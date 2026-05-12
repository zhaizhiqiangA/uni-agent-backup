"""
Parallel inference runner using the blackbox agent framework.

Replaces the white-box AgentLoopManager with OpenAICompatibleAgentFramework.
Each prompt is run as an independent agent session through the gateway.

Usage as CLI:
    python examples/blackbox/parallel_infer.py \
        --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --agent-runner my_module.my_agent_runner \
        --reward-fn my_module.my_reward_fn

Usage as Python API:
    from examples.blackbox.parallel_infer import run_inference

    async def my_agent_runner(*, raw_prompt, session, sample_index):
        ...

    def my_reward_fn(ctx):
        return [1.0]

    run_inference(
        agent_runner=my_agent_runner,
        reward_fn=my_reward_fn,
        model_path="~/models/...",
        data_path="~/data/...",
    )
"""

import argparse
import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Any

import numpy as np
import ray
from datasets import load_dataset
from tensordict import TensorDict

from verl.utils import hf_tokenizer, tensordict_utils as tu
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.transferqueue_utils import tq as _tq_mock
from verl.workers.rollout.llm_server import LLMServerManager

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.framework.types import SessionHandle, SessionRewardContext
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime
from uni_agent.utils import auto_await

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", level=os.getenv("VERL_LOGGING_LEVEL", "INFO")
)
logger = logging.getLogger(__name__)


# =====================================================================
# Tool parser detection
# =====================================================================


def detect_tool_parser(model_path: str) -> str | None:
    """Detect the appropriate tool parser name from the model's tokenizer chat template.

    Inspects the ``tokenizer_config.json`` chat_template Jinja string to see
    how the model expects tool calls to be formatted.
    Returns a registered ``ToolParser`` name, or ``None`` if the template
    doesn't handle ``tools``.
    """
    tok_config_path = os.path.join(os.path.expanduser(model_path), "tokenizer_config.json")
    if not os.path.isfile(tok_config_path):
        logger.warning(f"Could not find tokenizer_config.json at {tok_config_path}")
        return None

    with open(tok_config_path) as f:
        cfg = json.load(f)
    template = cfg.get("chat_template", "")

    if "tools" not in template:
        logger.info("Model chat template does not reference 'tools' — no tool parser needed")
        return None

    # Qwen3-Coder format: <tool_call><function=name><parameter=key>val</parameter></function></tool_call>
    if "<function=" in template and "<parameter=" in template:
        logger.info("Detected Qwen3-Coder tool format → tool_parser='qwen3_coder'")
        return "qwen3_coder"

    # Qwen3 base / Hermes format: <tool_call>{"name": ..., "arguments": ...}</tool_call>
    if '\\"name\\"' in template or '"name"' in template:
        logger.info("Detected JSON tool format → tool_parser='hermes'")
        return "hermes"

    # Fallback: unknown format
    logger.warning(f"Could not determine tool parser for chat_template (tools section present but format unrecognized)")
    return None


# =====================================================================
# Core inference function (Python API)
# =====================================================================


def run_inference(
    *,
    agent_runner: Callable[..., Awaitable[Any]],
    reward_fn: Callable[[SessionRewardContext], list[float]],
    model_path: str,
    data_path: str,
    prompt_length: int = 4096,
    response_length: int = 65536,
    temperature: float = 0.8,
    top_p: float = 0.9,
    n: int = 1,
    max_samples: int = -1,
    engine: str = "vllm",
    nnodes: int = 1,
    n_gpus_per_node: int = 8,
    tensor_parallel_size: int = 4,
    gateway_count: int = 1,
    completion_timeout: float = 300.0,
    tool_parser: str | None = None,
) -> dict[str, Any]:
    """Run parallel agent inference using the blackbox framework.

    Args:
        agent_runner: Async callable implementing the agent behavior.
            Signature: async def fn(*, raw_prompt, session: SessionHandle, sample_index: int) -> Any
        reward_fn: Callable scoring trajectories after session finalization.
            Signature: def fn(ctx: SessionRewardContext) -> list[float]
        model_path: Path to the model checkpoint.
        data_path: Path to the input dataset (Parquet).
        prompt_length: Maximum prompt length in tokens.
        response_length: Maximum response length in tokens.
        temperature: Sampling temperature.
        top_p: Nucleus sampling top-p.
        n: Number of rollouts per prompt.
        max_samples: Max samples to process (-1 = all).
        engine: Inference engine ("vllm" or "sglang").
        nnodes: Number of nodes.
        n_gpus_per_node: GPUs per node.
        tensor_parallel_size: TP size for the model.
        gateway_count: Number of gateway actors.
        completion_timeout: Timeout for session completion.
        tool_parser: Tool parser name for extracting structured tool calls from
            model output. If ``None``, auto-detected from the model's chat
            template. Set to ``""`` to disable tool parsing entirely.

    Returns:
        Dict with keys: "output" (TensorDict), "mean_score" (float),
        "per_sample_scores" (list[float]).
    """
    if not ray.is_initialized():
        ray.init()

    # 1. Load config from Hydra (for rollout/model settings)
    config = _init_hydra_config(
        model_path=model_path,
        engine=engine,
        prompt_length=prompt_length,
        response_length=response_length,
        temperature=temperature,
        top_p=top_p,
        n=n,
        nnodes=nnodes,
        n_gpus_per_node=n_gpus_per_node,
        tensor_parallel_size=tensor_parallel_size,
    )

    # 2. Load dataset
    logger.info(f"Loading dataset from: {data_path}")
    samples = load_dataset("parquet", data_files=os.path.expanduser(data_path), split="train").to_list()
    logger.info(samples[0]['prompt'])
    if max_samples > 0:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} samples, {n} rollout(s) each")

    if not samples:
        raise ValueError("No samples to process")

    # 3. Create LLM server manager
    logger.info("Initializing LLM server manager...")
    llm_server_manager = LLMServerManager.create(config=config)

    # 4. Detect tool parser and create GatewayServingRuntime
    resolved_tool_parser = tool_parser
    if resolved_tool_parser is None:
        resolved_tool_parser = detect_tool_parser(model_path)
    logger.info(f"Using tool_parser={resolved_tool_parser!r}")

    llm_client = llm_server_manager.get_client()
    servers = list(zip(llm_server_manager.server_addresses, llm_server_manager.server_handles, strict=True))
    logger.info(f"Setting up gateway ({gateway_count} actor(s)) for {len(servers)} server(s)...")
    gateway_actor_kwargs = {
        "tokenizer": hf_tokenizer(os.path.expanduser(model_path)),
        "host": "127.0.0.1",
        "base_sampling_params": {"temperature": temperature, "top_p": top_p},
    }
    if resolved_tool_parser:
        gateway_actor_kwargs["tool_parser_name"] = resolved_tool_parser
    gateway_runtime = GatewayServingRuntime(
        llm_client=llm_client,
        gateway_count=gateway_count,
        gateway_actor_kwargs=gateway_actor_kwargs,
    )

    # 5. Create framework
    framework = OpenAICompatibleAgentFramework(
        session_runtime=gateway_runtime,
        agent_runner=agent_runner,
        reward_fn=reward_fn,
        pad_token_id=0,
        wait_for_completion_after_agent_run=True,
        completion_timeout=completion_timeout,
    )

    # 6. Build prompts and run
    prompts = _build_prompts(samples, n)

    logger.info(f"Starting {len(prompts)} agent session(s)...")

    # Patch the mock TransferQueue with an in-memory store so trajectories
    # emitted by the framework's generate_sequences() are captured locally.
    _tq_store: dict[str, Any] = {}

    async def _dummy_kv_put(key, partition_id=None, tag=None, **kwargs):
        _tq_store[key] = tag

    async def _dummy_kv_batch_put(keys=None, fields=None, tags=None, partition_id=None, **kwargs):
        for i, key in enumerate(keys):
            _tq_store[key] = {"fields": fields, "tag": tags[i] if tags else None}

    _tq_mock.async_kv_put = _dummy_kv_put
    _tq_mock.async_kv_batch_put = _dummy_kv_batch_put

    @auto_await
    async def _generate():
        stats = await framework.generate_sequences(
            prompts,
            global_steps=0,
            partition_id="inference",
            num_sessions=n,
        )
        return stats

    output = _generate()

    # 7. Extract reward scores from the in-memory TQ store.
    # Each trajectory's rm_scores is a zero-filled tensor with the reward
    # score placed at the last position (see _trajectory_to_tq_field_and_tag).
    per_sample_scores = [0.0] * len(samples)
    sample_trajectory_counts = [0] * len(samples)
    for key, value in _tq_store.items():
        if not isinstance(value, dict) or "fields" not in value:
            continue
        fields = value["fields"]
        # _list_of_tq_fields_to_tensordict stores each _trajectory_to_tq_field
        # as an entry in a TensorDict keyed by "fields".
        rm_scores = fields.get("rm_scores", None)
        if rm_scores is None:
            continue
        # Each key is formatted as "{uid}_{session_id}_{index}" — extract sample index
        sample_idx = int(key.split("_")[1])
        score = float(rm_scores.sum(dim=-1).item())
        per_sample_scores[sample_idx] += score
        sample_trajectory_counts[sample_idx] += 1

    num_samples = len(samples)
    for i in range(num_samples):
        if sample_trajectory_counts[i] > 0:
            per_sample_scores[i] /= sample_trajectory_counts[i]

    overall_mean = float(np.mean(per_sample_scores)) if per_sample_scores else 0.0
    logger.info(f"Overall Mean RM Score across {num_samples} samples: {overall_mean:.4f}")
    print(f"\n=> Overall Mean RM Score: {overall_mean:.4f}\n")

    # 8. Cleanup
    asyncio.run(gateway_runtime.shutdown())

    return {
        "stats": output,
        "mean_score": overall_mean,
        "per_sample_scores": per_sample_scores,
    }


# =====================================================================
# Helpers
# =====================================================================


def _init_hydra_config(
    *,
    model_path: str,
    engine: str,
    prompt_length: int,
    response_length: int,
    temperature: float,
    top_p: float,
    n: int,
    nnodes: int,
    n_gpus_per_node: int,
    tensor_parallel_size: int,
) -> Any:
    """Initialize Hydra config with rollout/model settings."""
    from hydra import compose, initialize_config_dir

    config_dir = os.path.abspath("examples/blackbox/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="parallel_infer")

    config.actor_rollout_ref.model.path = os.path.expanduser(model_path)
    config.actor_rollout_ref.rollout.name = engine
    config.actor_rollout_ref.rollout.mode = "async"
    config.actor_rollout_ref.rollout.prompt_length = prompt_length
    config.actor_rollout_ref.rollout.response_length = response_length
    config.actor_rollout_ref.rollout.max_model_len = prompt_length + response_length + 1024
    config.actor_rollout_ref.rollout.n = n
    config.actor_rollout_ref.rollout.tensor_model_parallel_size = tensor_parallel_size
    config.actor_rollout_ref.rollout.gpu_memory_utilization = 0.9
    config.actor_rollout_ref.rollout.temperature = temperature
    config.actor_rollout_ref.rollout.top_p = top_p
    config.actor_rollout_ref.rollout.val_kwargs.temperature = temperature
    config.actor_rollout_ref.rollout.val_kwargs.top_p = top_p
    config.actor_rollout_ref.rollout.calculate_log_probs = True
    config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns = 100
    config.actor_rollout_ref.rollout.multi_turn.max_parallel_calls = 1
    config.actor_rollout_ref.rollout.nnodes = nnodes
    config.actor_rollout_ref.rollout.n_gpus_per_node = n_gpus_per_node
    config.trainer.nnodes = nnodes
    config.trainer.n_gpus_per_node = n_gpus_per_node
    return config


def _build_prompts(samples: list[dict], n: int) -> TensorDict:
    """Build a TensorDict batch from dataset samples, repeating each n times."""
    raw_prompts = []
    uids = []
    for i, sample in enumerate(samples):
        for _ in range(n):
            raw_prompts.append(sample["prompt"])
            uids.append(f"sample_{i}")
    return tu.get_tensordict(
        tensor_dict={
            "raw_prompt": raw_prompts,
            "uid": uids,
        }
    )


# =====================================================================
# CLI entry point
# =====================================================================


def main():
    parser = argparse.ArgumentParser(description="Uni-Agent Blackbox Parallel Inference Runner")
    parser.add_argument("--data-path", type=str, default="~/data/swe_agent/swe_bench_verified.parquet")
    parser.add_argument("--model-path", "--model", type=str, default="~/models/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--agent-runner", type=str, required=True, help="Fully qualified name of the agent_runner.")
    parser.add_argument("--reward-fn", type=str, required=True, help="Fully qualified name of the reward function.")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--prompt-length", type=int, default=4096)
    parser.add_argument("--response-length", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--engine", type=str, default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--n-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=4)
    parser.add_argument(
        "--tool-parser",
        type=str,
        default=None,
        help="Tool parser name (hermes, qwen3_coder, gpt-oss). Auto-detected from chat template if omitted.",
    )

    args = parser.parse_args()

    agent_runner = load_class_from_fqn(args.agent_runner, "agent_runner")
    reward_fn = load_class_from_fqn(args.reward_fn, "reward_fn")

    run_inference(
        agent_runner=agent_runner,
        reward_fn=reward_fn,
        model_path=args.model_path,
        data_path=args.data_path,
        prompt_length=args.prompt_length,
        response_length=args.response_length,
        temperature=args.temperature,
        top_p=args.top_p,
        n=args.n,
        max_samples=args.max_samples,
        engine=args.engine,
        nnodes=args.nnodes,
        n_gpus_per_node=args.n_gpus_per_node,
        tensor_parallel_size=args.tensor_parallel_size,
        tool_parser=args.tool_parser,
    )


if __name__ == "__main__":
    main()
