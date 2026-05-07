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
    output_dir: str | None = None,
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
        output_dir: If set, saves per-sample prompts, responses, and scores as JSONL.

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

    # 4. Create GatewayServingRuntime
    servers = list(zip(llm_server_manager.server_addresses, llm_server_manager.server_handles, strict=True))
    logger.info(f"Setting up gateway ({gateway_count} actor(s)) for {len(servers)} server(s)...")
    gateway_runtime = GatewayServingRuntime(
        servers=servers,
        load_balancer_handle=llm_server_manager.global_load_balancer,
        gateway_count=gateway_count,
        gateway_actor_kwargs={"tokenizer": hf_tokenizer(os.path.expanduser(model_path)), "host": "127.0.0.1"},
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
    print(prompts)
    print('!'*50)

    logger.info(f"Starting {len(prompts)} agent session(s)...")

    @auto_await
    async def _generate():
        return await framework.generate_sequences(prompts)

    output = _generate()
    print(dir(output))
    print('!'*50)

    # 7. Process results
    rm_scores = output["rm_scores"]
    score_per_row = rm_scores.sum(dim=-1).tolist()

    num_samples = len(samples)
    per_sample_scores = []
    for i in range(num_samples):
        start = i * n
        group = score_per_row[start : start + n]
        per_sample_scores.append(float(np.mean(group)))

    overall_mean = float(np.mean(per_sample_scores))
    logger.info(f"Overall Mean RM Score across {num_samples} samples: {overall_mean:.4f}")
    print(f"\n=> Overall Mean RM Score: {overall_mean:.4f}\n")

    # 8. Save output if requested
    # if output_dir:
    #     import json as _json

    #     os.makedirs(output_dir, exist_ok=True)
    #     out_path = os.path.join(output_dir, "results.jsonl")
    #     tokens_tensor = output.get("input_ids", output.get("tokens"))
    #     with open(out_path, "w") as _f:
    #         for i in range(len(prompts)):
    #             prompt_text = str(samples[i]["prompt"])
    #             response_ids = output["responses"][i].tolist()
    #             response_text = str(response_ids)
    #             record = {
    #                 "sample_idx": i,
    #                 "score": per_sample_scores[i] if i < len(per_sample_scores) else 0.0,
    #                 "num_turns": int(output.get("__num_turns__", [0])[i]) if "__num_turns__" in output else 0,
    #             }
    #             _f.write(_json.dumps(record) + "\n")
    #     logger.info(f"Saved results to {out_path}")

    # 9. Cleanup
    asyncio.run(gateway_runtime.shutdown())

    return {
        "output": output,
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
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save per-sample results as JSONL.")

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
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
