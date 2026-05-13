"""Parallel inference runner for the blackbox SWE-agent recipe.

Creates an LLM server, GatewayServingRuntime, and OpenAICompatibleAgentFramework,
then runs agent sessions in parallel and reports resolve rate.

Usage (CLI):
    python examples/swe_agent_blackbox/parallel_infer.py \
        --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
        --data-path ~/data/swe_agent/swe_bench_verified.parquet \
        --max-samples 10
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from typing import Any

import numpy as np
import ray
from tensordict import TensorDict

from verl.utils import hf_tokenizer, tensordict_utils as tu
from verl.utils.transferqueue_utils import tq as _tq_mock
from verl.workers.rollout.llm_server import LLMServerManager

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.framework.types import SessionRewardContext
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime
from uni_agent.utils import auto_await

from examples.swe_agent_blackbox._helpers import detect_tool_parser
from examples.swe_agent_blackbox.agent_runner import agent_runner
from examples.swe_agent_blackbox.dataset import load_swe_dataset
from examples.swe_agent_blackbox.reward import reward_fn

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=os.getenv("VERL_LOGGING_LEVEL", "INFO"),
)
logger = logging.getLogger(__name__)


# =====================================================================
# Core inference function
# =====================================================================


def run_inference(
    *,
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
    completion_timeout: float = 600.0,
    tool_parser: str | None = None,
) -> dict[str, Any]:
    """Run parallel SWE-agent inference using the blackbox framework."""
    if not ray.is_initialized():
        ray.init()

    # 1. Init Hydra config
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
    logger.info("Loading dataset from: %s", data_path)
    samples = load_swe_dataset(data_path, max_samples=max_samples)
    logger.info("Loaded %d samples, %d rollout(s) each", len(samples), n)

    if not samples:
        raise ValueError("No samples to process")

    # 3. Create LLM server
    logger.info("Initializing LLM server manager...")
    llm_server_manager = LLMServerManager.create(config=config)

    # 4. Detect tool parser and create GatewayServingRuntime
    resolved_tool_parser = tool_parser
    if resolved_tool_parser is None:
        resolved_tool_parser = detect_tool_parser(model_path)
    logger.info("Using tool_parser=%r", resolved_tool_parser)

    llm_client = llm_server_manager.get_client()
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
    logger.info("Starting %d agent session(s)...", len(prompts))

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
        return await framework.generate_sequences(
            prompts,
            global_steps=0,
            partition_id="inference",
            num_sessions=n,
        )

    stats = _generate()

    # 7. Collect scores
    per_sample_scores = [0.0] * len(samples)
    sample_trajectory_counts = [0] * len(samples)
    for key, value in _tq_store.items():
        if not isinstance(value, dict) or "fields" not in value:
            continue
        fields = value["fields"]
        rm_scores = fields.get("rm_scores", None)
        if rm_scores is None:
            continue
        sample_idx = int(key.split("_")[1])
        score = float(rm_scores.sum(dim=-1).item())
        per_sample_scores[sample_idx] += score
        sample_trajectory_counts[sample_idx] += 1

    for i in range(len(samples)):
        if sample_trajectory_counts[i] > 0:
            per_sample_scores[i] /= sample_trajectory_counts[i]

    resolved_count = sum(1 for s in per_sample_scores if s > 0)
    overall_mean = float(np.mean(per_sample_scores)) if per_sample_scores else 0.0
    logger.info(
        "Resolved %d / %d samples (%.2f%%), mean score: %.4f",
        resolved_count, len(samples), 100.0 * resolved_count / max(len(samples), 1), overall_mean,
    )
    print(f"\n=> Resolved: {resolved_count}/{len(samples)} | Mean Score: {overall_mean:.4f}\n")

    # 8. Cleanup
    asyncio.run(gateway_runtime.shutdown())

    return {
        "stats": stats,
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

    config_dir = os.path.abspath("examples/swe_agent_blackbox/config")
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
    """Build a TensorDict batch from preprocessed samples, repeating each n times."""
    raw_prompts = []
    uids = []
    tools_kwargs_list = []
    for i, sample in enumerate(samples):
        for _ in range(n):
            raw_prompts.append(sample["raw_prompt"])
            uids.append(f"sample_{i}")
            tools_kwargs_list.append(sample.get("tools_kwargs", {}))
    return tu.get_tensordict(
        tensor_dict={
            "raw_prompt": raw_prompts,
            "uid": uids,
            "tools_kwargs": tools_kwargs_list,
        }
    )


# =====================================================================
# CLI entry point
# =====================================================================


def main():
    parser = argparse.ArgumentParser(description="SWE-Agent Blackbox Parallel Inference")
    parser.add_argument("--data-path", type=str, default="~/data/swe_agent/swe_bench_verified.parquet")
    parser.add_argument("--model-path", "--model", type=str, default="~/models/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--max-turns", type=int, default=100)
    parser.add_argument("--prompt-length", type=int, default=4096)
    parser.add_argument("--response-length", type=int, default=65536)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--engine", type=str, default="vllm", choices=["vllm", "sglang"])
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--n-gpus-per-node", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", "--tp", type=int, default=4)
    parser.add_argument("--tool-parser", type=str, default=None)
    args = parser.parse_args()

    os.environ["SWE_AGENT_MAX_TURNS"] = str(args.max_turns)

    run_inference(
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
