"""Level 4 test: mini_swe_agent_runner + r2e-gym dataset + Qwen3.5-9B.

Usage:
    python -m examples.swe_agent_blackbox.test_r2e_mini_swe
"""
from __future__ import annotations

import asyncio
import logging
import os
from uuid import uuid4

import numpy as np
import ray

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.utils import hf_tokenizer
from verl.utils.transferqueue_utils import tq as _tq_mock
from verl.workers.rollout.llm_server import LLMServerManager

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime

from examples.swe_agent_blackbox.dataset import load_swe_dataset
from examples.swe_agent_blackbox.mini_swe_agent_runner import agent_runner as mini_swe_agent_runner
from examples.swe_agent_blackbox.parallel_infer import _init_hydra_config
from examples.swe_agent_blackbox.reward import reward_fn
from examples.swe_agent_blackbox.utils import detect_tool_parser

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=os.getenv("VERL_LOGGING_LEVEL", "INFO"),
    force=True,
)
logger = logging.getLogger(__name__)

# ── Config ──────────────────────────────────────────────────────────
MODEL_PATH = "/data1/models/Qwen/Qwen3.5-9B"
DATA_PATH = "/tmp/r2e_local_8.parquet"
PROMPT_LENGTH = 4096
RESPONSE_LENGTH = 16384
TEMPERATURE = 0.0
TOP_P = 0.9
N_GPU = 8
TP = 4
MAX_SAMPLES = 1


def main():
    if not ray.is_initialized():
        ray.init()

    config = _init_hydra_config(
        model_path=MODEL_PATH,
        engine="vllm",
        prompt_length=PROMPT_LENGTH,
        response_length=RESPONSE_LENGTH,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        n=1,
        nnodes=1,
        n_gpus_per_node=N_GPU,
        tensor_parallel_size=TP,
    )

    logger.info("Loading r2e dataset from: %s", DATA_PATH)
    samples = load_swe_dataset(DATA_PATH, max_samples=MAX_SAMPLES)
    logger.info("Loaded %d r2e sample(s)", len(samples))

    logger.info("Initializing LLM server...")
    llm_server_manager = LLMServerManager.create(config=config)

    resolved_tool_parser = detect_tool_parser(MODEL_PATH)
    logger.info("tool_parser=%r", resolved_tool_parser)

    llm_client = llm_server_manager.get_client()
    gateway_actor_kwargs = {
        "tokenizer": hf_tokenizer(MODEL_PATH),
        "host": "127.0.0.1",
        "base_sampling_params": {"temperature": TEMPERATURE, "top_p": TOP_P},
    }
    if resolved_tool_parser:
        gateway_actor_kwargs["tool_parser_name"] = resolved_tool_parser

    gateway_runtime = GatewayServingRuntime(
        llm_client=llm_client,
        gateway_count=1,
        gateway_actor_kwargs=gateway_actor_kwargs,
    )

    framework = OpenAICompatibleAgentFramework(
        session_runtime=gateway_runtime,
        agent_runner=mini_swe_agent_runner,
        reward_fn=reward_fn,
        pad_token_id=0,
        wait_for_completion_after_agent_run=True,
        completion_timeout=600.0,
    )

    from tensordict import TensorDict
    from verl.utils import tensordict_utils as _tu

    tools_kwargs_list = []
    for sample in samples:
        tk = (sample.get("extra_info") or {}).get("tools_kwargs", {})
        tools_kwargs_list.append(tk)

    raw_prompts = [sample["prompt"] for sample in samples]
    uids = [str(uuid4()) for _ in samples]
    td = TensorDict({"uid": uids}, batch_size=[len(samples)])
    _tu.assign_non_tensor_stack(td, "raw_prompt", raw_prompts)
    _tu.assign_non_tensor_stack(td, "tools_kwargs", tools_kwargs_list)
    batch = DataProto(batch=td, meta_info={})

    _tq_store: dict = {}

    async def _dummy_kv_put(key, partition_id=None, tag=None, **kwargs):
        _tq_store[key] = tag

    async def _dummy_kv_batch_put(keys=None, fields=None, tags=None, partition_id=None, **kwargs):
        for i, key in enumerate(keys):
            _tq_store[key] = {"fields": fields, "tag": tags[i] if tags else None}

    _tq_mock.async_kv_put = _dummy_kv_put
    _tq_mock.async_kv_batch_put = _dummy_kv_batch_put

    async def _run():
        logger.info("Starting framework.generate_sequences...")
        result = await framework.generate_sequences(
            batch.batch,
            global_steps=0,
            partition_id="inference",
            num_sessions=1,
        )
        logger.info("generate_sequences returned: %s", result)
        return result

    stats = asyncio.run(_run())

    # Collect scores
    scores = []
    for key, value in _tq_store.items():
        if isinstance(value, dict) and "fields" in value:
            rm = value["fields"].get("rm_scores")
            if rm is not None:
                scores.append(float(rm.float().mean().item()))

    resolved = sum(1 for s in scores if s > 0)
    mean = float(np.mean(scores)) if scores else 0.0
    print(f"\n=> r2e Resolved: {resolved}/{len(scores)} | Mean Score: {mean:.4f}\n")

    asyncio.run(gateway_runtime.shutdown())


if __name__ == "__main__":
    main()
