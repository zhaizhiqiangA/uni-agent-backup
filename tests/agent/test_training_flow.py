"""
Test script that validates the blackbox training flow with mock agent_runner/reward_fn.

Exercises:
1. GatewayServingRuntime + OpenAICompatibleAgentFramework (same as minimal_e2e.py)
2. Framework TensorDict output format
3. Bridge → TransferQueue entry format
4. Data integrity between input prompts and TQ entries

This is a CPU-only test that doesn't require GPUs or real model weights.
Run from repo root:
    python examples/blackbox/test_training_flow.py
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np
import ray
import torch

try:
    import transfer_queue as tq
except ImportError:
    print("Please install TQ by calling `pip install TransferQueue==0.1.6` and try again.")
    from verl.utils.transferqueue_utils import tq  # type: ignore[no-redef]

from tensordict import TensorDict
from tensordict.tensorclass import NonTensorStack

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.framework.types import SessionRewardContext
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime
from verl.utils import tensordict_utils as tu
from verl.workers.rollout.replica import TokenOutput

# Bridge function inlined from examples/blackbox/train.py to avoid heavy module imports
def _get_num_turns(output: TensorDict, row_idx: int) -> int:
    try:
        val = tu.get(output, "__num_turns__")
        if isinstance(val, (list, tuple)):
            return int(val[row_idx])
        if isinstance(val, NonTensorStack):
            return int(val[row_idx].data)
        if hasattr(val, "shape") and len(val.shape) > 0:
            return int(val[row_idx].item())
        return int(val)
    except (KeyError, TypeError, IndexError, ValueError):
        return 0

def bridge_framework_output_to_tq(output: TensorDict, global_steps: int, partition_id: str = "train"):
    from verl.utils.tensordict_utils import list_of_dict_to_tensordict as _lodtt
    batch_size = output.shape[0]
    uid_raw = output.get("uid", None)
    if uid_raw is not None and hasattr(uid_raw, "tolist"):
        uids = [str(u) for u in uid_raw.tolist()]
    else:
        uids = [f"_{global_steps}_{i}" for i in range(batch_size)]
    keys, rows, tags, counters = [], [], [], {}
    for i in range(batch_size):
        uid = uids[i] if i < len(uids) else f"_{global_steps}_{i}"
        c = counters.get(uid, 0); counters[uid] = c + 1
        key = f"{uid}_{c}_0"
        plen = int(output["attention_mask"][i, :output["prompts"].shape[1]].sum().item())
        rlen = int(output["response_mask"][i].sum().item())
        if rlen == 0: continue
        r = {"uid": uid, "global_steps": global_steps,
            "prompts": output["prompts"][i][:plen].clone(),
            "responses": output["responses"][i][:rlen].clone(),
            "response_mask": output["response_mask"][i][:rlen].clone(),
            "input_ids": output["input_ids"][i][:plen+rlen].clone(),
            "position_ids": output["position_ids"][i][..., :plen+rlen].clone(),
            "loss_mask": output["response_mask"][i][:rlen].clone(),
            "num_turns": _get_num_turns(output, i)}
        if "rollout_log_probs" in output:
            r["rollout_log_probs"] = output["rollout_log_probs"][i][:rlen].clone()
        if "rm_scores" in output and rlen > 0:
            rm = torch.zeros(rlen); rm[-1] = float(output["rm_scores"][i][:rlen].sum().item())
            r["rm_scores"] = rm
        keys.append(key); rows.append(r)
        tags.append({"global_steps": global_steps, "status": "success",
                     "prompt_len": plen, "response_len": rlen, "seq_len": plen + rlen})
    if not rows: return [], []
    tq.kv_batch_put(keys=keys, fields=_lodtt(rows), tags=tags, partition_id=partition_id)
    return keys, tags


# =====================================================================
# Mock components
# =====================================================================


class MinimalTokenizer:
    """Minimal tokenizer stub that maps characters to/from their ASCII codes."""

    pad_token_id = 0
    eos_token_id = ord("\n")

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, tools=None, **kwargs):
        del tools, kwargs
        parts = []
        for message in messages:
            parts.append(f"{message['role']}:{self._normalize_content(message.get('content', ''))}\n")
        if add_generation_prompt:
            parts.append("assistant:")
        text = "".join(parts)
        if tokenize:
            return [ord(char) for char in text]
        return text

    def decode(self, token_ids, skip_special_tokens=True):
        del skip_special_tokens
        return "".join(chr(tid) if 32 <= tid < 127 else "?" for tid in token_ids)

    def encode(self, text, add_special_tokens=False):
        del add_special_tokens
        return [ord(char) for char in text]

    @staticmethod
    def _normalize_content(content):
        if isinstance(content, list):
            return "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        return str(content) if content is not None else ""


@ray.remote
class MockRolloutServer:
    """Mock LLM server that returns a fixed response."""

    def __init__(self, response_text: str = "HELLO"):
        self.response_text = response_text
        self.calls: list[dict[str, Any]] = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, image_data=None, video_data=None):
        del image_data, video_data
        self.calls.append({
            "request_id": request_id,
            "prompt_ids": list(prompt_ids),
            "sampling_params": dict(sampling_params),
        })
        token_ids = [ord(char) for char in self.response_text]
        return TokenOutput(
            token_ids=token_ids,
            log_probs=[-0.1] * len(token_ids),
            stop_reason="completed",
        )

    def get_calls(self):
        return list(self.calls)


def build_prompts(n: int = 2) -> TensorDict:
    """Build a minimal batch TensorDict with n prompts."""
    prompts = []
    uids = []
    for i in range(n):
        prompts.append([{"role": "user", "content": f"Task {i}"}])
        uids.append(f"test-{i}")
    return tu.get_tensordict(
        tensor_dict={
            "raw_prompt": prompts,
            "uid": uids,
        }
    )


# =====================================================================
# Mock agent_runner and reward_fn (plain functions, as in the config)
# =====================================================================


async def mock_agent_runner(*, raw_prompt, session, sample_index):
    """Mock agent that calls the gateway and provides reward info."""
    import httpx

    assert session.base_url is not None, "session.base_url must be set"

    async with httpx.AsyncClient(timeout=10.0) as client:
        # First LLM call via gateway
        chat_resp = await client.post(
            f"{session.base_url}/chat/completions",
            json={
                "model": "mock-model",
                "messages": raw_prompt,
                "temperature": 0.0,
            },
        )
        chat_resp.raise_for_status()
        chat_data = chat_resp.json()

        # Complete the session with reward info
        reward_info = {"score": 1.0 - sample_index * 0.3, "label": f"sample-{sample_index}"}
        complete_resp = await client.post(
            session.base_url.removesuffix("/v1") + "/complete",
            json={"reward_info": reward_info},
        )
        complete_resp.raise_for_status()

    return chat_data["choices"][0]["message"]["content"], reward_info


def mock_reward_fn(ctx: SessionRewardContext) -> list[float]:
    """Mock reward: return the score from reward_info."""
    return [float(traj.reward_info["score"]) for traj in ctx.trajectories]


# =====================================================================
# Validation helpers
# =====================================================================


def check(message: str, condition: bool):
    """Assert and print a check result."""
    if condition:
        print(f"  ✅ {message}")
    else:
        print(f"  ❌ {message}")
        raise AssertionError(message)


def check_td_output(output: TensorDict, n: int):
    """Validate the framework's TensorDict output format."""
    print("\n1. Framework TensorDict output:")
    fields = {
        "prompts": ("shape", lambda x: x.shape == (n, max(0, x.shape[1]))),
        "responses": ("shape", lambda x: x.shape[0] == n),
        "response_mask": ("shape", lambda x: x.shape[0] == n),
        "input_ids": ("shape", lambda x: x.shape[0] == n),
        "attention_mask": ("shape", lambda x: x.shape[0] == n),
        "position_ids": ("shape", lambda x: x.shape[0] == n),
        "rm_scores": ("shape", lambda x: x.shape[0] == n),
    }
    for key, (desc, check_fn) in fields.items():
        assert key in output, f"Missing field: {key}"
        val = output[key]
        check(f"{key} present, {desc}={tuple(val.shape)}", check_fn(val))

    uids = tu.get(output, "uid")
    check(f"uid non-tensor field present: {uids}", uids is not None)
    check(f"uid count matches batch: {len(uids)} == {n}", len(uids) == n)

    num_turns = tu.get(output, "__num_turns__")
    check(f"__num_turns__ present: {num_turns}", num_turns is not None)

    if "rollout_log_probs" in output:
        rlp = output["rollout_log_probs"]
        check(f"rollout_log_probs present, shape={tuple(rlp.shape)}", rlp.shape[0] == n)

    print(f"  → TensorDict batch_size={output.shape[0]}")


def check_tq_entries(keys: list[str], tags: list[dict], n: int):
    """Validate the bridge output format."""
    print("\n2. Bridge → TQ entries:")
    check(f"produced {len(keys)} keys", len(keys) == n)
    check(f"produced {len(tags)} tags", len(tags) == n)

    for key, tag in zip(keys, tags):
        parts = key.rsplit("_", 2)
        check(f"key format valid: {key}", len(parts) == 3 and parts[2] == "0")
        assert "global_steps" in tag, f"Missing global_steps in tag for {key}"
        assert "status" in tag, f"Missing status in tag for {key}"
        assert tag["status"] == "success", f"Expected success status for {key}"
        assert "prompt_len" in tag, f"Missing prompt_len in tag for {key}"
        assert "response_len" in tag, f"Missing response_len in tag for {key}"
        assert "seq_len" in tag, f"Missing seq_len in tag for {key}"
        assert tag["seq_len"] == tag["prompt_len"] + tag["response_len"], (
            f"seq_len mismatch for {key}: {tag['seq_len']} != {tag['prompt_len']} + {tag['response_len']}"
        )
        print(f"  ✓ key={key}: prompt_len={tag['prompt_len']}, "
              f"response_len={tag['response_len']}, seq_len={tag['seq_len']}")


def check_tq_data(keys: list[str], n: int):
    """Validate data stored in TQ entries matches expectations."""
    print("\n3. TQ data integrity:")
    required_fields = ["uid", "prompts", "responses", "response_mask", "input_ids",
                       "position_ids", "loss_mask", "num_turns", "rm_scores"]
    select_fields = required_fields + ["rollout_log_probs", "global_steps"]

    data = tq.kv_batch_get(keys=keys, partition_id="train", select_fields=select_fields)

    for field in required_fields:
        assert field in data, f"Missing field in TQ: {field}"
        check(f"{field} present in TQ", field in data)

    # Check each required field has values of length == n
    for field in ["prompts", "responses", "response_mask", "input_ids", "rm_scores"]:
        val = data[field]
        check(f"{field} present and non-empty", val is not None and len(val) == n)

    # Check rm_scores: reward at last position per row
    rm_scores = data["rm_scores"]
    resp_mask = data["response_mask"]
    for i in range(n):
        resp_len = int(resp_mask[i].sum().item())
        if resp_len > 0 and rm_scores.shape[1] >= resp_len:
            row_scores = rm_scores[i, :resp_len]
            reward_val = float(row_scores.sum().item())
            check(f"row {i}: rm_scores sum={reward_val:.4f}", reward_val > 0)
            last_pos = float(row_scores[-1].item())
            check(f"row {i}: reward at last position ({last_pos:.4f})", last_pos > 0)

    # Check num_turns
    num_turns_raw = data.get("num_turns")
    if num_turns_raw is not None:
        if hasattr(num_turns_raw, "tolist"):
            nt_list = num_turns_raw.tolist()
        else:
            nt_list = [num_turns_raw[i] for i in range(n)]
        for i, nt in enumerate(nt_list):
            check(f"row {i}: num_turns={nt}", nt >= 0)

    # Check uids
    uid_raw = data.get("uid")
    if uid_raw is not None:
        if hasattr(uid_raw, "tolist"):
            uids = uid_raw.tolist()
        else:
            uids = [uid_raw[i] for i in range(n)]
        check(f"uids match keys ({len(uids)} entries)", len(uids) == len(keys))
        for i, (key, uid) in enumerate(zip(keys, uids)):
            check(f"row {i}: key starts with uid '{uid}'", key.startswith(str(uid)))

    # Check global_steps
    gs_raw = data.get("global_steps")
    if gs_raw is not None:
        if hasattr(gs_raw, "tolist"):
            gs_list = gs_raw.tolist()
        else:
            gs_list = [gs_raw[i] for i in range(n)]
        for i, step in enumerate(gs_list):
            check(f"row {i}: global_steps={step}", step > 0)


# =====================================================================
# Main test flow
# =====================================================================


async def run_test() -> dict[str, Any]:
    """Run the full test flow and return results."""
    from verl.workers.rollout.llm_server import GlobalRequestLoadBalancer

    started_ray = False
    runtime: GatewayServingRuntime | None = None
    results: dict[str, Any] = {}

    # TQ must be initialized before Ray (SimpleStorage uses shared memory)
    from omegaconf import OmegaConf
    tq.init(OmegaConf.create({
        "enable": True,
        "backend": {"storage_backend": "SimpleStorage"},
        "SimpleStorage": {"total_storage_size": 100000, "num_data_storage_units": 2},
    }))

    if not ray.is_initialized():
        ray.init(ignore_reinit_error=True, include_dashboard=False, num_cpus=2)
        started_ray = True

    try:
        # ---- Setup ----
        n_prompts = 2
        tokenizer = MinimalTokenizer()
        rollout_server = MockRolloutServer.remote("HELLO")
        print("Creating load balancer...", flush=True)
        load_balancer = GlobalRequestLoadBalancer.remote(servers={"server-0": rollout_server})

        runtime = GatewayServingRuntime(
            servers=[("server-0", rollout_server)],
            load_balancer_handle=load_balancer,
            gateway_count=1,
            gateway_actor_kwargs={
                "tokenizer": tokenizer,
                "host": "127.0.0.1",
            },
        )

        framework = OpenAICompatibleAgentFramework(
            session_runtime=runtime,
            agent_runner=mock_agent_runner,
            reward_fn=mock_reward_fn,
            pad_token_id=tokenizer.pad_token_id,
            wait_for_completion_after_agent_run=True,
            completion_timeout=10.0,
        )

        # ---- Generate sequences ----
        prompts = build_prompts(n_prompts)
        print("Running generate_sequences...", flush=True)
        output = await framework.generate_sequences(prompts)

        print(f"\n{'=' * 60}")
        print("BLACKBOX TRAINING FLOW TEST")
        print(f"{'=' * 60}")

        # ---- Validate framework output ----
        check_td_output(output, n_prompts)

        # ---- Bridge to TQ ----
        global_steps = 1
        keys, tags = bridge_framework_output_to_tq(
            output,
            global_steps=global_steps,
            partition_id="train",
        )

        # ---- Validate bridge output ----
        check_tq_entries(keys, tags, n_prompts)
        check_tq_data(keys, n_prompts)

        # ---- Verify rollout server received calls ----
        rollout_calls = ray.get(rollout_server.get_calls.remote())
        print(f"\n4. Rollout server calls:")
        check(f"received {len(rollout_calls)} generation calls", len(rollout_calls) == n_prompts)
        # Only /chat/completions goes through the rollout server; /complete hits the gateway directly

        # ---- TQ cleanup ----
        tq.kv_clear(keys=keys, partition_id="train")

        results = {
            "passed": True,
            "n_prompts": n_prompts,
            "n_trajectories": len(output),
            "n_tq_entries": len(keys),
            "n_rollout_calls": len(rollout_calls),
            "fields_in_output": list(output.keys()),
        }

    except Exception as e:
        print(f"\n  ❌ Test failed: {e}")
        results = {"passed": False, "error": str(e)}
        raise
    finally:
        if runtime is not None:
            await runtime.shutdown()
        if started_ray and ray.is_initialized():
            ray.shutdown()

    return results


def main():
    """Entry point."""
    import asyncio
    try:
        results = asyncio.run(run_test())
        print(f"\n{'=' * 60}")
        if results.get("passed"):
            print("RESULT: ✅ All checks passed")
        else:
            print(f"RESULT: ❌ Failed - {results.get('error', 'unknown error')}")
        print(json.dumps(results, indent=2, default=str))
    except Exception as e:
        print(f"\nRESULT: ❌ Fatal error - {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
