"""
Mini-SWE-Agent runner for the blackbox agent framework.

Uses mini-swe-agent's ``DefaultAgent`` with ``LitellmModel`` configured
to route LLM calls through the gateway via ``api_base``.

Usage with parallel_infer.py:
    python examples/blackbox/parallel_infer.py \
        --agent-runner examples.blackbox.mini_swe_agent_runner.agent_runner \
        --reward-fn examples.blackbox.mini_swe_agent_runner.reward_fn \
        --model-path ~/models/... \
        --data-path ~/data/...
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel

logger = logging.getLogger(__name__)


async def agent_runner(*, raw_prompt, session, sample_index: int) -> dict[str, Any]:
    """Agent runner using mini-swe-agent's DefaultAgent + LitellmModel.

    ``LitellmModel`` is pointed at the gateway URL (``session.base_url``)
    via ``api_base``, so all LLM calls are intercepted by the framework.
    """
    gateway_url = session.base_url
    assert gateway_url is not None, "session.base_url must be set"

    task = _extract_task(raw_prompt)

    # LitellmModel configured to route through the gateway
    model = LitellmModel(
        model_name="openai/default",
        cost_tracking="ignore_errors",
        model_kwargs={
            "api_base": gateway_url,
            "api_key": "not-needed",
        },
    )

    # Local bash environment for tool execution
    env = LocalEnvironment()

    # Mini-SWE-Agent with step limit
    agent = DefaultAgent(
        model=model,
        env=env,
        system_template=_DEFAULT_SYSTEM_TEMPLATE,
        instance_template=_DEFAULT_INSTANCE_TEMPLATE,
        step_limit=int(os.environ.get("MSWEA_STEP_LIMIT", "50")),
        cost_limit=0.0,  # 0 = no limit
        output_path=None,   # save outputs to a json file for debugging
    )

    try:
        result = agent.run(task=task)
        exit_status = result.get("exit_status", "unknown")
        submission = result.get("submission", "")

        logger.info(f"Agent done: exit_status={exit_status}, calls={agent.n_calls}")

        reward_info = {
            "score": _compute_score(exit_status, submission),
            "exit_status": exit_status,
            "n_calls": agent.n_calls,
            "submission_len": len(submission),
        }

    except Exception as e:
        logger.error(f"Agent failed for sample {sample_index}: {e}")
        reward_info = {
            "score": 0.0,
            "exit_status": type(e).__name__,
            "n_calls": 0,
            "submission_len": 0,
        }

    # Notify the gateway that the session is complete
    complete_url = gateway_url.removesuffix("/v1") + "/complete"
    async with httpx.AsyncClient(timeout=10.0) as client:
        await client.post(complete_url, json={"reward_info": reward_info})

    return reward_info


def reward_fn(ctx) -> list[float]:
    """Score trajectories from the session reward_info."""
    return [float(traj.reward_info.get("score", 0.0)) for traj in ctx.trajectories]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_task(raw_prompt: str | list[dict]) -> str:
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list):
        parts = []
        for msg in raw_prompt:
            c = msg.get("content", "")
            if isinstance(c, list):
                parts.append("".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c))
            else:
                parts.append(str(c))
        return "\n".join(parts)
    return str(raw_prompt)


def _compute_score(exit_status: str, submission: str) -> float:
    """Heuristic score: 1.0 if submitted with content, 0.0 otherwise."""
    if exit_status == "submitted" and submission.strip():
        return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Prompt templates (matching mini-swe-agent defaults)
# ---------------------------------------------------------------------------

_DEFAULT_SYSTEM_TEMPLATE = """You are a software engineering agent, tasked with solving issues in code repositories.
You have access to a bash shell. When you are finished, run the submit command.
"""

_DEFAULT_INSTANCE_TEMPLATE = """{{ task }}"""
