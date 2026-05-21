"""Reward evaluation for the blackbox SWE-agent recipe.

Delegates to white-box reward specs (SWEBenchRewardSpec, R2EGymRewardSpec)
for evaluation logic, keeping only the session-store bookkeeping here.
"""

from __future__ import annotations

import logging
import os

from uni_agent.blackbox.framework.types import SessionRewardContext
from uni_agent.interaction.env import AgentEnv

from examples.swe_agent_blackbox.utils import _active_sessions, pop_session

logger = logging.getLogger(__name__)

# Map data_source to white-box reward spec class (lazy to avoid hard dep on r2egym).
_SPEC_CLASSES: dict[str, type] = {}


def _get_spec_class(data_source: str) -> type | None:
    if not _SPEC_CLASSES:
        from uni_agent.reward.swe_bench import SWEBenchRewardSpec
        _SPEC_CLASSES["swe_bench"] = SWEBenchRewardSpec
        try:
            from uni_agent.reward.r2e_gym import R2EGymRewardSpec
            _SPEC_CLASSES["r2e_gym"] = R2EGymRewardSpec
        except Exception:
            pass
    return _SPEC_CLASSES.get(data_source)


async def reward_fn(ctx: SessionRewardContext) -> list[float]:
    """Score trajectories by evaluating the agent's submission in the sandbox.

    For each trajectory, retrieves env + metadata from session store,
    delegates evaluation to the appropriate white-box reward spec,
    and closes the env.
    """
    eval_timeout = int(os.environ.get("SWE_AGENT_EVAL_TIMEOUT", "600"))

    print(f"[REWARD] reward_fn called, {len(ctx.trajectories)} trajectories", flush=True)

    # Group trajectories by session_id — one session may produce multiple
    # trajectories (context overflow → gateway splits into segments).
    # We only evaluate the session once using the shared env.
    from collections import OrderedDict

    seen_sessions: OrderedDict[str, bool] = OrderedDict()
    scores: list[float] = []

    for idx, trajectory in enumerate(ctx.trajectories):
        sid = trajectory.session_id
        is_last = (idx == len(ctx.trajectories) - 1) or (
            idx + 1 < len(ctx.trajectories) and ctx.trajectories[idx + 1].session_id != sid
        )

        if sid in seen_sessions:
            # Already evaluated this session — duplicate score from first occurrence
            scores.append(scores[seen_sessions[sid]])
            print(f"[REWARD] trajectory session_id={sid} (duplicate, reusing score)", flush=True)
            continue

        print(f"[REWARD] trajectory session_id={sid}", flush=True)

        # Only pop (consume) the session entry on the last trajectory for this session
        if is_last:
            entry = pop_session(sid)
        else:
            entry = _active_sessions.get(sid)

        if entry is None:
            logger.warning("No session entry for trajectory %s", sid)
            print(f"[REWARD] ERROR: no session entry for {sid}", flush=True)
            print(f"[REWARD] Active sessions: {list(_active_sessions.keys())}", flush=True)
            scores.append(0.0)
            seen_sessions[sid] = len(scores) - 1
            continue

        metadata: dict = entry["metadata"]
        env: AgentEnv | None = entry.get("env")

        # Agent runner flagged this session as failed — no evaluation needed.
        if metadata.get("_failed"):
            logger.info("Session %s was marked failed by agent_runner, reward=0.0", sid)
            print(f"[REWARD] session {sid} was failed, reward=0.0", flush=True)
            scores.append(0.0)
            seen_sessions[sid] = len(scores) - 1
            continue

        if env is None:
            logger.warning("Session %s has no env, reward=0.0", sid)
            scores.append(0.0)
            seen_sessions[sid] = len(scores) - 1
            continue

        data_source = metadata.get("data_source", "unknown")
        reward_model = metadata.get("reward_model", {})

        print(f"[REWARD] data_source={data_source}, reward_model keys={list(reward_model.keys()) if isinstance(reward_model, dict) else type(reward_model)}", flush=True)

        try:
            spec_cls = _get_spec_class(data_source)
            if spec_cls is None:
                logger.warning("Unknown data_source: %s", data_source)
                print(f"[REWARD] ERROR: unknown data_source '{data_source}', available: {list(_SPEC_CLASSES.keys())}", flush=True)
                scores.append(0.0)
                seen_sessions[sid] = len(scores) - 1
                continue

            spec_metadata = reward_model.get("ground_truth", reward_model)
            print(f"[REWARD] spec_cls={spec_cls.__name__}, metadata keys={list(spec_metadata.keys()) if isinstance(spec_metadata, dict) else type(spec_metadata)}", flush=True)
            spec = spec_cls(
                run_id=f"swe_bb_{sid}",
                metadata=spec_metadata,
                env=env,
                eval_timeout=eval_timeout,
            )
            print(f"[REWARD] calling compute_reward...", flush=True)
            resolved, result = await spec.compute_reward()
            print(f"[REWARD] compute_reward result: resolved={resolved}, eval_completed={result.get('eval_completed')}", flush=True)
            scores.append(1.0 if resolved else 0.0)
        except Exception as e:
            logger.error("Failed to evaluate: %s", e)
            scores.append(0.0)
        finally:
            # Only close env after the last trajectory for this session
            if is_last:
                try:
                    await env.close()
                except Exception:
                    pass

        seen_sessions[sid] = len(scores) - 1

    return scores
