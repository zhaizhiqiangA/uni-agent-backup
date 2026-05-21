"""SWE-agent runner using mini-swe-agent's DefaultAgent.

Reuses mini-swe-agent's native components (LitellmModel, DockerEnvironment,
DefaultAgent) for the interaction loop, with minimal glue for the blackbox
gateway and reward system.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
from pathlib import Path
from typing import Any

from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_from_spec
from minisweagent.environments.docker import DockerEnvironment
from minisweagent.models.litellm_model import LitellmModel

from uni_agent.blackbox.framework.types import SessionHandle

from examples.swe_agent_blackbox.utils import register_session

logger = logging.getLogger(__name__)

# Load default swebench config from mini-swe-agent
_SWEBENCH_CONFIG = get_config_from_spec(str(builtin_config_dir / "benchmarks" / "swebench.yaml"))


# =====================================================================
# DockerEnvForReward: adapts DockerEnvironment for reward_fn
# =====================================================================


class DockerEnvForReward:
    """Adapts mini-swe-agent's sync DockerEnvironment to the async interface
    (communicate / write_file / read_file / close) that reward_fn expects.
    """

    def __init__(self, docker_env: DockerEnvironment):
        self._env = docker_env

    async def communicate(
        self,
        input: str,
        timeout: int | float = 60,
        check: str = "ignore",
        error_msg: str = "Command failed",
    ) -> str:
        result = await asyncio.to_thread(
            self._env.execute, {"command": input}, timeout=int(timeout),
        )
        output = result.get("output", "")
        rc = result.get("returncode", 0)
        if check != "ignore" and rc != 0:
            logger.error("%s:\n%s", error_msg, output)
            if check == "raise":
                raise RuntimeError(f"Command {input!r} failed (exit={rc}): {error_msg}")
        return output

    async def write_file(self, path: str | Path, content: str) -> None:
        encoded = base64.b64encode(content.encode()).decode()
        await self.communicate(
            f"echo {encoded} | base64 -d > {path}",
            check="raise", error_msg=f"Failed to write {path}",
        )

    async def read_file(self, path: str | Path, **_) -> str:
        return await self.communicate(f"cat {path}")

    async def close(self) -> None:
        await asyncio.to_thread(self._env.cleanup)


# =====================================================================
# Agent runner
# =====================================================================


async def agent_runner(
    *,
    raw_prompt,
    session: SessionHandle,
    sample_index: int,
    tools_kwargs: dict | None = None,
) -> None:
    """Run mini-swe-agent's DefaultAgent through the gateway."""
    tools_kwargs = tools_kwargs or {}
    print(f"[AGENT] mini_swe_agent_runner called, sample_index={sample_index}", flush=True)

    # 1. Extract task text from raw_prompt message list
    task = raw_prompt if isinstance(raw_prompt, str) else next(
        (m["content"] for m in raw_prompt if isinstance(m, dict) and m.get("role") == "user"),
        str(raw_prompt),
    )
    print(f"[AGENT] task extracted, {len(task)} chars", flush=True)

    # 2. Create DockerEnvironment (using mini-swe-agent swebench config)
    env_config = tools_kwargs.get("env", {})
    image = env_config.get("image", "")
    if not image:
        raise ValueError(f"No Docker image found in tools_kwargs.env for sample {sample_index}")
    env_cfg = dict(_SWEBENCH_CONFIG.get("environment", {}))
    env_cfg.pop("environment_class", None)
    env_cfg["image"] = image
    env_cfg["container_timeout"] = "2h"
    env_cfg.setdefault("env", {})["GIT_PAGER"] = "cat"
    docker_env = DockerEnvironment(**env_cfg)
    print(f"[AGENT] Docker container started: {docker_env.container_id[:12]}", flush=True)

    # 2b. Run post_setup_cmd if provided (needed for r2e-gym: venv symlinks, test dirs, etc.)
    post_setup_cmd = env_config.get("post_setup_cmd", "")
    if post_setup_cmd:
        print(f"[AGENT] Running post_setup_cmd ({len(post_setup_cmd)} chars)...", flush=True)
        result = docker_env.execute({"command": post_setup_cmd}, timeout=120)
        rc = result.get("returncode", 0)
        if rc != 0:
            logger.warning("post_setup_cmd failed (rc=%d): %s", rc, result.get("output", "")[:200])
        else:
            print("[AGENT] post_setup_cmd done.", flush=True)

    # 3. Prepare metadata for reward_fn
    reward_config = tools_kwargs.get("reward", {})
    metadata = {
        "data_source": reward_config.get("name", "unknown"),
        "reward_model": reward_config.get("metadata", {}),
    }

    try:
        # 4. Create LitellmModel pointing at gateway
        model_cfg = dict(_SWEBENCH_CONFIG.get("model", {}))
        model_cfg.update({
            "model_name": "openai/default",
            "model_kwargs": {
                "api_base": session.base_url,
                "api_key": "not-needed",
                "drop_params": True,
            },
            "cost_tracking": "ignore_errors",
        })
        model = LitellmModel(**model_cfg)

        # 5. Create DefaultAgent with swebench config
        agent_cfg = dict(_SWEBENCH_CONFIG.get("agent", {}))
        agent_cfg["step_limit"] = int(os.environ.get("SWE_AGENT_MAX_TURNS", str(agent_cfg.get("step_limit", 250))))
        agent_cfg["cost_limit"] = 0
        agent = DefaultAgent(model, docker_env, **agent_cfg)

        # 6. Run agent in thread (DefaultAgent is synchronous)
        print(f"[AGENT] starting DefaultAgent.run()...", flush=True)
        loop = asyncio.get_event_loop()
        info = await loop.run_in_executor(None, lambda: agent.run(task=task))

        exit_status = info.get("exit_status", "unknown")
        submission = info.get("submission", "")
        print(
            f"[AGENT] agent finished: exit_status={exit_status}, "
            f"steps={agent.n_calls}, submission={len(submission)} chars",
            flush=True,
        )

        # 7. Wrap env and register for reward evaluation
        reward_env = DockerEnvForReward(docker_env)
        register_session(session.session_id, reward_env, submission, metadata)
        logger.info("Mini-swe-agent done for sample %d", sample_index)

    except Exception as e:
        logger.warning("Mini-swe-agent runner failed for sample %d: %s", sample_index, e)
        print(f"[AGENT] FAILED sample {sample_index}: {e}", flush=True)
        try:
            docker_env.cleanup()
        except Exception:
            pass
        metadata["_failed"] = True
        register_session(session.session_id, env=None, submission="", metadata=metadata)
