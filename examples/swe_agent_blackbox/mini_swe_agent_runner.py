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
# Agent config loading (reused from uniagent_swe_agent_runner)
# =====================================================================


def load_agent_config(path: str) -> dict[str, Any]:
    """Load agent config from a YAML file."""
    import yaml

    with open(os.path.expanduser(path)) as f:
        configs = yaml.safe_load(f)
    if isinstance(configs, list):
        return configs[0] if configs else {}
    return configs or {}


# =====================================================================
# DockerEnvForReward: adapts DockerEnvironment for reward_fn
# =====================================================================


class DockerEnvForReward:
    """Wraps a mini-swe-agent DockerEnvironment to provide the async interface
    that reward_fn expects (communicate / write_file / close).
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
        cmd = f"echo {encoded} | base64 -d > {path}"
        await self.communicate(cmd, check="raise", error_msg=f"Failed to write {path}")

    async def read_file(self, path: str | Path, **_) -> str:
        cmd = f"cat {path}"
        return await self.communicate(cmd)

    async def close(self) -> None:
        await asyncio.to_thread(self._env.cleanup)

    async def run_action(self, action_cmd: str, action_timeout: int) -> str:
        return await self.communicate(action_cmd, timeout=action_timeout)


# =====================================================================
# Helpers
# =====================================================================


def _extract_task(raw_prompt) -> str:
    """Extract task text from raw_prompt (list of messages or string)."""
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list):
        for msg in raw_prompt:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                return content if isinstance(content, str) else str(content)
        # Fallback: concatenate all text content
        parts = []
        for msg in raw_prompt:
            if isinstance(msg, dict):
                c = msg.get("content", "")
                if c:
                    parts.append(str(c))
            elif isinstance(msg, str):
                parts.append(msg)
        return "\n".join(parts)
    return str(raw_prompt)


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

    # 1. Extract task text
    task = _extract_task(raw_prompt)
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
