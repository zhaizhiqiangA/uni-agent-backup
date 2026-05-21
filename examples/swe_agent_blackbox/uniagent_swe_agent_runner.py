"""SWE-agent runner for the blackbox (gateway) agent framework.

Reuses white-box components (AgentInteraction, OpenAICompatibleChatModel,
ToolsManager) for the multi-turn interaction loop, and keeps only the
blackbox-specific glue: config resolution, env creation, session store.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from uni_agent.blackbox.framework.types import SessionHandle
from uni_agent.interaction.env import AgentEnv, AgentEnvConfig
from uni_agent.interaction.interaction import AgentInteraction
from uni_agent.interaction.model import OpenAICompatibleChatModel
from uni_agent.interaction.tools_manager import ToolsManager, ToolsManagerConfig
from uni_agent.tools import ToolConfig

from examples.swe_agent_blackbox.utils import register_session

logger = logging.getLogger(__name__)


# =====================================================================
# Agent config loading
# =====================================================================


def load_agent_config(path: str) -> dict[str, Any]:
    """Load agent config from a YAML file (same format as white-box agent_config.yaml).

    The YAML is a list of agent configs; returns the first entry.
    """
    import yaml

    with open(os.path.expanduser(path)) as f:
        configs = yaml.safe_load(f)
    if isinstance(configs, list):
        return configs[0] if configs else {}
    return configs or {}


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# =====================================================================
# Environment creation
# =====================================================================


def _create_agent_env(run_id: str, tools_kwargs: dict, agent_config: dict) -> AgentEnv:
    """Create an AgentEnv from agent_config + per-sample tools_kwargs overrides."""
    env_defaults = agent_config.get("env", {})
    env_override = tools_kwargs.get("env", {})

    deployment_patch = {}
    if "image" in env_override and "deployment" not in env_override:
        env_override = dict(env_override)
        deployment_patch["image"] = env_override.pop("image")
    elif "image" in env_override:
        env_override = dict(env_override)
        deployment_patch["image"] = env_override.pop("image")
        deployment_patch.update(env_override.pop("deployment", {}))

    # Support per-sample command override via env.command
    if "command" in env_override:
        env_override = dict(env_override)
        deployment_patch["command"] = env_override.pop("command")

    if deployment_patch:
        env_override["deployment"] = deployment_patch

    env_config = _deep_merge(env_defaults, env_override)
    print(f"[AGENT] merged env_config: {env_config}", flush=True)
    return AgentEnv(run_id=run_id, env_config=AgentEnvConfig(**env_config))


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
    """Run the SWE-agent interaction loop through the gateway.

    Reuses white-box AgentInteraction for the multi-turn loop,
    OpenAICompatibleChatModel for gateway communication, and
    ToolsManager for tool parsing and command conversion.
    """
    tools_kwargs = tools_kwargs or {}
    agent_config = tools_kwargs.get("_agent_config", {})
    interaction_cfg = agent_config.get("interaction", {})
    print(f"[AGENT] agent_runner called, sample_index={sample_index}", flush=True)

    messages = (
        list(raw_prompt) if isinstance(raw_prompt, list)
        else [{"role": "user", "content": raw_prompt}] if isinstance(raw_prompt, str)
        else [{"role": "user", "content": str(raw_prompt)}]
    )
    print(f"[AGENT] messages prepared, {len(messages)} messages", flush=True)

    env = _create_agent_env(f"swe_bb_{sample_index}", tools_kwargs, agent_config)
    print(f"[AGENT] env created, starting...", flush=True)

    reward_config = tools_kwargs.get("reward", {})
    metadata = {
        "data_source": reward_config.get("name", "unknown"),
        "reward_model": reward_config.get("metadata", {}),
    }

    try:
        await env.start()
        print("[AGENT] env started!", flush=True)

        # Model: OpenAI-compatible client pointing at the gateway
        model = OpenAICompatibleChatModel(
            base_url=session.base_url,
            api_key="not-needed",
            model_name="default",
        )

        # Tools
        tools_config = agent_config.get("tools", [])
        tools_manager = ToolsManager(
            tools_manager_config=ToolsManagerConfig(
                tools=[ToolConfig(name=t["name"]) for t in tools_config],
                parser=agent_config.get("tool_parser", "qwen3_coder"),
            ),
        )
        model.set_tools_schemas(tools_manager.tools_schemas)

        # Interaction
        interaction = AgentInteraction(
            run_id=f"swe_bb_{sample_index}",
            env=env,
            model=model,
            tools_manager=tools_manager,
            messages=messages,
            action_timeout=interaction_cfg.get("action_timeout", 300),
            timeout_budget=interaction_cfg.get("timeout_budget", -1),
            max_turns=interaction_cfg.get("max_turns", 100),
        )

        result = await interaction.run()
        trajectory = result.get("trajectory", [])
        print(f"[AGENT] interaction finished, {len(trajectory)} steps", flush=True)
        for i, step in enumerate(trajectory):
            print(
                f"[AGENT] step {step.step_idx}: exit_reason={step.exit_reason}, "
                f"done={step.done}, action={step.action[:80] if step.action else 'N/A'}",
                flush=True,
            )

        # Store env for reward_fn. Do NOT close env here.
        register_session(session.session_id, env, "", metadata)
        logger.info("Agent done for sample %d", sample_index)

    except Exception as e:
        logger.warning("Agent runner failed for sample %d: %s", sample_index, e)
        print(f"[AGENT] FAILED sample {sample_index}: {e}", flush=True)
        # Close env on failure — no evaluation needed
        try:
            await env.close()
        except Exception:
            pass
        # Register with _failed flag so framework counts this as a completed
        # session (not a crash).  reward_fn will see _failed and return 0.0.
        metadata["_failed"] = True
        register_session(session.session_id, env=None, submission="", metadata=metadata)
