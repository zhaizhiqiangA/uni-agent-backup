"""SWE-agent runner for the blackbox (gateway) agent framework.

Creates an AgentEnv sandbox, runs a multi-turn tool-calling loop via
OpenAI client through the gateway, then stores the env for reward_fn
to evaluate.

Agent behavior (env defaults, tool list, interaction params) is driven by
the agent config passed through ``tools_kwargs["_agent_config"]``, loaded
from the same YAML format as the white-box
(``examples/agent_interaction/agent_config.yaml``).
"""

from __future__ import annotations

import json
import logging
import os
import shlex
from typing import Any

from openai import AsyncOpenAI

from uni_agent.blackbox.framework.types import SessionHandle
from uni_agent.interaction.env import AgentEnv, AgentEnvConfig
from uni_agent.interaction.env import ActionIncorrectSyntaxError, ActionTimeoutError, TerminalNotAliveError

from examples.swe_agent_blackbox.utils import register_session

logger = logging.getLogger(__name__)


# =====================================================================
# Agent config loading
# =====================================================================

# Hardcoded defaults — used when no agent_config is provided.
# Matches the structure of agent_config.yaml so they can be deep-merged.
_FALLBACK_AGENT_CONFIG: dict[str, Any] = {
    "env": {
        "deployment": {
            "type": "local",
            "command": "/usr/bin/python3 -m swerex.server --auth-token {token}",
            "timeout": 600,
            "startup_timeout": 600,
            "container_runtime": "docker",
        },
        "env_variables": {
            "PIP_PROGRESS_BAR": "off",
            "PIP_CACHE_DIR": "~/.cache/pip",
            "PAGER": "cat",
            "MANPAGER": "cat",
            "LESS": "-R",
            "TQDM_DISABLE": "1",
            "GIT_PAGER": "cat",
        },
    },
    "tools": [
        {"name": "str_replace_editor"},
        {"name": "execute_bash"},
        {"name": "submit"},
    ],
    "interaction": {
        "action_timeout": 300,
        "max_turns": 100,
    },
}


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


def _resolve_agent_config(tools_kwargs: dict) -> dict[str, Any]:
    """Merge agent_config from tools_kwargs over fallback defaults."""
    agent_config = tools_kwargs.get("_agent_config", {})
    if not agent_config:
        return dict(_FALLBACK_AGENT_CONFIG)
    return _deep_merge(_FALLBACK_AGENT_CONFIG, agent_config)


# =====================================================================
# Environment creation
# =====================================================================


def _create_agent_env(run_id: str, tools_kwargs: dict, agent_config: dict) -> AgentEnv:
    """Create an AgentEnv from agent_config + per-sample tools_kwargs overrides.

    ``agent_config["env"]`` provides defaults (deployment type, env_variables).
    ``tools_kwargs["env"]`` (from parquet) provides per-sample overrides (image, post_setup_cmd).
    Parquet ``env.image`` is at top level; ``AgentEnvConfig`` expects it inside ``deployment``.
    """
    env_defaults = agent_config.get("env", {})
    env_override = tools_kwargs.get("env", {})

    # Move top-level image into deployment (parquet format → AgentEnvConfig format)
    if "image" in env_override and "deployment" not in env_override:
        env_override = dict(env_override)
        env_override["deployment"] = {"image": env_override.pop("image")}
    elif "image" in env_override:
        env_override = dict(env_override)
        env_override["deployment"] = {"image": env_override.pop("image"), **env_override.pop("deployment", {})}

    env_config = _deep_merge(env_defaults, env_override)
    return AgentEnv(run_id=run_id, env_config=AgentEnvConfig(**env_config))


# =====================================================================
# Tool helpers
# =====================================================================


def _get_tools(agent_config: dict):
    """Load tool instances from agent_config["tools"] list."""
    from uni_agent.tools import get_tool

    return [get_tool(t["name"]) for t in agent_config.get("tools", [])]


def _get_tool_schemas(agent_config: dict) -> list[dict]:
    return [t.get_tool_schema() for t in _get_tools(agent_config)]


def _tool_call_to_bash(func_name: str, func_args: str) -> str:
    """Convert an OpenAI-format tool call to a bash command string.

    References: ``uni_agent.interaction.tools_manager.ToolsManager.get_tool_bash_command``
    (white-box). Input signature differs (raw name/args vs OpenAIFunctionToolCall),
    so we re-implement rather than import.
    """
    args = json.loads(func_args)

    if func_name == "execute_bash":
        return args.get("command", "")

    if func_name == "submit":
        return "echo '<<<Finished>>>'"

    cmd_parts = [shlex.quote(func_name)]

    base_command = args.get("command")
    if base_command is not None:
        cmd_parts.append(shlex.quote(base_command))

    for param_key, param_value in args.items():
        if param_key == "command":
            continue
        if isinstance(param_value, (list, dict)):
            param_str = json.dumps(param_value, ensure_ascii=False)
        else:
            param_str = str(param_value)
        cmd_parts.append(f"--{param_key}")
        cmd_parts.append(shlex.quote(param_str))

    return " ".join(cmd_parts)


# =====================================================================
# Message / prompt helpers
# =====================================================================


def _parse_raw_prompt(raw_prompt) -> list[dict]:
    if isinstance(raw_prompt, list):
        return raw_prompt
    if isinstance(raw_prompt, str):
        return [{"role": "user", "content": raw_prompt}]
    return [{"role": "user", "content": str(raw_prompt)}]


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

    Interaction behavior aligns with the white-box
    ``uni_agent.agent_loop.Interaction``: per-step logging, timeout budget,
    terminal-not-alive detection, and ``finish``/``submit`` termination.

    Flow:
    1. Resolve agent config (from tools_kwargs._agent_config or fallback)
    2. Create and start AgentEnv
    3. Install tools (from config)
    4. Run multi-turn loop via OpenAI client -> gateway
    5. Store env + submission in session store for reward_fn
    """
    tools_kwargs = tools_kwargs or {}
    agent_config = _resolve_agent_config(tools_kwargs)

    messages = _parse_raw_prompt(raw_prompt)
    interaction = agent_config.get("interaction", {})
    max_turns = interaction.get("max_turns", 100)
    action_timeout = interaction.get("action_timeout", 300)
    # Timeout budget: max consecutive action timeouts before exiting.
    # None or -1 means unlimited (white-box default behavior).
    timeout_budget = interaction.get("timeout_budget", -1)

    env = _create_agent_env(f"swe_bb_{sample_index}", tools_kwargs, agent_config)
    try:
        await env.start()
        tools = _get_tools(agent_config)
        await env.install_tools(tools)

        client = AsyncOpenAI(base_url=session.base_url, api_key="not-needed")
        tool_schemas = _get_tool_schemas(agent_config)
        submission = ""
        submitted = False
        exit_reason = "completed"
        step_idx = 0

        while step_idx < max_turns:
            step_idx += 1
            logger.info("=" * 25 + " STEP %d " % step_idx + "=" * 25)

            response = await client.chat.completions.create(
                model="default",
                messages=messages,
                tools=tool_schemas,
            )
            choice = response.choices[0]
            assistant_msg = choice.message
            messages.append(assistant_msg.model_dump())

            if not assistant_msg.tool_calls:
                exit_reason = "no_tool_calls"
                break

            for tc in assistant_msg.tool_calls:
                func_name = tc.function.name
                func_args = tc.function.arguments or "{}"
                action_cmd = _tool_call_to_bash(func_name, func_args)
                logger.info("ACTION: %s", action_cmd[:200])

                # Detect finish / submit — aligns with white-box check for both names
                if func_name in ("submit", "finish"):
                    submitted = True
                    exit_reason = "finished"
                    try:
                        args = json.loads(func_args)
                        submission = args.get("submission", "")
                    except json.JSONDecodeError:
                        submission = ""

                # Execute action with error handling — aligns with white-box Interaction.step()
                try:
                    observation = await env.run_action(action_cmd, action_timeout)
                except ActionTimeoutError as e:
                    logger.error("ActionTimeoutError: %s", e)
                    observation = str(e)
                    if timeout_budget > 0:
                        timeout_budget -= 1
                        logger.info("Remaining timeout budget: %d", timeout_budget)
                    elif timeout_budget == 0:
                        logger.error("Timeout budget exhausted, exiting")
                        exit_reason = "timeout_budget_exhausted"
                        # Still append the observation before breaking
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": observation,
                        })
                        break
                except ActionIncorrectSyntaxError as e:
                    logger.error("ActionIncorrectSyntaxError: %s", e)
                    observation = str(e)
                except TerminalNotAliveError as e:
                    logger.error("TerminalNotAliveError: %s", e)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": str(e),
                    })
                    exit_reason = "terminal_not_alive"
                    break

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": observation,
                })

                if submitted:
                    break

            if exit_reason in ("finished", "timeout_budget_exhausted", "terminal_not_alive"):
                break

        if step_idx >= max_turns:
            logger.error("Exit due to max step limit: %d", max_turns)
            exit_reason = "max_step_limit"

        # Store env + results for reward_fn. Do NOT close env here.
        reward_config = tools_kwargs.get("reward", {})
        metadata = {
            "data_source": reward_config.get("name", "unknown"),
            "reward_model": reward_config.get("metadata", {}),
        }
        register_session(session.session_id, env, submission, metadata)
        logger.info(
            "Agent done for sample %d: submitted=%s, turns=%d, exit_reason=%s",
            sample_index, submitted, step_idx, exit_reason,
        )

    except Exception:
        # On error, close env and re-raise. reward_fn won't be called.
        try:
            await env.close()
        except Exception:
            pass
        raise
