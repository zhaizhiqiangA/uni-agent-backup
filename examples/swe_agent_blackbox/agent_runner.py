"""SWE-agent runner for the blackbox (gateway) agent framework.

Creates an AgentEnv sandbox, runs a multi-turn tool-calling loop via
OpenAI client through the gateway, then stores the env for reward_fn
to evaluate.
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
from uni_agent.interaction.env import ActionIncorrectSyntaxError, ActionTimeoutError

from examples.swe_agent_blackbox.utils import register_session

logger = logging.getLogger(__name__)


# =====================================================================
# Environment creation
# =====================================================================

_DEFAULT_ENV_CONFIG: dict[str, Any] = {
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
}


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _create_agent_env(run_id: str, tools_kwargs: dict) -> AgentEnv:
    """Create an AgentEnv from tools_kwargs, deep-merged with defaults.

    References: ``examples.agent_train.swe_agent_local_config.yaml`` (white-box defaults).
    """
    env_config = _deep_merge(_DEFAULT_ENV_CONFIG, tools_kwargs.get("env", {}))
    return AgentEnv(run_id=run_id, env_config=AgentEnvConfig(**env_config))


# =====================================================================
# Tool helpers
# =====================================================================


def _get_swe_tools():
    from uni_agent.tools import get_tool

    return [get_tool("execute_bash"), get_tool("str_replace_editor"), get_tool("submit")]


def _get_swe_tool_schemas() -> list[dict]:
    return [t.get_tool_schema() for t in _get_swe_tools()]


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

    Flow:
    1. Parse task from raw_prompt
    2. Create and start AgentEnv
    3. Install tools (execute_bash, str_replace_editor, submit)
    4. Run multi-turn loop via OpenAI client -> gateway
    5. Store env + submission in session store for reward_fn
    """
    tools_kwargs = tools_kwargs or {}
    messages = _parse_raw_prompt(raw_prompt)
    max_turns = int(os.environ.get("SWE_AGENT_MAX_TURNS", "100"))
    action_timeout = int(os.environ.get("SWE_AGENT_ACTION_TIMEOUT", "300"))

    env = _create_agent_env(f"swe_bb_{sample_index}", tools_kwargs)
    try:
        await env.start()
        await env.install_tools(_get_swe_tools())

        client = AsyncOpenAI(base_url=session.base_url, api_key="not-needed")
        tool_schemas = _get_swe_tool_schemas()
        submission = ""
        submitted = False

        for turn in range(max_turns):
            response = await client.chat.completions.create(
                model="default",
                messages=messages,
                tools=tool_schemas,
            )
            choice = response.choices[0]
            assistant_msg = choice.message
            messages.append(assistant_msg.model_dump())

            if not assistant_msg.tool_calls:
                break

            for tc in assistant_msg.tool_calls:
                func_name = tc.function.name
                func_args = tc.function.arguments or "{}"
                action_cmd = _tool_call_to_bash(func_name, func_args)

                if func_name == "submit":
                    submitted = True
                    try:
                        args = json.loads(func_args)
                        submission = args.get("submission", "")
                    except json.JSONDecodeError:
                        submission = ""

                try:
                    observation = await env.run_action(action_cmd, action_timeout)
                except ActionTimeoutError as e:
                    observation = str(e)
                except ActionIncorrectSyntaxError as e:
                    observation = str(e)

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": observation,
                })

            if submitted:
                break

        # Store env + results for reward_fn. Do NOT close env here.
        # Read reward info from tools_kwargs.reward — same location as white-box
        # parquet (produced by examples/data_preprocess/ scripts).
        reward_config = tools_kwargs.get("reward", {})
        metadata = {
            "data_source": reward_config.get("name", "unknown"),
            "reward_model": reward_config.get("metadata", {}),
        }
        register_session(session.session_id, env, submission, metadata)
        logger.info(
            "Agent done for sample %d: submitted=%s, turns=%d",
            sample_index, submitted, turn + 1,
        )

    except Exception:
        # On error, close env and re-raise. reward_fn won't be called.
        try:
            await env.close()
        except Exception:
            pass
        raise
