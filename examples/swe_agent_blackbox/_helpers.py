"""Shared utilities for the blackbox SWE-agent recipe.

Provides environment creation, tool execution helpers, and a session store
for sharing env references between agent_runner and reward_fn.
"""

from __future__ import annotations

import json
import logging
import shlex
from typing import Any

from uni_agent.interaction.env import AgentEnv, AgentEnvConfig

logger = logging.getLogger(__name__)


# =====================================================================
# Session store: shares env between agent_runner and reward_fn
# =====================================================================

_active_sessions: dict[str, dict[str, Any]] = {}


def register_session(session_id: str, env: AgentEnv, submission: str, metadata: dict) -> None:
    """Store env and agent results for reward_fn to consume later."""
    _active_sessions[session_id] = {
        "env": env,
        "submission": submission,
        "metadata": metadata,
    }


def pop_session(session_id: str) -> dict[str, Any] | None:
    """Retrieve and remove a session entry. Returns None if not found."""
    return _active_sessions.pop(session_id, None)


def cleanup_all_sessions() -> None:
    """Emergency cleanup: close all remaining envs. Called on shutdown."""
    for sid, entry in list(_active_sessions.items()):
        try:
            env = entry.get("env")
            if env is not None:
                import asyncio

                asyncio.get_event_loop().run_until_complete(env.close())
        except Exception:
            pass
    _active_sessions.clear()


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
    """Recursively merge override into base. Returns a new dict."""
    result = dict(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def create_agent_env(run_id: str, tools_kwargs: dict) -> AgentEnv:
    """Create an AgentEnv from tools_kwargs, deep-merged with defaults.

    References: ``examples.agent_train.swe_agent_local_config.yaml`` (white-box defaults).
    """
    env_config = _deep_merge(_DEFAULT_ENV_CONFIG, tools_kwargs.get("env", {}))
    return AgentEnv(run_id=run_id, env_config=AgentEnvConfig(**env_config))


# =====================================================================
# Tool helpers
# =====================================================================

def get_swe_tools():
    """Return the standard SWE agent tool instances."""
    from uni_agent.tools import get_tool

    return [get_tool("execute_bash"), get_tool("str_replace_editor"), get_tool("submit")]


def get_swe_tool_schemas() -> list[dict]:
    """Return tool schemas in OpenAI function-calling format."""
    return [t.get_tool_schema() for t in get_swe_tools()]


def tool_call_to_bash(func_name: str, func_args: str) -> str:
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

    # Generic conversion: tool_name [--command <cmd>] --param1 val1 ...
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

def parse_raw_prompt(raw_prompt) -> list[dict]:
    """Normalize raw_prompt into a list of chat messages."""
    if isinstance(raw_prompt, list):
        return raw_prompt
    if isinstance(raw_prompt, str):
        return [{"role": "user", "content": raw_prompt}]
    return [{"role": "user", "content": str(raw_prompt)}]


# =====================================================================
# Tool parser detection
# =====================================================================


def detect_tool_parser(model_path: str) -> str | None:
    """Detect tool parser from the model's tokenizer chat template."""
    import json
    import os

    tok_config_path = os.path.join(os.path.expanduser(model_path), "tokenizer_config.json")
    if not os.path.isfile(tok_config_path):
        return None

    with open(tok_config_path) as f:
        cfg = json.load(f)
    template = cfg.get("chat_template", "")

    if "tools" not in template:
        return None
    if "<function=" in template and "<parameter=" in template:
        return "qwen3_coder"
    if '"name"' in template:
        return "hermes"
    return None
