"""Shared utilities for the blackbox SWE-agent recipe.

Session store for sharing env references between agent_runner and reward_fn,
and tool parser detection for inference/training setup.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


# =====================================================================
# Session store: shares env between agent_runner and reward_fn
# =====================================================================

_active_sessions: dict[str, dict[str, Any]] = {}


def register_session(session_id: str, env, submission: str, metadata: dict) -> None:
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
# Tool parser detection
# =====================================================================


def detect_tool_parser(model_path: str) -> str | None:
    """Detect tool parser from the model's tokenizer chat template."""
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
