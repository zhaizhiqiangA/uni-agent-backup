"""SWE-agent runner for the blackbox (gateway) agent framework.

Creates an AgentEnv sandbox, runs a multi-turn tool-calling loop via
OpenAI client through the gateway, then stores the env for reward_fn
to evaluate.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from openai import AsyncOpenAI

from uni_agent.blackbox.framework.types import SessionHandle
from uni_agent.interaction.env import ActionIncorrectSyntaxError, ActionTimeoutError

from examples.swe_agent_blackbox._helpers import (
    create_agent_env,
    get_swe_tool_schemas,
    get_swe_tools,
    parse_raw_prompt,
    register_session,
    tool_call_to_bash,
)

logger = logging.getLogger(__name__)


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
    messages = parse_raw_prompt(raw_prompt)
    max_turns = int(os.environ.get("SWE_AGENT_MAX_TURNS", "100"))
    action_timeout = int(os.environ.get("SWE_AGENT_ACTION_TIMEOUT", "300"))

    env = create_agent_env(f"swe_bb_{sample_index}", tools_kwargs)
    try:
        await env.start()
        await env.install_tools(get_swe_tools())

        client = AsyncOpenAI(base_url=session.base_url, api_key="not-needed")
        tool_schemas = get_swe_tool_schemas()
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
                action_cmd = tool_call_to_bash(func_name, func_args)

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
        metadata = {
            "data_source": tools_kwargs.get("data_source", "unknown"),
            "reward_model": tools_kwargs.get("reward_model", {}),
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
