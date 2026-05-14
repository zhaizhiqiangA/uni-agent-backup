"""Trainer adapter for the blackbox SWE-agent recipe.

Bridges verl's training loop with uni-agent's OpenAICompatibleAgentFramework.
Follows the same pattern as deepeyes_with_gateway's AgentFrameworkRolloutAdapterTQ.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch

from verl.utils import tensordict_utils as tu
from verl.utils.tokenizer import hf_processor, hf_tokenizer

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime
from uni_agent.utils import auto_await

from examples.swe_agent_blackbox.utils import detect_tool_parser
from examples.swe_agent_blackbox.uniagent_swe_agent_runner import agent_runner, load_agent_config
from examples.swe_agent_blackbox.reward import reward_fn

logger = logging.getLogger(__name__)


def _config_get(config_obj, key: str, default=None):
    if config_obj is None:
        return default
    if hasattr(config_obj, "get"):
        return config_obj.get(key, default)
    return getattr(config_obj, key, default)


def _nested_get(config_obj, path: tuple[str, ...], default=None):
    current = config_obj
    for key in path:
        current = _config_get(current, key, default)
        if current is default:
            return default
    return current


def _scalar_int(value) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.reshape(-1)[0].item()) if value.numel() else 0
    if isinstance(value, list | tuple):
        return int(value[0]) if value else 0
    return int(value)


def _truthy_first(value) -> bool:
    if isinstance(value, torch.Tensor):
        return bool(value.reshape(-1)[0].item()) if value.numel() else False
    if isinstance(value, list | tuple):
        return bool(value[0]) if value else False
    return bool(value)


class SWERolloutAdapter:
    """Sync trainer rollout manager that delegates to the blackbox framework."""

    def __init__(self) -> None:
        self.framework = None
        self.gateway_runtime = None
        self.replay_buffer = None
        self.num_train_sessions = 1
        self.num_val_sessions = 1

    @classmethod
    @auto_await
    async def create(
        cls,
        *,
        config,
        llm_client,
        teacher_client=None,
        reward_loop_worker_handles=None,
        replay_buffer=None,
        **_,
    ) -> SWERolloutAdapter:
        del teacher_client, reward_loop_worker_handles
        assert replay_buffer is not None, "SWERolloutAdapter requires replay_buffer"

        model_path = config.actor_rollout_ref.model.path
        if model_path is None:
            raise ValueError("config.actor_rollout_ref.model.path is required")

        trust_remote_code = _config_get(
            config.actor_rollout_ref.model,
            "trust_remote_code",
            _config_get(_config_get(config, "data", {}), "trust_remote_code", True),
        )
        tokenizer = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(model_path, trust_remote_code=trust_remote_code)

        custom_chat_template = _config_get(config.actor_rollout_ref.model, "custom_chat_template")
        if custom_chat_template:
            tokenizer.chat_template = custom_chat_template
            if processor is not None:
                processor.chat_template = custom_chat_template

        rollout_cfg = config.actor_rollout_ref.rollout
        agent_framework_cfg = _nested_get(rollout_cfg, ("custom", "agent_framework"), {})

        # Detect tool parser
        tool_parser_name = _config_get(agent_framework_cfg, "tool_parser_name")
        if not tool_parser_name:
            multi_turn_cfg = _config_get(rollout_cfg, "multi_turn", {})
            tool_parser_name = _config_get(multi_turn_cfg, "format")
        if not tool_parser_name:
            tool_parser_name = detect_tool_parser(model_path)
        logger.info("Using tool_parser=%r", tool_parser_name)

        gateway_count = _config_get(agent_framework_cfg, "gateway_count", None) or 1
        completion_timeout = float(_config_get(agent_framework_cfg, "completion_timeout", 600.0))

        gateway_actor_kwargs = {
            "tokenizer": tokenizer,
            "processor": processor,
            "host": None,
        }
        if tool_parser_name:
            gateway_actor_kwargs["tool_parser_name"] = tool_parser_name

        runtime = GatewayServingRuntime(
            llm_client=llm_client,
            gateway_count=gateway_count,
            gateway_actor_kwargs=gateway_actor_kwargs,
        )

        instance = cls()
        instance.replay_buffer = replay_buffer
        instance.gateway_runtime = runtime
        instance.num_train_sessions = int(_config_get(rollout_cfg, "n", 1))
        val_kwargs = _config_get(rollout_cfg, "val_kwargs", {})
        instance.num_val_sessions = int(_config_get(val_kwargs, "n", instance.num_train_sessions))

        # Load agent config from yaml (same format as white-box agent_config.yaml)
        agent_config_path = _config_get(agent_framework_cfg, "agent_config_path")
        instance.agent_cfg = load_agent_config(agent_config_path) if agent_config_path else {}
        if instance.agent_cfg:
            logger.info("Loaded agent config from: %s", agent_config_path)

        instance.framework = OpenAICompatibleAgentFramework(
            session_runtime=runtime,
            agent_runner=agent_runner,
            reward_fn=reward_fn,
            processor=processor,
            pad_token_id=tokenizer.pad_token_id or 0,
            wait_for_completion_after_agent_run=True,
            completion_timeout=completion_timeout,
        )
        return instance

    @auto_await
    async def generate_sequences(self, prompts) -> None:
        if self.framework is None:
            raise RuntimeError("framework must be initialized before generate_sequences")
        if self.replay_buffer is None:
            raise RuntimeError("replay_buffer must be initialized before generate_sequences")

        start = time.perf_counter()
        global_steps = _scalar_int(tu.get(prompts, "global_steps"))
        validate = _truthy_first(tu.get(prompts, "validate")) if "validate" in prompts.keys() else False
        partition_id = "val" if validate else "train"
        num_sessions = self.num_val_sessions if validate else self.num_train_sessions

        uids = tu.get(prompts, "uid")
        items = {
            str(uid): {"global_steps": global_steps, "status": "running"}
            for uid in (uids.tolist() if hasattr(uids, "tolist") else list(uids))
        }
        self.replay_buffer.add(partition_id, items)

        # Inject agent config into each sample's tools_kwargs
        if self.agent_cfg:
            tk_list = tu.get(prompts, "tools_kwargs")
            for i in range(len(tk_list)):
                tk_list[i]["_agent_config"] = self.agent_cfg

        stats = await self.framework.generate_sequences(
            prompts,
            global_steps=global_steps,
            partition_id=partition_id,
            num_sessions=num_sessions,
        )
        rollout_elapsed_s = time.perf_counter() - start
        logger.info(
            "generate_sequences: input=%s success=%s failed=%s outputs=%s elapsed=%.3fs",
            stats["num_input_prompts"],
            stats["num_success_sessions"],
            stats["num_failed_sessions"],
            stats["num_success_outputs"],
            rollout_elapsed_s,
        )
        if stats["num_success_outputs"] == 0:
            raise RuntimeError(
                f"All rollouts failed at global_steps={global_steps}. "
                f"failures={stats['num_failed_uids']}/{stats['num_input_prompts']}"
            )
