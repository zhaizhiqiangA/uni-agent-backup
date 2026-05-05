"""
Blackbox PPO training script.

Integrates OpenAICompatibleAgentFramework (blackbox agent system) with verl's
PPO training pipeline, replacing the white-box AgentLoopManager with a
gateway-based approach where verl only intercepts the agent's LLM calls.

Usage:
    python examples/blackbox/train.py \
        agent.agent_runner.class_path=my_module.MyAgentRunner \
        agent.reward_fn.class_path=my_module.MyRewardFn \
        data.train_files=/path/to/train.parquet \
        data.val_files=/path/to/val.parquet
"""

import logging
import math
import os
import time
import uuid
from collections import defaultdict
from functools import partial
from pprint import pprint
from typing import Any

import hydra
import numpy as np
import ray
import torch

try:
    import transfer_queue as tq
    from transfer_queue import KVBatchMeta
except ImportError:
    print("Please install TQ by calling `pip install TransferQueue==0.1.6` and try again.")
    from verl.utils.transferqueue_utils import KVBatchMeta, tq  # type: ignore[no-redef]

from omegaconf import DictConfig, OmegaConf, open_dict
from tensordict import NonTensorStack, TensorDict
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm as tqdm_progress

from verl.checkpoint_engine import CheckpointEngineManager
from verl.protocol import DataProto, DataProtoFuture
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    ResourcePoolManager,
    create_colocated_worker_cls,
)
from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler, run_ppo
from verl.trainer.main_ppo_sync import ReplayBuffer, compute_advantage_for_multi_trajectories
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    compute_variance_proxy_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.padding_utils import upsample_batch_to_divisible_size
from verl.trainer.ppo.ray_trainer import apply_kl_penalty
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch
from verl.trainer.ppo.utils import Role, need_critic, need_reference_policy
from verl.utils import hf_processor, hf_tokenizer
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.dataset.rl_dataset import collate_fn
from verl.utils.debug import marked_timer
from verl.utils.debug.metrics import calculate_debug_metrics
from verl.utils.device import auto_set_device
from verl.utils.fs import copy_to_local
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.tensordict_utils import list_of_dict_to_tensordict
from verl.utils.tracking import Tracking, ValidationGenerationsLogger
from verl.workers.config import CriticConfig
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker, TrainingWorkerConfig
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.utils.losses import value_loss
from verl.workers.utils.padding import response_from_nested, response_to_nested

from uni_agent.blackbox.framework import OpenAICompatibleAgentFramework
from uni_agent.blackbox.gateway.runtime import GatewayServingRuntime
from uni_agent.utils import auto_await as ua_auto_await

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


# =====================================================================
# Bridge: Convert framework TensorDict output → TransferQueue entries
# =====================================================================


def _extract_uids(td: TensorDict) -> list[str]:
    """Extract uid strings from a TensorDict non-tensor field.

    Handles NonTensorStack, list, numpy array, and single-value formats.
    """
    try:
        uid_raw = td["uid"]
    except (KeyError, TypeError):
        return []
    if isinstance(uid_raw, list):
        return [str(u) for u in uid_raw]
    if isinstance(uid_raw, NonTensorStack):
        return [str(uid_raw[i].data) for i in range(len(uid_raw))]
    if hasattr(uid_raw, "tolist"):
        return [str(u) for u in uid_raw.tolist()]
    if hasattr(uid_raw, "__len__") and not isinstance(uid_raw, str):
        return [str(uid_raw[i]) for i in range(len(uid_raw))]
    return [str(uid_raw)]


def _get_num_turns(output: TensorDict, row_idx: int) -> int:
    """Extract num_turns from output TensorDict row."""
    try:
        val = tu.get(output, "__num_turns__")
        if isinstance(val, (list, tuple)):
            return int(val[row_idx])
        if isinstance(val, NonTensorStack):
            return int(val[row_idx].data)
        if hasattr(val, "shape") and len(val.shape) > 0:
            return int(val[row_idx].item())
        return int(val)
    except (KeyError, TypeError, IndexError, ValueError):
        return 0


def bridge_framework_output_to_tq(
    output: TensorDict,
    global_steps: int,
    partition_id: str = "train",
) -> tuple[list[str], list[dict]]:
    """Convert framework TensorDict output into TransferQueue entries.

    Each row in the padded TensorDict becomes a TQ entry with unpadded
    (nested) tensors in the same format that AgentLoopWorkerTQ produces.
    Returns (keys, tags) for use with ReplayBuffer.
    """
    batch_size = output.shape[0]
    uids = _extract_uids(output)
    if not uids:
        # Fallback: generate synthetic uids
        uids = [f"sample_{global_steps}_{i}" for i in range(batch_size)]

    keys: list[str] = []
    rows: list[dict[str, Any]] = []
    tags: list[dict[str, Any]] = []

    # Track uid occurrence count to produce unique keys (handles multi-trajectory)
    uid_counters: dict[str, int] = {}

    for i in range(batch_size):
        uid = uids[i]
        session_idx = uid_counters.get(uid, 0)
        uid_counters[uid] = session_idx + 1
        key = f"{uid}_{session_idx}_0"

        # Compute actual lengths from attention_mask and response_mask
        prompt_mask = output["attention_mask"][i, : output["prompts"].shape[1]]
        prompt_len = int(prompt_mask.sum().item())
        response_len = int(output["response_mask"][i].sum().item())
        if response_len == 0:
            logger.warning(f"Empty response for key {key}, skipping")
            continue

        seq_len = prompt_len + response_len

        row: dict[str, Any] = {
            "uid": uid,
            "global_steps": global_steps,
            "prompts": output["prompts"][i][:prompt_len].clone(),
            "responses": output["responses"][i][:response_len].clone(),
            "response_mask": output["response_mask"][i][:response_len].clone(),
            "input_ids": output["input_ids"][i][:seq_len].clone(),
            "position_ids": output["position_ids"][i][..., :seq_len].clone(),
            "loss_mask": output["response_mask"][i][:response_len].clone(),
            "num_turns": _get_num_turns(output, i),
        }

        # Optional rollout_log_probs
        if "rollout_log_probs" in output:
            row["rollout_log_probs"] = output["rollout_log_probs"][i][:response_len].clone()

        # rm_scores: nest at last response position (matching _agent_loop_postprocess)
        if "rm_scores" in output and response_len > 0:
            rm = torch.zeros(response_len, dtype=torch.float32)
            rm[-1] = float(output["rm_scores"][i][:response_len].sum().item())
            row["rm_scores"] = rm

        keys.append(key)
        rows.append(row)
        tags.append(
            {
                "global_steps": global_steps,
                "status": "success",
                "prompt_len": prompt_len,
                "response_len": response_len,
                "seq_len": seq_len,
            }
        )

    if not rows:
        logger.warning("bridge_framework_output_to_tq: no valid rows produced")
        return [], []

    fields_td = list_of_dict_to_tensordict(rows)
    tq.kv_batch_put(keys=keys, fields=fields_td, tags=tags, partition_id=partition_id)
    return keys, tags


# =====================================================================
# BlackboxPPOTrainer
# =====================================================================


class PPOTrainer:
    """PPO Trainer using OpenAICompatibleAgentFramework for rollout generation.

    The white-box AgentLoopManager is replaced by the blackbox framework.
    The gateway intercepts LLM calls during agent execution, collecting
    token-level trajectories. Training steps (old_log_prob, ref, values,
    advantage, updates) use the same TransferQueue pipeline as the whitebox.

    Key differences from PPOTrainer (main_ppo_sync.py):
    - init_workers: creates GatewayServingRuntime + framework instead of AgentLoopManager
    - step: calls framework.generate_sequences() + bridge instead of agent_loop_manager
    - _validate: adapted to use framework + bridge
    - No reward_loop_manager, teacher_model_manager
    """

    def __init__(
        self,
        config: DictConfig,
        role_worker_mapping: dict[Role, Any],
        resource_pool_manager: ResourcePoolManager,
    ):
        self.config = config
        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_critic = need_critic(self.config)
        self.use_reference_policy = need_reference_policy(self.config)
        self.replay_buffer = ReplayBuffer()
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        self._init_tokenizer()
        self._init_dataloader()

    def _init_tokenizer(self):
        """Initialize tokenizer and processor."""
        local_path = copy_to_local(
            self.config.actor_rollout_ref.model.path,
            use_shm=self.config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust_remote_code = self.config.data.get("trust_remote_code", False)
        self.tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        self.processor = hf_processor(local_path, trust_remote_code=trust_remote_code, use_fast=True)

    def _init_dataloader(self):
        """Initialize train and validate dataloaders."""
        self.train_dataset = create_rl_dataset(
            self.config.data.train_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            is_train=True,
            max_samples=self.config.data.get("train_max_samples", -1),
        )
        self.val_dataset = create_rl_dataset(
            self.config.data.val_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            is_train=False,
            max_samples=self.config.data.get("val_max_samples", -1),
        )

        gen_batch_size = self.config.data.get("gen_batch_size", self.config.data.train_batch_size)
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=gen_batch_size,
            num_workers=self.config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=collate_fn,
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
        )
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=self.config.data.val_batch_size or len(self.val_dataset),
            num_workers=self.config.data["dataloader_num_workers"],
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )
        logger.info(
            f"train and validate dataloader initialized, train dataset size: "
            f"{len(self.train_dataset)}, val dataset size: {len(self.val_dataset)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        logger.info(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            logger.warning(f"Warning: Could not set total_training_steps in config. Error: {e}")

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Resource pools from configuration
        2. Worker groups for actor and critic
        3. LLM server manager (rollout replicas + load balancer)
        4. GatewayServingRuntime + OpenAICompatibleAgentFramework
        5. Checkpoint engine manager
        """
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # 1. Define actor and rollout class
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls

        # 2. Define critic class
        if self.use_critic:
            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)
            critic_cfg.engine.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            critic_cfg.engine.max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            worker_cfg = TrainingWorkerConfig(
                model_type="value_model",
                model_config=critic_cfg.model_config,
                engine_config=critic_cfg.engine,
                optimizer_config=critic_cfg.optim,
                checkpoint_config=critic_cfg.checkpoint,
            )
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=worker_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # 3. Create worker groups for actor rollout and critic
        all_wg: dict[str, RayWorkerGroup] = {}
        wg_kwargs: dict[str, Any] = {}
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                nsys_opts = OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                assert nsys_opts is not None, "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(nsys_opts)
        wg_kwargs["device_name"] = self.config.trainer.device

        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            if not class_dict:
                continue
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = RayWorkerGroup(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            logger.info(f"create worker group {list(spawn_wg.keys())}")

        # 4. Initialize critic model engine
        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.reset()
            value_loss_ = partial(value_loss, config=self.config.critic)
            self.critic_wg.set_loss_fn(value_loss_)
            logger.info("critic model engine initialized")

        # 5. Initialize actor and ref model engine
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()
        logger.info("actor and ref model engine initialized")

        lora_rank = self.config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = self.config.actor_rollout_ref.model.get("lora_rank", 0)
        self.ref_in_actor = lora_rank > 0 or self.config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        if self.use_reference_policy:
            self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # 6. Create LLM server manager (rollout replicas + load balancer)
        self.llm_server_manager = LLMServerManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
        )

        # 7. Create GatewayServingRuntime
        servers = list(
            zip(
                self.llm_server_manager.server_addresses,
                self.llm_server_manager.server_handles,
                strict=True,
            )
        )
        gateway_count = self.config.actor_rollout_ref.rollout.agent.get("gateway_count", 1)
        self.gateway_runtime = GatewayServingRuntime(
            servers=servers,
            load_balancer_handle=self.llm_server_manager.global_load_balancer,
            gateway_count=gateway_count,
            gateway_actor_kwargs={
                "tokenizer": self.tokenizer,
                "host": "127.0.0.1",
            },
        )

        # 8. Load agent_runner and reward_fn from config (plain functions via FQN)
        agent_config = self.config.agent
        self._agent_runner = load_class_from_fqn(agent_config.agent_runner.fqn, "agent_runner")
        self._reward_fn = load_class_from_fqn(agent_config.reward_fn.fqn, "reward_fn")

        # 9. Create OpenAICompatibleAgentFramework
        self.framework = OpenAICompatibleAgentFramework(
            session_runtime=self.gateway_runtime,
            agent_runner=self._agent_runner,
            reward_fn=self._reward_fn,
            processor=self.processor,
            pad_token_id=self.tokenizer.pad_token_id,
            wait_for_completion_after_agent_run=True,
            completion_timeout=30.0,
        )

        # 10. Initialize checkpoint engine manager
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            trainer=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )
        logger.info("checkpoint engine manager initialized")

        # sleep all replicas to load checkpoint
        self.checkpoint_manager.sleep_replicas()

        logger.info("all initialize finished, ready to fit")

    # ── auto_await bridge for the async framework call ──────────────

    @ua_auto_await
    async def _run_framework(self, batch: TensorDict) -> TensorDict:
        """Run framework.generate_sequences with auto_await bridge."""
        return await self.framework.generate_sequences(batch)

    # ── Checkpoint ──────────────────────────────────────────────────

    def _load_checkpoint(self):
        """Load checkpoint from local directory."""
        self.global_steps = 0

        if self.config.trainer.resume_mode == "disable":
            return
        elif self.config.trainer.resume_mode == "auto":
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)
            if global_step_folder is None:
                logger.info("Training from scratch")
                return
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
            assert "global_step_" in self.config.trainer.resume_from_path, "resume ckpt must specify global_steps"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                working_dir = os.getcwd()
                global_step_folder = os.path.join(working_dir, global_step_folder)
        else:
            logger.exception(f"Unknown resume mode {self.config.trainer.resume_mode}")

        self.global_steps = int(global_step_folder.split("global_step_")[-1])
        logger.info(f"Resuming from {global_step_folder}, setting global step to {self.global_steps}")

        self.actor_rollout_wg.load_checkpoint(
            local_path=os.path.join(global_step_folder, "actor"),
            del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
        )
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                local_path=os.path.join(global_step_folder, str(Role.Critic)),
                del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
            )

        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            logger.warning("No dataloader state found, will start from scratch")

    def _save_checkpoint(self):
        """Save actor, critic, and dataloader checkpoints."""
        from verl.utils.fs import local_mkdir_safe

        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        logger.info(f"Saving checkpoint to {local_global_step_folder}")

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        actor_local_path = os.path.join(local_global_step_folder, "actor")
        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        torch.save(self.train_dataloader.state_dict(), dataloader_local_path)

        actor_ckpt_cfg = self.config.actor_rollout_ref.actor.get("checkpoint", {})
        if actor_ckpt_cfg.get("async_save", False):
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    # ── Training step ───────────────────────────────────────────────

    def step(self, batch_dict: dict, metrics: dict, timing_raw: dict) -> KVBatchMeta:
        """Single training step: rollout via framework → bridge → train.

        Returns KVBatchMeta for downstream training pipeline.
        """
        # 1. Prepare batch
        batch_dict["uid"] = np.array(
            [str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object
        )
        batch_td = tu.get_tensordict(batch_dict)
        tu.assign_non_tensor_data(batch_td, "global_steps", self.global_steps)

        # 2. Run rollout via blackbox framework
        with marked_timer("gen", timing_raw, color="red"):
            output_td = self._run_framework(batch_td)

        # 3. Bridge framework output to TransferQueue
        keys, tags = bridge_framework_output_to_tq(
            output_td,
            self.global_steps,
            partition_id="train",
        )
        self.replay_buffer.add(
            "train",
            {k: {"global_steps": self.global_steps, "status": "success"} for k in keys},
        )

        # 4. Sample from replay buffer (data is already in TQ)
        batch = self.replay_buffer.sample(partition_id="train", global_steps=self.global_steps)
        batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature

        # 5. Sleep replicas (free GPU memory for training)
        self.checkpoint_manager.sleep_replicas()

        # 6. Balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 7. Compute old_log_prob
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            batch = self._compute_old_log_prob(batch, metrics=metrics)

        # 8. [OPTIONAL] compute ref_log_prob
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 9. [OPTIONAL] compute critic values
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)

        # 10. Compute advantage and return
        with marked_timer("adv", timing_raw, color="brown"):
            batch = self._compute_advantage(batch, metrics=metrics)

        # 11. [OPTIONAL] update critic
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)

        # 12. Update actor
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor(batch, metrics=metrics)

        return batch

    # ── Training pipeline methods (same as whitebox PPOTrainer) ──────

    def _balance_batch(self, batch: KVBatchMeta, metrics: dict, logging_prefix: str = "global_seqlen") -> KVBatchMeta:
        """Reorder data such that each dp rank gets similar total tokens."""
        role, worker_group = "actor", self.actor_rollout_wg
        if role not in worker_group._dispatch_info:
            dp_rank_mapping = worker_group._query_dispatch_info(role)
            worker_group._dispatch_info[role] = dp_rank_mapping
        else:
            dp_rank_mapping = worker_group._dispatch_info[role]
        dp_size = max(dp_rank_mapping) + 1

        batch_multiple = self._get_required_batch_multiple(dp_size)
        batch = upsample_batch_to_divisible_size(batch, batch_multiple, self.tokenizer.eos_token_id)
        global_seqlen_lst = torch.tensor([tag["seq_len"] for tag in batch.tags], dtype=torch.int64)
        workload_lst = calculate_workload(global_seqlen_lst)

        global_partition_lst = get_seqlen_balanced_partitions(workload_lst, k_partitions=dp_size, equal_size=True)
        batch.reorder([j for partition in global_partition_lst for j in partition])
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst.tolist(), partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)
        return batch

    def _get_required_batch_multiple(self, dp_size: int) -> int:
        """Return the global batch multiple for downstream train steps."""
        required_multiple = dp_size
        if self.use_critic:
            critic_global_mini_batch_size = self.config.critic.ppo_mini_batch_size
            critic_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            required_multiple = math.lcm(required_multiple, critic_global_mini_batch_size)
        if self.config.trainer.critic_warmup <= self.global_steps:
            actor_global_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
            actor_global_mini_batch_size *= self.config.actor_rollout_ref.rollout.n
            required_multiple = math.lcm(required_multiple, actor_global_mini_batch_size)
        return required_multiple

    def _compute_old_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the old log prob of the batch."""
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        if bypass_recomputing_logprobs:
            data = tq.kv_batch_get(
                keys=batch.keys, partition_id=batch.partition_id, select_fields=["rollout_log_probs"]
            )
            data["old_log_probs"] = data.pop("rollout_log_probs")
            tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data)
            return batch

        batch.extra_info.update(
            {
                "calculate_entropy": True,
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        output: KVBatchMeta = self.actor_rollout_wg.compute_log_prob(batch)
        assert len(output) == len(batch)

        fields = ["entropy", "log_probs", "response_mask"]
        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            fields.extend(["responses", "rollout_log_probs"])
        t_start = time.time()
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        t_end = time.time()
        print(f"[DEBUG] _compute_old_log_prob time to get data: {t_end - t_start:.2f}", flush=True)

        data["old_log_probs"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["entropy"] = response_from_nested(data.pop("entropy"), data["response_mask"])
        t_start = time.time()
        tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=data.select("old_log_probs", "entropy")
        )
        t_end = time.time()
        print(f"[DEBUG] _compute_old_log_prob time to put data: {t_end - t_start:.2f}", flush=True)

        data_padded = DataProto(batch=data.to_padded_tensor())
        actor_config = self.config.actor_rollout_ref.actor
        entropy_agg = agg_loss(
            loss_mat=data_padded.batch["entropy"],
            loss_mask=data_padded.batch["response_mask"],
            loss_agg_mode=actor_config.loss_agg_mode,
            loss_scale_factor=actor_config.loss_scale_factor,
        )
        old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
        metrics.update(old_log_prob_metrics)

        if self.config.actor_rollout_ref.rollout.calculate_log_probs:
            metrics.update(calculate_debug_metrics(data_padded))

        return batch

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the reference log prob of the batch."""
        metadata = {
            "calculate_entropy": False,
            "compute_loss": False,
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        batch.extra_info.update(metadata)

        if self.ref_in_actor:
            output = self.actor_rollout_wg.compute_log_prob(batch)
        else:
            output = self.ref_policy_wg.compute_ref_log_prob(batch)
        assert len(output) == len(batch)

        t_start = time.time()
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["log_probs", "response_mask"]
        )
        t_end = time.time()
        print(f"[DEBUG] _compute_ref_log_prob time to get data: {t_end - t_start:.2f}", flush=True)
        data["ref_log_prob"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        t_start = time.time()
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("ref_log_prob"))
        t_end = time.time()
        print(f"[DEBUG] _compute_ref_log_prob time to put data: {t_end - t_start:.2f}", flush=True)

        return batch

    def _compute_values(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the values of the batch."""
        output = self.critic_wg.infer_batch(batch)
        ray.get(output.futures)

        t_start = time.time()
        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["values", "response_mask"]
        )
        t_end = time.time()
        print(f"[DEBUG] _compute_values time to get data: {t_end - t_start:.2f}", flush=True)
        data["values"] = response_from_nested(data.pop("values"), data["response_mask"])
        t_start = time.time()
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=data.select("values"))
        t_end = time.time()
        print(f"[DEBUG] _compute_values time to put data: {t_end - t_start:.2f}", flush=True)

        return batch

    def _compute_advantage(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Compute the advantage of the batch."""
        fields = [
            "uid",
            "response_mask",
            "rm_scores",
            "rollout_log_probs",
            "old_log_probs",
            "ref_log_prob",
            "values",
        ]
        t_start = time.time()
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        response_mask = data["response_mask"]
        t_end = time.time()
        print(f"[DEBUG] _compute_advantage time to get data: {t_end - t_start:.2f}", flush=True)
        data_padded = DataProto(batch=data.to_padded_tensor())
        data_padded.batch["token_level_scores"] = data_padded.batch["rm_scores"]
        data_padded.non_tensor_batch["uid"] = np.array(data_padded.batch.pop("uid").tolist(), dtype=object)

        if self.config.algorithm.use_kl_in_reward:
            data_padded, kl_metrics = apply_kl_penalty(
                data_padded,
                kl_ctrl=self.kl_ctrl_in_reward,
                kl_penalty=self.config.algorithm.kl_penalty,
            )
            metrics.update(kl_metrics)
        else:
            data_padded.batch["token_level_rewards"] = data_padded.batch["token_level_scores"]

        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
        rollout_correction = (
            rollout_corr_config is not None
            and "rollout_log_probs" in data_padded.batch
            and not bypass_recomputing_logprobs
        )
        if rollout_correction:
            data_padded, is_metrics = compute_rollout_correction_and_add_to_batch(data_padded, rollout_corr_config)
            metrics.update(is_metrics)

        data_padded = compute_advantage_for_multi_trajectories(
            data_padded,
            batch_keys=batch.keys,
            adv_estimator=self.config.algorithm.adv_estimator,
            gamma=self.config.algorithm.gamma,
            lam=self.config.algorithm.lam,
            num_repeat=self.config.actor_rollout_ref.rollout.n,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
            config=self.config.algorithm,
        )

        out_fields = ["advantages", "returns"]
        if self.config.algorithm.use_kl_in_reward:
            out_fields.append("token_level_rewards")
        if rollout_correction:
            out_fields.append("response_mask")
            if "rollout_is_weights" in data_padded.batch:
                out_fields.append("rollout_is_weights")

        output = {}
        for field in out_fields:
            output[field] = response_to_nested(data_padded.batch[field], response_mask)
        output_td = TensorDict(output, batch_size=len(batch))
        t_start = time.time()
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output_td)
        t_end = time.time()
        print(f"[DEBUG] _compute_advantage time to put data: {t_end - t_start:.2f}", flush=True)

        return batch

    def _update_critic(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the critic network."""
        ppo_mini_batch_size = self.config.critic.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        extra_info = {
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.critic.ppo_epochs,
            "seed": self.config.critic.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.critic.shuffle},
        }
        batch.extra_info.update(extra_info)

        output: DataProtoFuture = self.critic_wg.train_mini_batch(batch)
        output_td: TensorDict = output.get()
        output_td = rename_dict(output_td["metrics"], "critic/")
        output_td["perf/mfu/critic"] = output_td.pop("critic/mfu")
        critic_metrics = reduce_metrics(output_td)
        metrics.update(critic_metrics)
        return batch

    def _update_actor(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the actor network."""
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )

        extra_info = {
            "calculate_entropy": calculate_entropy,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.actor_rollout_ref.actor.ppo_epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        batch.extra_info.update(extra_info)

        output_td: TensorDict = self.actor_rollout_wg.update_actor(batch)
        output_td = rename_dict(output_td["metrics"], "actor/")
        output_td["perf/mfu/actor"] = output_td.pop("actor/mfu")
        actor_metrics = reduce_metrics(output_td)
        metrics.update(actor_metrics)
        return batch

    # ── Profiling ───────────────────────────────────────────────────

    def _start_profiling(self):
        """Start profiling if enabled."""
        do_profile = (
            not self.prev_step_profile and self.curr_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self):
        """Stop profiling if enabled."""
        self.next_step_profile = (
            self.global_steps + 1 in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        do_profile = (
            self.curr_step_profile and not self.next_step_profile
            if self.config.global_profiler.profile_continuous_steps
            else self.curr_step_profile
        )
        self.prev_step_profile = self.curr_step_profile
        self.curr_step_profile = self.next_step_profile
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()

    # ── Validation ──────────────────────────────────────────────────

    def _validate(self) -> dict[str, float]:
        """Run validation using the blackbox framework."""
        sample_uids: list[str] = []
        sample_inputs: list[str] = []
        sample_outputs: list[str] = []
        sample_gts: list[Any] = []
        sample_scores: list[float] = []
        sample_turns: list[int] = []
        data_sources: list[str] = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        for batch_dict in self.val_dataloader:
            batch_dict["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object
            )
            batch_td = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch_td, "global_steps", self.global_steps)

            # Run framework
            output_td = self._run_framework(batch_td)

            # Bridge to TQ
            keys, tags = bridge_framework_output_to_tq(
                output_td,
                self.global_steps,
                partition_id="val",
            )
            self.replay_buffer.add(
                "val",
                {k: {"global_steps": self.global_steps, "status": "success"} for k in keys},
            )

            # Sample from replay buffer
            batch = self.replay_buffer.sample(partition_id="val", global_steps=self.global_steps)

            # Sleep replicas for weight update
            self.checkpoint_manager.sleep_replicas()
            self.checkpoint_manager.update_weights()

            # Collect validation data
            final_indices = []
            session_max: dict[str, tuple[int, int]] = {}
            for pos, key in enumerate(batch.keys):
                parts = key.rsplit("_", 2)
                if len(parts) == 3:
                    session_key = f"{parts[0]}_{parts[1]}"
                    index = int(parts[2])
                    if session_key not in session_max or index > session_max[session_key][0]:
                        session_max[session_key] = (index, pos)
                else:
                    session_max[key] = (0, pos)
            final_indices = sorted(pos for _, pos in session_max.values())
            final_keys = [batch.keys[i] for i in final_indices]

            fields = ["uid", "prompts", "responses", "rm_scores", "num_turns", "reward_model", "data_source"]
            data = tq.kv_batch_get(keys=final_keys, partition_id=batch.partition_id, select_fields=fields)
            data["prompts"] = data["prompts"].to_padded_tensor(padding=self.tokenizer.pad_token_id)
            data["responses"] = data["responses"].to_padded_tensor(padding=self.tokenizer.pad_token_id)

            sample_uids.extend(data.pop("uid").tolist())
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["responses"]]
            sample_outputs.extend(output_texts)
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in data["prompts"]]
            sample_inputs.extend(input_texts)
            scores = data["rm_scores"].sum(dim=1).tolist()
            sample_scores.extend(scores)
            sample_turns.extend(data.pop("num_turns").tolist())
            reward_extra_infos_dict["reward"].extend(scores)

            reward_model = data.pop("reward_model", None)
            if reward_model is not None:
                sample_gts.extend([item.get("ground_truth", None) for item in reward_model.tolist()])
            else:
                sample_gts.extend([None] * len(final_keys))

            data_source = data.pop("data_source", None)
            if data_source is not None:
                data_sources.extend(data_source.tolist())
            else:
                data_sources.extend(["unknown"] * len(final_keys))

            tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
            self.replay_buffer.remove(batch.partition_id, batch.keys)

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log validation samples to tracking backend."""
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0 or not hasattr(self, "validation_generations_logger"):
            return
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])
        rng = np.random.RandomState(42)
        rng.shuffle(samples)
        samples = samples[:generations_to_log]
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _val_metrics_update(
        self, data_sources, sample_uids, reward_extra_infos_dict, sample_turns
    ) -> dict[str, float]:
        """Process validation metrics."""
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict: dict[str, float] = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max(int(name.split("@")[-1].split("/")[0]) for name in metric2val)
                for metric_name, metric_val in metric2val.items():
                    if (
                        var_name == core_var
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and f"@{n_max}" in metric_name
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    metric_dict[f"{metric_sec}/{data_source}/{var_name}/{metric_name}"] = metric_val

        if sample_turns:
            turns_arr = np.array(sample_turns)
            metric_dict["val-aux/num_turns/min"] = float(turns_arr.min())
            metric_dict["val-aux/num_turns/max"] = float(turns_arr.max())
            metric_dict["val-aux/num_turns/mean"] = float(turns_arr.mean())

        return metric_dict

    # ── Metrics ─────────────────────────────────────────────────────

    def _compute_metrics(self, batch: KVBatchMeta, metrics: dict, timing_raw: dict, global_steps: int, epoch: int):
        """Compute training metrics from batch data."""
        non_padding_mask = np.array([not tag.get("is_padding", False) for tag in batch.tags], dtype=bool)
        fields = [
            "prompts",
            "responses",
            "response_mask",
            "values",
            "advantages",
            "returns",
            "rm_scores",
            "token_level_rewards",
            "num_turns",
        ]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        num_turns = np.array(data.pop("num_turns").tolist())
        prompt_length = data["prompts"].offsets().diff()
        response_length = data["responses"].offsets().diff()
        global_token_num = (prompt_length + response_length).tolist()
        data_padded = data.to_padded_tensor()
        data_padded["token_level_scores"] = data_padded["rm_scores"]
        if "token_level_rewards" not in data_padded:
            data_padded["token_level_rewards"] = data_padded["rm_scores"]
        data_padded["prompt_length"] = prompt_length.float()
        data_padded["response_length"] = response_length.float()
        batch_dp = DataProto(batch=data_padded, meta_info={"global_token_num": global_token_num})
        metrics_batch = batch_dp.select_idxs(non_padding_mask) if non_padding_mask.any() else batch_dp

        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        metrics.update(compute_data_metrics(batch=metrics_batch, use_critic=self.use_critic))
        metrics.update(compute_timing_metrics(batch=batch_dp, timing_raw=timing_raw))
        n_gpus = self.resource_pool_manager.get_n_gpus()
        metrics.update(compute_throughout_metrics(batch=batch_dp, timing_raw=timing_raw, n_gpus=n_gpus))
        gradient_norm = metrics.get("actor/grad_norm", None)
        metrics.update(compute_variance_proxy_metrics(batch=metrics_batch, gradient_norm=gradient_norm))

        if non_padding_mask.any():
            num_turns = num_turns[non_padding_mask]
        metrics.update(
            {
                "training/num_turns/mean": float(num_turns.mean()),
                "training/num_turns/max": float(num_turns.max()),
                "training/num_turns/min": float(num_turns.min()),
            }
        )

    # ── Training loop ───────────────────────────────────────────────

    def fit(self):
        """Main training loop."""
        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        self._load_checkpoint()
        self.checkpoint_manager.update_weights()

        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        current_epoch = self.global_steps // len(self.train_dataloader)
        progress_bar = tqdm_progress(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        self.global_steps += 1
        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        last_val_metrics = None
        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                is_last_step = self.global_steps >= self.total_training_steps
                metrics: dict[str, Any] = {}
                timing_raw: dict[str, Any] = {}

                self._start_profiling()
                with marked_timer("step", timing_raw):
                    batch = self.step(batch_dict, metrics, timing_raw)

                    if self.config.trainer.save_freq > 0 and (
                        is_last_step or self.global_steps % self.config.trainer.save_freq == 0
                    ):
                        with marked_timer("save_checkpoint", timing_raw, color="green"):
                            self._save_checkpoint()

                    with marked_timer("update_weights", timing_raw, color="red"):
                        self.checkpoint_manager.update_weights()
                self._stop_profiling()

                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                self._compute_metrics(batch, metrics, timing_raw, global_steps=self.global_steps, epoch=epoch)

                tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
                self.replay_buffer.remove(batch.partition_id, batch.keys)

                self.logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return


# =====================================================================
# TaskRunner and Entry Point
# =====================================================================


@ray.remote
class TaskRunner:
    """Ray remote task runner for blackbox PPO training."""

    def __init__(self):
        self.role_worker_mapping: dict[Role, Any] = {}
        self.mapping: dict[Role, str] = {}

    def add_actor_rollout_worker(self, config):
        """Add actor rollout worker to mapping."""
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"

    def add_critic_worker(self, config):
        """Add critic worker to mapping."""
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
            self.mapping[Role.Critic] = "global_pool"

    def init_resource_pool_mgr(self, config):
        """Initialize resource pool manager."""
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")
            reward_pool = [config.reward.reward_model.n_gpus_per_node] * config.reward.reward_model.nnodes
            resource_pool_spec["reward_pool"] = reward_pool
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node
            self.mapping[Role.RewardModel] = "global_pool"

        self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def run(self, config):
        """Run the blackbox PPO training."""
        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        tq.init(config.transfer_queue)

        self.add_actor_rollout_worker(config)
        self.add_critic_worker(config)
        self.init_resource_pool_mgr(config)

        trainer = PPOTrainer(
            config=config,
            role_worker_mapping=self.role_worker_mapping,
            resource_pool_manager=self.resource_pool_manager,
        )
        trainer.init_workers()
        trainer.fit()


@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    """Main entry point for blackbox PPO training."""
    auto_set_device(config)
    config.transfer_queue.enable = True
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )
    run_ppo(config, task_runner_class=TaskRunner)


if __name__ == "__main__":
    main()
