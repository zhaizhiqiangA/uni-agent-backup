"""Training entry point for the blackbox SWE-agent recipe.

Uses verl's PPO training pipeline with a custom TaskRunner that delegates
rollout generation to the SWERolloutAdapter (agent_loop_manager_class).

The adapter (trainer_adapter.py) creates an OpenAICompatibleAgentFramework
that runs agent sessions through the gateway and collects token-level trajectories.

Usage:
    python examples/swe_agent_blackbox/train.py \
        data.train_files=/path/to/r2e_gym_train.parquet \
        data.val_files=/path/to/swe_bench_val.parquet
"""

import logging
import os

import ray
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from verl.trainer.main_ppo_sync import PPOTrainer, run_ppo
from verl.trainer.ppo.utils import Role, need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker

logger = logging.getLogger(__name__)


class TaskRunner:
    """Ray remote task runner for SWE-agent blackbox PPO training."""

    def __init__(self):
        self.role_worker_mapping = {}
        self.mapping = {}

    def add_actor_rollout_worker(self, config):
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        ref_in_actor = lora_rank > 0 or config.actor_rollout_ref.model.get("lora_adapter_path") is not None

        role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"

    def add_critic_worker(self, config):
        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
            self.mapping[Role.Critic] = "global_pool"

    def init_resource_pool_mgr(self, config):
        from verl.single_controller.ray import ResourcePoolManager

        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            resource_pool_spec["reward_pool"] = [
                config.reward.reward_model.n_gpus_per_node
            ] * config.reward.reward_model.nnodes
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node
            self.mapping[Role.RewardModel] = "global_pool"

        self.resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec, mapping=self.mapping
        )

    def run(self, config):
        from pprint import pprint

        pprint(OmegaConf.to_container(config, resolve=True))
        OmegaConf.resolve(config)

        from verl.utils.transferqueue_utils import tq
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


def main():
    from hydra import compose, initialize_config_dir

    config_dir = os.path.abspath("examples/swe_agent_blackbox/config")
    with initialize_config_dir(config_dir=config_dir, version_base=None):
        config = compose(config_name="ppo_trainer")

    auto_set_device(config)
    config.transfer_queue.enable = True

    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    run_ppo(config, task_runner_class=ray.remote(num_cpus=1)(TaskRunner))


if __name__ == "__main__":
    main()
