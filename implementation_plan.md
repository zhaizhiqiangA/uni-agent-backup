# Blackbox Agent Training: Implementation Plan

## Problem

Integrate `OpenAICompatibleAgentFramework` (blackbox agent system, `uni_agent/blackbox/`) with verl's PPO training pipeline, replacing the white-box `AgentLoopManager`/`AgentLoopWorker`. The blackbox approach means verl does **not** know the agent's internal loop — a gateway intercepts the agent's LLM calls via an OpenAI-compatible endpoint, collecting token-level trajectories.

**Constraints:**
- No modifications to files under `verl/` (git submodule)
- All new code in `examples/blackbox/train.py`
- New YAML config files allowed
- No LoRA, teacher model, reward_loop_manager support
- agent_runner and reward_fn user-implemented, loaded from config
- No DataProto in the blackbox framework (`uni_agent/blackbox/`) — DataProto/KVBatchMeta still OK in the training pipeline
- Use `auto_await` to bridge the framework's async `generate_sequences()` into the sync step()

## Architecture

### Current (Whitebox) Flow

```
DataLoader → dict → AgentLoopManager.generate_sequences()
  → AgentLoopWorker (multi-turn agent, writes tokens to TransferQueue)
  → ReplayBuffer.poll() → KVBatchMeta
  → _balance_batch → _compute_old_log_prob (TQ r/w) → ...
```

### Target (Blackbox) Flow

```
DataLoader → dict → TensorDict batch
  → [auto_await] OpenAICompatibleAgentFramework.generate_sequences(batch)
  →  GatewayServingRuntime: create_session → agent_runner communicates via gateway
  →  Gateway intercepts LLM calls → load_balancer → rollout server
  →  finalize_session → Trajectories → TrajectoryAssembler → padded TensorDict
  → [Bridge: padded TensorDict → TQ entries]
  → ReplayBuffer.sample() → KVBatchMeta
  → _balance_batch → _compute_old_log_prob → ... (same as whitebox)
```

## Key Design Decisions

### D1: Bridge framework output to TransferQueue, then reuse whitebox training pipeline

The 10-step training pipeline after rollout (balance, old_log_prob, ref, values, advantage, actor/critic updates) already works with KVBatchMeta/TQ. Rather than rewriting these, bridge the framework's TensorDict output into TransferQueue format and sample from ReplayBuffer as the whitebox does.

The bridge function converts the framework's padded TensorDict into the same nested-tensor TQ format that `AgentLoopWorkerTQ._agent_loop_postprocess` produces.

### D2: auto_await bridges async framework call

`OpenAICompatibleAgentFramework.generate_sequences()` is async. The trainer's `step()` runs synchronously. Use `auto_await` (from `uni_agent.utils.py`) to bridge:

```python
from uni_agent.utils import auto_await

class BlackboxPPOTrainer(PPOTrainer):
    @auto_await
    async def _run_framework(self, batch: TensorDict) -> TensorDict:
        return await self.framework.generate_sequences(batch)
```

`auto_await` handles three cases:
- No running event loop → `asyncio.run(coro)`
- Called from async context → returns coroutine directly
- Running loop, sync caller → runs coroutine in thread pool

### D3: Agent_runner and reward_fn loaded from YAML as FQN

Users provide fully-qualified class paths. Loaded at runtime via `load_class_from_fqn`.

```python
# agent_runner — callable with this signature:
async def agent_runner(*, raw_prompt, session: SessionHandle, sample_index: int) -> Any

# reward_fn:
def reward_fn(ctx: SessionRewardContext) -> list[float]
    """Return one score per trajectory."""
```

### D4: Borrow from PPOTrainer, override agent-loop parts

The `BlackboxPPOTrainer` extends from or duplicates `PPOTrainer` (in `main_ppo_sync.py`) but overrides:
- `__init__`: skip ReplayBuffer (data comes synchronously)
- `init_workers`: create LLMServerManager + GatewayServingRuntime + OpenAICompatibleAgentFramework instead of AgentLoopManager
- `step`: call framework + bridge + manual ReplayBuffer insert + sample instead of agent_loop_manager.generate_sequences
- `_validate`: adapted to use framework

Other methods (`_compute_old_log_prob`, `_compute_ref_log_prob`, etc.) stay as they are since they work with KVBatchMeta.

## Component Breakdown

### 1. YAML Config (`examples/blackbox/ppo_trainer.yaml`)

Based on `verl/verl/trainer/config/ppo_trainer.yaml`, extended with:

```yaml
defaults:
  - model_engine: dp
  - actor@actor_rollout_ref.actor: ${model_engine}_actor
  - data@data: legacy_data
  - ref@actor_rollout_ref.ref: ${model_engine}_ref
  - rollout@actor_rollout_ref.rollout: rollout
  - model@actor_rollout_ref.model: hf_model
  - critic@critic: ${model_engine}_critic
  - model@critic.model: hf_model
  - reward@reward: reward
  - algorithm@algorithm.rollout_correction: rollout_correction
  - _self_

actor_rollout_ref:
  rollout:
    agent:
      gateway_count: 1

agent:
  agent_runner:
    class_path: null
    kwargs: {}
  reward_fn:
    class_path: null
    kwargs: {}
```

### 2. Framework Output → TQ Bridge

Takes the padded TensorDict from `OpenAICompatibleAgentFramework.generate_sequences()` and writes each trajectory row into TransferQueue in the same format that `AgentLoopWorkerTQ._agent_loop_postprocess` produces.

**Input (padded TensorDict from framework):**
| Field | Shape/Dtype | Description |
|-------|-------------|-------------|
| `prompts` | (B, max_plen) int64 | Padded prompts |
| `responses` | (B, max_rlen) int64 | Padded responses |
| `response_mask` | (B, max_rlen) int64 | Binary mask over response |
| `input_ids` | (B, max_seq) int64 | Full sequence |
| `attention_mask` | (B, max_seq) int64 | Attention mask |
| `position_ids` | (B, dim, seq) int64 | Position IDs |
| `rollout_log_probs` | (B, max_rlen) float32 | Optional |
| `rm_scores` | (B, max_rlen) float32 | Optional |
| `uid` | (B,) string | Non-tensor batch |
| `__num_turns__` | (B,) int | Non-tensor batch |

**Output per TQ entry (key: `{uid}_0_0`):**
- Unpadded 1D tensors: `prompts`, `responses`, `response_mask`, `input_ids`, `position_ids`, `loss_mask`
- `rm_scores`: nested tensor with reward score at last response position
- `num_turns`: int
- Tags: `{global_steps, status: "success", prompt_len, response_len, seq_len}`

**Bridge function:**
```python
def bridge_framework_output_to_tq(output: TensorDict, global_steps: int,
                                   pad_token_id: int) -> tuple[list[str], list[dict]]:
    """Convert framework TensorDict → TQ entries. Returns (keys, tags)."""
    batch_size = output.shape[0]
    uids = tu.get(output, "uid")
    keys, rows, tags = [], [], []

    for i in range(batch_size):
        uid = uids[i]
        key = f"{uid}_0_0"
        prompt_len = output["attention_mask"][i, :output["prompts"].shape[1]].sum().item()
        response_len = output["response_mask"][i].sum().item()

        row = {
            "uid": uid, "global_steps": global_steps,
            "prompts": output["prompts"][i][:prompt_len],
            "responses": output["responses"][i][:response_len],
            "response_mask": output["response_mask"][i][:response_len],
            "input_ids": output["input_ids"][i][:prompt_len + response_len],
            "position_ids": output["position_ids"][i][..., :prompt_len + response_len],
            "loss_mask": output["response_mask"][i][:response_len],
            "num_turns": tu.get(output, "__num_turns__")[i],
        }
        if "rollout_log_probs" in output:
            row["rollout_log_probs"] = output["rollout_log_probs"][i][:response_len]
        if "rm_scores" in output and response_len > 0:
            rm = torch.zeros(response_len)
            rm[-1] = output["rm_scores"][i].sum().item()
            row["rm_scores"] = rm

        keys.append(key); rows.append(row)
        tags.append({"global_steps": global_steps, "status": "success",
                      "prompt_len": prompt_len, "response_len": response_len,
                      "seq_len": prompt_len + response_len})

    fields_td = list_of_dict_to_tensordict(rows)
    tq.kv_batch_put(keys=keys, fields=fields_td, tags=tags, partition_id="train")
    return keys, tags
```

### 3. Trainer: BlackboxPPOTrainer

In `examples/blackbox/train.py`. Reuses imports from verl (dataloaders, core_algos, metric utils, ReplayBuffer, `list_of_dict_to_tensordict`, `response_to_nested`/`response_from_nested`, etc.).

Reuses training step methods from `main_ppo_sync.py`:
- `ReplayBuffer`, `compute_advantage_for_multi_trajectories`
- `_balance_batch`, `_compute_old_log_prob`, `_compute_ref_log_prob`, `_compute_values`
- `_compute_advantage`, `_update_critic`, `_update_actor`, `_compute_metrics`

**`__init__`**
- Same as PPOTrainer: tokenizer, dataloader
- Create `ReplayBuffer`
- Store agent config

**`init_workers`**
```
1-7: Same as PPOTrainer (actor/rollout, critic, ref workers)
8.  LLMServerManager.create()
9.  GatewayServingRuntime:
      servers = zip(server_addresses, server_handles)
      runtime = GatewayServingRuntime(servers, load_balancer,
                  gateway_count=N, gateway_actor_kwargs={tokenizer, host})
10. Load agent_runner/reward_fn from config (load_class_from_fqn)
11. self.framework = OpenAICompatibleAgentFramework(
       session_runtime=runtime, agent_runner=..., reward_fn=...)
12. CheckpointEngineManager (same)
    Skip: reward_loop_manager, teacher_model_manager
```

**`step`** (overrides PPOTrainer.step)
```
1. Prepare batch (same: uids, global_steps, TensorDict)
2. rollout_td = self._run_framework(batch)     # auto_await bridge
3. keys, tags = bridge_framework_output_to_tq(rollout_td, global_steps, pad_token_id)
4. self.replay_buffer.add("train", {k: {"global_steps": global_steps, "status": "success"}
                                      for k in keys})
5. batch = self.replay_buffer.sample(partition_id="train", global_steps=global_steps)
   # finds data immediately since already in TQ
6-11: Same as whitebox PPOTrainer.step (balance, old_log_prob, ref, values, adv, update)
   # These work with KVBatchMeta as before
```

**`_validate`** — adapted to use framework + bridge

**`fit`** — same training loop, minus reward_loop_manager references

### 4. Entry Point

```python
@hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)
def main(config):
    auto_set_device(config)
    config.transfer_queue.enable = True
    validate_config(config, ...)
    run_ppo(config, task_runner_class=BlackboxTaskRunner)
```

`BlackboxTaskRunner` — adapted from `main_ppo_sync.py`'s TaskRunner, uses `BlackboxPPOTrainer`.

## Implementation Order

1. Create `examples/blackbox/ppo_trainer.yaml` config
2. Write bridge function (framework TensorDict → TQ entries)
3. Write `BlackboxPPOTrainer` with overridden init/init_workers/step/fit/validate
4. Write `BlackboxTaskRunner` and Hydra entry point
5. Verify no DataProto imports in `uni_agent/blackbox/`
