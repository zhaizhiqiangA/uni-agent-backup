# RFC: Blackbox Agent Integration

> Training Third-Party Agents via an OpenAI-Compatible Gateway

**Status**: Implemented & Verified
**Last Updated**: 2026-05-21

---

## 1. Motivation

Training coding agents with reinforcement learning (RL) is challenging because each agent has its own architecture: its own interaction loop, environment management, tool definitions, and prompt templates. Integrating a new agent into an RL training pipeline typically requires deep changes to both the agent and the trainer.

This RFC presents a **blackbox** approach: the training infrastructure treats the agent as an opaque entity that communicates with the policy model solely through an **OpenAI-compatible API gateway**. The gateway intercepts every LLM call, collects token-level trajectories, and feeds them to the RL trainer — without any knowledge of the agent's internals.

We demonstrate this with two concrete integrations:

1. **uniagent** — a multi-tool coding agent using the uni-agent white-box components
2. **mini-swe-agent** — a third-party agent from the [mini-swe-agent](https://github.com/klieret/mini-swe-agent) project, integrated with zero changes to its source code

Both agents solve SWE-bench and R2E-Gym tasks and are trained end-to-end with **GRPO** via the [verl](https://github.com/volcengine/verl) training framework.

---

## 2. Architecture

```
                          verl GRPO Trainer (main_ppo_sync)
                                      │
                        ┌─────────────┴─────────────┐
                        │    SWERolloutAdapter        │
                        │  (AgentLoopManager impl)    │
                        └─────────────┬─────────────┘
                                      │
              ┌───────────────────────┴───────────────────────┐
              │       OpenAICompatibleAgentFramework           │
              │       (uni_agent.blackbox.framework)           │
              └───────┬───────────────────┬───────────────────┘
                      │                   │
          ┌───────────┴───────┐   ┌───────┴──────────┐
          │   agent_runner    │   │    reward_fn      │
          │ (your agent here) │   │  (your eval here) │
          └───────┬───────────┘   └──────────────────┘
                  │                        │
          ┌───────┴────────┐       ┌───────┴────────┐
          │  GatewayActor  │       │   Sandbox Env   │
          │ (LLM proxy +   │       │  (Docker, etc.)  │
          │  trajectory     │       │                  │
          │  collection)    │       │                  │
          └───────┬────────┘       └──────────────────┘
                  │
          ┌───────┴────────┐
          │  vLLM / SGLang  │
          │  (inference)    │
          └────────────────┘
```

**Key insight**: The framework only sees OpenAI API calls (`/v1/chat/completions`). Everything else — the agent's reasoning loop, tool execution, environment interaction — is invisible to the training infrastructure.

### Data Flow

```
prompt ─→ create_session() ─→ agent_runner() ─→ LLM calls via gateway
                                                        │
                                              gateway collects:
                                              • prompt_ids
                                              • response_ids
                                              • response_mask
                                              • response_logprobs
                                                        │
                    session finalizes ─→ trajectories ─→ reward_fn() ─→ scores
                                                                    │
                                              TransferQueue ◀── trajectories + scores
                                                                    │
                                              GRPO trainer ◀──── sample from replay buffer
```

---

## 3. Interface Contracts

You only need to implement **two functions** to integrate an agent into the blackbox framework.

### 3.1 `agent_runner`

```python
async def agent_runner(
    *,
    raw_prompt: str | list[dict],
    session: SessionHandle,
    sample_index: int,
    tools_kwargs: dict | None = None,
) -> None:
    """Run an agent session through the gateway.

    Args:
        raw_prompt: The task description — either a string or an OpenAI-format
            message list (e.g., [{"role": "user", "content": "..."}]).
        session: Gateway session handle. Contains:
            - session_id: unique identifier for this session
            - base_url: the OpenAI-compatible API endpoint (e.g.,
              "http://127.0.0.1:41007/sessions/<id>/v1")
        sample_index: Index of this sample in the batch.
        tools_kwargs: Per-sample configuration from the dataset. Typically
            contains env config, reward config, and agent-specific settings.
    """
```

**What you must do:**
1. Extract the task from `raw_prompt`
2. Create your agent's environment (Docker container, local shell, etc.)
3. Configure your LLM client to point at `session.base_url`
4. Run the agent until completion
5. (If using sandbox-based reward) Store the env reference for later evaluation

**What you must NOT do:**
- Manage the LLM inference server (the framework handles this)
- Implement training logic (the framework handles this too)
- Modify the gateway or framework code

### 3.2 `reward_fn`

```python
async def reward_fn(ctx: SessionRewardContext) -> list[float]:
    """Score trajectories after a session is finalized.

    Args:
        ctx: Contains:
            - trajectories: list[Trajectory] — all token-level trajectories
              from this session (a session may produce multiple trajectories
              if the conversation exceeds the model's context window)
            - sample_fields: per-sample metadata from the dataset

    Returns:
        One float score per trajectory. Typically 1.0 for success, 0.0 for
        failure, but any scalar value is supported.
    """
```

**What you must do:**
1. Determine which trajectories to evaluate (often just the last one)
2. Run your evaluation logic (execute tests in sandbox, compare outputs, etc.)
3. Return one score per trajectory

---

## 4. Recipe: Integrating Two Agents

### 4.1 uniagent — Multi-Tool Coding Agent

The uniagent runner uses uni-agent's white-box interaction components, but routes LLM calls through the blackbox gateway instead of directly through verl's AgentLoop.

**Architecture**: Docker container + swerex server + 3 tools (execute_bash, str_replace_editor, submit)

**Key components created by the runner**:
- `AgentEnv` — Docker-based sandbox with swerex execution server
- `OpenAICompatibleChatModel` — LLM client pointing at `session.base_url`
- `ToolsManager` — converts tool calls between formats
- `AgentInteraction` — orchestrates the multi-turn interaction loop

```python
# examples/swe_agent_blackbox/uniagent_swe_agent_runner.py

async def agent_runner(*, raw_prompt, session, sample_index, tools_kwargs=None):
    tools_kwargs = tools_kwargs or {}

    # 1. Extract task
    messages = _parse_messages(raw_prompt)
    task = next(m["content"] for m in messages if m["role"] == "user")

    # 2. Create environment from config
    env_config = _deep_merge(agent_config.get("env", {}), tools_kwargs.get("env", {}))
    env = AgentEnv(run_id=run_id, env_config=AgentEnvConfig(**env_config))

    # 3. Create LLM client pointing at gateway
    model = OpenAICompatibleChatModel(
        model_name="default",
        base_url=session.base_url,
    )

    # 4. Create tools and interaction
    tools_mgr = ToolsManager(tools=[execute_bash, str_replace_editor, submit])
    interaction = AgentInteraction(model, env, tools_mgr, max_turns=100)

    # 5. Run
    await interaction.run(task=task)

    # 6. Store env for reward evaluation
    register_session(session.session_id, env, metadata)
```

**Config-driven**: Environment, tools, and interaction parameters come from `agent_config.yaml` and are deep-merged with per-sample `tools_kwargs` from the dataset.

### 4.2 mini-swe-agent — Third-Party Agent (Zero Source Changes)

Mini-swe-agent is a third-party coding agent with its own `DefaultAgent`, `DockerEnvironment`, and `LitellmModel` classes. We integrate it by pointing its LLM client at the gateway — no changes to mini-swe-agent's source code required.

**Architecture**: Docker container (direct `docker exec`) + single BASH_TOOL

**Key components — all from minisweagent package**:

| Component | Source | Role |
|-----------|--------|------|
| `DefaultAgent` | `minisweagent.agents.default` | Agent loop (query LLM → parse tool call → execute → repeat) |
| `DockerEnvironment` | `minisweagent.environments.docker` | Docker container management |
| `LitellmModel` | `minisweagent.models.litellm_model` | LLM client via litellm (supports OpenAI-compatible API) |

```python
# examples/swe_agent_blackbox/mini_swe_agent_runner.py

async def agent_runner(*, raw_prompt, session, sample_index, tools_kwargs=None):
    tools_kwargs = tools_kwargs or {}
    task = raw_prompt if isinstance(raw_prompt, str) else next(
        (m["content"] for m in raw_prompt if m.get("role") == "user"),
        str(raw_prompt),
    )

    # 1. Create DockerEnvironment (from tools_kwargs.env config)
    image = tools_kwargs.get("env", {}).get("image")
    docker_env = DockerEnvironment(image=image, container_timeout="2h")

    # 2. Run post-setup commands (venv symlinks, test dirs for r2e-gym)
    post_setup_cmd = tools_kwargs.get("env", {}).get("post_setup_cmd", "")
    if post_setup_cmd:
        docker_env.execute({"command": post_setup_cmd}, timeout=120)

    # 3. Create LitellmModel pointing at gateway
    model = LitellmModel(
        model_name="openai/default",
        model_kwargs={
            "api_base": session.base_url,   # ← this is the only integration point
            "api_key": "not-needed",
            "drop_params": True,
        },
    )

    # 4. Create DefaultAgent with swebench config
    agent = DefaultAgent(model, docker_env, step_limit=250, cost_limit=0)

    # 5. Run agent (synchronous — wrap in thread pool)
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, lambda: agent.run(task=task))

    # 6. Adapt env for reward evaluation and store reference
    reward_env = DockerEnvForReward(docker_env)
    register_session(session.session_id, reward_env, metadata)
```

**The `DockerEnvForReward` adapter**: mini-swe-agent's `DockerEnvironment` is synchronous (`execute()`/`cleanup()`), but the reward function expects an async interface (`communicate()`/`write_file()`/`close()`). The adapter bridges this gap:

```python
class DockerEnvForReward:
    def __init__(self, docker_env):
        self._env = docker_env

    async def communicate(self, input, timeout=60, check="ignore"):
        result = await asyncio.to_thread(
            self._env.execute, {"command": input}, timeout=int(timeout)
        )
        return result.get("output", "")

    async def write_file(self, path, content):
        encoded = base64.b64encode(content.encode()).decode()
        await self.communicate(f"echo {encoded} | base64 -d > {path}")

    async def close(self):
        await asyncio.to_thread(self._env.cleanup)
```

### 4.3 Reward Evaluation

Both runners share the same reward function, which delegates to dataset-specific evaluation specs:

```python
# examples/swe_agent_blackbox/reward.py

async def reward_fn(ctx: SessionRewardContext) -> list[float]:
    scores = []
    for trajectory in ctx.trajectories:
        entry = pop_session(trajectory.session_id)
        if entry is None:
            scores.append(0.0)
            continue

        env = entry["env"]
        metadata = entry["metadata"]
        data_source = metadata.get("data_source")

        # Select evaluation spec based on dataset
        spec_cls = {"swe_bench": SWEBenchRewardSpec, "r2e_gym": R2EGymRewardSpec}[data_source]
        spec = spec_cls(env=env, metadata=metadata)

        resolved, result = await spec.compute_reward()
        scores.append(1.0 if resolved else 0.0)

        await env.close()
    return scores
```

**Multi-trajectory handling**: When an agent's conversation exceeds the model's context window, the gateway splits it into multiple trajectories sharing the same `session_id`. The reward function evaluates the session once and reuses the score for subsequent trajectories from the same session.

---

## 5. Gateway: What the Framework Handles

The `GatewayActor` is a FastAPI server that sits between the agent and the inference engine. It provides:

### 5.1 OpenAI-Compatible API

Agents communicate with the gateway using the standard OpenAI chat completions API:

```
POST /sessions/{session_id}/v1/chat/completions
```

This means **any agent that supports OpenAI-compatible API** can be integrated by simply changing the `base_url`.

### 5.2 Tool Call Parsing

The gateway detects and parses tool calls from the model's output based on the model's chat template:

| Parser | Detection | Format |
|--------|-----------|--------|
| `qwen3_coder` | `<function=` + `<parameter=` in template | XML-style tool calls |
| `hermes` | `"name"` JSON pattern in template | JSON tool calls |

Detection is automatic from the model's `tokenizer_config.json`.

### 5.3 Trajectory Collection

Every LLM call through the gateway produces token-level data:

```python
@dataclass
class Trajectory:
    uid: str                    # Sample identifier
    session_id: str             # Session this belongs to
    trajectory_id: int          # Index within session
    prompt_ids: list[int]       # Input token IDs
    response_ids: list[int]     # Generated token IDs
    response_mask: list[int]    # 1 for real tokens, 0 for injected
    response_logprobs: list[float] | None
    reward_score: float | None  # Set by reward_fn
    num_turns: int              # Number of conversation turns
```

### 5.4 Context Overflow Handling

When the accumulated conversation exceeds the model's maximum context length, the gateway:
1. Materializes the current trajectory (saves it as-is)
2. Starts a new trajectory within the same session
3. The session produces multiple trajectories, all sharing the same `session_id`

### 5.5 Argument Normalization

Different model templates expect different types for `tool_call.function.arguments`:
- OpenAI standard: JSON string
- Qwen3.5 template: dict (uses `|items` Jinja2 filter)

The gateway normalizes this automatically in `_normalize_message`, parsing JSON strings to dicts when the model template requires it.

---

## 6. Training Integration with verl (GRPO)

### 6.1 SWERolloutAdapter

The `SWERolloutAdapter` bridges verl's training loop with the blackbox framework by implementing the `AgentLoopManager` interface:

```python
# examples/swe_agent_blackbox/trainer_adapter.py

class SWERolloutAdapter:
    @classmethod
    async def create(cls, *, config, llm_client, replay_buffer, **_):
        # 1. Detect tool parser from model
        # 2. Create GatewayServingRuntime
        # 3. Load agent config from YAML
        # 4. Create OpenAICompatibleAgentFramework
        instance.framework = OpenAICompatibleAgentFramework(
            session_runtime=runtime,
            agent_runner=agent_runner,    # your agent_runner
            reward_fn=reward_fn,          # your reward_fn
            pad_token_id=tokenizer.pad_token_id or 0,
        )
        return instance

    async def generate_sequences(self, prompts):
        # Delegate to framework
        stats = await self.framework.generate_sequences(
            prompts,
            global_steps=global_steps,
            partition_id=partition_id,
            num_sessions=num_sessions,
        )
```

### 6.2 Configuration

Training uses verl's `main_ppo_sync` with a Hydra config that specifies the adapter:

```yaml
# examples/swe_agent_blackbox/config/swe_agent_blackbox.yaml
actor_rollout_ref:
  rollout:
    agent:
      agent_loop_manager_class: examples.swe_agent_blackbox.trainer_adapter.SWERolloutAdapter
      agent_framework:
        gateway_count: 1
        completion_timeout: 600
        agent_config_path: examples/swe_agent_blackbox/config/agent_config.yaml
```

### 6.3 Training Launch

```bash
python3 -m verl.trainer.main_ppo_sync \
    --config-path=examples/swe_agent_blackbox/config \
    --config-name=swe_agent_blackbox \
    actor_rollout_ref.model.path=~/models/Qwen3-Coder-30B-A3B-Instruct \
    data.train_files=~/data/r2e_gym_train.parquet \
    data.val_files=~/data/swe_bench_val.parquet \
    algorithm.adv_estimator=grpo
```

### 6.4 Memory Management (Multi-GPU)

When vLLM and the actor model share GPUs (hybrid engine mode):

| Setting | Value | Reason |
|---------|-------|--------|
| `enable_sleep_mode` | `false` | Avoids cuMem fragmentation causing OOM during wake |
| `gpu_memory_utilization` | `0.5` | vLLM uses 50%, actor uses the rest |
| `param_offload` + `optimizer_offload` | `true` | FSDP offloads to CPU, freeing GPU for KV cache |

### 6.5 Verified Training Metrics (GRPO, Step 1)

| Metric | Value |
|--------|-------|
| timing/step | 89.3s |
| response_length/mean | 870.5 tokens |
| num_turns/mean | 5.0 |
| critic/score/mean | 0.0 (model didn't solve tasks yet) |

---

## 7. End-to-End Walkthrough

### Inference (evaluate an agent without training)

```bash
python examples/swe_agent_blackbox/parallel_infer.py \
    --model-path ~/models/Qwen3.5-9B \
    --data-path ~/data/swe_bench_verified.parquet \
    --max-samples 5 \
    --temperature 0.8 \
    --tensor-parallel-size 4 \
    --runner mini_swe     # or: --runner uniagent
```

**What happens:**
1. vLLM starts with the specified model
2. Gateway creates a session for each sample
3. `agent_runner` runs the agent in a Docker container
4. Agent calls LLM through the gateway on every turn
5. After agent finishes, `reward_fn` evaluates in the same container
6. Results: `Resolved: 1/5 | Mean Score: 0.2000`

### Training (improve the agent with GRPO)

```bash
bash examples/swe_agent_blackbox/scripts/run_train.sh
```

**What happens per training step:**
1. Sample a batch from the training dataset
2. For each sample, run `agent_runner` through the gateway (collects trajectories)
3. `reward_fn` scores each trajectory
4. Trajectories + scores written to TransferQueue
5. GRPO computes advantages (no critic needed) and updates the policy
6. Updated weights synced to vLLM for the next step

---

## 8. Integration Checklist

To integrate your own agent:

- [ ] **Implement `agent_runner`**: Create your environment, point your LLM client at `session.base_url`, run your agent
- [ ] **Implement `reward_fn`**: Evaluate the agent's output and return scores
- [ ] **Handle environment lifecycle**: Create env in `agent_runner`, clean up in `reward_fn`
- [ ] **Test with inference**: Run `parallel_infer.py` with `--runner` pointing to your runner
- [ ] **Plug into training**: Create a `trainer_adapter.py` referencing your `agent_runner` and `reward_fn`, set `agent_loop_manager_class` in config

### Minimal Example

```python
# my_agent_runner.py
async def agent_runner(*, raw_prompt, session, sample_index, tools_kwargs=None):
    task = raw_prompt if isinstance(raw_prompt, str) else str(raw_prompt)
    env = MyEnvironment()
    client = openai.AsyncOpenAI(base_url=session.base_url, api_key="not-needed")
    result = await my_agent_loop(client, env, task)

# my_reward.py
async def reward_fn(ctx):
    return [1.0 if is_correct(t) else 0.0 for t in ctx.trajectories]
```

---

## Appendix: Key Source Files

| File | Purpose |
|------|---------|
| `uni_agent/blackbox/framework/framework.py` | `OpenAICompatibleAgentFramework` — session orchestration |
| `uni_agent/blackbox/framework/types.py` | `SessionHandle`, `Trajectory`, `SessionRewardContext` |
| `uni_agent/blackbox/gateway/gateway.py` | `_GatewayActor` — OpenAI-compatible server + trajectory collection |
| `uni_agent/blackbox/gateway/runtime.py` | `GatewayServingRuntime` — Ray-based lifecycle |
| `examples/swe_agent_blackbox/uniagent_swe_agent_runner.py` | Agent runner (uniagent) |
| `examples/swe_agent_blackbox/mini_swe_agent_runner.py` | Agent runner (mini-swe-agent) |
| `examples/swe_agent_blackbox/reward.py` | Reward function (SWE-bench + R2E-Gym) |
| `examples/swe_agent_blackbox/trainer_adapter.py` | `SWERolloutAdapter` — verl GRPO integration |
| `examples/swe_agent_blackbox/parallel_infer.py` | Parallel inference entry point |
