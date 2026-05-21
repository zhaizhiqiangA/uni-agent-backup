# Blackbox SWE-Agent Recipe — 特性设计文档

> 版本：v1.7 | 最后更新：2025-05-21

## 1. 概述

基于 uni-agent 黑盒（Gateway）框架实现的 SWE-agent recipe，用于通过强化学习（PPO）训练代码修复 Agent。

**目标模型**：Qwen3-Coder-30B-A3B-Instruct（可替换为其他支持工具调用的模型）

**目标任务**：
- 训练集：R2E-Gym（函数级代码生成/修复）
- 验证集：SWE-bench Verified（仓库级 issue 修复）

---

## 2. 架构设计

### 2.1 整体流程

```
                       verl PPO Trainer (main_ppo_sync)
                                  │
                    ┌─────────────┴─────────────┐
                    │  SWERolloutAdapter    │
                    │  (agent_loop_manager)      │
                    └─────────────┬─────────────┘
                                  │
              ┌───────────────────┴───────────────────┐
              │   OpenAICompatibleAgentFramework       │
              │   (uni_agent.blackbox.framework)       │
              └───────┬───────────────────┬───────────┘
                      │                   │
          ┌───────────┴───┐       ┌───────┴──────────┐
          │  agent_runner  │       │    reward_fn      │
          │  (交互循环)     │       │   (评估评分)       │
          └───────┬───────┘       └───────┬──────────┘
                  │                       │
          ┌───────┴───────┐       ┌───────┴──────────┐
          │  Gateway       │       │  Session Store    │
          │  (LLM 代理)    │       │  (env 共享)       │
          └───────┬───────┘       └───────┬──────────┘
                  │                       │
          ┌───────┴───────┐       ┌───────┴──────────┐
          │  vLLM/SGLang   │       │  AgentEnv         │
          │  (推理引擎)     │       │  (Docker 沙箱)     │
          └───────────────┘       └──────────────────┘
```

### 2.2 核心设计决策

| 决策 | 选择 | 原因 |
|------|------|------|
| 流程架构 | deepeyes_with_gateway 模式 | 架构清晰，已验证 |
| Reward 评估位置 | reward_fn 中执行 | 职责分离，符合 framework 设计 |
| Agent Runner | 内联 async 函数，配置驱动 | 交互循环从 agent_config.yaml 读取 env/tools/interaction 配置 |
| Reward 逻辑 | 参考白盒实现 | 经过验证，与白盒结果可对比 |
| Env 生命周期 | agent_runner 创建保持存活，reward_fn 评估后关闭 | 支持 reward_fn 中的沙箱测试评估 |
| 容器命名 | UUID 后缀（`uni-agent-{run_id}-{uuid8}`） | 避免不同运行之间容器名冲突 |
| 交互行为 | 对齐白盒 Interaction.step() | timeout_budget、TerminalNotAliveError、finish/submit 检测 |
| 数据集 | 纯工具函数，加载+镜像名映射 | 远程镜像名自动映射为本地预构建镜像 |
| 训练集成 | agent_loop_manager_class 配置 | verl main_ppo_sync 原生支持 |

### 2.3 Session Store 模式

黑盒框架将 agent_runner 与 reward_fn 分离，但 SWE-bench 评估需要沙箱环境。通过模块级 dict 解决：

```python
# utils.py
_active_sessions: dict[str, dict] = {}

def register_session(session_id, env, submission, metadata):
    _active_sessions[session_id] = {...}

def pop_session(session_id):
    return _active_sessions.pop(session_id, None)
```

**生命周期**：
1. `agent_runner` 创建 AgentEnv，运行交互循环
2. 完成后调用 `register_session()` 存入 env 引用，**不关闭 env**
3. `reward_fn` 调用 `pop_session()` 取出 env
4. 在 env 中执行测试评估，**关闭 env**
5. 异常路径：agent_runner 捕获异常时关闭 env 并 re-raise

### 2.4 字段转发机制

Framework 的 `_runner_kwargs_for_sample()` 只转发 `tools_kwargs`。Parquet 数据由 `examples/data_preprocess/` 脚本预处理，reward 信息已在 `tools_kwargs.reward` 中：

```python
# uniagent_swe_agent_runner.py — 从 tools_kwargs.reward 读取 reward 信息
reward_config = tools_kwargs.get("reward", {})
metadata = {
    "data_source": reward_config.get("name", "unknown"),
    "reward_model": reward_config.get("metadata", {}),
}
```

数据加载不做额外字段映射（对齐白盒 `examples/agent_interaction/parallel_infer.py`），字段映射在构建 `DataProto` 时内联完成。

---

## 3. 模块说明

### 3.1 文件结构

```
examples/swe_agent_blackbox/
├── utils.py                 # 共享工具：session store、工具检测
├── uniagent_swe_agent_runner.py  # Agent runner：env 创建 + 白盒组件复用（AgentInteraction + ToolsManager）
├── mini_swe_agent_runner.py # Agent runner：mini-swe-agent 原生 DefaultAgent + DockerEnvironment
├── reward.py                # Reward：SWE-bench / R2E-Gym 评估
├── dataset.py               # 数据集加载（只做加载和截断）
├── trainer_adapter.py       # 训练适配器（SWERolloutAdapter）
├── parallel_infer.py        # 并行推理入口（--runner 选择 uniagent/mini_swe）
├── config/
│   ├── ppo_trainer.yaml     # PPO 训练配置
│   └── parallel_infer.yaml  # 推理配置
├── docs/
│   ├── DESIGN.md            # 特性设计文档
│   ├── GUIDE.md             # 执行指南
│   └── VERIFICATION.md      # 验证清单
└── scripts/
    ├── run_infer.sh          # 推理启动脚本
    └── run_train.sh          # 训练启动脚本
```

### 3.2 uniagent_swe_agent_runner

**复用白盒组件**：多轮交互循环、工具解析/转换、错误处理均委托给白盒 `AgentInteraction`、`OpenAICompatibleChatModel`、`ToolsManager`，不再重复实现。

**配置驱动**：通过 `load_agent_config(path)` 读取白盒格式的 agent_config.yaml，env 默认配置、工具列表、交互参数均从配置读取。

### 3.2b mini_swe_agent_runner

**复用 mini-swe-agent 原生组件**：直接使用 `DefaultAgent`（agent 循环）、`DockerEnvironment`（docker exec）、`LitellmModel`（通过 api_base 指向 gateway）。模板和配置从 mini-swe-agent 内置的 `swebench.yaml` 加载，不重复定义。

**post_setup_cmd 支持**：容器启动后执行 `tools_kwargs.env.post_setup_cmd`（r2e-gym 需要 venv symlink、test directory setup 等）。

**单一 bash 工具**：与 uniagent runner 的 3 工具（execute_bash/str_replace_editor/submit）不同，mini-swe-agent 使用单一 BASH_TOOL，通过 `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` 提交。

**DockerEnvForReward 适配器**：`DockerEnvironment` 的 sync `execute()`/`cleanup()` 包装为 reward_fn 期望的 async `communicate()`/`write_file()`/`close()` 接口。

**运行方式**：`DefaultAgent` 是同步的，通过 `asyncio.run_in_executor` 在线程池中运行。

**对外暴露**：`agent_runner()` 函数和 `load_agent_config()` 工具函数。

**内部函数**（私有）：
- `_resolve_agent_config`：合并 yaml 配置与 fallback 默认值
- `_create_agent_env`：创建 AgentEnv，deep-merge yaml 默认 + parquet per-sample

**职责**：创建沙箱环境，组装白盒组件运行交互循环，存入 session store。

**流程**：
1. 解析 `raw_prompt` 为消息列表
2. 创建并启动 AgentEnv（Docker 容器 + swerex 服务）
3. 创建 `OpenAICompatibleChatModel`（指向 gateway）、`ToolsManager`、`AgentInteraction`
4. 调用 `interaction.run()` 执行多轮交互
5. 将 (env, metadata) 存入 session store

### 3.3 reward

**职责**：在沙箱环境中运行测试，判定 agent 提交是否正确。

**复用白盒评估**：直接实例化白盒 `SWEBenchRewardSpec` / `R2EGymRewardSpec` 调用 `compute_reward()`，不重复实现评估逻辑。

**多 trajectory 去重**：Gateway 因上下文溢出会将一个 session 拆分为多条 trajectories（共享同一个 session_id）。reward_fn 按 session_id 去重，只评估一次，后续同 session_id 的 trajectory 复用首次评分。

**评估流程**：
1. 从 session store 取出 env + metadata（仅在 session 最后一条 trajectory 时 pop）
2. 根据 `data_source` 选择对应的白盒 reward spec
3. 调用 `spec.compute_reward()` 执行测试评估
4. 关闭 env，返回分数

**评分**：resolved = 1.0，否则 0.0

### 3.4 trainer_adapter

**类**：`SWERolloutAdapter`

**接口**（匹配 verl main_ppo_sync 的 AgentLoopManager）：
- `create(config, llm_client, replay_buffer, **_)` → 创建 GatewayServingRuntime + Framework
- `generate_sequences(prompts)` → 调用 framework.generate_sequences() + 管理 replay buffer

**配置加载路径**：`actor_rollout_ref.rollout.agent.agent_loop_manager_class`

### 3.5 dataset

**纯工具函数**，不继承任何基类：
- `load_swe_dataset(data_path, max_samples)` → 加载 parquet、截断、返回原始样本
- `_remap_image_to_local(image_name)` → 将远程 registry 镜像名转换为本地预构建镜像名
- `_remap_sample_images(sample)` → 对每个样本的 `extra_info.tools_kwargs.env.image` 执行映射

**镜像名映射**：数据预处理时如果使用 `DEPLOYMENT=vefaas`（默认），镜像名指向远程 registry（如 `enterprise-public-cn-beijing.cr.volces.com/swe-bench-verified/sweb.eval.x86_64.astropy_1776_astropy-12907:v2`）。加载时自动映射为本地格式（`sweb.eval.x86_64.astropy__astropy-12907:latest`），确保使用已预装 swe-rex 的本地镜像。

---

## 4. 训练集成

### 4.1 与 verl 的对接

训练直接通过 `python3 -m verl.trainer.main_ppo_sync` 启动，无需自定义 `train.py`：

1. `run_train.sh` 调用 `python3 -m verl.trainer.main_ppo_sync --config-path=... --config-name=ppo_trainer`
2. verl 使用内置 `TaskRunner`，创建 Ray 集群，初始化 workers（actor、critic、ref）
3. `PPOTrainer.init_workers()` 读取 `agent_loop_manager_class` 配置
4. 通过 FQN 加载 `SWERolloutAdapter`，调用 `create()` 初始化
5. 训练循环中调用 `generate_sequences()` 生成 rollout

### 4.2 配置层级

```
ppo_trainer.yaml (Hydra compose)
  ├── defaults → verl 标准组件配置
  ├── actor_rollout_ref.rollout.agent → agent 相关配置
  │   ├── gateway_count: 1
  │   └── agent_loop_manager_class: ...SWERolloutAdapter
  ├── data → 数据路径与参数
  └── trainer → 训练超参数
```

### 4.3 显存管理（RTX 3090, 24GB）

在 hybrid engine 模式下，vLLM 和 FSDP actor 共享 GPU 显存。关键配置：

- **`enable_sleep_mode: false`**：禁用 vLLM 的 cumem sleep/wake 机制。sleep mode 使用 `cuMemCreate/cuMemMap` 管理 KV cache，actor 训练后 PyTorch CUDA allocator 碎片化导致 wake_up 时无法分配连续物理页 → OOM。禁用后 KV cache 常驻 GPU，避免碎片化。
- **`param_offload + optimizer_offload`**：FSDP 将 actor 参数和优化器状态卸载到 CPU，腾出 GPU 空间给常驻的 KV cache。
- **`gpu_memory_utilization: 0.5`**：vLLM 使用 50% GPU 显存（含模型权重 + KV cache），actor 使用剩余空间。

此方案参考 deepeyes_with_gateway 的成功实践。

### 4.4 已验证训练配置

| 参数 | 值 | 说明 |
|------|-----|------|
| 模型 | Qwen3-4B-Instruct-2507 | 纯文本模型（非 VL），避免 cuDNN Conv3d 问题 |
| TP | 4 | 张量并行 |
| max_model_len | 8192 | 支持多轮交互 |
| response_length | 2048 | 单次生成最大长度 |
| max_assistant_turns | 2 | agent 最多 2 轮工具调用 |
| GRPO (no critic) | gamma=1.0, lam=1.0 | 无需 critic 网络 |
| FSDP offload | param + optimizer | CPU 卸载参数和优化器 |

---

## 5. 依赖关系

### 5.1 外部依赖

| 包 | 用途 |
|----|------|
| `verl` | 训练框架（PPO、Ray workers、TransferQueue） |
| `uni_agent` | 黑盒框架、AgentEnv、工具系统 |
| `swebench` | SWE-bench 评估（harness、grading、log parsers） |
| `r2egym` | R2E-Gym 评估（execution log parser） |
| `swerex` | 沙箱执行服务（Docker 容器内运行） |
| `openai` | AsyncOpenAI 客户端（agent 通过 gateway 调用 LLM） |
| `ray` | 分布式计算 |
| `datasets` | Parquet 数据加载 |
| `minisweagent` | mini-swe-agent（DefaultAgent、DockerEnvironment、LitellmModel） |

### 5.2 内部依赖

```
agent_runner ──→ utils (session store)
               ──→ uni_agent.blackbox.framework.types (SessionHandle)
               ──→ uni_agent.interaction.env (AgentEnv, AgentEnvConfig)
               ──→ uni_agent.interaction.interaction (AgentInteraction)
               ──→ uni_agent.interaction.model (OpenAICompatibleChatModel)
               ──→ uni_agent.interaction.tools_manager (ToolsManager, ToolsManagerConfig)
               ──→ uni_agent.tools (ToolConfig)
               ──→ agent_config.yaml (env, tools, interaction config)

reward ────────→ utils (session store)
               ──→ uni_agent.blackbox.framework.types (SessionRewardContext)
               ──→ uni_agent.interaction.env (AgentEnv)
               ──→ uni_agent.reward.swe_bench (SWEBenchRewardSpec)
               ──→ uni_agent.reward.r2e_gym (R2EGymRewardSpec)

trainer_adapter → agent_runner, reward, utils (detect_tool_parser)
               ──→ uni_agent.blackbox.framework (Framework)
               ──→ uni_agent.blackbox.gateway (Runtime)

parallel_infer → agent_runner, reward, dataset, utils (detect_tool_parser)
               ──→ uni_agent.blackbox.framework (Framework)
               ──→ uni_agent.blackbox.gateway (Runtime)
```
