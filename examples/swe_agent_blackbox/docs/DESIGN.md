# Blackbox SWE-Agent Recipe — 特性设计文档

> 版本：v1.2 | 最后更新：2025-05-14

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
| 交互行为 | 对齐白盒 Interaction.step() | timeout_budget、TerminalNotAliveError、finish/submit 检测 |
| 数据集 | 纯工具函数，只做加载和截断 | 对齐白盒，字段映射在使用时做 |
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
# agent_runner.py — 从 tools_kwargs.reward 读取 reward 信息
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
├── agent_runner.py          # Agent runner：env 创建 + 工具转换 + 多轮交互循环（自包含）
├── reward.py                # Reward：SWE-bench / R2E-Gym 评估
├── dataset.py               # 数据集加载（只做加载和截断）
├── trainer_adapter.py       # 训练适配器（SWERolloutAdapter）
├── parallel_infer.py        # 并行推理入口
├── train.py                 # 训练入口（TaskRunner + run_ppo）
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

### 3.2 agent_runner

**自包含模块**：env 创建、工具转换、prompt 解析、多轮交互循环全部内聚在此文件中。

**配置驱动**：通过 `load_agent_config(path)` 读取白盒格式的 agent_config.yaml，env 默认配置、工具列表、交互参数（max_turns、action_timeout、timeout_budget）均从配置读取，无硬编码依赖。

**对外暴露**：`agent_runner()` 函数和 `load_agent_config()` 工具函数。

**内部函数**（私有）：
- `_resolve_agent_config`：合并 yaml 配置与 fallback 默认值
- `_create_agent_env`：创建 AgentEnv，deep-merge yaml 默认 + parquet per-sample；处理 parquet image 字段层级映射
- `_get_tools` / `_get_tool_schemas`：从配置加载工具实例和 schema
- `_tool_call_to_bash`：转换 tool call 为 bash（参考白盒 `ToolsManager.get_tool_bash_command`）
- `_parse_raw_prompt`：将 raw_prompt 标准化为消息列表

**交互行为**（对齐白盒 `uni_agent.agent_loop.Interaction`）：
- 提交检测：`"finish"` 和 `"submit"` 均识别
- timeout_budget：可配置，每次 ActionTimeoutError 递减，耗尽退出
- TerminalNotAliveError：捕获后退出
- 逐步日志：每步打印 STEP header + ACTION
- exit_reason 追踪：finished / no_tool_calls / max_step_limit / timeout_budget_exhausted / terminal_not_alive

**职责**：创建沙箱环境，运行 Agent 与 LLM 的多轮交互循环。

**流程**：
1. 解析 `raw_prompt` 为消息列表
2. 创建并启动 AgentEnv（Docker 容器 + swerex 服务）
3. 安装工具（execute_bash、str_replace_editor、submit）
4. 通过 AsyncOpenAI 客户端调用 Gateway（`session.base_url`）
5. 多轮循环：LLM 生成 → 解析 tool_calls → 转换为 bash → env.run_action → 观察结果
6. 检测到 submit 工具调用时提取 submission 并退出
7. 将 (env, submission, metadata) 存入 session store

**关键参数**（环境变量）：
- `SWE_AGENT_MAX_TURNS`：最大交互轮数，默认 100
- `SWE_AGENT_ACTION_TIMEOUT`：单步操作超时（秒），默认 300

### 3.3 reward

**职责**：在沙箱环境中运行测试，判定 agent 提交是否正确。

**评估流程**：

**SWE-bench**：
1. 从 reward_model 中提取 instance 元数据（repo、version、base_commit、test_patch）
2. 构建 eval script（conda 激活、git checkout、apply test patch、运行测试）
3. 写入容器并执行
4. 解析输出（START_TEST_OUTPUT / END_TEST_OUTPUT 之间的内容）
5. 使用 swebench harness 的 `get_eval_tests_report` + `get_resolution_status` 判定

**R2E-Gym**：
1. 执行容器内 `/root/run_tests.sh`
2. 使用 r2egym 的 `parse_log_fn` 解析输出
3. 对比 `parsed_status` 与 `expected_status`（ground truth JSON）

**评分**：resolved = 1.0，否则 0.0

### 3.4 trainer_adapter

**类**：`SWERolloutAdapter`

**接口**（匹配 verl main_ppo_sync 的 AgentLoopManager）：
- `create(config, llm_client, replay_buffer, **_)` → 创建 GatewayServingRuntime + Framework
- `generate_sequences(prompts)` → 调用 framework.generate_sequences() + 管理 replay buffer

**配置加载路径**：`actor_rollout_ref.rollout.agent.agent_loop_manager_class`

### 3.5 dataset

**纯工具函数**，不继承任何基类，不做字段预处理（对齐白盒）：
- `load_swe_dataset(data_path, max_samples)` → 加载 parquet、截断、返回原始样本

---

## 4. 训练集成

### 4.1 与 verl 的对接

训练通过 verl 的 `main_ppo_sync.py` 管线执行：

1. `train.py` 定义 `TaskRunner`，调用 `run_ppo(config, task_runner_class=TaskRunner)`
2. verl 创建 Ray 集群，初始化 workers（actor、critic、ref）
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

### 5.2 内部依赖

```
agent_runner ──→ utils (session store)
               ──→ uni_agent.blackbox.framework.types (SessionHandle)
               ──→ uni_agent.interaction.env (AgentEnv, ActionTimeoutError, ActionIncorrectSyntaxError, TerminalNotAliveError)
               ──→ uni_agent.tools (get_tool)
               ──→ agent_config.yaml (env, tools, interaction config)

reward ────────→ utils (session store)
               ──→ uni_agent.blackbox.framework.types (SessionRewardContext)
               ──→ uni_agent.interaction.env (AgentEnv)
               ──→ swebench.harness (eval, grading)
               ──→ r2egym.repo_analysis (log parser)

trainer_adapter → agent_runner, reward, utils (detect_tool_parser)
               ──→ uni_agent.blackbox.framework (Framework)
               ──→ uni_agent.blackbox.gateway (Runtime)

parallel_infer → agent_runner, reward, dataset, utils (detect_tool_parser)
               ──→ uni_agent.blackbox.framework (Framework)
               ──→ uni_agent.blackbox.gateway (Runtime)

train ──────────→ verl.trainer.main_ppo_sync (PPOTrainer, run_ppo)
```
