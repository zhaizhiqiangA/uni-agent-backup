# Blackbox SWE-Agent Recipe — 执行指南

> 版本：v1.6 | 最后更新：2025-05-21

---

## 1. 环境准备

### 1.1 基础环境

```bash
# Python >= 3.10
python --version

# CUDA (需与模型推理引擎匹配)
nvidia-smi
```

### 1.2 安装依赖

```bash
# uni-agent（本仓库）
cd /path/to/uni-agent
pip install -e .

# verl 训练框架
pip install verl

# SWE-bench 评估依赖
pip install swebench

# R2E-Gym 评估依赖
pip install r2egym

# 沙箱执行服务
pip install swerex

# Docker（AgentEnv 默认使用 Docker 容器）
docker --version
```

### 1.3 Docker 镜像

SWE-bench/R2E-Gym 评估需要预构建的 Docker 镜像，镜像中包含目标仓库的 conda 环境和依赖。

**SWE-bench 镜像构建**：
```bash
# 构建沙箱镜像（含 swe-rex 安装）
python examples/agent_env/build_swe_sandbox_images.py \
    --dataset-dir ~/dataset/SWE-bench_Verified \
    --max-instances 10
```

**R2E-Gym 镜像构建**：
```bash
# 安装 r2e-gym（数据预处理和镜像构建需要）
pip install -e /path/to/R2E-Gym

# 构建沙箱镜像
python examples/agent_env/build_r2e_gym_sandbox_images.py \
    --dataset-dir ~/dataset/r2e-gym-subset-filtered \
    --max-instances 10
```

**数据集预处理**（生成带本地镜像名的 parquet）：
```bash
# SWE-bench
DEPLOYMENT=local python examples/data_preprocess/swe_bench_verified.py \
    --dataset-dir ~/dataset/SWE-bench_Verified \
    --max-instances 100

# R2E-Gym
DEPLOYMENT=local python examples/data_preprocess/r2e_gym_subset_filtered.py \
    --dataset-dir ~/dataset/r2e-gym-subset-filtered \
    --max-instances 100
```

注意：`dataset.py` 加载时会自动将远程 registry 镜像名映射为本地格式，无需手动处理。

---

## 2. 模型权重准备

### 2.1 推荐模型

| 模型 | 路径示例 | 说明 |
|------|----------|------|
| Qwen3-Coder-30B-A3B-Instruct | `~/models/Qwen3-Coder-30B-A3B-Instruct` | 主力模型，支持工具调用 |
| Qwen3-Coder-Plus | `~/models/Qwen3-Coder-Plus` | 备选 |

### 2.2 权重下载

```bash
# 示例：通过 huggingface-cli 下载
huggingface-cli download Qwen/Qwen3-Coder-30B-A3B-Instruct \
    --local-dir ~/models/Qwen3-Coder-30B-A3B-Instruct
```

### 2.3 模型要求

- 支持 **function calling / tool use**（chat_template 中包含 tools 相关逻辑）
- uni-agent 会自动从 `tokenizer_config.json` 的 `chat_template` 检测工具调用格式
  - `<function=` + `<parameter=` → `qwen3_coder` 解析器
  - `"name"` JSON 格式 → `hermes` 解析器

---

## 3. 数据集准备

### 3.1 数据集格式

数据集为 Parquet 格式，每行一个样本，需包含以下字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `prompt` | `str` 或 `list[dict]` | 任务描述（用户消息） |
| `data_source` | `str` | 数据来源标识（`swe_bench` 或 `r2e_gym`） |
| `reward_model` | `dict` | 评估所需的 ground truth 元数据 |
| `extra_info` | `dict` | 额外信息，可含 `tools_kwargs` |
| `tools_kwargs` | `dict` | 可选，环境配置覆盖 |

### 3.2 SWE-bench Verified

```bash
# 示例：准备 SWE-bench 验证集
# 数据集需包含 repo, version, base_commit, test_patch, instance_id, FAIL_TO_PASS, PASS_TO_PASS 等字段
DATA_DIR=~/data/swe_agent
mkdir -p ${DATA_DIR}

# 将处理好的 parquet 放入
# ${DATA_DIR}/swe_bench_verified.parquet
```

**reward_model 字段示例**（SWE-bench）：
```json
{
  "ground_truth": {
    "repo": "django/django",
    "version": "3.1",
    "base_commit": "abc123...",
    "test_patch": "diff --git a/...",
    "instance_id": "django__django-12345",
    "FAIL_TO_PASS": "[\"test_xyz\"]",
    "PASS_TO_PASS": "[\"test_abc\"]"
  }
}
```

### 3.3 R2E-Gym

```bash
# 示例：准备 R2E-Gym 训练集
DATA_DIR=~/data/swe_agent
# ${DATA_DIR}/r2e_gym_train.parquet
```

**reward_model 字段示例**（R2E-Gym）：
```json
{
  "ground_truth": {
    "repo": "pytest-dev/pytest",
    "expected_output_json": "{\"test_a\": \"PASSED\"}"
  }
}
```

---

## 4. 推理（Inference）

### 4.1 快速启动

```bash
# 使用默认参数
bash examples/swe_agent_blackbox/scripts/run_infer.sh
```

### 4.2 自定义参数

```bash
# 通过环境变量覆盖
MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct \
DATA_PATH=~/data/swe_agent/swe_bench_verified.parquet \
MAX_SAMPLES=10 \
TP=8 \
TEMPERATURE=0.8 \
bash examples/swe_agent_blackbox/scripts/run_infer.sh
```

### 4.3 直接调用 Python

```bash
python examples/swe_agent_blackbox/parallel_infer.py \
    --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --max-samples 5 \
    --temperature 0.8 \
    --top-p 0.9 \
    --tensor-parallel-size 4 \
    --engine vllm \
    --max-turns 100 \
    --agent-config-path examples/agent_interaction/agent_config.yaml
```

### 4.4 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `SWE_AGENT_MAX_TURNS` | `100` | Agent 最大交互轮数（被 agent_config.yaml 覆盖） |
| `SWE_AGENT_ACTION_TIMEOUT` | `300` | 单步操作超时（秒）（被 agent_config.yaml 覆盖） |
| `SWE_AGENT_EVAL_TIMEOUT` | `600` | 评估脚本执行超时（秒） |
| `VERL_LOGGING_LEVEL` | `INFO` | 日志级别 |

### 4.5 输出

推理完成后输出 resolve rate：
```
=> Resolved: 3/10 | Mean Score: 0.3000
```

---

## 5. 训练（Training）

### 5.1 快速启动

```bash
# 使用默认参数
bash examples/swe_agent_blackbox/scripts/run_train.sh
```

### 5.2 自定义参数

```bash
MODEL_PATH=~/models/Qwen3-Coder-30B-A3B-Instruct \
TRAIN_DATA=~/data/swe_agent/r2e_gym_train.parquet \
VAL_DATA=~/data/swe_agent/swe_bench_val.parquet \
TP=8 \
TRAIN_BATCH_SIZE=8 \
TOTAL_EPOCHS=30 \
bash examples/swe_agent_blackbox/scripts/run_train.sh
```

### 5.3 Hydra 参数覆盖

训练直接通过 verl 的 `main_ppo_sync` 启动，可通过命令行覆盖任意参数：

```bash
python3 -m verl.trainer.main_ppo_sync \
    --config-path=examples/swe_agent_blackbox/config \
    --config-name=ppo_trainer \
    actor_rollout_ref.model.path=~/models/Qwen3-Coder-30B-A3B-Instruct \
    data.train_files=~/data/swe_agent/r2e_gym_train.parquet \
    data.val_files=~/data/swe_agent/swe_bench_val.parquet \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.n=1 \
    trainer.total_epochs=30 \
    trainer.save_freq=10 \
    trainer.test_freq=5 \
    trainer.n_gpus_per_node=8
```

### 5.4 关键训练参数

| 参数 | 路径 | 默认值 | 说明 |
|------|------|--------|------|
| TP 大小 | `actor_rollout_ref.rollout.tensor_model_parallel_size` | `4` | 张量并行度 |
| 温度 | `actor_rollout_ref.rollout.temperature` | `0.8` | 采样温度 |
| Prompt 长度 | `data.max_prompt_length` | `4096` | 最大 prompt token 数 |
| Response 长度 | `data.max_response_length` | `65536` | 最大 response token 数 |
| 训练 batch size | `data.train_batch_size` | `8` | 每个 training step 的样本数 |
| Rollout 数 | `actor_rollout_ref.rollout.n` | `1` | 每个样本的 rollout 数（GRPO 可 >1） |
| Advantage 估计 | `algorithm.adv_estimator` | `grpo` | 优势函数估计方法 |
| Gateway 数 | `actor_rollout_ref.rollout.agent.gateway_count` | `1` | Gateway actor 数量 |

---

## 6. 验证清单

### 6.1 导入测试

```bash
python -c "from examples.swe_agent_blackbox.uniagent_swe_agent_runner import agent_runner; print('OK')"
python -c "from examples.swe_agent_blackbox.reward import reward_fn; print('OK')"
python -c "from examples.swe_agent_blackbox.dataset import load_swe_dataset; print('OK')"
python -c "from examples.swe_agent_blackbox.trainer_adapter import SWERolloutAdapter; print('OK')"
python -c "from examples.swe_agent_blackbox.utils import register_session, pop_session, detect_tool_parser; print('OK')"
```

### 6.2 单样本推理

```bash
python examples/swe_agent_blackbox/parallel_infer.py \
    --model-path ~/models/Qwen3-Coder-30B-A3B-Instruct \
    --data-path ~/data/swe_agent/swe_bench_verified.parquet \
    --max-samples 1
```

### 6.3 训练冒烟测试

```bash
python3 -m verl.trainer.main_ppo_sync \
    --config-path=examples/swe_agent_blackbox/config \
    --config-name=ppo_trainer \
    actor_rollout_ref.model.path=~/models/Qwen3-Coder-30B-A3B-Instruct \
    data.train_files=~/data/swe_agent/r2e_gym_train.parquet \
    data.val_files=~/data/swe_agent/swe_bench_val.parquet \
    data.train_batch_size=2 \
    data.train_max_samples=4 \
    data.val_max_samples=2 \
    trainer.total_epochs=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1
```

---

## 7. 故障排查

| 问题 | 可能原因 | 解决方式 |
|------|----------|----------|
| `Docker: not found` | 未安装 Docker | 安装 Docker 并确保当前用户有权限 |
| `swerex.server 启动失败` | Docker 镜像不存在或 Python 版本不满足 swe-rex >=3.10 | 使用 `build_swe_sandbox_images.py` 构建本地镜像（已预装 swe-rex） |
| `tool_parser=None` | 模型不支持工具调用 | 使用支持 function calling 的模型 |
| `Session entry not found` | agent_runner 异常导致 env 未注册 | 检查 agent_runner 日志 |
| `Eval timeout` | 测试脚本执行超时 | 增大 `SWE_AGENT_EVAL_TIMEOUT` |
| `All rollouts failed` | LLM 服务或 Gateway 启动失败 | 检查 vLLM/SGLang 服务状态 |
| `OOM during training` | response_length 过大 | 减小 `data.max_response_length` |
| `CUDA OOM at cumem_allocator.cpp` | vLLM sleep/wake 内存碎片化 | 已修复：`enable_sleep_mode: false` + FSDP offload |
| `Prompt length exceeds max_model_len` | agent 多轮交互累积消息过长 | 增大 `max_model_len` 或减小 `max_assistant_turns` |
| `KeyError: rollout_log_probs` | 失败样本缺少 logprob 字段 | 已修复：`framework.py` 写入零张量 fallback |
| `System message must be at the beginning` / `Can only get item pairs from a mapping` | Qwen3.5 chat template 要求 tool_call.arguments 为 dict，但 litellm 传 JSON string | 已修复：`gateway.py` `_normalize_message` 中 json.loads 转换 |
| 多 trajectory 同 session 报 `no session entry` | Gateway 上下文溢出拆分多 trajectory，pop_session 被第一条消费 | 已修复：`reward.py` 按 session_id 去重，只评估一次 |
| r2e-gym 容器缺 venv symlink / test dir | mini_swe_agent_runner 未执行 post_setup_cmd | 已修复：容器启动后执行 post_setup_cmd |
| `Semaphore is bound to a different event loop` | Ray workers 使用不同事件循环 | 已修复：`framework.py` Semaphore 懒初始化 |
| `FlashAttention2 not available` | 模型/硬件不支持 | 已修复：`_attn_implementation: "eager"` |
| `message.name is not supported` | gateway 不支持 tool message 的 name 字段 | 已修复：`gateway.py` 改为 warning，`model.py` 恢复 name 赋值 |
| 容器名冲突 `Conflict. The container name is already in use` | 前次运行残留同名容器 | 已修复：`deployment.py` 容器名加 UUID 后缀 |
| `Failed to create local sandbox after 5 retries` | 容器启动失败但详细日志被 loguru 吞掉 | `deployment.py` 已添加 print 诊断日志 |
| 日志不打印 INFO 级别 | verl 的 `DataProto` import 先执行了 `basicConfig` | 已修复：`parallel_infer.py` 使用 `force=True` |
| `TypeError: 'NoneType' object is not iterable` | gateway 未将 tools 传给 tool_parser | 已修复：`gateway.py` 正确传递 parsed_tools |
| 推理卡住无输出 | `wait_for_completion_after_agent_run=True` 但无人调用 complete | 已修复：推理场景设为 `False` |
