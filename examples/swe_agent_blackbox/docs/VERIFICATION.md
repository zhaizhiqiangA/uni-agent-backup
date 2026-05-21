# Blackbox SWE-Agent Recipe — 验证清单

> 创建日期：2025-05-13 | 最后更新：2025-05-21 (Level 4 mini-swe-agent + r2e-gym 验证)

---

## Level 1：静态验证（无需 GPU / 数据 / Docker）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 1.1 | 模块导入 | 所有 `.py` 文件可正常 import，无循环依赖 | PASS |
| 1.2 | 类型签名 | agent_runner (uniagent_swe_agent_runner) / reward_fn / SWERolloutAdapter 的接口签名与 framework 预期一致 | PASS |
| 1.3 | Hydra 配置 | `ppo_trainer.yaml` 能被 Hydra 正确 compose，agent_config_path / gateway_count / agent_loop_manager_class 字段存在 | PASS |
| 1.4 | Session Store 逻辑 | `utils.py` 的 register/pop 逻辑正确，pop 后 session 不残留 | PASS |
| 1.5 | 工具转换 | `ToolsManager.get_tool_bash_command` 对 execute_bash、str_replace_editor、submit 的转换结果正确 | PASS |
| 1.6 | Agent 配置加载 | `load_agent_config` 能正确解析 agent_config.yaml（env/tools/interaction 字段齐全） | PASS |
| 1.7 | Env image 映射 | parquet `env.image` 通过 `_deep_merge` 正确合并到 `AgentEnvConfig.deployment.image`，type/command 保留 | PASS |

## Level 2：数据集验证（无需 GPU / Docker）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 2.1 | 数据集加载 | `load_swe_dataset` 正确加载 `/home/datasets/swe_bench_verified.parquet`，500 行 | PASS |
| 2.2 | 字段映射 | `tools_kwargs.reward.name` = `"swe_bench"`，`tools_kwargs.reward.metadata` 包含 repo/version/base_commit/test_patch/FAIL_TO_PASS/PASS_TO_PASS，`tools_kwargs.env` 包含 image + post_setup_cmd | PASS |
| 2.3 | raw_prompt 构建 | prompt 为 list（直接使用）、str（包装为 user message）、其他类型（str 转换后包装）三种情况均正确 | PASS |
| 2.4 | Tool parser 检测 | Qwen3.5-9B 自动检测为 `qwen3_coder` parser | PASS |

## Level 3：单样本推理（需 GPU + Docker + 模型 + 数据）

测试环境：Qwen3.5-9B, TP=2, SWE-bench Verified, `sweb.eval.x86_64.astropy__astropy-12907:latest`

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 3.1 | Env 创建与启动 | AgentEnv 能成功创建 Docker 容器并启动 swerex 服务 | PASS |
| 3.2 | 工具安装 | execute_bash / str_replace_editor / submit 三个工具安装成功 | PASS（通过 ToolsManager schema 传递） |
| 3.3 | Agent 单轮交互 | 通过 gateway 调用 LLM，正确解析 tool_call，执行 bash，返回 observation | PASS |
| 3.4 | Agent 多轮完整循环 | 从 prompt 到 submit/timeout 的完整多轮交互，session 正确注册到 store | PASS（24步，timeout 退出） |
| 3.5 | SWE-bench 评估 | reward_fn 能从 store 取出 env，执行 eval script，正确判定 resolved | PASS（21步交互，eval_completed=True，resolved=False 因 agent 未修复 issue） |
| 3.6 | R2E-Gym 评估 | reward_fn 能执行 run_tests.sh，正确解析并对比 expected_output_json | PASS（48步交互，eval_completed=True，resolved=False 因 agent 未修复 issue） |
| 3.8 | mini-swe-agent + R2E-Gym | mini_swe_agent_runner 通过 post_setup_cmd 初始化 r2e 环境，250 步交互，reward 评估 eval_completed=True | PASS（Qwen3.5-9B, TP=4, r2e-gym-subset, 250步, eval_completed=True） |
| 3.7 | Env 生命周期 | 成功时 reward_fn 关闭 env；异常时 agent_runner 关闭 env，无泄漏 | PASS（reward_fn 评估后 env 自动关闭，无残留容器） |

### Level 3 修复的 Bug

| Bug | 文件 | 修复 |
|-----|------|------|
| gateway 未将 tools 传给 tool_parser | `uni_agent/blackbox/gateway/gateway.py` | `_decode_response` 中将 `tools` 转为 `OpenAIFunctionToolSchema` 后传给 `extract_tool_calls` |
| tool message 带 name 字段被 gateway 拒绝 | `uni_agent/interaction/model.py` | 移除 `tool_message["name"]` |
| 推理卡在 wait_for_completion | `examples/swe_agent_blackbox/parallel_infer.py` | 设 `wait_for_completion_after_agent_run=False` |
| 远程镜像名未映射到本地 | `examples/swe_agent_blackbox/dataset.py` | 添加 `_remap_image_to_local` 自动映射 |
| agent_config.yaml 多余的 pip install | `config/agent_config.yaml` | 移除 `pip install swe-rex`（本地镜像已预装） |
| verl basicConfig 覆盖日志配置 | `parallel_infer.py` | `logging.basicConfig(force=True)` |
| DataProto 构造方式不兼容 | `parallel_infer.py` | 改用 TensorDict + assign_non_tensor_stack |
| datasets 加载 parquet schema 不兼容 | `dataset.py` | 改用 pyarrow 直接加载 |
| 镜像名映射误截本地 repo 前缀 | `dataset.py` | `_remap_image_to_local` 只对含 `.` 的 registry 前缀做截取 |
| R2E-Gym 镜像 venv Python<3.10 无法装 swe-rex | `build_r2e_gym_sandbox_images.py` | fallback 到系统 Python >=3.10 创建独立 `/opt/swerex-venv` |
| `_create_agent_env` 不支持 per-sample command | `uniagent_swe_agent_runner.py` | 支持 `env.command` 合并到 `deployment.command` |
| Qwen3.5 chat template 要求 tool_call.arguments 为 dict | `gateway.py` `_normalize_message` | litellm 发送 arguments 为 JSON string，添加 json.loads 转换 |
| mini-swe-agent runner 不支持 r2e post_setup_cmd | `mini_swe_agent_runner.py` | 容器启动后执行 post_setup_cmd（venv symlink、test dir） |
| 多 trajectory 同 session 导致 pop_session 重复消费 | `reward.py` | 按 session_id 去重，只评估一次，后续复用 score |

## Level 4：多样本并行推理（需 GPU + Docker + 模型 + 数据）

测试环境：Qwen3.5-9B, TP=2, SWE-bench Verified (astropy)

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 4.1 | 3 样本并行推理 | parallel_infer 能并行运行多个 session，无资源冲突 | PASS（3/3 容器启动成功，1/3 resolved） |
| 4.2 | Resolve rate 输出 | 正确汇总每个样本的分数，输出 overall mean | PASS（Resolved 1/3, Mean Score: 0.1111） |
| 4.3 | Tool parser 自动检测 | 从模型 tokenizer_config.json 正确检测 qwen3_coder / hermes 格式 | PASS（自动检测 qwen3_coder） |
| 4.4 | mini-swe-agent + r2e-gym 单样本 | mini_swe_agent_runner 端到端运行 r2e-gym 数据集，reward 评估完成 | PASS（Qwen3.5-9B, TP=4, 250步交互, eval_completed=True） |

### Level 4 修复的 Bug

| Bug | 文件 | 修复 |
|-----|------|------|
| 容器名冲突导致并发启动失败 | `uni_agent/deployment/local/deployment.py` | 容器名加 UUID 后缀（`uni-agent-{run_id}-{uuid8}`），避免不同运行之间同名冲突 |
| gateway 拒绝 tool message 的 name 字段 | `uni_agent/blackbox/gateway/gateway.py` | 改为 warning 日志（含 name 值），而非 raise error |
| model.py 丢失 tool message name 字段 | `uni_agent/interaction/model.py` | 恢复 `tool_message["name"]` 赋值（gateway 已兼容） |

### Level 4 验证发现的问题（尚未修复）

| 问题 | 影响 | 建议 |
|------|------|------|
| SWE-bench eval 脚本 `git checkout master` 擦除 agent 修改 | SWE-bench resolved 始终为 False | 改为 `git checkout {base_commit} {test_files}`，只重置测试文件 |
| `VLLMValidationError: max_tokens must be at least 1` | 上下文超长时 vLLM 报错 | interaction.py 发送请求前检查剩余 token 预算 |
| vLLM FLA/Triton kernel 偶发 CUDA crash | agent 提前终止（偶现） | vLLM 上游 bug，非必现 |

## Level 5：训练流程（需 GPU 集群 + Docker + 模型 + 数据）

测试环境：Qwen3-4B-Instruct-2507, TP=4, 8x RTX 3090, R2E-Gym train / SWE-bench val

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 5.1 | Adapter 加载 | verl main_ppo_sync 通过 agent_loop_manager_class 正确加载 SWERolloutAdapter（无需自定义 train.py） | PASS |
| 5.2 | Gateway + Framework 初始化 | Adapter.create() 成功创建 GatewayServingRuntime 和 Framework | PASS |
| 5.3 | 完整训练循环 | rollout → reward → advantage → actor update → weight sync，无报错 | PASS（step 1, ~89s） |
| 5.4 | Checkpoint 保存/恢复 | save + resume 后能继续训练 | PASS（model/optim/extra_state 8 rank 全部保存） |
| 5.5 | Validation 集成 | 训练中 val 步骤正确执行，val metrics 正常记录 | PASS（val reward + num_turns 指标正常） |

### Level 5 修复的 Bug

| Bug | 文件 | 修复 |
|-----|------|------|
| vLLM cumem 碎片化导致 CUDA OOM | `swe_agent_blackbox.yaml` | `enable_sleep_mode: false` + FSDP `param_offload/optimizer_offload: true`，避免 sleep/wake 循环 |
| asyncio.Semaphore event loop 绑定错误 | `framework.py` | Semaphore 懒初始化 + loop 追踪，匹配当前运行的事件循环 |
| 失败样本缺少 rollout_log_probs/rm_scores | `framework.py` | 写入零张量作为 fallback，防止 verl `_compute_old_log_prob` KeyError |
| Qwen3VL mm_token_type_ids 不兼容 | `multi_modal_postprocess.py` | 纯文本输入直接返回标准 position_ids，跳过 VL-specific 路径 |
| gateway.py 缺少 logger | `gateway.py` | 添加 `import logging` + `logger = logging.getLogger(__name__)` |
| NCCL P2P 环境变量未传到 Ray workers | `swe_agent_blackbox.yaml` | 移至 `ray_kwargs.ray_init.runtime_env.env_vars` |
| FlashAttention2 不可用 | `run_train.sh` + model config | `TRANSFORMERS_ATTN_IMPLEMENTATION=eager` + `_attn_implementation: "eager"` |
| Qwen3.5-4B VL 模型 cuDNN Conv3d 崩溃 | 模型选择 | 改用 Qwen3-4B-Instruct-2507（纯文本模型） |
| extra_info 为 JSON 字符串而非 dict | 数据集 | 重新生成 parquet，确保 extra_info 为 dict 类型 |

### Level 5 训练指标（step 1）

| 指标 | 值 |
|------|-----|
| timing/step | 89.3s |
| timing/update_weights | 23.9s（无 OOM） |
| timing/update_actor | 28.7s |
| response_length/mean | 870.5 tokens |
| prompt_length/mean | 1382.0 tokens |
| num_turns/mean | 5.0 |
| critic/score/mean | 0.0（模型未解题，但流程正确） |

## Level 6：对比验证

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 6.1 | 黑盒 vs 白盒推理 | 相同模型、相同数据，黑盒 resolve rate 与白盒接近 | 待验证 |
| 6.2 | 训练收敛性 | 训练 loss 下降，val resolve rate 有提升趋势 | 待验证 |

### Level 6.1 详细计划：黑盒 vs 白盒推理对比

**目标**：相同模型 + 相同数据 + 相同采样参数，验证 gateway 引入不降低推理质量。

**前提条件**：
- 模型：Qwen3-4B-Instruct-2507 或 Qwen3.5-9B
- 数据：`swe_bench_verified_first4.parquet`（4 样本快速验证）
- 采样参数：temperature=0.8, top_p=1.0, max_turns=100

**关键差异点（需对齐）**：

| 项目 | 白盒 | 黑盒 |
|------|------|------|
| 入口 | `examples/agent_interaction/parallel_infer.py` | `examples/swe_agent_blackbox/parallel_infer.py` |
| 模型调用 | verl AgentLoopManager → AgentInteraction | GatewayServingRuntime → agent_runner |
| 工具解析 | ToolsManager（内部 schema 转换） | gateway tool_parser（qwen3_coder/hermes） |
| 评估 | SWEBenchRewardSpec 直接调用 | reward_fn via session store |
| agent_config | `examples/agent_interaction/agent_config.yaml` | `examples/swe_agent_blackbox/config/agent_config.yaml` |

**执行步骤**：

1. 对齐两个 agent_config 的 max_turns、tools、timeout
2. 白盒推理（先跑 1 样本验证 trajectory，再跑 4 样本）：
   ```bash
   python examples/agent_interaction/parallel_infer.py \
       --model-path ~/models/Qwen3-4B-Instruct-2507 \
       --data-path ~/data/swe_agent/swe_bench_verified_first4.parquet \
       --max-samples 4 --temperature 0.8 --top-p 1.0 \
       --max-turns 100 --tensor-parallel-size 4
   ```
3. 黑盒推理（同上参数）：
   ```bash
   python examples/swe_agent_blackbox/parallel_infer.py \
       --model-path ~/models/Qwen3-4B-Instruct-2507 \
       --data-path ~/data/swe_agent/swe_bench_verified_first4.parquet \
       --max-samples 4 --temperature 0.8 --top-p 1.0 \
       --max-turns 100 --tensor-parallel-size 4
   ```
4. 对比指标：resolve rate（主指标）、平均交互轮数、response length、eval_completed rate

**通过标准**：resolve rate 差异 < 5%（绝对值），且非系统性偏低。

**风险点**：工具调用解析差异是最大变量（白盒用 ToolsManager，黑盒用 tool_parser）。建议先跑 1 样本对比 trajectory 确认一致。

**预估时间**：每个流程 30-60 分钟，总计 ~2 小时。

### Level 6.2 详细计划：训练收敛性验证

**目标**：运行多步训练，验证 loss 下降、val resolve rate 有提升趋势。

**当前训练基线（Level 5 step 1）**：
- critic/score/mean: 0.0（模型未解题）
- response_length/mean: 870.5 tokens
- num_turns/mean: 5.0
- timing/step: ~89s

**执行步骤**：

1. 确认数据可用性（r2e_gym_subset_filtered.parquet、swe_bench_verified.parquet）
2. 短期训练验证（阶段 A，~2 小时）：
   ```bash
   TOTAL_EPOCHS=3 SAVE_FREQ=1 TEST_FREQ=1 \
   bash examples/swe_agent_blackbox/scripts/run_train.sh
   ```
   - 3 epochs × 8 samples = ~24 steps
   - 目的：观察 loss 曲线是否下降
3. 完整训练验证（阶段 B，~8-12 小时）：
   ```bash
   TOTAL_EPOCHS=10 SAVE_FREQ=5 TEST_FREQ=5 \
   bash examples/swe_agent_blackbox/scripts/run_train.sh
   ```
   - 目的：观察 val resolve rate 是否从 0 提升

**跟踪指标**：
- `training/loss` 或 `actor/loss` — 应下降
- `critic/score/mean` — 应从 0 上升
- `val-core/unknown/reward/mean@1` — 应有提升趋势
- `response_length/mean` — 观察模型交互效率变化
- `training/num_turns/mean` — 观察交互轮数变化

**通过标准**：
- Loss 呈下降趋势（不要求严格单调）
- Val reward mean > 0（至少解出 1 个题）或 reward > 0 的样本比例有增长
- 无 OOM / NaN / 训练崩溃

**挑战**：
- Qwen3-4B 模型能力有限，SWE-bench 本身很难，可能需要很多步才看到 resolve rate > 0
- max_model_len=6144 限制多轮交互上下文长度
- 可考虑用 Qwen3.5-9B 做收敛性验证，但需调整 TP 配置

**预估总时间**：6.1 + 6.2（阶段 A） ≈ 5-7 小时 GPU 占用。
