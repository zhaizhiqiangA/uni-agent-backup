# Blackbox SWE-Agent Recipe — 验证清单

> 创建日期：2025-05-13

---

## Level 1：静态验证（无需 GPU / 数据 / Docker）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 1.1 | 模块导入 | 所有 `.py` 文件可正常 import，无循环依赖 | PASS |
| 1.2 | 类型签名 | agent_runner (uniagent_swe_agent_runner) / reward_fn / SWERolloutAdapter 的接口签名与 framework 预期一致 | PASS |
| 1.3 | Hydra 配置 | `ppo_trainer.yaml` 和 `parallel_infer.yaml` 能被 Hydra 正确 compose，无字段缺失 | PASS |
| 1.4 | Session Store 逻辑 | `utils.py` 的 register/pop 逻辑正确，pop 后 session 不残留 | PASS |
| 1.5 | 工具转换 | `ToolsManager.get_tool_bash_command` 对 execute_bash、str_replace_editor、submit 的转换结果正确 | PASS |
| 1.6 | Agent 配置加载 | `load_agent_config` 能正确解析白盒 agent_config.yaml | PASS |
| 1.7 | Env image 映射 | parquet `env.image` 正确映射到 `AgentEnvConfig.deployment.image` | PASS |

## Level 2：数据集验证（无需 GPU / Docker）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 2.1 | 数据集加载 | `load_swe_dataset` 能正确加载 parquet 文件 | 待验证（需数据） |
| 2.2 | 字段映射 | `preprocess_swe_sample` 正确合并 data_source / reward_model 到 tools_kwargs | 待验证（需数据） |
| 2.3 | raw_prompt 构建 | prompt 为 str / list / 已有 raw_prompt 三种情况都能正确处理 | 待验证 |

## Level 3：单样本推理（需 GPU + Docker + 模型 + 数据）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 3.1 | Env 创建与启动 | AgentEnv 能成功创建 Docker 容器并启动 swerex 服务 | 待验证 |
| 3.2 | 工具安装 | execute_bash / str_replace_editor / submit 三个工具安装成功 | 待验证 |
| 3.3 | Agent 单轮交互 | 通过 gateway 调用 LLM，正确解析 tool_call，执行 bash，返回 observation | 待验证 |
| 3.4 | Agent 多轮完整循环 | 从 prompt 到 submit 的完整多轮交互，session 正确注册到 store | 待验证 |
| 3.5 | SWE-bench 评估 | reward_fn 能从 store 取出 env，执行 eval script，正确判定 resolved | 待验证 |
| 3.6 | R2E-Gym 评估 | reward_fn 能执行 run_tests.sh，正确解析并对比 expected_output_json | 待验证 |
| 3.7 | Env 生命周期 | 成功时 reward_fn 关闭 env；异常时 agent_runner 关闭 env，无泄漏 | 待验证 |

## Level 4：多样本并行推理（需 GPU + Docker + 模型 + 数据）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 4.1 | 5-10 样本推理 | parallel_infer 能并行运行多个 session，无资源冲突 | 待验证 |
| 4.2 | Resolve rate 输出 | 正确汇总每个样本的分数，输出 overall mean | 待验证 |
| 4.3 | Tool parser 自动检测 | 从模型 tokenizer_config.json 正确检测 qwen3_coder / hermes 格式 | 待验证 |

## Level 5：训练流程（需 GPU 集群 + Docker + 模型 + 数据）

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 5.1 | Adapter 加载 | main_ppo_sync 通过 agent_loop_manager_class 正确加载 SWERolloutAdapter | 待验证 |
| 5.2 | Gateway + Framework 初始化 | Adapter.create() 成功创建 GatewayServingRuntime 和 Framework | 待验证 |
| 5.3 | 2 样本 2 步训练 | 完整训练循环：rollout → reward → advantage → actor update，无报错 | 待验证 |
| 5.4 | Checkpoint 保存/恢复 | save + resume 后能继续训练 | 待验证 |
| 5.5 | Validation 集成 | 训练中 val 步骤正确执行，val metrics 正常记录 | 待验证 |

## Level 6：对比验证

| # | 场景 | 验证点 | 状态 |
|---|------|--------|------|
| 6.1 | 黑盒 vs 白盒推理 | 相同模型、相同数据，黑盒 resolve rate 与白盒接近 | 待验证 |
| 6.2 | 训练收敛性 | 训练 loss 下降，val resolve rate 有提升趋势 | 待验证 |
