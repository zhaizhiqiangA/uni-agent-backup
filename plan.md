uni-agent作为verl的配套项目，意在扩展verl的agent rl支持。当前的支持分为两类：
1. 白盒agent系统，继承verl的AgentLoopBase
2. 黑盒agent系统，这套系统和白盒是相对独立的流程，不依赖AgentLoopBase，AgentLoopWorker, AgentLoopManager。其基础代码位于uni_agent/blackbox。目前已有了基础的模块实现，并且examples/blackbox/minimal_e2e.py有一个调用示范，但是还没有完整的训练流程。verl不应当感知agent系统的内部流程，仅能通过gateway截获agent的LLM调用。可以从这个PR了解其设计：https://github.com/verl-project/verl/pull/5931

我需要你完成一个基于黑盒agent系统进行训练的训练脚本examples/blackbox/train.py。请在verl/verl/trainer/main_ppo_sync.py的基础上修改，并完全去除对AgentLoopManager的依赖。不要改动verl submodule下的文件。除了yaml文件之外，所有新生成的代码应放在examples/blackbox/train.py中。

注意：
1、agent_runner和reward_fn由用户负责实现，并且在yaml文件里配置。
2、数据加载流程复用现有的
3、不用支持lora, teacher model，reward_loop_manager
4、PPOTrainer的async_rollout_manager应当被OpenAICompatibleAgentFramework对象取代。
5、跑测试时必须使用wtc_uniagent docker容器main_ppo_sync.py


在写代码之前，先完成一个详尽的计划文档。有疑问多提出。