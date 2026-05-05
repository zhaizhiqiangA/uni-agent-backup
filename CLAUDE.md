# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Test Commands

```bash
# Environment setup (uv preferred)
uv venv --python 3.12
source .venv/bin/activate
uv pip install pre-commit hydra-core
pre-commit install
git submodule update --init --recursive
pip install --no-deps -e ./verl
pip install swe-rex loguru pydantic pydantic_settings aiohttp

# Lint & format (ruff, line-length 120)
ruff check --fix uni_agent/
ruff format uni_agent/

# Type check
mypy uni_agent/

# Run all pre-commit hooks
pre-commit run --all-files

# Run pre-commit on specific files
pre-commit run --files uni_agent/path/to/file.py

# Start monitoring dashboard
python -m dashboard.server --log-dir /tmp/swebench_qwen3_coder --port 8765

# Run examples
python examples/agent_env/demo.py
python examples/search_agent/demo.py
python examples/agent_interaction/parallel_infer.py
python examples/agent_interaction/parallel_verify_swe.py
python examples/blackbox/minimal_e2e.py
```

**Important:** `verl/` is explicitly excluded from ruff and mypy checks. Do not modify files in `verl/` — it's a git submodule (`https://github.com/volcengine/verl.git`).

## Code Architecture

### Overview

Uni-Agent is a framework for building, running, and training agents at scale. It integrates with [verl](https://github.com/verl-project/verl) for RL training. The project lives in `uni_agent/`; `verl/` is a pinned submodule dependency.

### Two Execution Paths

**1. Training path (verl integration):** `UniAgentLoop` (in `uni_agent/agent_loop.py`) extends `verl`'s `AgentLoopBase`. It is configured via YAML (see `examples/agent_interaction/agent_config.yaml`) activated in RL training scripts (see `examples/agent_train/`). It uses `AgentChatModel` which talks to verl's internal `AsyncLLM` server manager and tokenizer. The output is `AgentLoopOutput` (prompt_ids, response_ids, response_mask, reward_score).

**2. Inference-only path (OpenAI-compatible):** `OpenAICompatibleAgentFramework` (in `uni_agent/blackbox/framework/`) processes a batch of prompts via a FastAPI gateway (`uni_agent/blackbox/gateway/`). Uses `OpenAICompatibleChatModel` which calls any OpenAI-compatible `/v1/chat/completions` endpoint. Trajectories are assembled into training-ready `TensorDict` via `TrajectoryAssembler`.

### Core Interaction Loop

Both paths share `AgentInteraction` (`uni_agent/interaction/interaction.py`), which runs a step loop:
1. **Model** generates response with tool call schemas
2. **Parse** extracts structured tool calls from the response (XML or structured format)
3. **Execute** tool in the environment
4. **Observe** output, append to message history
5. **Repeat** until `finish`/`submit` tool or max_turns/timeout

### Package Layout

```
uni_agent/
├── agent_loop.py           # UniAgentLoop — verl training entry point
├── interaction/             # Core agent interaction
│   ├── interaction.py       #   AgentInteraction step loop
│   ├── model.py            #   AgentChatModel (verl) + OpenAICompatibleChatModel
│   ├── env.py              #   AgentEnv (SWE-ReX container environment)
│   ├── tools_manager.py    #   ToolsManager (tool schema/execution)
│   └── tool_parser.py      #   XML tool call parser
├── tools/                   # Built-in tools (registry pattern)
│   ├── base.py             #   AbstractTool base class
│   ├── registry.py         #   Tool registry
│   ├── execute_bash/       #   Bash execution tool
│   ├── str_replace_editor/ #   File editing tool
│   ├── finish/             #   Finish tool
│   ├── submit/             #   Submit tool
│   └── search_arxiv/       #   arXiv search tool
├── reward/                  # Reward specs (registry pattern)
│   ├── base.py             #   AbstractRewardSpec
│   ├── registry.py         #   Reward spec registry
│   ├── swe_bench.py        #   SWE-bench reward
│   ├── swe_rebench.py      #   SWE-Rebench reward
│   └── r2e_gym.py          #   R2E-Gym reward
├── deployment/              # Environment backends
│   ├── local/deployment.py #   LocalDocker/Podman sandbox
│   └── vefaas/deployment.py#   VEFAAS cloud deployment
├── blackbox/                # OpenAI-compatible agent framework
│   ├── framework/           #   OpenAICompatibleAgentFramework, TrajectoryAssembler
│   └── gateway/             #   FastAPI gateway, runtime, session manager
├── async_logging.py         # Async file + stream logging
└── utils.py                 # auto_await decorator, event loop helpers

examples/
├── agent_env/              # Minimal environment demo
├── search_agent/           # arXiv search agent demo
├── agent_interaction/      # Parallel inference/verification (YAML configs)
├── agent_train/            # RL training shell scripts (sync, fully-async)
├── data_preprocess/        # Dataset preprocessing scripts
└── blackbox/               # OpenAI-compatible framework minimal e2e

dashboard/                  # Streaming web dashboard (stdlib only)
```

### Key Design Patterns

- **Unified agent stack**: agents organized around `model` (reasoning), `tool` (perception/action), and `env` (runtime) — each layer swappable independently
- **Tool & Reward registry**: tools (`uni_agent/tools/registry.py`) and reward specs (`uni_agent/reward/registry.py`) use the same pattern: register by name, load by config dict with `"name"` key
- **Deployment backend**: `DeployConfig` is a discriminated union of `LocalDeploymentConfig | VefaasDeploymentConfig` (field `type: "local"` or `type: "vefaas"`)
- **async_logging**: per-run-id loggers with `add_file_handler()` for directory-scoped log files
- **auto_await** (`uni_agent/utils.py`): decorator that lets async functions be called with or without `await`, handling three cases (no event loop, called from sync context with running loop, called from async context)

### Environment (AgentEnv)

Uses `swerex` library for container-based runtime. Deployment types:
- **Local**: Docker/Podman sandbox (default image, configurable runtime)
- **VEFAAS**: Cloud-based ephemeral sandbox (via installation script + token)

The environment starts, installs tools, runs agent actions, and can be stopped/cleaned up.

### Verl Integration

For RL training, `UniAgentLoop` converts `AgentLoopOutput` (prompt_ids, response_ids, response_mask, reward_score, etc.) into verl's format. Training entry points are in `examples/agent_train/` — see `single_node_debug.sh` (sync), `train_fully_async.sh` (async with GSPO), `train_sync.sh`. Config is loaded from a YAML file pointed to by `actor_rollout_ref.rollout.agent.agent_loop_config_path`.
