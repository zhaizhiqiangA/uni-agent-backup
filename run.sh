#!/usr/bin/env bash
set -xeuo pipefail

CUDA_VISIBLE_DEVICES=4,5,6,7 python examples/blackbox/parallel_infer.py \
    --agent-runner examples.blackbox.mini_swe_agent_runner.agent_runner \
    --reward-fn examples.blackbox.mini_swe_agent_runner.reward_fn \
    --model-path /home/wtc/models/qwen3-4b \
    --data-path /home/wtc/dataset/swe_bench_verified.parquet \
    --max-samples 2 \
    --prompt-length 4096 \
    --response-length 512 \
    --temperature 0.0 \
    --n-gpus-per-node 1 \
    --tensor-parallel-size 1 \
    --n 1 \
    --output-dir /home/wtc/agent_output