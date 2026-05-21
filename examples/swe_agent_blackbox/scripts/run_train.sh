#!/usr/bin/env bash
# PPO training for the blackbox SWE-agent recipe.
#
# Uses verl's main_ppo_sync pipeline with SWERolloutAdapter.
# Training data: R2E-Gym; Validation data: SWE-bench.
#
# Usage:
#   bash examples/swe_agent_blackbox/scripts/run_train.sh

set -euo pipefail

# ── Model ────────────────────────────────────────────────────────────────
MODEL_PATH="${MODEL_PATH:-$HOME/models/Qwen3.5-9B}"

# ── Data ─────────────────────────────────────────────────────────────────
TRAIN_DATA="${TRAIN_DATA:-$HOME/data/swe_agent/r2e_gym_subset_filtered.parquet}"
VAL_DATA="${VAL_DATA:-$HOME/data/swe_agent/swe_bench_verified.parquet}"

# ── Training parameters ──────────────────────────────────────────────────
TP="${TP:-4}"
NNODES="${NNODES:-1}"
N_GPUS="${N_GPUS:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-30}"
SAVE_FREQ="${SAVE_FREQ:-10}"
TEST_FREQ="${TEST_FREQ:-5}"

# ── Agent parameters ─────────────────────────────────────────────────────
export SWE_AGENT_MAX_TURNS="${SWE_AGENT_MAX_TURNS:-100}"
export SWE_AGENT_ACTION_TIMEOUT="${SWE_AGENT_ACTION_TIMEOUT:-300}"
export SWE_AGENT_EVAL_TIMEOUT="${SWE_AGENT_EVAL_TIMEOUT:-600}"

# ── Logging ──────────────────────────────────────────────────────────────
export VERL_LOGGING_LEVEL="${VERL_LOGGING_LEVEL:-INFO}"

# ── TQ nested readback fix ───────────────────────────────────────────────
# Ensures sequence fields (input_ids, etc.) are restored as nested tensors
# after TQ round-trip, required by FSDP no-padding mode.
export VERL_FORCE_TQ_NESTED_READBACK="${VERL_FORCE_TQ_NESTED_READBACK:-1}"

# ── NCCL workaround for RTX 3090 (no NVLink) ───────────────────────────
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"

# ── Attention implementation ──────────────────────────────────────────
export TRANSFORMERS_ATTN_IMPLEMENTATION="${TRANSFORMERS_ATTN_IMPLEMENTATION:-eager}"

echo "=== SWE-Agent Blackbox Training ==="
echo "Model:     ${MODEL_PATH}"
echo "Train:     ${TRAIN_DATA}"
echo "Val:       ${VAL_DATA}"
echo "TP:        ${TP}"
echo "Nodes/GPUs: ${NNODES}x${N_GPUS}"
echo "==================================="

cd "$(dirname "$0")/../../.."

python3 -m verl.trainer.main_ppo_sync \
    --config-path=/home/dyp/uni-agent/examples/swe_agent_blackbox/config \
    --config-name=swe_agent_blackbox \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.rollout.tensor_model_parallel_size="${TP}" \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.save_freq="${SAVE_FREQ}" \
    trainer.test_freq="${TEST_FREQ}"
