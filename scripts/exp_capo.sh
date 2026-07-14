#!/bin/bash
# =============================================================
# Experiment 1: CAPO + Co-Evolution (Full Darwin Optimization)
# Three-level hierarchical advantage + evolution
# Usage: bash scripts/exp_capo.sh [extra_overrides]
# =============================================================
set -x

EXTRA_OVERRIDES="$@"

# Clean up old Ray working_dir packages to free disk space
if [ -d "/tmp/ray/session_latest/runtime_resources" ]; then
    echo "Cleaning old working_dir packages..."
    find /tmp/ray/session_latest/runtime_resources -name "*.tar.gz" -mtime +1 -delete 2>/dev/null || true
fi

# Start Ray with large object store to avoid spilling to disk.
# Object store uses mmap (sparse allocation), so virtual size != actual disk usage.
# Only the data actually written consumes physical memory/disk.
RAY_OBJECT_STORE_MEMORY=$((60 * 1024 * 1024 * 1024))
ray start --head \
    --port=6379 \
    --dashboard-host=0.0.0.0 \
    --dashboard-port=8265 \
    --include-dashboard=true \
    --object-store-memory=${RAY_OBJECT_STORE_MEMORY}

ROOT_DIR=$(pwd)
DATE=$(date +%m%d)
TIME=$(date +%H%M%S)
EXPERIMENT="${DATE}-${TIME}-CAPO"

# mkdir -p "${ROOT_DIR}/saves/${EXPERIMENT}"
mkdir -p "/root/autodl-tmp/saves/${EXPERIMENT}"
mkdir -p "/root/autodl-tmp/saves/${EXPERIMENT}/save"
PROMPT_DATA="json@${ROOT_DIR}/datasets/blended"
SAVE_PATH="/root/autodl-tmp/saves/${EXPERIMENT}/save"
CKPT_PATH="${SAVE_PATH}/ckpt"
LOG_PATH="/root/autodl-tmp/saves/${EXPERIMENT}/run.log"

PRETRAIN_POP_A="/root/autodl-tmp/models/qwen2.5_3b"
PRETRAIN_POP_B="/root/autodl-tmp/models/llama3.2_3b"

WANDB_MODE="online"
WANDB_KEY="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"
WANDB_PATH="/root/autodl-tmp/saves/${EXPERIMENT}"
PROMPT_MAX_LEN=4096
GENERATE_MAX_LEN=4096

export PYTORCH_NVML_BASED_CUDA_CHECK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_USE_V1=0
# export HYDRA_FULL_ERROR=1
# export CUDA_LAUNCH_BLOCKING=1
export NCCL_DEBUG=WARN

# GPUs visible to this experiment. Adjust if you want a subset of the machine.
export CUDA_VISIBLE_DEVICES=0,1

# Auto-detect number of visible GPUs and adjust resource params accordingly
NUM_GPUS=$(python3 -c "print(len('${CUDA_VISIBLE_DEVICES}'.split(',')))")
NUM_POPULATIONS=2  # 2 populations in this experiment
GPU_PER_POPULATION=$((NUM_GPUS / NUM_POPULATIONS))  # GPUs per population

if [ "$GPU_PER_POPULATION" -ge 2 ]; then
    VLLM_NUM_ENGINES=1
    VLLM_TP=${GPU_PER_POPULATION}
    ZERO_STAGE=3
    SYNC_BACKEND="nccl"
    VLLM_GPU_MEM=0.4
else
    VLLM_NUM_ENGINES=1
    VLLM_TP=1
    ZERO_STAGE=1
    SYNC_BACKEND="nccl"
    VLLM_GPU_MEM=0.4
fi

echo "=== Detected ${NUM_GPUS} GPU(s): gpu_per_population=${GPU_PER_POPULATION}, vllm_num_engines=${VLLM_NUM_ENGINES}, vllm_tp=${VLLM_TP}, zero_stage=${ZERO_STAGE}, sync_backend=${SYNC_BACKEND} ==="

ENV_JSON=$(cat <<EOF
{
  "working_dir": "${ROOT_DIR}",
  "excludes": [".git/", "datasets/", "saves/", "*.whl", "logs/", "wandb/", "checkpoints/", "*.pt", "*.bin", "*.safetensors", "__pycache__/"],
  "env_vars": {
    "no_proxy": "localhost,127.0.0.1",
    "VLLM_USE_V1": "0",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "PYTORCH_NVML_BASED_CUDA_CHECK": "1",
    "NCCL_DEBUG": "WARN"
  }
}
EOF
)

echo "=== Running: CAPO + Co-Evolution (Darwin Optimization) ==="

ray job submit --address="http://localhost:8265" \
    --runtime-env-json="${ENV_JSON}" \
    -- python -m marti.cli.commands.train --config-name "CAPO_evo" \
    advantage_estimator="CAPO" \
    agent_workflow="parallel" \
    workflow_version=old \
    parallel_loading=True \
    default_agent.is_reasoning_model=False \
    default_agent.ref_num_nodes=1 \
    default_agent.ref_num_gpus_per_node=${GPU_PER_POPULATION} \
    default_agent.actor_num_nodes=1 \
    default_agent.actor_num_gpus_per_node=${GPU_PER_POPULATION} \
    default_agent.vllm_num_engines=${VLLM_NUM_ENGINES} \
    default_agent.vllm_tensor_parallel_size=${VLLM_TP} \
    default_agent.vllm_sync_backend="${SYNC_BACKEND}" \
    default_agent.colocate_all_models=True \
    default_agent.vllm_enable_sleep=False \
    default_agent.deepspeed_enable_sleep=False \
    default_agent.vllm_gpu_memory_utilization=${VLLM_GPU_MEM} \
    default_agent.lora_rank=64 \
    default_agent.lora_alpha=64 \
    shared_deepspeed_engines=True \
    shared_vllm_engines=True \
    default_agent.pretrain="${PRETRAIN_POP_A}" \
    default_agent.save_path="${SAVE_PATH}" \
    default_agent.micro_train_batch_size=2 \
    default_agent.train_batch_size=64 \
    default_agent.num_episodes=1 \
    default_agent.save_steps=50 \
    default_agent.eval_steps=10 \
    default_agent.logging_steps=1 \
    default_agent.max_samples=10000 \
    default_agent.micro_rollout_batch_size=2 \
    default_agent.rollout_batch_size=64 \
    default_agent.training_mode="rl" \
    default_agent.n_samples_per_prompt=6 \
    default_agent.max_epochs=4 \
    default_agent.prompt_max_len=${PROMPT_MAX_LEN} \
    default_agent.generate_max_len=${GENERATE_MAX_LEN} \
    default_agent.temperature=1.0 \
    default_agent.eval_temperature=0.7 \
    default_agent.lambd=1.0 \
    default_agent.gamma=1.0 \
    default_agent.zero_stage=${ZERO_STAGE} \
    default_agent.bf16=True \
    default_agent.flash_attn=True \
    default_agent.actor_learning_rate=1e-6 \
    default_agent.critic_pretrain=null \
    default_agent.init_kl_coef=0.00 \
    default_agent.use_kl_loss=True \
    default_agent.max_ckpt_num=1 \
    default_agent.normalize_reward=False \
    default_agent.adam_offload=True \
    default_agent.gradient_checkpointing=True \
    default_agent.ckpt_path="${CKPT_PATH}" \
    packing_samples=True \
    mask_truncated_completions=True \
    shared_agents=False \
    evolution_interval=70 \
    evolution_save_dir="${SAVE_PATH}/evolution" \
    prompt_data="${PROMPT_DATA}" \
    input_key="prompt" \
    label_key="answer" \
    extra_eval_dir="${ROOT_DIR}/datasets/separated" \
    extra_eval_tasks=["math","coding","science"] \
    use_wandb=True \
    wandb_mode="${WANDB_MODE}" \
    wandb_key="${WANDB_KEY}" \
    wandb_path="${WANDB_PATH}" \
    wandb_project="darwin-optimization" \
    wandb_run_name="${EXPERIMENT}" \
    agents.0.agent-0.pretrain="${PRETRAIN_POP_A}" \
    agents.1.agent-1.pretrain="${PRETRAIN_POP_A}" \
    agents.2.agent-2.pretrain="${PRETRAIN_POP_A}" \
    agents.3.agent-3.pretrain="${PRETRAIN_POP_B}" \
    agents.4.agent-4.pretrain="${PRETRAIN_POP_B}" \
    agents.5.agent-5.pretrain="${PRETRAIN_POP_B}" \
    problem_generation_enabled=False \
    trajectory_top_ratio=0.5 \
    ${EXTRA_OVERRIDES} 2>&1 | tee "${LOG_PATH}"

echo "Experiment ${EXPERIMENT} finished."
ray stop
