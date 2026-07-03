#!/bin/bash
#SBATCH --job-name=exp_ablation_capo
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=7-00:00:00
#SBATCH --partition=gpu
# =============================================================
# CAPO Ablation: vary k (n_samples_per_prompt) and m (tasks/batch)
# All under the DO (co-evolution) framework
# All experiments run sequentially within ONE SLURM allocation
# Usage: sbatch scripts/exp_ablation_capo.slurm
# =============================================================
set -e
mkdir -p logs

source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

ray start --head --port=6379 --dashboard-host=0.0.0.0 --dashboard-port=8265 --include-dashboard=true

ROOT_DIR=$(pwd)
PROMPT_DATA="json@${ROOT_DIR}/datasets/blended"
PRETRAIN_POP_A="/public/share/114514/models/Qwen2.5-3B-Instruct"
PRETRAIN_POP_B="/public/share/114514/models/Qwen2.5-1.5B-Instruct"
WANDB_MODE="offline"
PROMPT_MAX_LEN=8192
GENERATE_MAX_LEN=4096

export PYTORCH_NVML_BASED_CUDA_CHECK=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export HYDRA_FULL_ERROR=1
export CUDA_LAUNCH_BLOCKING=1
export NCCL_DEBUG=WARN

ENV_JSON=$(cat <<EOF
{
  "working_dir": "${ROOT_DIR}",
  "excludes": [".git/", "datasets/", "saves/"],
  "env_vars": {"no_proxy": "localhost,127.0.0.1"}
}
EOF
)

# Helper: run one experiment variant
run_variant() {
    local VARIANT_NAME=$1
    shift
    local EXTRA="$@"

    local DATE=$(date +%m%d)
    local TIME=$(date +%H%M%S)
    local EXPERIMENT="${DATE}-${TIME}-${VARIANT_NAME}"

    mkdir -p "${ROOT_DIR}/saves/${EXPERIMENT}"
    local SAVE_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/save"
    local CKPT_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/ckpt"
    local LOG_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/run.log"
    local WANDB_PATH="${ROOT_DIR}/saves/${EXPERIMENT}"

    echo ""
    echo "=== ${VARIANT_NAME} ==="

    ray job submit --address="http://localhost:8265" \
        --runtime-env-json="${ENV_JSON}" \
        -- python -m marti.cli.commands.train --config-name "CAPO_evo" \
        advantage_estimator="CAPO" \
        workflow_version=old \
        parallel_loading=True \
        default_agent.is_reasoning_model=False \
        default_agent.ref_num_nodes=1 \
        default_agent.ref_num_gpus_per_node=4 \
        default_agent.critic_num_nodes=1 \
        default_agent.critic_num_gpus_per_node=4 \
        default_agent.actor_num_nodes=1 \
        default_agent.actor_num_gpus_per_node=4 \
        default_agent.vllm_num_engines=2 \
        default_agent.vllm_tensor_parallel_size=2 \
        default_agent.vllm_sync_backend="nccl" \
        default_agent.colocate_all_models=True \
        default_agent.vllm_enable_sleep=True \
        default_agent.deepspeed_enable_sleep=True \
        default_agent.vllm_gpu_memory_utilization=0.6 \
        default_agent.pretrain="${PRETRAIN_POP_A}" \
        default_agent.save_path="${SAVE_PATH}" \
        default_agent.micro_train_batch_size=2 \
        default_agent.train_batch_size=64 \
        default_agent.num_episodes=1 \
        default_agent.save_steps=50 \
        default_agent.eval_steps=10 \
        default_agent.logging_steps=1 \
        default_agent.max_samples=4000 \
        default_agent.micro_rollout_batch_size=2 \
        default_agent.rollout_batch_size=64 \
        default_agent.training_mode="rl" \
        default_agent.n_samples_per_prompt=4 \
        default_agent.max_epochs=1 \
        default_agent.prompt_max_len=${PROMPT_MAX_LEN} \
        default_agent.generate_max_len=${GENERATE_MAX_LEN} \
        default_agent.temperature=1.0 \
        default_agent.eval_temperature=0.7 \
        default_agent.lambd=1.0 \
        default_agent.gamma=1.0 \
        default_agent.zero_stage=3 \
        default_agent.bf16=True \
        default_agent.actor_learning_rate=1e-6 \
        default_agent.critic_learning_rate=9e-6 \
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
        prompt_data="${PROMPT_DATA}" \
        input_key="prompt" \
        label_key="answer" \
        extra_eval_dir="${ROOT_DIR}/datasets/separated" \
        extra_eval_tasks=["math","coding","science"] \
        use_wandb=True \
        wandb_mode="${WANDB_MODE}" \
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
        ${EXTRA} 2>&1 | tee "${LOG_PATH}"
}

echo "============================================"
echo " CAPO Ablation Experiments"
echo "============================================"

# C1: k=1 (degenerates to REINFORCE++ behavior)
run_variant "C1_capo_k1" \
    default_agent.n_samples_per_prompt=1

# C2: m≈1 (single task per batch)
run_variant "C2_capo_m1" \
    default_agent.rollout_batch_size=16 \
    default_agent.train_batch_size=16

# C3: k=1 AND m≈1
run_variant "C3_capo_k1_m1" \
    default_agent.n_samples_per_prompt=1 \
    default_agent.rollout_batch_size=4 \
    default_agent.train_batch_size=4

# C4: n=2 per population (4 agents total) — requires separate YAML config
# Cannot reduce agent count via CLI overrides alone.
# Create a CAPO_evo_n2.yaml with 4 agents, then:
#   run_variant "C4_capo_n2" --config-name "CAPO_evo_n2"

# C5: Full CAPO (reference)
run_variant "C5_capo_full"

echo ""
echo "============================================"
echo " All CAPO ablation experiments finished!"
echo "============================================"

ray stop
