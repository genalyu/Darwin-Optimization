#!/bin/bash
#SBATCH --job-name=run_experiment
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
# =============================================================
# Darwin Optimization Experiment Launcher (SLURM wrapper)
# Usage: sbatch scripts/run_experiment.slurm <advantage_estimator> [extra_overrides]
#   advantage_estimator: CAPO | group_norm | reinforce_baseline
# =============================================================
set -x

# Ensure log directory exists
mkdir -p logs

# Load modules (uncomment / adjust for your cluster)
# module load cuda/12.1
# module load python/3.10

# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

ADV_ESTIMATOR=${1:?"Usage: sbatch scripts/run_experiment.slurm <CAPO|group_norm|reinforce_baseline> [extra_overrides]"}
shift
EXTRA_OVERRIDES="$@"

# === Ray ===
ray start --head --port=6379 --dashboard-host=0.0.0.0 --dashboard-port=8265 --include-dashboard=true

ROOT_DIR=$(pwd)
DATE=$(date +%m%d)
TIME=$(date +%H%M%S)
EXPERIMENT="${DATE}-${TIME}-${ADV_ESTIMATOR}"

mkdir -p "${ROOT_DIR}/saves/${EXPERIMENT}"
PROMPT_DATA="json@${ROOT_DIR}/datasets/blended"
SAVE_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/save"
CKPT_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/ckpt"
LOG_PATH="${ROOT_DIR}/saves/${EXPERIMENT}/run.log"

# >>> CHANGE THESE TO YOUR MODEL PATHS <<<
PRETRAIN_POP_A="/public/share/114514/models/Qwen2.5-3B-Instruct"
PRETRAIN_POP_B="/public/share/114514/models/Qwen2.5-1.5B-Instruct"

WANDB_MODE="offline"
WANDB_PATH="${ROOT_DIR}/saves/${EXPERIMENT}"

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

ray job submit --address="http://localhost:8265" \
    --runtime-env-json="${ENV_JSON}" \
    -- python -m marti.cli.commands.train --config-name "CAPO_evo" \
    advantage_estimator="${ADV_ESTIMATOR}" \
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
    agents.2.agent-2.pretrain="${PRETRAIN_POP_B}" \
    agents.3.agent-3.pretrain="${PRETRAIN_POP_B}" \
    problem_generation_enabled=False \
    problem_scoring_weight=0.3 \
    trajectory_top_ratio=0.5 \
    ${EXTRA_OVERRIDES} 2>&1 | tee "${LOG_PATH}"

echo "Experiment ${EXPERIMENT} finished."
ray stop
