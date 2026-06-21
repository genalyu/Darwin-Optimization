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
# Usage: sbatch scripts/exp_ablation_capo.slurm
# =============================================================
# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

set -e
mkdir -p logs

echo "============================================"
echo " CAPO Ablation Experiments"
echo "============================================"

# --- C1: k=1 (degenerates to REINFORCE++ behavior) ---
echo ""
echo "=== C1: CAPO k=1 (no response-level comparison) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    default_agent.n_samples_per_prompt=1

# --- C2: m=1 equivalent (single task per batch) ---
echo ""
echo "=== C2: CAPO m≈1 (minimal task diversity) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    default_agent.rollout_batch_size=16 \
    default_agent.train_batch_size=16

# --- C3: k=1 AND m=1 (only agent-level comparison remains) ---
echo ""
echo "=== C3: CAPO k=1, m≈1 (only agent-level) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    default_agent.n_samples_per_prompt=1 \
    default_agent.rollout_batch_size=4 \
    default_agent.train_batch_size=4

# --- C4: n=2 (2 agents instead of 4) ---
echo ""
echo "=== C4: CAPO n=2 (2 agents) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    agents.0.agent-0.pretrain="/mnt/user/model/qwen2.5-7b-instruct" \
    agents.1.agent-1.pretrain="/mnt/user/model/llama-3-8b-instruct"

# --- C5: Full CAPO (reference, same as exp_capo.sh) ---
echo ""
echo "=== C5: Full CAPO (n=4, k=4, m>1) — reference ==="
sbatch --wait scripts/run_experiment.slurm CAPO

echo ""
echo "============================================"
echo " All CAPO ablation experiments launched!"
echo "============================================"
