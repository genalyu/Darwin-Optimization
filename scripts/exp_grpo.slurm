#!/bin/bash
#SBATCH --job-name=exp_grpo
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=48:00:00
#SBATCH --partition=gpu
# =============================================================
# Experiment 2: GRPO + Co-Evolution
# GRPO advantage estimator (group_norm) under the DO framework
# Each agent does (r - mean) / std across k=4 responses
# Usage: sbatch scripts/exp_grpo.slurm
# =============================================================
# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

mkdir -p logs
echo "=== Running: GRPO + Co-Evolution ==="
sbatch scripts/run_experiment.slurm group_norm "$@"
