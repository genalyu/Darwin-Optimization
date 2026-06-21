#!/bin/bash
#SBATCH --job-name=exp_reinforce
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
# Experiment 3: REINFORCE++ + Co-Evolution
# REINFORCE++ advantage estimator (reinforce_baseline) under DO
# Each agent does r - mean(r) across k responses (no std div)
# Usage: sbatch scripts/exp_reinforce.slurm
# =============================================================
# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

mkdir -p logs
echo "=== Running: REINFORCE++ + Co-Evolution ==="
sbatch scripts/run_experiment.slurm reinforce_baseline "$@"
