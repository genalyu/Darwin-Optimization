#!/bin/bash
#SBATCH --job-name=exp_capo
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
# Experiment 1: CAPO + Co-Evolution (Full Darwin Optimization)
# Three-level hierarchical advantage + evolution
# Usage: sbatch scripts/exp_capo.slurm
# =============================================================
# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

mkdir -p logs
echo "=== Running: CAPO + Co-Evolution (Darwin Optimization) ==="
sbatch scripts/run_experiment.slurm CAPO "$@"
