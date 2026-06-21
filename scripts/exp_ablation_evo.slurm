#!/bin/bash
#SBATCH --job-name=exp_ablation_evo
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
# Co-Evolution Ablation: disable individual evolution components
# All use CAPO advantage estimator
# Usage: sbatch scripts/exp_ablation_evo.slurm
# =============================================================
# Conda environment
source /public/home/genalyu/miniconda3/etc/profile.d/conda.sh
conda activate /public/home/genalyu/miniconda3/envs/do

set -e
mkdir -p logs

echo "============================================"
echo " Co-Evolution Ablation Experiments"
echo "============================================"

# --- D0: No evolution (pure CAPO, no ecosystem) ---
echo ""
echo "=== D0: CAPO without evolution (baseline) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    evolution_enabled=false

# --- D1: No SFT (skip elite trajectory fine-tuning) ---
echo ""
echo "=== D1: CAPO + Evo without SFT ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    evolution_sft_epochs=0

# --- D2: No natural selection (random selection instead of top-k) ---
echo ""
echo "=== D2: CAPO + Evo without selection (keep all) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    selection_top_k=2

# --- D3: No model merge (skip merging, use best agent directly) ---
echo ""
echo "=== D3: CAPO + Evo without merge (perturb from best only) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    model_merge_method="linear" \
    selection_top_k=1

# --- D4: No perturbation (only elite, noise_levels all 0) ---
echo ""
echo "=== D4: CAPO + Evo without perturbation (elite only) ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    gaussian_noise_levels="[0.0,0.0,0.0]"

# --- E1: Perturbation ablation — lower noise ---
echo ""
echo "=== E1: CAPO + Evo, noise=[0.0, 0.005, 0.01] ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    gaussian_noise_levels="[0.0,0.005,0.01]"

# --- E2: Perturbation ablation — higher noise ---
echo ""
echo "=== E2: CAPO + Evo, noise=[0.0, 0.02, 0.05] ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    gaussian_noise_levels="[0.0,0.02,0.05]"

# --- E3: Layer selection — skip infrastructure ---
echo ""
echo "=== E3: CAPO + Evo, layer_selection=skip_infra ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    perturbation_layer_selection=skip_infra

# --- E4: Layer selection — deep only ---
echo ""
echo "=== E4: CAPO + Evo, layer_selection=deep_only ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    perturbation_layer_selection=deep_only

# --- E5: Merge method — SLERP ---
echo ""
echo "=== E5: CAPO + Evo, merge_method=slerp ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    model_merge_method="slerp"

# --- E6: Merge method — TIES ---
echo ""
echo "=== E6: CAPO + Evo, merge_method=ties ==="
sbatch --wait scripts/run_experiment.slurm CAPO \
    model_merge_method="ties"

echo ""
echo "============================================"
echo " All co-evolution ablation experiments launched!"
echo "============================================"
