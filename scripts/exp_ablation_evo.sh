#!/bin/bash
# =============================================================
# Co-Evolution Ablation: disable individual evolution components
# All use CAPO advantage estimator
# Usage: bash scripts/exp_ablation_evo.sh
# =============================================================
set -e

echo "============================================"
echo " Co-Evolution Ablation Experiments"
echo "============================================"

# --- D0: No evolution (pure CAPO, no ecosystem) ---
echo ""
echo "=== D0: CAPO without evolution (baseline) ==="
bash scripts/run_experiment.sh CAPO \
    evolution_enabled=false

# --- D1: No SFT (skip elite trajectory fine-tuning) ---
echo ""
echo "=== D1: CAPO + Evo without SFT ==="
bash scripts/run_experiment.sh CAPO \
    evolution_sft_epochs=0

# --- D2: No natural selection (random selection instead of top-k) ---
# Set selection_top_k = agents_per_population (keep all, no selection pressure)
echo ""
echo "=== D2: CAPO + Evo without selection (keep all) ==="
bash scripts/run_experiment.sh CAPO \
    selection_top_k=2

# --- D3: No model merge (skip merging, use best agent directly) ---
# Note: the merge method can be set to use only the best agent
# by setting merge weights to put all weight on the best agent
# For a true "no merge" ablation, we'd need a code change.
# Alternative: set evolution_interval very high so merge rarely happens
echo ""
echo "=== D3: CAPO + Evo without merge (perturb from best only) ==="
bash scripts/run_experiment.sh CAPO \
    model_merge_method="linear" \
    selection_top_k=1

# --- D4: No perturbation (only elite, noise_levels all 0) ---
echo ""
echo "=== D4: CAPO + Evo without perturbation (elite only) ==="
bash scripts/run_experiment.sh CAPO \
    gaussian_noise_levels="[0.0,0.0,0.0]"

# --- E1: Perturbation ablation — lower noise ---
echo ""
echo "=== E1: CAPO + Evo, noise=[0.0, 0.005, 0.01] ==="
bash scripts/run_experiment.sh CAPO \
    gaussian_noise_levels="[0.0,0.005,0.01]"

# --- E2: Perturbation ablation — higher noise ---
echo ""
echo "=== E2: CAPO + Evo, noise=[0.0, 0.02, 0.05] ==="
bash scripts/run_experiment.sh CAPO \
    gaussian_noise_levels="[0.0,0.02,0.05]"

# --- E3: Layer selection — skip infrastructure ---
echo ""
echo "=== E3: CAPO + Evo, layer_selection=skip_infra ==="
bash scripts/run_experiment.sh CAPO \
    perturbation_layer_selection=skip_infra

# --- E4: Layer selection — deep only ---
echo ""
echo "=== E4: CAPO + Evo, layer_selection=deep_only ==="
bash scripts/run_experiment.sh CAPO \
    perturbation_layer_selection=deep_only

# --- E5: Merge method — SLERP ---
echo ""
echo "=== E5: CAPO + Evo, merge_method=slerp ==="
bash scripts/run_experiment.sh CAPO \
    model_merge_method="slerp"

# --- E6: Merge method — TIES ---
echo ""
echo "=== E6: CAPO + Evo, merge_method=ties ==="
bash scripts/run_experiment.sh CAPO \
    model_merge_method="ties"

echo ""
echo "============================================"
echo " All co-evolution ablation experiments launched!"
echo "============================================"
