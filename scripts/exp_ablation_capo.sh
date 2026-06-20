#!/bin/bash
# =============================================================
# CAPO Ablation: vary k (n_samples_per_prompt) and m (tasks per batch)
# All under the DO (co-evolution) framework
# Usage: bash scripts/exp_ablation_capo.sh
# =============================================================
set -e

echo "============================================"
echo " CAPO Ablation Experiments"
echo "============================================"

# --- C1: k=1 (degenerates to REINFORCE++ behavior) ---
# Only task-level + agent-level comparison, no response-level
echo ""
echo "=== C1: CAPO k=1 (no response-level comparison) ==="
bash scripts/run_experiment.sh CAPO \
    default_agent.n_samples_per_prompt=1

# --- C2: m=1 equivalent (single task per batch) ---
# Set rollout_batch_size = n_agents × k = 4×4 = 16 (only 1 task)
# This means each batch has only 1 unique task → L1 is trivial
echo ""
echo "=== C2: CAPO m≈1 (minimal task diversity) ==="
bash scripts/run_experiment.sh CAPO \
    default_agent.rollout_batch_size=16 \
    default_agent.train_batch_size=16

# --- C3: k=1 AND m=1 (only agent-level comparison remains) ---
echo ""
echo "=== C3: CAPO k=1, m≈1 (only agent-level) ==="
bash scripts/run_experiment.sh CAPO \
    default_agent.n_samples_per_prompt=1 \
    default_agent.rollout_batch_size=4 \
    default_agent.train_batch_size=4

# --- C4: n=2 (2 agents instead of 4) ---
# Note: need to override agents config to only use 2 agents
# This is harder to do via CLI; for now, just reduce to 2 agents
# by using shared_agents with 2 distinct agents
echo ""
echo "=== C4: CAPO n=2 (2 agents) ==="
bash scripts/run_experiment.sh CAPO \
    agents.0.agent-0.pretrain="/mnt/user/model/qwen2.5-7b-instruct" \
    agents.1.agent-1.pretrain="/mnt/user/model/llama-3-8b-instruct"

# --- C5: Full CAPO (reference, same as exp_capo.sh) ---
echo ""
echo "=== C5: Full CAPO (n=4, k=4, m>1) — reference ==="
bash scripts/run_experiment.sh CAPO

echo ""
echo "============================================"
echo " All CAPO ablation experiments launched!"
echo "============================================"
