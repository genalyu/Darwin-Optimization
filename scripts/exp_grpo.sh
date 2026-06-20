#!/bin/bash
# Experiment 2: GRPO + Co-Evolution
# GRPO advantage estimator (group_norm) under the DO framework
# Each agent does (r - mean) / std across k=4 responses, independently
echo "=== Running: GRPO + Co-Evolution ==="
bash scripts/run_experiment.sh group_norm "$@"
