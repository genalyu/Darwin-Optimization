#!/bin/bash
# Experiment 3: REINFORCE++ + Co-Evolution
# REINFORCE++ advantage estimator (reinforce_baseline) under the DO framework
# Each agent does r - mean(r) across k responses (no std division), independently
echo "=== Running: REINFORCE++ + Co-Evolution ==="
bash scripts/run_experiment.sh reinforce_baseline "$@"
