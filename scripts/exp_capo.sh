#!/bin/bash
# Experiment 1: CAPO + Co-Evolution (Full Darwin Optimization)
# This is the main method — three-level hierarchical advantage + evolution
echo "=== Running: CAPO + Co-Evolution (Darwin Optimization) ==="
bash scripts/run_experiment.sh CAPO "$@"
