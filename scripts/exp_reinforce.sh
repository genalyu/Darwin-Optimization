#!/usr/bin/env bash
set -euo pipefail
# The archived experiment used the per-question baseline variant.
# Use CAPO_VARIANT=reinforce to run the uncentered-return control.
export CAPO_VARIANT="${CAPO_VARIANT:-reinforce_baseline}"
case "$CAPO_VARIANT" in reinforce|reinforce_baseline) ;; *) exit 2 ;; esac
exec bash "$(dirname "$0")/exp_capo.sh" "$@"
