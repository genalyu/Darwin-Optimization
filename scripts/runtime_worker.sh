#!/usr/bin/env bash
# Build once on a CPU worker, then install from the read-only wheel archive.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WHEELS:?absolute wheel archive path required}"
[[ "$WHEELS" == /* ]] || exit 2
python3 -c 'import platform,sys; assert sys.version_info[:2]==(3,12) and platform.machine()=="x86_64"'
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1 DS_BUILD_OPS=0
unset PYTHONPATH
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
python3 -m venv --without-pip "$tmp/env"
py="$tmp/env/bin/python"
installer=(python3 -m pip --python "$py")
lock=requirements-rerun.txt
case "${1:-}" in
    build)
        mkdir -p "$(dirname "$WHEELS")"
        mkdir "$WHEELS"
        mkdir "$tmp/dist"
        python3 -m pip wheel --prefer-binary --timeout 120 --retries 4 --no-cache-dir             --wheel-dir "$tmp/dist" -r "$lock"
        cp "$lock" "$tmp/dist/"
        (cd "$tmp/dist"; sha256sum *.whl requirements-rerun.txt > SHA256SUMS)
        cp "$tmp/dist/"*.whl "$tmp/dist/requirements-rerun.txt" "$WHEELS/"
        cp "$tmp/dist/SHA256SUMS" "$WHEELS/"
        WHEELS="$tmp/dist"
        ;;
    smoke)
        : "${DATA_DIR:?}" "${MODEL_DIR:?}" "${MODEL_SIZE:?}" "${OUTPUT_ROOT:?}"
        [[ "$OUTPUT_ROOT" == /* && "$MODEL_DIR" == /* && "$DATA_DIR" == /* ]] || exit 2
        : "${WHEEL_SHA256:?verified wheel manifest digest required}"
        [[ "$(sha256sum "$WHEELS/SHA256SUMS" | cut -d" " -f1)" == "$WHEEL_SHA256" ]] || exit 2
        [[ -f "$MODEL_DIR/config.json" && -f "$DATA_DIR/release.json" ]] || exit 2
        mkdir "$OUTPUT_ROOT"
        ;;
    *) exit 2 ;;
esac
(cd "$WHEELS"; diff <(printf '%s\n' *.whl | LC_ALL=C sort) <(awk '$2 ~ /[.]whl$/ {print $2}' SHA256SUMS | LC_ALL=C sort))
cmp "$lock" "$WHEELS/requirements-rerun.txt"
(cd "$WHEELS"; sha256sum --quiet -c SHA256SUMS)
"${installer[@]}" install --no-cache-dir --no-index --find-links "$WHEELS" -r "$lock"
"${installer[@]}" check
export PATH="$tmp/env/bin:$PATH" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled RAY_USAGE_STATS_ENABLED=0
python3 -c 'import torch,ray,vllm,peft,transformers,deepspeed; from marti.agents.base_agent import AgentRegistry; from marti.cli.commands import train; print("runtime imports verified")'
python3 -m unittest discover -s tests -p test_rerun.py
python3 scripts/check_qwen.py
python3 scripts/check_rollout.py
if [[ "$1" == build ]]; then
    sha256sum "$WHEELS/SHA256SUMS"
    echo 'runtime verified'
    exit 0
fi
python3 -c 'import torch; assert torch.cuda.device_count() in (4,8) and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(),torch.cuda.device_count())'
test "$(python3 scripts/check_split.py "$DATA_DIR")" = verified
python3 scripts/prepare_checker.py "$tmp/check"
export PATH="$tmp/check/usr/bin:$PATH"
export MODEL_DIR MODEL_SIZE DATA_DIR SEED=42 CAPO_VARIANT=original EVOLUTION_MODE=full
for stage in 1 cycle; do
    RUN_DIR="$OUTPUT_ROOT/$stage" SMOKE_ONLY="$stage" bash scripts/exp_capo.sh
    cat "$OUTPUT_ROOT/$stage/cost.json"
done
