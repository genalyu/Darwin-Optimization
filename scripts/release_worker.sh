#!/usr/bin/env bash
# Execute within the worker. A prior read-only raw directory may be mounted.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${RELEASE_DIR:?Set a fresh output directory}"
export PYTHONPATH="$PWD:${PYTHONPATH:-}" PYTHONUNBUFFERED=1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$(dirname "$RELEASE_DIR")"
mkdir "$RELEASE_DIR"
mkdir "$work/split"
if [[ -n "${RAW_INPUT:-}" ]]; then
    test -d "$RAW_INPUT"
    # Only raw upstream files are reused. Never carry over a prior result.
    python3 - "$RAW_INPUT" "$work/split/raw" <<'PY'
from pathlib import Path
import sys
from scripts.source_rows import SCI_LOCK
from scripts.training_sources import LOCK
src,dst=map(Path,sys.argv[1:])
dst.mkdir()
files=["GSM8K","MBPP","HumanEval","MMLU",*SCI_LOCK]
files.extend(k for k in LOCK if k.endswith('00015.parquet'))
for name in files:
    path=src/name
    if path.is_file():
        (dst/name).symlink_to(path.resolve(strict=True))
print("cached",len(list(dst.iterdir())),"of",len(files))
PY
fi
python3 scripts/prepare_checker.py "$work/check"
export PATH="$work/check/usr/bin:$PATH"
python3 scripts/replay_split.py "$work/split"
python3 scripts/check_references.py "$work/split"
python3 scripts/validate_release.py "$work/split"
# Do not replicate raw archives or expose a partial release to the trainer.
for item in blended eval manifest.json references-linux.json; do
    cp -R "$work/split/$item" "$RELEASE_DIR/"
done
cp "$work/split/release.json" "$RELEASE_DIR/"
test "$(python3 scripts/check_split.py "$RELEASE_DIR")" = verified
echo "release verified"
