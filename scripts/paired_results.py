"""Compare two ordered sets of three independently replayed benchmark runs."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import TASKS, digest, identity
from scripts.check_split import check
from scripts.qwen_files import MODELS


def read_run(folder, meta, task, rows):
    table = json.loads((folder/f"{task}.scores.json").read_text())
    if len(table) != len(rows) or any(len(group) != 6 for group in table):
        raise ValueError("invalid score dimensions")
    result = np.empty((len(rows), 6))
    run_id = digest(json.dumps(meta, sort_keys=True))
    for slot in range(6):
        lines = (folder/f"{task}.{slot}.jsonl").read_text().splitlines()
        if len(lines) != len(rows):
            raise ValueError("wrong output length")
        for i, line in enumerate(lines):
            record, score = json.loads(line), table[i][slot]
            expected = identity(task, rows[i], i, slot, meta["policies"], meta["seed"])
            if (record["run_id"] != run_id or score["record_sha256"] != digest(line)
                    or any(record[k] != v for k,v in expected.items())
                    or score["correct"] not in (0,1)):
                raise ValueError(f"evidence mismatch {folder}/{task}/{slot}/{i}")
            result[i,slot] = score["correct"]
    return np.stack([result.max(1), result.mean(1)], axis=-1)


def paired(values, rng, draws=10000):
    # [method, seed, question, metric]. Resample questions jointly across seeds
    # and methods. Intervals are conditional on the three observed training seeds.
    delta = values[1]-values[0]
    by_question = delta.mean(0)
    samples = np.concatenate([
        by_question[rng.integers(len(by_question), size=(min(128,draws-i),len(by_question)))].mean(1)
        for i in range(0,draws,128)])
    return values.mean(2), samples


def summary(means, samples):
    return {key:dict(left=means[0,:,i].mean(), right=means[1,:,i].mean(),
                     delta_by_seed=(means[1,:,i]-means[0,:,i]).tolist(),
                     delta=(means[1,:,i]-means[0,:,i]).mean(),
                     question_ci95=np.quantile(samples[:,i],[.025,.975]).tolist())
            for i,key in enumerate(("any6","mean1"))}


def compare(root, folders):
    if check(root) != "verified":
        raise ValueError("split not verified")
    metadata = [json.loads((f/"benchmark.json").read_text()) for f in folders]
    fingerprint = digest((root/"manifest.json").read_text())
    if len({m["uuid"] for m in metadata}) != 6:
        raise ValueError("reused evaluation")
    revision = metadata[0]["model_revision"]
    if revision not in {m["revision"] for m in MODELS.values()}:
        raise ValueError("unknown model revision")
    for seed,m in zip([42,43,44]*2,metadata):
        if (m["seed"] != seed or m["smoke"] or m["manifest"] != fingerprint
                or m["policies"] not in (1,3,6) or m["model_revision"] != revision
                or (m["temperature"],m["top_p"],m["max_tokens"],m["thinking"]) != (.7,.95,4096,False)):
            raise ValueError("unmatched evaluation conditions")
    rng = np.random.default_rng(42)
    report, means, samples = {}, [], []
    for task,n in TASKS.items():
        rows = json.loads((root/"eval"/f"{task}.json").read_text())
        if len(rows) != n:
            raise ValueError(task)
        values = np.stack([read_run(f,m,task,rows) for f,m in zip(folders,metadata)])
        avg, draws = paired(values.reshape(2,3,n,2),rng)
        means.append(avg)
        samples.append(draws)
        report[task] = summary(avg,draws)
    report["macro"] = summary(np.mean(means,axis=0), np.mean(samples,axis=0))
    return dict(seeds=[42,43,44], uuids=[m["uuid"] for m in metadata],
                contrast="right minus left", interval="paired question bootstrap, fixed seeds, 10000 draws",
                results=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    for name in ("left","right"):
        parser.add_argument("--"+name,nargs=3,type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.root,args.left+args.right),indent=2))
