"""A frozen candidate and a separate, content-bound Linux validation record."""
import hashlib
import json
from pathlib import Path

LOCK = 'e3d67c5767a4d06328ec1252834417db94b0a699ca52bed6143fb4a491da7472'
ORDERS = {
    "42": "6b738330211d45ae25d6572dc86a0756ac5fddcd7004b643776cb22e5d1d8aa8",
    "43": "50cbd48cfa49e7393687da17a52665e0dc7e5219b86fd0a04951bcecaaf27728",
    "44": "1b4da2d15ddfa7a9da87eea410129927fc04b7ada69e8c943b0098132c4aa001",
}
CHECKS = ["candidate", "dedup", "gold_review", "score_roundtrip", "loader", "linux_references"]
ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checker_versions():
    files = ["scripts/"+f+".py" for f in ("audit_split","benchmark","check_loader","check_references",
             "check_split","validate_release","training_sources","source_rows")]
    files += ["marti/scoring.py","marti/verifiers/verify_coding.py","marti/data/prompts_loader.py",
              "marti/helpers/distributed/distributed_sampler.py","scripts/gold_review.json"]
    return {name:sha(ROOT/name) for name in files}


def validate_references(root):
    path=root/"references-linux.json"
    report=json.loads(path.read_bytes())
    if report["backend"]!="linux" or report["manifest"]!=LOCK:
        raise ValueError("reference report belongs to a different split or runtime")
    expected=set()
    for task in ("MBPP","HumanEval"):
        rows=json.loads((root/"eval"/(task+".json")).read_bytes())
        expected.update((task,r["source_id"]) for r in rows)
    for split in ("train","test"):
        rows=json.loads((root/"blended"/(split+".json")).read_bytes())
        expected.update(("KodCode",r["source_id"]) for r in rows if r["task"]=="coding")
    results=report["results"]
    if (len(expected)!=1414 or len(results)!=len(expected) or
            {(r["task"],r["source_id"]) for r in results if r["status"]=="passed"}!=expected):
        raise ValueError("missing, duplicated or failed reference cases")
    return sha(path)


def candidate(root):
    root=Path(root)
    if sha(root/"manifest.json")!=LOCK:
        raise ValueError("unexpected manifest, use the pinned candidate")
    manifest=json.loads((root/"manifest.json").read_bytes())
    if manifest["status"]!="candidate" or len(manifest["upstream"])!=39:
        raise ValueError("invalid candidate provenance")
    for name,expected in manifest["outputs"].items():
        file={"train":"blended/train.json","dev":"blended/test.json"}.get(name,"eval/"+name+".json")
        if sha(root/file)!=expected:
            raise ValueError("checksum mismatch: "+name)
    return manifest


def check(root):
    root=Path(root)
    candidate(root)
    record=root/"release.json"
    if not record.exists():
        return "candidate"
    data=json.loads(record.read_bytes())
    if (data["manifest"]!=LOCK or data["checks"]!=CHECKS or data["orders"]!=ORDERS
            or data["runtime"]!="linux" or data["checker_versions"]!=checker_versions()
            or data["references"]!=validate_references(root)):
        raise ValueError("stale or incomplete release evidence")
    return "verified"


if __name__=="__main__":
    import sys
    print(check(sys.argv[1]))
