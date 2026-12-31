import hashlib
import json
from pathlib import Path


def check(root):
    root = Path(root)
    manifest=json.loads((root/"manifest.json").read_text())
    for name,expected in manifest["outputs"].items():
        file={"train":"blended/train.json","dev":"blended/test.json"}.get(name,"eval/"+name+".json")
        if hashlib.sha256((root/file).read_bytes()).hexdigest()!=expected:
            raise ValueError("checksum mismatch: "+name)
    if manifest["train_counts"]!={"math":600,"coding":600,"science":800}:
        raise ValueError("unexpected mixture")
    if set(manifest["outputs"])!={"train","dev","GSM8K","MATH-500","HumanEval","MBPP","SciBench","GPQA","MMLU"}:
        raise ValueError("missing dataset")
    if manifest["status"] == "verified" and (manifest.get("unresolved",True) or not manifest.get("upstream")):
        raise ValueError("unresolved benchmark provenance")
    return manifest["status"]


if __name__=="__main__":
    import sys
    print(check(sys.argv[1]))
