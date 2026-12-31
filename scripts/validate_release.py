"""Run on a fresh Linux candidate after check_references.py. Never edit the manifest."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.check_split import (candidate,check,checker_versions,validate_references,
                                 LOCK,ORDERS,CHECKS)


def review(root):
    note=json.loads(Path(__file__).with_name("gold_review.json").read_bytes())
    if note["manifest"]!=LOCK:
        raise ValueError("review belongs to another dataset")
    expected={"07199":42*145/52, "07287":22*1.008/6.02214076e23,
              "20501":.5*1.2*(6**2-3**2), "22672":6.67e-11*6e24*800*(1/6.4e6-1/7.4e6),
              "17469":100/4, "39056":4.54/4.468, "45674":25/65, "48787":1040/100-9.81}
    if set(note["train"]+note["test"])!=set(expected):
        raise ValueError("unreviewed replacement")
    for split in ("train","test"):
        rows=json.loads((root/"blended"/(split+".json")).read_bytes())
        science={r["id"].split("-")[-1]:r for r in rows if r["task"]=="science"}
        if set(science).intersection(note["excluded"]):
            raise ValueError("excluded item returned")
        for row in science.values():
            if re.search(r"(?i)\b(?:answer|ans)\s*(?:is|:|=)\s*[-+]?\d",row["prompt"]):
                raise ValueError("visible answer: "+row["id"])
        for key in note[split]:
            if abs(float(science[key]["answer"])-expected[key])>=.05*abs(expected[key]):
                raise ValueError("incorrect replacement: "+key)


def main(root):
    if sys.platform!="linux":
        raise RuntimeError("require Linux worker")
    from scripts.audit_split import audit
    from scripts.benchmark import TASKS,validate_training,validate
    from scripts.check_loader import check_loader
    from marti.verifiers.verify_coding import sandbox
    candidate(root)
    if audit(root):
        raise ValueError("overlapping split")
    review(root)
    validate_training(root)
    validate({task:json.loads((root/"eval"/(task+".json")).read_bytes()) for task in TASKS})
    orders=check_loader(root)
    if orders!=ORDERS:
        raise ValueError("unmatched sampler order")
    sandbox()
    evidence=dict(manifest=LOCK,runtime=sys.platform,checks=CHECKS,orders=orders,
                  checker_versions=checker_versions(),references=validate_references(root))
    with (root/"release.json").open("x") as out:
        json.dump(evidence,out,sort_keys=True,indent=2)
    print(check(root))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    main(parser.parse_args().root)
