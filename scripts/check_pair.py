"""Independently reconstruct A/B selection and verify paired training inputs."""
import argparse
import json
from itertools import combinations, product
from math import prod, isclose
from pathlib import Path

IDS = [f"agent-{i}" for i in range(6)]


def reconstruct(rows):
    if len(rows)!=96 or any(len(row)!=6 or any(type(x)!=int or x not in range(7) for x in row) for row in rows):
        raise ValueError("expected three complete 32-question windows")
    candidates = [a+b for a,b in product(combinations(range(3),2),combinations(range(3,6),2))]
    def covered(subset):
        return sum(6**len(subset)-prod(6-r[i] for i in subset) for r in rows)
    best = max(candidates,key=covered)
    total = covered(best)
    gains = {i:total-6*covered([j for j in best if j!=i]) for i in best}
    answer = {}
    for k, group in enumerate([best[:2],best[2:]]):
        mass = sum(gains[i] for i in group)
        answer[f"pop_{k}"] = dict(selected=[IDS[i] for i in group],
                                  scores=[gains[i]/(96*6**4) for i in group],
                                  weights=[gains[i]/mass if mass else .5 for i in group])
    return answer


def compare(expected,actual):
    if expected.keys()!=actual.keys():
        raise ValueError("population mismatch")
    for pop, want in expected.items():
        got = actual[pop]
        if want["selected"]!=got["selected"]:
            raise ValueError("unexpected survivors")
        for key in ("scores","weights"):
            if len(got[key])!=2 or any(not isclose(x,y,abs_tol=1e-12,rel_tol=1e-10)
                                       for x,y in zip(want[key],got[key])):
                raise ValueError(f"incorrect {key}")


def audit(left,right,seed,steps):
    windows = [[],[]]
    costs = [0,0]
    for step in range(1,steps+1):
        inputs = []
        for index,root in enumerate((left,right)):
            record = json.loads((root/"rollouts"/f"{step:04}.json").read_text())
            agents = record["agents"]
            if (record["variant"]!="AB"[index] or record["step"]!=step or record["seed"]!=seed or
                    record["evolution"]!="full" or record["repeats"]!=6 or set(agents)!=set(IDS)
                    or len(record["prompts"])!=32):
                raise ValueError(f"protocol mismatch at step {step}")
            if any(len(a["successes"])!=32 or not 0<a["generated_tokens"]<=192*4096 for a in agents.values()):
                raise ValueError("invalid rollout counts")
            inputs.append([record["prompts"],[agents[k]["seed"] for k in IDS]])
            costs[index] += sum(a["generated_tokens"] for a in agents.values())
            window = windows[index]
            window.extend(zip(*(agents[k]["successes"] for k in IDS)))
            del window[:-96]
            if step%8==0:
                trace = json.loads((root/"evolution"/f"evolution_step_{step}.json").read_text())
                if trace["global_step"]!=step or trace["evolution_step"]!=step//8 or trace["mode"]!="full":
                    raise ValueError("wrong cycle")
                compare(reconstruct(window),trace["populations"])
                inputs[-1].append([trace["populations"][p]["mutation_seed"] for p in ("pop_0","pop_1")])
        if inputs[0]!=inputs[1]:
            raise ValueError(f"unpaired questions or seeds at step {step}")
    return dict(seed=seed, steps=steps, cycles=steps//8, responses_per_run=steps*1152,
                generated_tokens=dict(A=costs[0],B=costs[1]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("A",type=Path)
    parser.add_argument("B",type=Path)
    parser.add_argument("--seed",required=True,type=int,choices=[42,43,44])
    parser.add_argument("--steps",type=int,default=200,choices=[2,9,200])
    args=parser.parse_args()
    print(json.dumps(audit(args.A,args.B,args.seed,args.steps)))
