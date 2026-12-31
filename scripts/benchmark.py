"""Held-out generation and offline replay. Run from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_split import check
from marti.scoring import numeric_reward, math_result
from marti.prompt_templates import messages

TASKS = {"GSM8K":500, "MATH-500":500, "MBPP":500, "HumanEval":164,
         "MMLU":500, "SciBench":500, "GPQA":448}
CODE = {"MBPP", "HumanEval"}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def checker(task, gold):
    if task == "MBPP":
        return "\n".join(gold)
    if task == "HumanEval":
        return gold["test"] + "\ncheck(" + gold["entry_point"] + ")"
    raise ValueError(task)


def validate(datasets):
    import ast
    for task, rows in datasets.items():
        for row in rows:
            gold = row["gt"]
            if task in CODE:
                tree = ast.parse(checker(task, gold))
                if not any(isinstance(x, ast.Assert) for x in ast.walk(tree)):
                    raise ValueError(row["source_id"])
                if task == "HumanEval" and not any(isinstance(x, ast.FunctionDef) and x.name == "check"
                                                   for x in tree.body):
                    raise ValueError(row["source_id"])
            else:
                correct = r"\boxed{" + gold + "}"
                wrong = r"\boxed{123456789012345}"
                if not score(task,correct,gold)[0] or score(task,wrong,gold)[0]:
                    raise ValueError(row["source_id"])
        print(task, len(rows), "syntax" if task in CODE else "score roundtrip")


def score(task, answer, gold):
    answer = answer.split("</think>")[-1]
    if task in CODE:
        from marti.verifiers.verify_coding import verify_answer
        tests = checker(task, gold)
        result = verify_answer(answer, tests, timeout=3.)
        return int(result["correct"]), result["status"]
    if task in ("MMLU", "GPQA"):
        boxes = re.findall(r"\\boxed\s*\{([^{}]*)\}", answer)
        choice = boxes[-1].strip().upper() if boxes else ""
        return int(choice == gold), "choice" if choice in tuple("ABCD") else "invalid"
    if task == "SciBench":
        return int(numeric_reward(answer, gold)), "numeric"
    if task not in ("GSM8K", "MATH-500"):
        raise ValueError(task)
    return math_result(answer, gold)


def validate_training(root):
    for split in ("train","test"):
        rows = json.loads((root/"blended"/(split+".json")).read_text())
        for task, fn in (("math",lambda x,g:math_result(x,g)[0]),("science",numeric_reward)):
            subset = [r for r in rows if r["task"]==task]
            if not subset:
                raise ValueError("missing task")
            for row in subset:
                g = row["answer"]
                if not fn(r"\boxed{"+str(g)+"}",g) or fn("",g):
                    raise ValueError(row["id"])
            print(split, task, len(subset), "score roundtrip")


def identity(task, row, index, slot, policies, seed):
    return dict(task=task, index=index, source_id=row["source_id"], slot=slot,
                policy=slot // (6 // policies), seed=seed*100000 + index*6 + slot,
                query_sha256=digest(row["query"]))


def generate(args, datasets, meta):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, max_model_len=32768,
              enable_lora=bool(args.adapters), max_lora_rank=64, seed=args.seed)
    for slot in range(6):
        policy = slot // (6 // meta["policies"])
        adapter = (LoRARequest(f"agent{policy}", policy+1, str(args.adapters[policy].resolve()))
                   if args.adapters else None)
        for task, rows in datasets.items():
            path = args.output / f"{task}.{slot}.jsonl"
            with path.open("x") as out:
                for start in range(0,len(rows),32):
                    batch = rows[start:start+32]
                    ids = [identity(task,r,start+i,slot,meta["policies"],args.seed)
                           for i,r in enumerate(batch)]
                    prompts = [tokenizer.apply_chat_template(
                        messages(r["query"], task in CODE),
                        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in batch]
                    params = [SamplingParams(temperature=.7, top_p=.95, max_tokens=4096,
                                             seed=item["seed"]) for item in ids]
                    before = time.monotonic()
                    outputs = llm.generate(prompts, params, lora_request=adapter, use_tqdm=False)
                    elapsed = time.monotonic()-before
                    if len(outputs) != len(ids):
                        raise RuntimeError("incomplete batch")
                    for item, prompt, result in zip(ids,prompts,outputs):
                        response, = result.outputs
                        if result.prompt != prompt or len(result.prompt_token_ids)>28672:
                            raise RuntimeError("prompt mismatch or over budget")
                        item.update(run_id=digest(json.dumps(meta,sort_keys=True)),answer=response.text, finish=response.finish_reason,
                                    prompt_tokens=len(result.prompt_token_ids),
                                    generated_tokens=len(response.token_ids),
                                    seconds_share=elapsed/len(batch))
                        print(json.dumps(item),file=out)


def replay(folder, datasets, meta):
    report = {}
    for task, rows in datasets.items():
        table = [[] for _ in rows]
        for slot in range(6):
            records = (folder/f"{task}.{slot}.jsonl").read_text().splitlines()
            if len(records)!=len(rows):
                raise ValueError("incomplete output")
            for i,(line,row) in enumerate(zip(records,rows)):
                record = json.loads(line)
                expected = identity(task,row,i,slot,meta["policies"],meta["seed"])
                expected["run_id"] = digest(json.dumps(meta,sort_keys=True))
                if any(record[k]!=v for k,v in expected.items()) or record["finish"] not in ("length","stop"):
                    raise ValueError(f"misaligned output {task}/{slot}/{i}")
                value, status = score(task,record["answer"],row["gt"])
                table[i].append(dict(correct=value,status=status,record_sha256=digest(line)))
        counts = [sum(x["correct"] for x in group) for group in table]
        report[task] = dict(n=len(rows), any6=sum(c>0 for c in counts)/len(rows),
                            mean1=sum(counts)/(6*len(rows)),
                            deploy1=sum(group[0]["correct"] for group in table)/len(rows))
        yield task, table, report[task]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=["generate","replay","validate"])
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--seed",type=int,choices=[42,43,44],default=42)
    p.add_argument("--model")
    p.add_argument("--model-size",choices=("4","9"))
    p.add_argument("--adapters",type=Path,nargs="+")
    p.add_argument("--scaling-checkpoint",type=Path)
    p.add_argument("--layout", type=int, nargs=2, metavar=("POPULATIONS", "WIDTH"))
    p.add_argument("--tp",type=int,default=1)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    status = check(args.data)
    if args.action=="validate":
        validate_training(args.data)
        validate({task:json.loads((args.data/"eval"/(task+".json")).read_text()) for task in TASKS})
        return
    if not args.output:
        p.error("output directory required")
    config = args.output/"benchmark.json"
    fingerprint = digest((args.data/"manifest.json").read_text())
    if args.action=="generate":
        if args.layout or args.scaling_checkpoint:
            from marti.scaling import evaluation_slots
            if not args.layout or not args.scaling_checkpoint or args.adapters:
                p.error("use --layout P N with --scaling-checkpoint alone")
            slots = evaluation_slots(*args.layout)
            expected = {f"agent-{i}" for i in range(args.layout[0]*args.layout[1])}
            if {a.name for a in args.scaling_checkpoint.glob("agent-*") if a.is_dir()} != expected:
                p.error("checkpoint does not match layout")
            args.adapters = [args.scaling_checkpoint/f"agent-{i}" for i in slots]
        n = len(args.adapters or []) or 1
        if not args.model or n not in (1,3,6) or len(set(a.resolve() for a in args.adapters or [])) != len(args.adapters or []):
            p.error("provide base model and zero, one, three or six distinct ordered adapters")
        from scripts.qwen_files import MODELS,prepare
        if not args.model_size:
            p.error("generation requires --model-size 4 or 9")
        prepare(Path(args.model),args.model_size)
        import uuid
        meta = dict(model_revision=MODELS[args.model_size]["revision"],layout=args.layout,uuid=uuid.uuid4().hex,seed=args.seed,policies=n,model=args.model,manifest=fingerprint,smoke=args.smoke,
                    adapters=[str(a.resolve()) for a in args.adapters or []],tp=args.tp,
                    adapter_sha256=[hashlib.sha256((a/"adapter_model.safetensors").read_bytes()).hexdigest()
                                    for a in args.adapters or []],
                    temperature=.7,top_p=.95,max_tokens=4096,thinking=False)
    else:
        meta = json.loads(config.read_text())
        if meta["manifest"]!=fingerprint or meta["policies"] not in (1,3,6):
            raise ValueError("run manifest mismatch")
    if status!="verified" and not meta["smoke"]:
        raise ValueError("unverified split")
    datasets = {}
    for task,size in TASKS.items():
        rows = json.loads((args.data/"eval"/(task+".json")).read_text())
        if len(rows)!=size or len({r["source_id"] for r in rows})!=size:
            raise ValueError(task)
        datasets[task] = rows[:2] if meta["smoke"] else rows
    if args.action=="generate":
        args.output.mkdir(parents=True,exist_ok=False)
        config.write_text(json.dumps(meta,indent=2))
        generate(args,datasets,meta)
    else:
        report = {}
        for task,table,metrics in replay(args.output,datasets,meta):
            (args.output/f"{task}.scores.json").write_text(json.dumps(table))
            report[task] = metrics
        (args.output/"scores.json").write_text(json.dumps(dict(smoke=meta["smoke"],tasks=report),indent=2))


if __name__=="__main__":
    main()
