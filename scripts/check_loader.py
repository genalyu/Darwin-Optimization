"""Validate the actual mixed-data reader, prompt labels, batches and seed order."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader
from marti.helpers.common import blending_datasets
from marti.helpers.distributed.distributed_sampler import ResumableRandomSampler
from marti.data.prompts_loader import PromptDatasetWithLabel
from scripts.check_split import check


def check_loader(root):
    check(root)
    folder = root/'blended'
    strategy = SimpleNamespace(args=SimpleNamespace(input_key="prompt",label_key="answer"))
    train, dev = blending_datasets("json@"+str(folder),"1.0",strategy,42,max_count=10000)
    datasets = {}
    for split, actual, size in (("train",train,2000),("test",dev,500)):
        expected = json.loads((folder/(split+".json")).read_text())
        dataset = PromptDatasetWithLabel(actual,None,strategy)
        if len(dataset)!=size or len(expected)!=size:
            raise ValueError(f"{split} length changed")
        for i,row in enumerate(expected):
            if dataset[i]!=dict(prompt=row["prompt"],label=row["answer"],task=row["task"],indice=i):
                raise ValueError(f"{split} loader mismatch at {i}")
        datasets[split]=dataset
    dataset=datasets["train"]
    orders=set()
    hashes={}
    for seed in (42,43,44):
        sampler=ResumableRandomSampler(dataset,32,seed=seed)
        loader=DataLoader(dataset,batch_size=32,sampler=sampler,drop_last=True)
        h=hashlib.sha256()
        for epoch in range(4):
            sampler.set_epoch(epoch)
            order=tuple(i for batch in loader for i in batch["indice"].tolist())
            if order in orders or len(order)!=1984 or len(set(order))!=1984 or tuple(sampler)!=order:
                raise ValueError(f"unexpected permutation seed={seed} epoch={epoch}")
            orders.add(order)
            sampler.set_epoch(epoch,consumed_samples=32)
            if tuple(sampler)!=order[32:] or len(sampler)!=len(order)-32:
                raise ValueError("failed resume")
            for idx in order[:max(0,200-epoch*62)*32]:
                h.update(hashlib.sha256(dataset[idx]["prompt"].encode()).digest())
        hashes[str(seed)]=h.hexdigest()
        print(seed,h.hexdigest())
    return hashes


if __name__=="__main__":
    check_loader(Path(sys.argv[1]))
