"""Independent row checks plus lexical near-duplicate screening across splits."""
import ast
from collections import Counter, defaultdict
import json
import re
import unicodedata
from pathlib import Path

COUNTS={'GSM8K':500,'HumanEval':164,'MBPP':500,'MATH-500':500,'GPQA':448,'SciBench':500,'MMLU':500}


def body(row):
    q=row.get('body',row.get('prompt',''))
    for suffix in ('\n\nFunction signature:', 'Your code should pass the following unit tests:', 'The unit of the answer should be'):
        q=q.partition(suffix)[0]
    q=unicodedata.normalize('NFKC',q).casefold()
    return ''.join(re.findall(r'\w+|[+*/=<>-]',q))


def grams(text):
    return {text[i:i+9] for i in range(len(text)-8)} or {text}


def audit(root):
    root=Path(root)
    def load(path):
        return json.loads((root/path).read_text())
    train=load('blended/train.json')
    dev=load('blended/test.json')
    if len(dev)!=500 or Counter(x['task'] for x in train)!={'math':600,'coding':600,'science':800}:
        raise ValueError('split size')
    if len({(x['source'],x['source_id']) for x in train})!=2000 or len({body(x) for x in train})!=2000:
        raise ValueError('duplicate training records')
    coding=[x for x in dev+train if x['task']=='coding']
    if len(coding)!=750 or len({r['source_id'] for r in coding})!=750:
        raise ValueError("duplicate or missing coding source")
    if any('Your code should pass the following unit tests:' in r['prompt'] or
           r['answer'].strip() in r['prompt'] for r in coding):
        raise ValueError("visible coding tests")
    held={x['id']:x for x in dev}
    for name,n in COUNTS.items():
        rows=load('eval/'+name+'.json')
        if len(rows)!=n or len({r['source_id'] for r in rows})!=n:
            raise ValueError(name)
        for r in rows:
            held[f"{name}:{r['source_id']}"]=r
    if Counter(x['task'] for x in dev)!={'math':150,'coding':150,'science':200}:
        raise ValueError('unexpected dev mixture')
    combined=train+dev
    if len({(x['source'],x['source_id']) for x in combined})!=len(combined):
        raise ValueError('repeated upstream source')
    if len({body(x) for x in combined})!=len(combined):
        raise ValueError('repeated normalized question')
    for r in combined:
        if r['task']=='coding':
            if r['level'] not in ('medium','hard') or r['answer'].strip() in r['prompt'] or 'Your code should pass the following unit tests:' in r['prompt']:
                raise ValueError(r['id'])
            ast.parse(r['answer'])
        if r['task']=='math' and r['level'] not in ('Level 4','Level 5'):
            raise ValueError(r['id'])
        if r['task']=='science' and r['category'] not in ('Physics','Chemistry','Biology'):
            raise ValueError(r['id'])
    tests={k:r for k,r in held.items() if 'query' in r}
    if len(tests)!=sum(COUNTS.values()) or len({' '.join(r['query'].casefold().split()) for r in tests.values()})!=len(tests):
        raise ValueError("duplicate or missing test prompt")
    hits=screen(combined,tests)
    hits.extend((a,b,sim) for a,b,sim in screen(combined,{x['id']:x for x in combined}) if a<b)
    return hits


def screen(train,held):
    index=defaultdict(list)
    sizes={}
    for uid,row in held.items():
        items=grams(body(row))
        sizes[uid]=len(items)
        for g in items:
            index[g].append(uid)
    hits=[]
    for r in train:
        items=grams(body(r))
        overlaps=Counter(uid for g in items for uid in index[g])
        for uid,common in overlaps.items():
            similarity=common/(len(items)+sizes[uid]-common)
            if similarity>=.5:
                hits.append((r['id'],uid,round(similarity,4)))
    return sorted(hits,key=lambda hit:-hit[2])


if __name__=='__main__':
    import sys
    hits=audit(sys.argv[1])
    print(json.dumps(hits))
    if hits:
        raise SystemExit(1)
