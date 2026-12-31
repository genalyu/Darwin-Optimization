"""Reproduce the pinned split without fetching the training corpus on every worker."""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.check_split import check
from scripts.source_rows import sources, evaluation, science_evaluation

LOCK = 'e3d67c5767a4d06328ec1252834417db94b0a699ca52bed6143fb4a491da7472'
INDEX = ROOT/'scripts'/'selection.json'
SEPARATOR = '\n\nYour code should pass the following unit tests:'
SIGNATURE = '\n\nFunction signature: '


def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()


def validate(data,expected):
    if hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError('split replay checksum mismatch')


def originals(manifest):
    validate(encode(manifest),LOCK)
    pool={}
    for name,digest in manifest['inputs'].items():
        data=(ROOT/name).read_bytes()
        validate(data,digest)
        if name.startswith('datasets/'):
            for row in json.loads(data):
                if row['id'] in pool:
                    raise ValueError('duplicate input')
                pool[row['id']]=row
    return pool


def prefix(row):
    return row['prompt'].partition(SEPARATOR)[0].strip()+SIGNATURE


def freeze(root):
    check(root)
    manifest=json.loads((root/'manifest.json').read_bytes())
    pool=originals(manifest)
    math_rows=json.loads((root/'eval/MATH-500.json').read_bytes())
    positions={r['query']:i for i,r in enumerate(json.loads((ROOT/'maslab/datasets/MATH-500.json').read_bytes()))}
    index={'manifest':manifest,'math_order':[[positions[r['query']],r['source_id']] for r in math_rows]}
    for split in ('train','test'):
        records=[]
        for row in json.loads((root/'blended'/f'{split}.json').read_bytes()):
            base=pool[row['id']]
            fields={k:v for k,v in row.items() if k not in base}
            if fields.keys()-{'category','source_id','level','subset'}:
                raise ValueError('unexpected metadata')
            if row['task']=='coding':
                fields['signature']=row['prompt'].removeprefix(prefix(base))
                if not fields['signature'].strip().startswith('def '):
                    raise ValueError('signature')
            records.append([row['id'],fields])
        index[split]=records
    return index


def replay(root,index):
    manifest=index['manifest']
    pool=originals(manifest)
    def save(name,rel,rows):
        data=encode(rows)
        validate(data,manifest['outputs'][name])
        path=root/rel
        path.parent.mkdir(exist_ok=True,parents=True)
        path.write_bytes(data)
    for split in ('train','test'):
        rows=[]
        for key,fields in index[split]:
            row=dict(pool[key],**fields)
            if row['task']=='coding':
                row['prompt']=prefix(pool[key])+row.pop('signature')
            rows.append(row)
        save('dev' if split=='test' else split,f'blended/{split}.json',rows)
    cache=root/'raw'
    raw=sources(cache,('GSM8K','HumanEval','MBPP','MMLU'))
    old=json.loads((ROOT/'maslab/datasets/MATH-500.json').read_bytes())
    if sorted(i for i,_ in index['math_order'])!=list(range(500)):
        raise ValueError('MATH-500 permutation')
    raw['MATH-500']=([dict(problem=old[i]['query'].rsplit(' Provide your step-by-step solution',1)[0],
                           answer=old[i]['gt'],unique_id=uid) for i,uid in index['math_order']],None)
    benchmarks=evaluation(raw)
    legacy=json.loads((ROOT/'maslab/datasets/GPQA.json').read_bytes())
    benchmarks.update(science_evaluation(cache,legacy,{}))
    for name,rows in benchmarks.items():
        save(name,f'eval/{name}.json',rows)
    (root/'manifest.json').write_bytes(encode(manifest))
    print(check(root),LOCK)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--freeze',action='store_true')
    args=parser.parse_args()
    if args.freeze:
        index=freeze(args.root)
        INDEX.write_text(json.dumps(index,ensure_ascii=False,separators=(',',':'))+'\n')
    else:
        replay(args.root,json.loads(INDEX.read_bytes()))
