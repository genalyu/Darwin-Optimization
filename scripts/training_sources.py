"""Match legacy prompts to upstream train records before split selection."""
import ast
import hashlib
import json
import re
import shutil
from collections import defaultdict
from decimal import Decimal
from urllib.request import urlopen

import pyarrow.parquet as pq

KOD = 'https://huggingface.co/datasets/KodCode/KodCode-V1/resolve/97d81f0695ddd7c5c02bfe16436db9a17a4a21e5/data/'
WEB = 'https://huggingface.co/datasets/TIGER-Lab/WebInstruct-verified/resolve/3e8a350b3a935d68fe70bdf379692500abc9ff51/data/'
MARK = '\n\nYour code should pass the following unit tests:'
UNIT = '\n\nThe unit of the answer should be '
LOCK = {
    "train-00000-of-00015.parquet": "4f572ead849ffed59012afa9a4aabf67add1538792bf49a268c486a75de68724",
    "train-00001-of-00015.parquet": "62a45303582e2f4c8684dd7df184862adce037651c564d66e527cb7e99f87b07",
    "train-00002-of-00015.parquet": "f9e60b3cc8e45b8b5cfad72800eadb3d79fa58425b72dc4caa5d80563e57390d",
    "train-00003-of-00015.parquet": "aadbbf5182fd77ca9256d778c368f801eabf9ab093935101362808a28c5a6a45",
    "train-00004-of-00015.parquet": "ffef5bb1949c1481d5e6f7fd7339b99610f8e459153a6824c37c9a23d2eeae3f",
    "train-00005-of-00015.parquet": "d0ac58440bab5cd0f2f6cb289f198160430c9beb65fe1a2279603a2da3e02f58",
    "train-00006-of-00015.parquet": "826c783de127514660a712bd5d71f53387a05b73d72968cb17a34e1b4cee4ab5",
    "train-00007-of-00015.parquet": "91f409e0ff16a442c53d44afda2e70efee0dc9d6b81488abd1f5f58d33a2d8fc",
    "train-00008-of-00015.parquet": "dc1d104ad4805f787e8e86efcdae8e8244036463ba1b4e15b3e152fa7f7b8f70",
    "train-00009-of-00015.parquet": "b57e9d45f0e97fa96cd1caabc5e472bba379d7f88f08f7e0d822cdd5d816d4a3",
    "train-00010-of-00015.parquet": "32ae629d2c29116bdd187fb88c1af7343a2dd41809af337e3818b71f37cec10f",
    "train-00011-of-00015.parquet": "1eca0b968b4ce285d40da86dd4e7ccb0ac4c8bb92f8a9e1019ea1b36804a78a0",
    "train-00012-of-00015.parquet": "3dc3a7f5f118ff6082722582822ed7608c677926cbf6421af287d280b87ced16",
    "train-00013-of-00015.parquet": "07a6a8a2b4eff953beb674d65c7d2e061f937f78ffb3c29288123051a5b022e5",
    "train-00014-of-00015.parquet": "3f71cb4eebef1e0c7a4bbea99760b57c79c77c35de6561de2e047225f3b34966",
}
LOCK['train-00000-of-00001.parquet']='e55a8e985e18e378e4cee9059442e94ed3e8d0f6280c4b3c6e0b2231982fc975'


def fetch(cache,name):
    path=cache/name
    url=(WEB if name.endswith('00001.parquet') else KOD)+name
    tmp=path.with_suffix('.part')
    if not path.exists():
        with urlopen(url,timeout=120) as src, tmp.open('wb') as dest:
            shutil.copyfileobj(src,dest)
    sha=hashlib.sha256()
    with (path if path.exists() else tmp).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            sha.update(chunk)
    if sha.hexdigest()!=LOCK[name]:
        raise ValueError('source checksum mismatch '+name)
    if not path.exists():
        tmp.rename(path)
    return path,url


def verified_science(row,ref):
    if ref['category'] not in ('Physics','Chemistry','Biology'):
        return False
    _,marker,tail=row['prompt'].partition(UNIT)
    if not marker or not tail.startswith('"') or not tail.endswith('".'):
        return False
    match=re.fullmatch(r'\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*)',ref['answer'].strip())
    return bool(match and match[2].strip()==tail[1:-2].strip() and Decimal(match[1])==Decimal(row['answer']))


def verified_code(row,ref):
    if ref['gpt_difficulty'] not in ('medium','hard') or len(ref['test_info'] or [])!=1:
        return False
    signature=ref['test_info'][0]['function_declaration']
    if not signature or not signature.strip().startswith('def '):
        return False
    head,sep,tests=ref['test'].partition('\n')
    if not sep or not head.startswith('from solution import ') or not tests.strip():
        return False
    if not row['answer'].strip().startswith(tests.strip()):
        return False
    # Only calls to the original test functions may follow the source test suite.
    suffix=row['answer'].strip()[len(tests.strip()):].strip()
    try:
        names={n.name for n in ast.parse(tests.strip()).body if isinstance(n,ast.FunctionDef)}
        calls=ast.parse(suffix).body
        return bool(names and calls) and all(isinstance(n,ast.Expr) and isinstance(n.value,ast.Call)
            and isinstance(n.value.func,ast.Name) and n.value.func.id in names
            and not n.value.args and not n.value.keywords for n in calls)
    except SyntaxError:
        return False


def match_train(cache, train, hashes):
    wanted=defaultdict(list)
    for r in train:
        if r['task'] in ('science','coding'):
            sep=MARK if r['task']=='coding' else UNIT
            wanted[(r['task'],r['prompt'].partition(sep)[0].strip())].append(r)
    matches=defaultdict(list)
    for name in LOCK:
        path,url=fetch(cache,name)
        hashes[url]=LOCK[name]
        task='science' if url.startswith(WEB) else 'coding'
        fields=['id','category','answer'] if task=='science' else ['question_id','gpt_difficulty','test','test_info','subset']
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['question']+fields):
            for ref in batch.to_pylist():
                for r in wanted.get((task,ref['question'].strip()),()):
                    if task=='science' and verified_science(r,ref):
                        matches[r['id']].append(dict(source_id=ref['id'],category=ref['category']))
                    elif task=='coding' and verified_code(r,ref):
                        signature=ref['test_info'][0]['function_declaration'].strip()
                        matches[r['id']].append(dict(source_id=ref['question_id'],level=ref['gpt_difficulty'],
                            subset=ref['subset'],prompt=ref['question'].strip()+'\n\nFunction signature: '+signature))
    for r in train:
        items=matches.get(r['id'],[])
        if len(items)==1:
            r.update(items[0])
