"""Run pinned reference solutions against the actual saved checkers in isolation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark import checker
from scripts.check_split import check
from scripts.source_rows import SHA256
from scripts.training_sources import LOCK, fetch
from marti.verifiers.verify_coding import verify_code

# macOS is a diagnostic only. Load the interpreter before applying Seatbelt,
# then deny process creation, writes, network and access outside runtime files.
LOCAL = """
import ctypes, resource, sys, os
for key, limit in [(resource.RLIMIT_CPU,3),(resource.RLIMIT_FSIZE,0),
                   (resource.RLIMIT_NOFILE,32),(resource.RLIMIT_CORE,0)]:
    hard = resource.getrlimit(key)[1]
    if hard != resource.RLIM_INFINITY:
        limit = min(limit,hard)
    resource.setrlimit(key,(limit,limit))
profile = f'(version 1)(deny default)(allow file-read* file-map-executable (subpath "/usr/lib") (subpath "/System/Library") (subpath "{sys.base_prefix}"))(allow sysctl-read)'
if ctypes.CDLL('/usr/lib/libsandbox.dylib').sandbox_init(profile.encode(),0,None):
    sys.exit(90)
try:
    open('/etc/hosts')
except PermissionError:
    pass
else:
    sys.exit(90)
try:
    exec(compile(sys.stdin.read(),'<reference>','exec'),{'__name__':'__main__'})
except BaseException as exc:
    sys.exit({'AssertionError':17,'ModuleNotFoundError':18,'SyntaxError':19,
              'PermissionError':20,'NameError':21}.get(type(exc).__name__,22))
"""


def diagnostic(python, code, tests):
    try:
        result = subprocess.run([python,'-I','-S','-B','-c',LOCAL],cwd='/',env={},
            input=('from typing import *\n'+code+'\n'+tests).encode(),
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=4)
    except subprocess.TimeoutExpired:
        return 'timeout'
    statuses = {0:'passed',17:'assertion',18:'dependency',19:'syntax',20:'permission',
                21:'name',22:'exception'}
    if result.returncode not in statuses:
        raise RuntimeError(f"diagnostic sandbox failed: {result.returncode}")
    return statuses[result.returncode]


def cases(root):
    import pyarrow.parquet as pq
    cache = root/'raw'
    for name in ('MBPP','HumanEval'):
        raw = (cache/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=SHA256[name]:
            raise ValueError(name)
        if name=='HumanEval':
            raw=gzip.decompress(raw)
        refs = {r['task_id']:r for r in map(json.loads,raw.splitlines())}
        for row in json.loads((root/'eval'/(name+'.json')).read_text()):
            key = row['source_id']
            ref = refs[key]
            solution = ref['code'] if name=='MBPP' else ref['prompt']+ref['canonical_solution']
            yield name,key,solution,checker(name,row['gt'])
    rows = [r for split in ('train','test') for r in json.loads((root/'blended'/(split+'.json')).read_text()) if r['task']=='coding']
    wanted = {r['source_id']:r for r in rows}
    if len(wanted)!=750:
        raise ValueError("missing or duplicate training reference")
    for name in LOCK:
        if not name.endswith('00015.parquet'):
            continue
        path,_ = fetch(cache,name)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2048,columns=['question_id','solution']):
            for ref in batch.to_pylist():
                key=ref['question_id']
                if key in wanted:
                    yield 'KodCode',key,ref['solution'],wanted.pop(key)['answer']
    if wanted:
        raise ValueError("unmatched training references")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--mac-python",type=Path)
    args=p.parse_args()
    check(args.root)
    if args.mac_python and sys.platform!='darwin':
        p.error("macOS diagnostics only")
    def run(case):
        task,key,solution,tests=case
        if args.mac_python:
            status=diagnostic(args.mac_python,solution,tests)
        else:
            status=verify_code(solution,tests,timeout=3 if task!='KodCode' else 1)['status']
        return dict(task=task,source_id=key,status=status)
    backend='mac-diagnostic' if args.mac_python else 'linux'
    for test,ok in [('assert True',True),('assert False',False),('raise SystemExit(0)',False)]:
        if (run(('probe',0,'pass',test))['status']=='passed')!=ok:
            raise RuntimeError('checker self-test failed')
    with ThreadPoolExecutor(4) as pool:
        results=list(pool.map(run,cases(args.root)))
    if len(results)!=1414:
        raise RuntimeError("incomplete references")
    report=dict(backend=backend,manifest=hashlib.sha256((args.root/'manifest.json').read_bytes()).hexdigest(),
                results=results)
    (args.root/f'references-{backend}.json').write_text(json.dumps(report,indent=2))
    print(Counter((x['task'],x['status']) for x in results))
    if any(x['status']!='passed' for x in results):
        raise SystemExit(1)


if __name__=="__main__":
    main()
