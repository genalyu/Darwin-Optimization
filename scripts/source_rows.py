"""Read pinned upstream records. Cache only inside the requested dataset directory."""
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import urlopen

GH = 'https://raw.githubusercontent.com/'
HF = 'https://huggingface.co/datasets/'
URLS = {
    'GSM8K': GH+'openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl',
    'HumanEval': GH+'openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz',
    'MBPP': GH+'google-research/google-research/b58316bfe718ba898b4a6f332624186b17140061/mbpp/mbpp.jsonl',
    'MATH-500': HF+'HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl',
    'MMLU': HF+'cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/all/test-00000-of-00001.parquet',
}
for subject in 'algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus'.split():
    URLS[subject] = HF+'EleutherAI/hendrycks_math/resolve/21a5633873b6a120296cce3e2df9d5550074f4a3/'+subject+'/train-00000-of-00001.parquet'


SHA256 = {
    "GSM8K": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    "HumanEval": "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef",
    "MATH-500": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
    "MBPP": "ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f",
    "MMLU": "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7",
    "algebra": "73347f5b55869f21ff094361025dbd12d291e971aa4d72142eacee10438e449f",
    "counting_and_probability": "d37ae017930df41678edee50dcde18c17fb06afaff9eb505c1b95f1002bfcb31",
    "geometry": "9dbf5e5b55499e696e0ba72da9d85d4f0be3acbf7eaa6cb014b0fc78bb63784f",
    "intermediate_algebra": "0c87f3798ebdfb915b1f9b6fc13c1a8d064c3cb91631ccbe85b83ed5d71150f6",
    "number_theory": "81c08649149b39811f2d1d7ddf5dfccf6c4c8044a2e169cfb24db09160c941f4",
    "prealgebra": "765b526fb5c0b8385cb7be2c16bf4f6f28cf71f2bc15c826abfbb5fa7f8616cc",
    "precalculus": "28bb1ff95525c8d32521509bef91de76339659f5467a381e6e8deea204538f0e"
}


def sources(cache):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cache.mkdir(parents=True,exist_ok=True)
    def read(name):
        url=URLS[name]
        path=cache/name
        data=path.read_bytes() if path.exists() else urlopen(url,timeout=60).read()
        sha=hashlib.sha256(data).hexdigest()
        if sha != SHA256[name]:
            raise ValueError('source checksum mismatch: '+name)
        if url.endswith('parquet'):
            rows=pq.read_table(pa.BufferReader(data)).to_pylist()
        else:
            raw=gzip.decompress(data) if url.endswith('.gz') else data
            rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
        if not path.exists():
            path.write_bytes(data)
        return rows,sha
    with ThreadPoolExecutor(5) as pool:
        return dict(zip(URLS,pool.map(read,URLS)))


def evaluation(data):
    result={}
    numeric=r"Provide your step-by-step solution to the problem. The final answer should be enclosed within \boxed{}, e.g. \boxed{n}."
    code="Provide your Python code to solve the problem. The code should be enclosed within ```python and ``` tags, e.g.\n```python\ndef function():\n    pass\n```\nOnly one code snippet is allowed in your solution."
    for name in ('GSM8K','HumanEval','MBPP','MATH-500','MMLU'):
        rows=data[name][0]
        if name=='MBPP':
            rows=[r for r in rows if 11<=r['task_id']<=510]
            if [r['task_id'] for r in rows]!=list(range(11,511)):
                raise ValueError('MBPP order')
        result[name]=[]
        for i,r in enumerate(rows[:500]):
            tag='math'
            if name=='GSM8K':
                body=r['question']
                answer=r['answer'].split('#### ')[1].strip().replace(',','')
                query=body+'\n\n'+numeric
            elif name=='MATH-500':
                body,answer=r['problem'],r['answer']
                query=body+' '+numeric
            elif name=='HumanEval':
                tag='coding'
                body=r['prompt']
                answer={k:r[k] for k in ('test','entry_point')}
                query="Read the following function signature and docstring, and fully implement the function described.\n\n"+body+"\n\n"+code
            elif name=='MBPP':
                tag='coding'
                body=r['text']
                answer=([r['test_setup_code']] if r['test_setup_code'] else [])+r['test_list']
                tests='\n'.join(f"({n}) {t}" for n,t in enumerate(r['test_list'],1))
                query=body+'\n\nYour solution should pass the following test cases:\n'+tests+'\n\n'+code
            else:
                tag='science'
                body=r['question']
                answer='ABCD'[r['answer']]
                opts='\n'.join(f"({a}) {b}" for a,b in zip("ABCD",r['choices']))
                query=body+'\n\n'+opts+'\n\n'+r'Provide your step-by-step solution to the problem. The final answer should be either A, B, C, or D enclosed within \boxed{}, e.g. \boxed{A}.'
            result[name].append(dict(query=query,gt=answer,tag=[tag],source=name,
                                     source_id=r.get('task_id',r.get('unique_id',i)),body=body))
    return result


def math_index(data):
    index={}
    for subject,(rows,_) in data.items():
        if subject.islower():
            for i,r in enumerate(rows):
                index.setdefault(r['problem'],[]).append((subject,i,r))
    return index


def math_match(index,r):
    matches=index.get(r['prompt'],[])
    if len(matches)!=1:
        return False
    subject,i,record=matches[0]
    if record['level'] not in ('Level 4','Level 5'):
        return False
    last=record['solution'].rsplit(r'\boxed{',1)
    if len(last)!=2 or not last[1].startswith(r['answer']+'}'):
        return False
    r.update(source_id=f'{subject}/train/{i}',level=record['level'])
    return True
