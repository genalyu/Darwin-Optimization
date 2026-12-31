"""Read pinned upstream records. Cache only inside the requested dataset directory."""
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
if __package__:
    from .pinned_source import fetch_pinned
else:
    from pinned_source import fetch_pinned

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


def sources(cache, names=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cache.mkdir(parents=True,exist_ok=True)
    def read(name):
        url=URLS[name]
        path=cache/name
        data=fetch_pinned(url,path,SHA256[name]).read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        if sha != SHA256[name]:
            raise ValueError('source checksum mismatch: '+name)
        if url.endswith('parquet'):
            rows=pq.read_table(pa.BufferReader(data)).to_pylist()
        else:
            raw=gzip.decompress(data) if url.endswith('.gz') else data
            rows=[json.loads(line) for line in raw.splitlines() if line.strip()]
        return rows,sha
    with ThreadPoolExecutor(5) as pool:
        names = tuple(URLS if names is None else names)
        return dict(zip(names,pool.map(read,names)))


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


SCI_LOCK = {
    "sci_atkins.json": "d2dd481ade7a3a2c6a108e2539bddaf2df83ecb5ef4021f04f520d55ec51f5ac",
    "sci_calculus.json": "69779c85d33afe2bf17d6f2a0cb7ccbb172e609cc21c3e86b17e1c21eb9fb2c6",
    "sci_chemmc.json": "134baf281dc7636fd01729b7f3b52465a44ea55fec5cb00e76a5fe809da520a0",
    "sci_class.json": "113f73bf829e73ed4ab7ccb97a3a8cc50531075ebdb13e5421d62230a96e239a",
    "sci_diff.json": "009547bcb646c7c88532908b9c3a689f02af66233869ea6e35c2d7c676478565",
    "sci_fund.json": "d6b90173970bfa5ed04355c77731c5a28921a0224a0fb7240817f6cb18ea3790",
    "sci_matter.json": "641291cb3d62b18bd73daa1f62988733d039f4df940f77f46052e92ac284ea94",
    "sci_quan.json": "a3c4f483b5dd7ce162d3d95610bb56614b5003ecba80f450c79755811176e4f1",
    "sci_stat.json": "a0f84cf8fbb94512174e4ecddb5a7bfa2b6ce7ddde0094c70d886a51a003dcfb",
    "sci_thermo.json": "723e550d350dbb13644bf72eda5f19a5d8978aa5abd1c779399051618604494b",
    "gpqa.zip": "461ae7329f15a3e35f8184d2dac24b990f34fdf12f366ca4062d8e6638cd08dc"
}


def science_evaluation(cache,legacy,hashes):
    """GPQA Main file order. SciBench has one file per textbook, sorted by basename."""
    import csv
    import io
    import math
    import re
    import zipfile
    sci=[]
    def download(filename):
        expected=SCI_LOCK[filename]
        path=cache/filename
        if filename=='gpqa.zip':
            url=GH+'idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/dataset.zip'
        else:
            url=GH+'mandyyyyii/scibench/e14e0ca3d3db0f02928a18d435b9c3d15656a7c5/dataset/original/'+filename[4:]
        data=fetch_pinned(url,path,expected).read_bytes()
        if hashlib.sha256(data).hexdigest()!=expected:
            raise ValueError(filename)
        return url,data
    with ThreadPoolExecutor(4) as pool:
        fetched=list(pool.map(download,SCI_LOCK))
    for (filename,expected),(url,data) in zip(SCI_LOCK.items(),fetched):
        hashes[url]=expected
        if filename=='gpqa.zip':
            # Public research dataset. Use the release password supplied by its authors.
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                raw=z.read('dataset/gpqa_main.csv',pwd=b'deserted-untie-orchid')
            main=list(csv.DictReader(io.StringIO(raw.decode())))
            continue
        for i,r in enumerate(json.loads(data)):
            if len(sci)>=500:
                break
            body=r['problem_text'].strip()
            unit=r['unit'].strip()
            query=body+(' The unit of the answer should be '+unit+'.' if unit else '')
            query+='\n\n'+r'Provide your step-by-step solution to the problem. The final answer should be a decimal number enclosed within \boxed{}, e.g. \boxed{1}, \boxed{0.1}, or \boxed{0.01}. The unit part given in the problem should not be enclosed.'
            answer=r['answer_number'].strip().replace('−','-').replace(',','')
            if not math.isfinite(float(answer)):
                raise ValueError(filename)
            sci.append(dict(query=query,gt=answer,tag=['science'],source='SciBench',
                            body=body,unit=unit,source_id=f'{filename[4:]}:{i}'))
    gpqa=[]
    compact=lambda text: ''.join(text.split())
    lookup={compact(r['query'].rsplit('\n\n(A) ',1)[0]):r for r in legacy}
    for i,r in enumerate(main):
        body=r['Question'].strip()
        old=lookup.get(compact(body))
        if old is None:
            matches=[q for q in legacy if compact(q['query']).startswith(compact(body))]
            if len(matches)!=1:
                raise ValueError(('question',i))
            old=matches[0]
        opts=re.split(r'\n\([ABCD]\) ',old['query'].rsplit('\n\nProvide your step-by-step',1)[0])[-4:]
        target=[r['Correct Answer']]+[r[f'Incorrect Answer {j}'] for j in (1,2,3)]
        if (sorted(map(compact,opts))!=sorted(map(compact,target)) or
                compact(opts['ABCD'.index(old['gt'])])!=compact(target[0])):
            raise ValueError(('options',i))
        gpqa.append(dict(old,source_id=i,body=body))
    if len(gpqa)!=448 or len(sci)!=500 or len({q['query'] for q in gpqa})!=448:
        raise ValueError("incomplete science split")
    return {'GPQA':gpqa,'SciBench':sci}
