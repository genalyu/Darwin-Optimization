"""Rebuild a candidate split from supplied files. Never claim original ordering or difficulty."""
import ast, collections, hashlib, json, math, re, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = {'math': ('math',600), 'coding':('kodcode',600), 'science':('webinstruct',800)}
EVAL = ['GSM8K','MATH-500','HumanEval','MBPP','SciBench','GPQA','MMLU']


def digest(x):
    return hashlib.sha256(x).hexdigest()


def norm(x):
    return ''.join(unicodedata.normalize('NFKC',x).casefold().split())


def invalid(r):
    if r['source'] != TASKS[r['task']][0] or not r['answer'].strip() or not norm(r['prompt']):
        return 'fields'
    if r['task']=='science':
        try:
            if not math.isfinite(float(r['answer'])):
                return 'number'
        except ValueError:
            return 'number'
    if r['task']=='coding':
        # Pinned reference imports or tests require facilities absent from
        # the isolated, standard-library-only scoring environment.
        incompatible = {'Filter_60852_I':'packaging','Filter_73048_I':'temporary_files',
                        'Filter_73140_I':'pytest_random_estimate','Prefill_1852_I':'numpy'}
        if r.get('source_id') in incompatible:
            return 'unsupported_checker:'+incompatible[r['source_id']]
        try:
            tree = ast.parse(r['answer'])
        except SyntaxError:
            return 'syntax'
        tests = {f.name for f in tree.body if isinstance(f,ast.FunctionDef) and
                 any(isinstance(n,ast.Assert) for n in ast.walk(f))}
        invoked = {s.value.func.id for s in tree.body if isinstance(s,ast.Expr)
                   and isinstance(s.value,ast.Call) and isinstance(s.value.func,ast.Name)}
        if not tests or not tests <= invoked:
            return 'unchecked_tests'


def build(out):
    sources, counts, excluded, held = {}, {}, {}, {}
    def read(rel):
        data=(ROOT/rel).read_bytes()
        sources[rel]=digest(data)
        return json.loads(data)
    train=read('datasets/blended/train.json')
    dev=read('datasets/blended/test.json')
    for r in dev:
        held[norm(r['prompt'].partition('Your code should pass the following unit tests:')[0].partition('The unit of the answer should be')[0])]=r['id']
    if __package__:
        from .source_rows import sources as fetch_sources, evaluation, math_index, math_match, URLS, science_evaluation
    else:
        from source_rows import sources as fetch_sources, evaluation, math_index, math_match, URLS, science_evaluation
    raw=fetch_sources(out/'raw')
    sources_map={URLS[k]:v[1] for k,v in raw.items()}
    upstream=evaluation(raw)
    upstream.update(science_evaluation(out/'raw', read('maslab/datasets/GPQA.json'), sources_map))
    if __package__:
        from .training_sources import match_train
    else:
        from training_sources import match_train
    match_train(out/'raw',train+[r for r in dev if r['task']=='coding'],sources_map)
    math=math_index(raw)
    benchmarks={}
    for name in EVAL:
        rows=upstream[name]
        if not rows or len(rows)>500:
            raise ValueError(name)
        for i,r in enumerate(rows):
            if not r['query'].strip() or not str(r['gt']).strip() or r['gt'] is None:
                raise ValueError((name,i))
            if name in ('GPQA','MMLU') and r['gt'] not in list('ABCD'):
                raise ValueError((name,i))
            if name=='HumanEval':
                ast.parse(r['gt']['test'])
                if not r['gt']['entry_point'].isidentifier():
                    raise ValueError(i)
            if name=='MBPP':
                ast.parse('\n'.join(r['gt']))
            held[norm(r.get('body',r['query']))]=f'{name}:{i}'
        benchmarks[name]=rows
        counts[name]=len(rows)
    if len(set(r['id'] for r in train+dev))!=len(train)+len(dev):
        raise ValueError('duplicate id')
    groups=collections.defaultdict(list)
    for r in train:
        groups[norm(r['prompt'].partition('\n\nFunction signature:')[0].partition('The unit of the answer should be')[0])].append(r)
    pool=collections.defaultdict(list)
    for key,rows in groups.items():
        for r in rows:
            reason=invalid(r)
            if r['task']=='math' and not math_match(math,r):
                reason='unmatched_math'
            if r['task']!='math' and not r.get('source_id'):
                reason='unmatched_'+r['task']
            if key in held:
                reason='held:'+held[key]
            elif len(rows)>1:
                reason='duplicate_group'
            elif len(key)>=24 and any(key in q or (len(q)>=24 and q in key) for q in held):
                reason='substring'
            if reason:
                excluded[r['id']]=reason
            else:
                pool[r['task']].append(r)
    if __package__:
        from .audit_split import screen
    else:
        from audit_split import screen
    reference={r['id']:r for r in dev}
    for name,rows in benchmarks.items():
        reference.update({f"{name}:{r['source_id']}":r for r in rows})
    near=screen([r for rows in pool.values() for r in rows],reference)
    for rid,uid,score in near:
        excluded.setdefault(rid,'near:'+uid)
    for task in pool:
        pool[task]=[r for r in pool[task] if r['id'] not in excluded]
    rank=lambda r:digest(('split-v1:'+r['id']).encode())
    selected=[]
    for task,(_,n) in TASKS.items():
        if len(pool[task])<n:
            raise ValueError((task,len(pool[task]),collections.Counter(x.split(':')[0] for x in excluded.values())))
        selected.extend(sorted(pool[task],key=rank)[:n])
    selected.sort(key=rank)
    # Preserve matching dev prompts, replace unmatched or unsupported suites
    # from the unused screened pool, never from the 600 chosen training items.
    reserve=sorted(pool['coding'],key=rank)[TASKS['coding'][1]:]
    unavailable={rid for rid,_,_ in screen(reserve,{r['id']:r for r in selected})}
    candidates=iter(r for r in reserve if r['id'] not in unavailable)
    replacements={}
    for i,r in enumerate(dev):
        if r['task']=='coding' and (not r.get('source_id') or invalid(r)):
            dev[i]=next(candidates)
            replacements[r['id']]=dev[i]['id']

    out.mkdir(parents=True,exist_ok=True)
    def save(path,obj):
        data=(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
        return digest(data)
    hashes={name:save(out/'eval'/(name+'.json'),rows) for name,rows in benchmarks.items()}
    hashes['train']=save(out/'blended/train.json',selected)
    hashes['dev']=save(out/'blended/test.json',dev)
    meta=dict(dev_replacements=replacements,upstream=sources_map,inputs=sources,outputs=hashes,excluded=excluded,eval_counts=counts,
              train_counts=collections.Counter(r['task'] for r in selected),
              eligible={k:len(v) for k,v in pool.items()},status='candidate',
              lexical_screen=dict(n=9,jaccard=0.5,flagged_pairs=near),unresolved=['gold correctness review','runtime scoring validation'])
    print(save(out/'manifest.json',meta),meta['train_counts'],counts,collections.Counter(x.split(':')[0] for x in excluded.values()))


if __name__=='__main__':
    build(ROOT/'datasets/rebuilt-v1')
