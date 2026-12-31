"""Capture training-process GPU-hours separately from scheduler billing and setup."""
import argparse
from datetime import datetime, timezone
import hashlib
import math
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.qwen_files import MODELS


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4<<20),b''):
            h.update(block)
    return h.hexdigest()


def audit_timings(folder, steps, cycles):
    paths = folder / 'timings'
    if {p.name for p in paths.glob('*.json')} != {f'{i:04}.json' for i in range(1, steps+1)}:
        raise ValueError('incomplete step timings')
    totals = {}
    for i in range(1, steps+1):
        row = json.loads((paths / f'{i:04}.json').read_text())
        phases = row['phases']
        required = {'generation_and_scoring', 'preparation', 'update'}
        if i in cycles:
            required.add('evolution')
        if (row['step'] != i or set(phases) - {'validation'} != required
                or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0
                       for t in [row['seconds'], *phases.values()])
                or sum(phases.values()) > row['seconds'] + 1e-6):
            raise ValueError(f'invalid phase timing at step {i}')
        for name, seconds in dict(total=row['seconds'], **phases).items():
            totals[name] = totals.get(name, 0) + seconds
    return totals


def audit(folder, args):
    steps=int(args['rollout_limit'])
    agents={f'agent-{i}' for i in range(int(args['population_count'])*int(args['agents_per_population']))}
    repeats=int(args['n_samples_per_prompt'])
    seed=int(args['default_agent.seed'])
    total=0
    records=folder/'rollouts'
    if {p.name for p in records.glob('*.json')}!={f'{i:04}.json' for i in range(1,steps+1)}:
        raise ValueError('missing or extra rollout step')
    for i in range(1,steps+1):
        r=json.loads((records/f'{i:04}.json').read_text())
        if (r['step']!=i or r['seed']!=seed or r['variant']!=args['capo_variant']
                or r['evolution']!=args['evolution_mode'] or r['repeats']!=repeats
                or set(r['agents'])!=agents or len(r['prompts'])!=32):
            raise ValueError(f'protocol mismatch: step {i}')
        for a in r['agents'].values():
            counts=a['successes']
            tokens=a['generated_tokens']
            if (len(counts)!=32 or any(type(c)!=int or c<0 or c>repeats for c in counts)
                    or type(tokens)!=int or not 0<tokens<=32*repeats*4096):
                raise ValueError(f'invalid counts: step {i}')
            total+=tokens
    cycles=list(range(int(args['evolution_interval']),steps+1,int(args['evolution_interval'])))
    if args['evolution_enabled'].lower()!='true':
        cycles=[]
    evidence=folder/'evolution'
    if {p.name for p in evidence.glob('evolution_step_*.json')}!={f'evolution_step_{i}.json' for i in cycles}:
        raise ValueError('missing or extra evolution checkpoint')
    for i in cycles:
        e=json.loads((evidence/f'evolution_step_{i}.json').read_text())
        if e['global_step']!=i or e['mode']!=args['evolution_mode']:
            raise ValueError('wrong evolution trace')
    adapters=folder/'ckpt'/'step-final'
    hashes={agent:digest(adapters/agent/'adapter_model.safetensors') for agent in sorted(agents)}
    return dict(steps=steps, cycles=len(cycles),rollout_tokens=total,
                phase_seconds=audit_timings(folder,steps,cycles),
                rollout_responses=steps*32*repeats*len(agents),adapters=hashes)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('data',type=Path)
    p.add_argument('size',choices=MODELS)
    p.add_argument('gpus',type=int)
    p.add_argument('overrides',nargs=argparse.REMAINDER)
    a=p.parse_args()
    args=dict(x.split('=',1) for x in a.overrides)
    if not 1<=a.gpus<=8 or a.gpus!=int(args['population_count'])*int(args['default_agent.actor_num_gpus_per_node']):
        raise ValueError('unexpected device budget')
    files=[f for d in ('marti','scripts') for f in (ROOT/d).rglob('*')
           if f.suffix in ('.py','.yaml','.sh','.json') and f.is_file()]
    record=dict(overrides=a.overrides,gpus=a.gpus,model_revision=MODELS[a.size]['revision'],
                manifest=digest(a.data/'manifest.json'),smoke=int(args['rollout_limit'])!=200,
                sources={str(f.relative_to(ROOT)):digest(f) for f in sorted(files)},
                packages={k:version(k) for k in ['torch','transformers','ray','deepspeed','peft','vllm','math-verify']},
                start_utc=datetime.now(timezone.utc).isoformat())
    with (a.folder/'protocol.json').open('x') as out:
        json.dump(record,out,indent=2)
    start=time.monotonic()
    status='failed'
    results={}
    try:
        subprocess.run([sys.executable,'-m','marti.cli.commands.train','--config-name','CAPO_evo',*a.overrides],check=True)
        elapsed=time.monotonic()-start
        status='incomplete'
        results=audit(a.folder/'save',args)
        status='complete'
    finally:
        if status=='failed':
            elapsed=time.monotonic()-start
        with (a.folder/'cost.json').open('x') as out:
            json.dump(dict(status=status,trainer_seconds=elapsed,trainer_gpu_hours=a.gpus*elapsed/3600,
                           protocol_sha256=digest(a.folder/'protocol.json'),**results),out,indent=2)


if __name__=='__main__':
    main()
