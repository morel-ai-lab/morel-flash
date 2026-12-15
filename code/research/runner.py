"""Versioned research runner: prepare → run/resume → audit. Linux; no network."""
import argparse
import datetime as dt
import fcntl
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from .tasks import BATCH, EVAL, ROOT, TRAIN_T, VOCAB, digest, generate, pair_scores

BIN = ROOT/'burn-lab/target/release/examples/v2'
CAP = 2560*1024  # KiB
MODELS = ['attn','ssm','morel','sync','bind']
STUDY = dict(schema=2, phase='study', tokens=122880, tasks=['pair','text'],
             models=MODELS, sizes=[32,64], seeds=[42,123,2026])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def atomic(path, data):
    # Same filesystem, flushed before publication. Ignore abandoned .part files.
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,path)


def seal(path, value):
    atomic(path,canonical({'body':value,'sha256':digest(canonical(value))}))


def unseal(path):
    box=json.loads(path.read_bytes())
    require(box['sha256']==digest(canonical(box['body'])),f'damaged record: {path}')
    return box['body']


def validate(c):
    require(set(c)==set(STUDY) and type(c['schema']) is int and c['schema']==2,'unknown schema or config keys')
    require(c['phase'] in ('study','smoke','explore'),'invalid phase')
    n=c['tokens']
    require(type(n) is int and 0<n<=131072 and n%768==0,'tokens must be 768*k within budget')
    for k,allowed in [('tasks',EVAL),('models',MODELS),('sizes',(32,64)),('seeds',None)]:
        xs=c[k]
        require(isinstance(xs,list) and 0<len(xs)<=8,f'invalid {k}')
        for x in xs:
            require(type(x) is (int if k in ('seeds','sizes') else str),f'bad type: {k}')
            require(x in allowed if allowed else 0<=x<2**32,f'unsupported {k}')
        require(len(set(xs))==len(xs),f'duplicate {k}')
    require(c['phase']!='study' or c==STUDY,'study is fixed; use explore')
    require(c['phase']!='smoke' or n<=3072,'smoke too large')


def grid(c):
    validate(c)
    for i,seed in enumerate(c['seeds']):
        models=c['models']; j=i%len(models)
        for task in c['tasks']:
            for size in c['sizes']:
                for model in models[j:]+models[:j]:
                    yield dict(task=task,model=model,size=size,seed=seed,tokens=c['tokens'])


def key(job):
    return '{task}-{size}-{model}-{seed}'.format(**job)


def sources():
    paths=[ROOT/f for f in ('docs/v2-protocol.md','research/tasks.py','research/runner.py',
                            'burn-lab/Cargo.toml','burn-lab/Cargo.lock')]
    for d in ('burn-lab/src','burn-lab/examples/v2'):
        paths.extend((ROOT/d).rglob('*.rs'))
    return {str(f.relative_to(ROOT)):digest(f.read_bytes()) for f in sorted(paths)}


def hardware():
    cpu=next((s.partition(':')[2].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
              if s.startswith('model name')),platform.machine())
    return dict(cpu=cpu,threads=4,available=len(os.sched_getaffinity(0)),os=platform.platform(),
                mem=Path('/proc/meminfo').read_text().splitlines()[0],python=platform.python_version(),
                rust=subprocess.check_output(['rustc','-V'],text=True).strip(),backend='Burn 0.22.1 Flex FP32')


def prepare(root,c):
    validate(c)
    root.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():
        m=unseal(root/'manifest.json')
        require(m['config']==c,'destination already contains a different study')
        verify_inputs(root,m,True)
        return m
    require(not any(p.name!='.lock' for p in root.iterdir()),'new experiment requires an empty directory')
    files=generate(c)
    m=dict(config=c,grid=list(grid(c)),source=sources(),binary=digest(BIN.read_bytes()),
           data={k:digest(v) for k,v in files.items()},host=hardware(),created=now(),
           settings=dict(batch=BATCH,lr=.003,optimizer='AdamW',weight_decay=.0001,ram_limit_kib=CAP))
    for d in ['data','runs','failures']:
        (root/d).mkdir()
    for name,b in files.items():
        atomic(root/'data'/name,b)
    seal(root/'manifest.json',m)
    return m


def verify_inputs(root,m,execute=False):
    require(m['grid']==list(grid(m['config'])),'invalid grid')
    require(sources()==m['source'],'frozen source changed')
    expected=generate(m['config'])
    require({k:digest(v) for k,v in expected.items()}==m['data'],'regenerated inputs differ')
    for name,raw in expected.items():
        require((root/'data'/name).read_bytes()==raw,f'input changed: {name}')
    if execute:
        require(digest(BIN.read_bytes())==m['binary'],'executable changed: use a fresh directory')
        require(hardware()==m['host'],'execution environment changed')
    return expected


def shape(job):
    size=job['size']; d,params={32:(48,31968),64:(64,64000)}[size]
    vocab=VOCAB[job['task']]
    core={'morel':2*d*d+4*d,'ssm':3*d*d,'attn':4*d*d,'sync':4*d*d+4*d,'bind':4*d*d+4*d}[job['model']]
    h=(params-2*d*vocab-6*d-core)//(2*d)
    return dict(params=params,d=d,hidden=h,vocab=vocab,batch=BATCH,train_t=TRAIN_T[job['task']])


def estimate(job):
    s=shape(job);t=max(EVAL[job['task']].values())
    return 128*2**20+4*(10*s['params']+BATCH*t*(160*s['d']+12*s['hidden']+8*s['vocab']+8*t))


def measures(job,raw,data):
    task=job['task']
    for k,v in {**shape(job),**job}.items():
        if k!='size':require(raw[k]==v,f'{k} mismatch')
    require(0<raw['rss_kib']<CAP and 0<raw['train_s']<3600,'resource bounds')
    require(len(raw['losses'])*BATCH*TRAIN_T[task]==job['tokens'],'incomplete training')
    require(all(math.isfinite(x) and x>=0 for x in raw['losses']),'nonfinite training')
    require(set(raw['eval'])==set(EVAL[task]),'incomplete evaluation')
    scores={}
    for tag,t in EVAL[task].items():
        r=raw['eval'][tag]; times=r['time_ms']; nll=r['nll']
        require(len(times)==3 and all(0<x<3600000 for x in times),'invalid timing')
        require(len(nll)==(4608 if task=='text' else 1536) and all(math.isfinite(x) and x>=0 for x in nll),'invalid NLL')
        score=dict(ms=statistics.median(times),loss=statistics.fmean(nll))
        if task=='pair':
            stats,errors=pair_scores(data[tag+'.bin'],t,r['pred'])
            score.update(stats,errors=errors)
        else:
            require(not r['pred'],'unexpected predictions')
            score.update(ppl=math.exp(score['loss']))
        scores[tag]=score
    return scores


def check_record(path,m,job,data):
    r=unseal(path)
    require(r['job']==job and r['manifest']==digest(canonical(m)),'foreign run')
    require(r['estimate_bytes']==estimate(job) and 0<=r['sampled_kib']<CAP and r['wall_s']>=r['raw']['train_s'],'bad resource fields')
    require(measures(job,r['raw'],data)==r['metrics'],'summary does not match raw records')
    return r


def audit(root,partial=False,execute=False):
    m=unseal(root/'manifest.json');data=verify_inputs(root,m,execute)
    expected={key(j):j for j in m['grid']}
    actual={p.stem for p in (root/'runs').glob('*.json')}
    require(actual<=expected.keys(),'unregistered result')
    require(partial or len(actual)==len(expected),f'incomplete: {len(actual)}/{len(expected)}')
    rows={k:check_record(root/'runs'/f'{k}.json',m,expected[k],data) for k in sorted(actual)}
    return m,rows,data


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def execute_one(root,m,job,data):
    start=now();t0=time.monotonic();peak=0
    cmd=[str(BIN),str((root/'data').resolve()),*[str(job[k]) for k in ('task','model','size','seed','tokens')]]
    require(estimate(job)<CAP*1024,'estimated RSS above safety limit')
    with tempfile.TemporaryFile() as fp, tempfile.TemporaryFile() as err:
        with subprocess.Popen(cmd,stdout=fp,stderr=err,env=dict(os.environ,RAYON_NUM_THREADS='4')) as proc:
            try:
                while True:
                    try:
                        proc.wait(timeout=.05)
                        break
                    except subprocess.TimeoutExpired:
                        try:
                            lines=Path(f'/proc/{proc.pid}/status').read_text().splitlines()
                        except (FileNotFoundError,ProcessLookupError):
                            continue
                        peak=max([peak]+[int(s.split()[1]) for s in lines if s.startswith('VmHWM:')])
                        require(peak<CAP,'RSS limit exceeded')
                        require(time.monotonic()-t0<180,'run timeout')
            except BaseException:
                proc.kill();proc.wait();raise
        wall=time.monotonic()-t0
        if proc.returncode:
            err.seek(0);raise RuntimeError(err.read().decode(errors='replace')[-4096:] or f'exit {proc.returncode}')
        fp.seek(0);raw=json.load(fp)
    rec=dict(job=job,manifest=digest(canonical(m)),start_utc=start,wall_s=wall,sampled_kib=peak,
             estimate_bytes=estimate(job),raw=raw,metrics=measures(job,raw,data))
    seal(root/'runs'/(key(job)+'.json'),rec)
    return rec


def resume(root,limit=None):
    m,done,data=audit(root,True,True)
    print('verified',len(done),'of',len(m['grid']),flush=True)
    count=0
    for job in m['grid']:
        k=key(job)
        if k in done:continue
        if limit is not None and count>=limit:break
        try:
            r=execute_one(root,m,job,data)
        except BaseException as exc:
            seal(root/'failures'/f'{k}-{time.time_ns()}.json',dict(job=job,error=repr(exc),time=now()))
            raise
        count+=1
        print(k, f"train={r['raw']['train_s']:.3f}s wall={r['wall_s']:.3f}s RSS={r['raw']['rss_kib']/1024:.2f}MiB",flush=True)
    return count


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','run','audit','status'])
    p.add_argument('directory',type=Path)
    p.add_argument('--config',type=Path)
    p.add_argument('--limit',type=int,help='maximum new runs in this invocation')
    a=p.parse_args();root=a.directory
    if a.action=='prepare':
        require(a.config is not None,'provide --config');root.mkdir(exist_ok=True,parents=True)
    if a.action in ('status','audit'):
        m,rows,_=audit(root,partial=a.action=='status')
        print('verified',len(rows),'of',len(m['grid']),m['config']['phase'],'failures recorded:',len(list((root/'failures').glob('*.json'))))
        return
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if a.action=='prepare':
            m=prepare(root,json.loads(a.config.read_bytes()));print('locked',digest(canonical(m)),len(m['grid']),'runs')
        else:
            require(a.limit is None or a.limit>0,'limit must be positive')
            print('completed new runs:',resume(root,a.limit))


if __name__=='__main__':
    main()
