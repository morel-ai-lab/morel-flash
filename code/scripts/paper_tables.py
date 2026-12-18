"""Validate the frozen logs before typesetting their estimates."""
import json
import math
from pathlib import Path
from statistics import median
from experiment import evidence
from report import collect, read_runs, summarize, primary, MAIN, NAMES, Key

root = Path('results/full')
frozen = json.loads(Path('results/freeze.json').read_text())
assert evidence() == frozen['hashes']
groups, files = collect(read_runs(root))
s = summarize(groups)
for _, obj in files.values():
    c = obj['config']
    assert obj['hashes'] == frozen['hashes']
    assert obj['data_sha256'] == __import__('experiment').SHA
    assert c['steps'] == len(obj['train_loss'])
    assert c['steps'] * c['batch'] * c['length'] == c['tokens'] == frozen['tokens']
    assert all(math.isfinite(x) for x in obj['train_loss'])
    assert obj['params'] < 100000 and c['batch'] <= 64 and obj['rss_kib'] < 2.5*1024**2
    for e in obj['eval']:
        assert e['length'] <= 64 and median(e['raw_ms']) == e['ms']
        assert math.isclose(math.exp(e['loss']),e['ppl'])
        if c['task'] == 'synth':
            assert e['total'] == [192,192,128] and e['n'] == 512
            assert math.isclose(sum(e['correct'][:2])/384,e['recall'])
            assert e['unsupported'] == 1-e['correct'][2]/128
        else:
            assert e['n'] == 4096
    for g in obj['gates']:
        assert median(g['raw_d']) == g['ms_dense'] and median(g['raw_s']) == g['ms_sparse']
        assert g['max_diff'] < .001
        if not g['tau']:
            assert g['active'] == 1. and g['loss'] == obj['eval'][0]['loss']
        d, h = c['d'], c['hidden']
        assert math.isclose(g['saved'], (1-g['active'])*2*h/(2*d+1+c['vocab']+2*h))
assert len({o['binary_sha256'] for _,o in files.values()}) == 1
print('Validated 60 frozen runs, 150 evaluation sets, 120 routing pairs.')
print('Hardware:',next(iter(files.values()))[1]['hardware'])
print('Peak estimate MiB:',max(o['estimated_bytes'] for _,o in files.values())/2**20)
print('Peak measured MiB:',max(o['rss_kib'] for _,o in files.values())/1024)


def pm(row,key,digits,k=1):
    return f"${row[key+'_mean']*k:.{digits}f}\\pm {row[key+'_sd']*k:.{digits}f}$"


def table(name,rows):
    lines = [' & '.join(map(str,row)) + r' \\' for row in rows]
    Path(f'papers/main/{name}.tex').write_text('\n'.join(lines)+'\n')


rows=[]
for size in (32,64):
    for m in MAIN:
        t = s[primary('text',m,size)]
        a = s[primary('synth',m,size)]
        rows.append([NAMES[m],t['params'],pm(t,'ppl',3),pm(t,'train_s',2),pm(a,'recall',2,100),pm(a,'train_s',2)])
table('main_rows',rows)
rows=[]
for m in ('morel','nolocal','nomem','single','nogate'):
    t=s[primary('text',m,32)]
    a=s[primary('synth',m,32)]
    rows.append([NAMES[m],t['params'],pm(t,'ppl',3),pm(a,'recall',1,100),pm(a,'fact',1,100),pm(a,'source',1,100)])
table('ablation_rows',rows)
rows=[]
for size in (32,64):
    for mode in ('token','layer'):
        for tau in (.5,.9):
            r=s[Key('text','morel',size,32,mode,tau)]
            rows.append([size,mode,f'{tau:.2f}',f"{r['active_mean']*100:.1f}",f"{r['saved_mean']*100:.1f}",
                         pm(r,'speedup',2),pm(r,'ppl',2)])
table('gate_rows',rows)
