"""Post-hoc position diagnostic. Only compare original vs swapped within model."""
import json
import os
from pathlib import Path
from statistics import mean, stdev
import subprocess
import time
from experiment import evidence, hardware, digest, SEEDS

DIR = Path('results/fields')
BIN = Path('burn-lab/target/release/examples/fields')
MODELS = ('morel','nolocal','attn','ssm')


def run():
    hashes = evidence()
    assert hashes == json.loads(Path('results/freeze.json').read_text())['hashes']
    for f in ['burn-lab/examples/fields.rs','scripts/fields.py']:
        hashes[f] = digest(Path(f))
    DIR.mkdir(exist_ok=True)
    for m in MODELS:
        for seed in SEEDS:
            ref = json.loads(Path(f'results/full/synth-32-{m}-{seed}.json').read_text())
            for order in ('orig','swap'):
                cmd = [str(BIN),str(seed),m,order]
                start = time.perf_counter()
                rec = json.loads(subprocess.check_output(cmd,env=dict(os.environ,RAYON_NUM_THREADS='4')))
                wall = time.perf_counter()-start
                rec.update(config=dict(ref['config'], phase='posthoc', order=order), params=ref['params'],
                           estimated_bytes=ref['estimated_bytes'], hashes=hashes, hardware=hardware(),
                           binary_sha256=digest(BIN), cmd=cmd,wall_s=wall)
                if order == 'orig':
                    assert rec['train_loss'] == ref['train_loss'], 'Replay diverged'
                    for i,key in enumerate(('fact','source')):
                        assert score(rec['rows'],3,lambda r:r[0]==i and r[1]) == ref['eval'][0][key]
                file=DIR/f'{m}-{order}-{seed}.json'
                file.write_text(json.dumps(rec,ensure_ascii=False,allow_nan=False)+'\n')
                print(file,round(wall,3),flush=True)


def score(rows,col,filt):
    return mean(r[2]==r[col] for r in rows if filt(r))


def summarize():
    header = ['# 事后诊断：近邻与键绑定（非预注册主比较）',
              '观察到值与来源分化后，另跑 32k、T8、原三种子。固定有序记录哈希分区、抽样、查询键与目标；交换每条记录中 value 和 source 的输入位置并从头训练。原顺序重放逐步核对训练损失及两项测试准确率，不增加独立种子。每次保留全部 512 个预测。',
              '以下均为百分数；事实、来源、第一条、第二条仅统计有答案查询；缺失误答只统计缺失例。异值配对只统计两条记录对应字段不同的正例，先分别计算查询第一和第二条时的正确率，再二者等权平均。单纯按固定位置复制会得 50%。',
              '|模型|字段顺序|正例|事实|来源|第一条|第二条|缺失误答|异值配对|\n|---|---|---|---|---|---|---|---|---|']
    table=[]
    ref=None
    for m in MODELS+('copy_second','copy_first'):
        for order in (('orig','swap') if m in MODELS else ('orig',)):
            vals=[]
            for seed in SEEDS:
                path=DIR/f'{m if m in MODELS else "morel"}-{order}-{seed}.json'
                rows=json.loads(path.read_text())['rows']
                ids=[r[:3]+r[4:] for r in rows]
                if ref is None: ref=ids
                assert ids==ref and len(rows)==512
                col={'copy_second':4,'copy_first':5}.get(m,3)
                acc=lambda f:score(rows,col,f)
                vals.append([acc(lambda r:r[1]),acc(lambda r:r[0]==0 and r[1]),acc(lambda r:r[0]==1 and r[1]),
                             acc(lambda r:r[1]==1),acc(lambda r:r[1]==2),1-acc(lambda r:r[1]==0),
                             mean(acc(lambda r:r[1]==j and r[4]!=r[5]) for j in (1,2))])
            fmt=lambda x:f'{mean(x)*100:.1f} ± {stdev(x)*100:.1f}' if m in MODELS else f'{mean(x)*100:.1f}'
            table.append('|'+ '|'.join([m,order]+[fmt(x) for x in zip(*vals)])+'|')
    foot='不读查询键的规则只按类型复制某一条记录。理论独立均匀时，正例期望为 1/2 + (1/2)(1/4) = 62.5%，缺失误答为 100%。实际留出集经哈希和有限抽样，以上列实测。该启发式不是学习模型；接近它不能证明模型使用了相同算法。异值分层也不能排除其它捷径。'
    output='\n\n'.join(header)+'\n'+'\n'.join(table)+'\n\n'+foot+'\n'
    (DIR/'diagnostic.md').write_text(output)
    print(output)


if __name__=='__main__':
    run()
    summarize()
