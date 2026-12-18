"""Build an auditable report for a complete study, or a neutral CSV for exploration."""
import argparse
import csv
import json
import math
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, stdev

from .runner import MODELS, STUDY, audit, canonical, digest, require
from .verify import independent

NAMES = dict(attn='Attention', ssm='SSM', morel='MoreL v1', sync='Sync', bind='Bind')
COLORS = dict(attn='#77899c', ssm='#a37127', morel='#975180', sync='#2873b6', bind='#007c65')
SEEDS = STUDY['seeds']


def paired(a, b):
    """Each independent observation is one seed, never a query or a batch."""
    from scipy.stats import t
    require(set(a) == set(b) == set(SEEDS), 'expected the three paired study seeds')
    d = [a[s] - b[s] for s in SEEDS]
    avg, sd = mean(d), stdev(d)
    margin = float(t.ppf(.975, len(d) - 1)) * sd / math.sqrt(len(d))
    observed = abs(math.fsum(d))
    tol = 8 * math.ulp(math.fsum(map(abs, d)))
    count = sum(abs(math.fsum(x*y for x, y in zip(d, signs))) >= observed - tol
                for signs in product((-1, 1), repeat=len(d)))
    return {**{f'delta_{s}': x for s, x in zip(SEEDS, d)}, 'mean': avg, 'sd': sd,
            'lo': avg-margin, 'hi': avg+margin, 'p': count / 2**len(d), 'dz': avg/sd if sd else None}


def screen(gains, missing_delta, bind_ppl, sync_ppl):
    require(len(gains) == len(SEEDS) and sync_ppl > 0, 'invalid screen inputs')
    relative = bind_ppl / sync_ppl - 1
    checks = dict(all_positive=min(gains) > 0, gain_5pp=mean(gains) >= .05-1e-12,
                  missing_cap=missing_delta <= .05+1e-12, ppl_cap=relative <= .05+1e-12)
    return dict(passed=all(checks.values()), checks=checks, gain=mean(gains),
                missing_delta=missing_delta, relative_ppl=relative)


def tabulate(runs):
    rows, groups = [], defaultdict(dict)
    for name, r in runs.items():
        j, raw = r['job'], r['raw']
        for tag, metrics in r['metrics'].items():
            values = {k: v for k, v in metrics.items() if k != 'errors'}
            values.update(train_s=raw['train_s'], wall_s=r['wall_s'], tokens_s=j['tokens']/raw['train_s'],
                          rss_mib=max(r['sampled_kib'],raw['rss_kib'])/1024, est_mib=r['estimate_bytes']/2**20)
            groups[j['size'], j['model'], tag][j['seed']] = values
            rows.append(dict(run=name, **j, tag=tag, params=raw['params'], hidden=raw['hidden'], **values))
    return rows, groups


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def estimates(groups):
    summary = {}
    for key, seeds in groups.items():
        size, model, tag = key
        require(set(seeds) == set(SEEDS), 'wrong seed set')
        row = dict(size=size, model=model, tag=tag)
        for field in seeds[SEEDS[0]]:
            values = [seeds[s][field] for s in SEEDS]
            row[field] = mean(values)
            row[field+'_sd'] = stdev(values)
        summary[key] = row
    return summary


def contrasts(groups):
    for size in STUDY['sizes']:
        for other in ('sync', 'morel', 'attn', 'ssm'):
            for tag, metric in [('t8', 'both'), ('text32', 'ppl'), ('t8', 'missing_error')]:
                def get(model):
                    return {s: v[metric] for s, v in groups[size, model, tag].items()}
                label = 'secondary' if other != 'sync' else ('guardrail' if metric == 'missing_error' else 'primary')
                yield dict(role=label, size=size, tag=tag, metric=metric, left='bind', right=other,
                           **paired(get('bind'), get(other)))


def fmt(row, field, scale=100, places=2, tex=False):
    sign = r'\pm' if tex else ' ± '
    result = f"{row[field]*scale:.{places}f}{sign}{row[field+'_sd']*scale:.{places}f}"
    return '$'+result+'$' if tex else result


def chart(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), layout='constrained')
    for col, size in enumerate(STUDY['sizes']):
        top, bot = axes[:, col]
        top.set_title(f'{size}k parameters', loc='left', weight='bold', color='#18364a')
        for model, marker in zip(MODELS, ('^', 'v', 'X', 's', 'o')):
            e = summary[size,model,'t8']
            common = dict(color=COLORS[model], marker=marker, capsize=3, label=NAMES[model],
                          markersize=7, linewidth=1.7, markeredgecolor='white')
            top.errorbar(e['missing_error'], e['both'], xerr=e['missing_error_sd'],
                         yerr=e['both_sd'], **common)
            tags = ('t8','t16','t32','t64')
            vals = [summary[size,model,k] for k in tags]
            bot.errorbar(range(4), [v['both'] for v in vals], yerr=[v['both_sd'] for v in vals], **common)
        top.set(xlabel='Wrong answer on missing keys (lower is better)', xlim=(-.06, 1.03))
        top.xaxis.set_major_formatter(PercentFormatter(1,0))
        bot.set_xticks(range(4), [8,16,32,64]); bot.set_xlabel('Length with trailing padding')
        for ax in (top,bot):
            ax.set_ylim(-.065,.86)
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.grid(color='#dee6ec', alpha=.8);ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            if col == 0: ax.set_ylabel('Both queries correct')
    axes[0,0].legend(frameon=False,loc='upper right',ncol=2,fontsize=9)
    fig.suptitle('Matched retrieval: accuracy, abstention and distance   |   3 seeds, mean ± SD',
                 color='#193e54',weight='bold',fontsize=14)
    fig.savefig(out/'binding.png', dpi=160);plt.close(fig)


def table(header, rows):
    return '\n'.join(['|'+header+'|','|'+'---|'*(1+header.count('|'))] + ['|'+'|'.join(map(str,r))+'|' for r in rows])


def report(m, runs, summary, contrasts, decisions, info):
    total = sum(r['raw']['train_s'] for r in runs.values())
    wall = sum(r['wall_s'] for r in runs.values())
    peak = max(max(r['raw']['rss_kib'],r['sampled_kib']) for r in runs.values())/1024
    est = max(r['estimate_bytes'] for r in runs.values())/2**20
    yield '# MoreL Flash v2｜延迟写入、键绑定与缺失识别'
    yield ('[冻结清单](../manifest.json) · [按种子明细](runs.csv) · [分组均值与 SD](summary.csv) · '
           '[配对检验](contrasts.csv) · [判据](screen.json) · [独立核验](audit.json)')
    yield '## 1. 预定筛选结果'
    yield ('Bind 将一半通道的键延迟一步，另一半延迟两步，再与当前值相乘并逐通道累加；Sync 保持同位。'
           '其余结构与参数相同。主指标要求同一上下文只改变查询键时，两个答案都正确。'
           '每档须同时满足：三对双对率差均为正、均差至少 +5 pp、缺失误答率增幅不超过 5 pp、字符 PPL 相对增幅不超过 5%。'
           '这是研究筛选线，不是统计显著性或上线标准。')
    names = dict(all_positive='三个种子均为正',gain_5pp='双对率增幅',missing_cap='缺失误答上限',ppl_cap='PPL 上限')
    for size, d in decisions.items():
        fail = '、'.join(names[k] for k, passed in d['checks'].items() if not passed)
        yield (f"**{size}k：{'通过' if d['passed'] else '未通过'}。** Bind − Sync 双对率 {d['gain']*100:+.2f} pp，"
               f"缺失误答 {d['missing_delta']*100:+.2f} pp，PPL 相对变化 {d['relative_ppl']:+.2%}。"
               + (f'未满足：{fail}。' if fail else ''))
    yield '![双查询正确与缺失误答、长度外推](binding.png)'
    yield '## 2. 相同 token 预算下的质量与训练时间'
    yield ('固定 31,968 / 64,000 参数，B=24，单任务每次 122,880 输入 tokens。合成 T8、640 步；文本 T32、160 步。'
           '字符 PPL 取 Tiny Shakespeare 后 10% 开头 4,608 个目标。表中为种子 42、123、2026 的均值 ± 样本标准差。'
           '百分数均以 % 表示，pp 为百分点。时间为单进程训练秒数，不含预载、评估与编译。')
    rows=[]
    for size, model in product(STUDY['sizes'],MODELS):
        p, text = summary[size,model,'t8'],summary[size,model,'text32']
        rows.append([size,NAMES[model],fmt(p,'both'),fmt(p,'missing_error'),fmt(p,'with_none'),fmt(text,'ppl',1,3),fmt(p,'train_s',1),fmt(text,'train_s',1)])
    yield table('档位|模型|双对 ↑|缺失误答 ↓|三问全对 ↑|PPL ↓|合成 s|文本 s',rows)
    yield ('单头因果 Attention 和对角 SSM 均为小型单块对照，后者不代表完整 Mamba。MoreL v1 沿用旧架构，'
           '在新数据上独立重训，不与旧表直接作差。模型等参靠调整 FFN 宽度，不等计算量。训练例共享同一批上下文，'
           '每批只有一对独立语义记录，不能把 24 个问题视作 24 个独立样本。')
    yield '## 3. 配对差与证据边界'
    rows=[]
    for r in contrasts:
        if r['right']!='sync':continue
        scale=1 if r['metric']=='ppl' else 100
        vals=[f"{r['delta_'+str(seed)]*scale:+.3f}" for seed in SEEDS]
        rows.append([r['size'],r['metric'],*vals,f"{r['mean']*scale:+.3f}",
                     f"[{r['lo']*scale:+.3f}, {r['hi']*scale:+.3f}]",f"{r['p']:.2f}"])
    yield table('档位|Bind − Sync|42|123|2026|均差|95% t 参考区间|双侧 p',rows)
    yield ('比例差以 pp 计；PPL 在这里是绝对差，筛选线则用两组均值的比。独立单位是种子，不是问题。'
           '双侧检验枚举八种符号翻转，假设零假设下符号对称；最小 p=0.25。区间依赖配对差近似正态，'
           '三对不足以验证。未做多重显著性或等价声明；种子 SD 不反映重抽留出集的变化。CSV 另列次要对照。')
    yield '## 4. 距离和布局'
    rows=[]
    for size, model in product(STUDY['sizes'],MODELS):
        tags=['t8','t16','t32','t64','gap16']; items=[summary[size,model,k] for k in tags]
        failed=next((tag[1:] for tag,e in zip(tags[1:4],items[1:4]) if items[0]['both']-e['both']>=.1-1e-12),'—')
        rows.append([size,NAMES[model],*[fmt(e,'both',100,1) for e in items],f"{100*(items[4]['both']-items[1]['both']):+.2f}",failed])
    yield table('档位|模型|T8|T16|T32|T64|间隔 T16|间隔 − T16 pp|失效 T',rows)
    yield ('T8→64 只增加固定尾填充。间隔 T16 在两个键后各插入一个填充符，并减少两个尾填充，长度和问题不变。'
           '失效指均值曲线首次较 T8 下降至少 10 pp，低起点未触发不等于稳定。'
           '间隔变化也改变了字段绝对位置；尾填充是有嵌入的普通输入，连续写入可能干扰记忆。本试验不能单独区分位置、写入污染和归一化的影响。')
    yield '## 5. 检索质量拆分与反例'
    rows=[]
    for size, model in product(STUDY['sizes'],MODELS):
        p=summary[size,model,'t8']
        rows.append([size,NAMES[model],*[fmt(p,k,100,1) for k in ('positive','fact','source','first','second','changed')]])
    yield table('档位|模型|正例|事实|来源|第一条|第二条|换键后答案变化',rows)
    yield ('64 个留出语义对各有两种记录顺序、两种字段顺序、两种查询类型，共 512 组三问，每组两个已知键与一个缺失键。'
           '两个候选的目标不同。按类型固定复制第二条可得 50% 正例、0% 双对、100% 缺失误答；恒答 NONE 的缺失误答为 0%，双对也为 0%。'
           '所以还列出三问全对率。以下按种子 42 的 T8 查询顺序取首个错误三元组，33 表示 NONE，不是频率估计。')
    for size in STUDY['sizes']:
        name=f'pair-{size}-bind-42'; errors=runs[name]['metrics']['t8']['errors']
        if errors:
            e=errors[0]
            yield f"- [Bind {size}k](../runs/{name}.json)：上下文 `{e['context']}`；问题 `{e['questions']}`，应答 `{e['targets']}`，预测 `{e['predictions']}`。"
    yield '## 6. 实现开销和复核'
    yield (f'独立核验了 {info["independent_evaluations"]} 组合成评估、{info["text_targets"]} 个留出文本目标。'
           f'每种子训练实际接触的不同语义对数依次为 {", ".join(str(info[f"unique_train_pairs_{s}"]) for s in SEEDS)}。'
           f'训练合计 {total:.2f} s，进程 wall-clock 合计 {wall:.2f} s，单进程 VmHWM 与轮询取大最高 {peak:.2f} MiB，预留估算最高 {est:.2f} MiB。'
           '这些数值不含编译和 Python 驱动。评估 ms 为整套留出三次计时的中位数，包含读回和评分。')
    yield ('数学上的前缀和及逆向前缀为线性工作量。本轮不声称实际训练线性或加速。只使用软门，不复用 v1 的稀疏收益。'
           '两记录、固定语法、64 组语义留出和短序列均限制解释；缺失误答不是开放域幻觉率。'
           '本项目不用于训练或发布通用大模型，不寻求商业产品对比。')
    yield f'运行清单 SHA-256：`{digest(canonical(m))}`。汇总文件中的比率为 0–1；同一运行的耗时在多个评估条件下重复，不可直接跨行相加。'


def build(root):
    m,runs,data=audit(root)
    info=independent(m['config'],runs,data)
    rows,groups=tabulate(runs)
    out=root/'report';out.mkdir(exist_ok=True)
    write_csv(out/'runs.csv',rows)
    (out/'audit.json').write_bytes(canonical(info))
    if m['config']['phase']!='study':
        print('Not a study: raw summary only',out);return
    summary=estimates(groups);stats=list(contrasts(groups));decisions={}
    for size in STUDY['sizes']:
        gains=[groups[size,'bind','t8'][s]['both']-groups[size,'sync','t8'][s]['both'] for s in SEEDS]
        delta=summary[size,'bind','t8']['missing_error']-summary[size,'sync','t8']['missing_error']
        decisions[size]=screen(gains,delta,summary[size,'bind','text32']['ppl'],summary[size,'sync','text32']['ppl'])
    write_csv(out/'summary.csv',summary.values());write_csv(out/'contrasts.csv',stats)
    (out/'screen.json').write_text(json.dumps(decisions,indent=2)+'\n')
    chart(summary,out)
    (out/'report.md').write_text('\n\n'.join(report(m,runs,summary,stats,decisions,info))+'\n')
    tex=[]
    for size,model in product(STUDY['sizes'],MODELS):
        row=summary[size,model,'t8'];txt=summary[size,model,'text32']
        tex.append(' & '.join([str(size),NAMES[model],fmt(row,'both',100,1,True),fmt(row,'missing_error',100,1,True),
                               fmt(row,'with_none',100,1,True),fmt(txt,'ppl',1,2,True),fmt(row,'train_s',1,2,True)])+r' \\')
    (out/'binding_rows.tex').write_text('\n'.join(tex)+'\n')
    print(len(runs),'runs;',len(rows),'evaluations;',len(stats),'contrasts;',out)
    print(decisions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    build(parser.parse_args().root)
