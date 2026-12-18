"""Summarize the pre-registered grid in docs/protocol.md; never run training."""

import argparse
import csv
import json
import math
import shlex
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from typing import NamedTuple

from scipy.stats import t

SEEDS = (42, 123, 2026)
MAIN = ('attn', 'ssm', 'morel')
ABLATIONS = ('nolocal', 'nomem', 'single', 'nogate')
SIZES = (32, 64)
MODELS = tuple(product(MAIN, SIZES)) + tuple((m, 32) for m in ABLATIONS)
LENGTHS = {'text': (32,), 'synth': (8, 16, 32, 64)}
QUALITY = {'text': 'ppl', 'synth': 'recall'}
MODES = ('token', 'layer')
TAUS = (0., .25, .5, .75, .9)
NAMES = {'attn': 'Attention', 'ssm': 'SSM', 'morel': 'MoreL',
         'nolocal': '去局部', 'nomem': '去双 EMA', 'single': '仅快 EMA', 'nogate': '去门'}


class Key(NamedTuple):
    task: str
    model: str
    size: int
    length: int
    mode: str = ''
    tau: float | None = None


def primary(task, model, size):
    return Key(task, model, size, LENGTHS[task][0])


def sign_flip(diffs):
    """Exact two-sided tail of |sum|, including ties and repeated outcomes."""
    observed = abs(math.fsum(diffs))
    tol = 8 * math.ulp(math.fsum(map(abs, diffs)))
    hits = 0
    for signs in product((-1, 1), repeat=len(diffs)):
        perm = math.fsum(s * x for s, x in zip(signs, diffs))
        hits += abs(perm) >= observed - tol
    return hits / 2**len(diffs)


def paired(left, right):
    """The pairing unit is a seed, not a token or a held-out example."""
    if set(left) != set(right) or len(left) < 2:
        raise ValueError('配对种子不匹配或少于两对')
    delta = {f'delta_{s}': left[s] - right[s] for s in sorted(left)}
    diffs = list(delta.values())
    n = len(diffs)
    avg, sd = mean(diffs), stdev(diffs)
    margin = t.ppf(.975, n - 1) * sd / math.sqrt(n)
    return dict(n=n, morel_mean=mean(left.values()), morel_sd=stdev(left.values()),
                baseline_mean=mean(right.values()), baseline_sd=stdev(right.values()),
                **delta, delta_mean=avg, delta_sd=sd, ci95_low=avg - margin,
                ci95_high=avg + margin, dz=avg / sd if sd else None, p_exact=sign_flip(diffs))


def failure_point(curve):
    """First observed length at least 10 percentage points below T=8."""
    for length in LENGTHS['synth'][1:]:
        if curve[8] - curve[length] >= .1 - 1e-12:
            return length
    return None


def read_runs(directory):
    for path in sorted(directory.glob('*.json')):
        try:
            obj = json.loads(path.read_text(encoding='utf-8'))
        except json.JSONDecodeError as exc:
            raise ValueError(f'{path.name}: {exc}') from exc
        if isinstance(obj, dict) and 'config' in obj:
            yield path.name, obj


def number(record, field, *, positive=False, rate=False, integer=False):
    v = record[field]
    if (type(v) not in (int, float) or not math.isfinite(v) or v < 0
            or (positive and v == 0) or (rate and v > 1) or (integer and type(v) is not int)):
        raise ValueError(f'{field} 数值无效: {v!r}')
    return v


def check_errors(errors):
    if not isinstance(errors, list):
        raise ValueError('errors 应为列表')
    for e in errors:
        if not isinstance(e['input'], list) or not all(type(x) is int for x in e['input']):
            raise ValueError('失败例 input 应为整数列表')
        number(e, 'target', integer=True)
        number(e, 'pred', integer=True)


def normalize(run):
    """Yield one metric record per evaluation or gate scan for a single seed."""
    c = run['config']
    task, model, size = c['task'], c['model'], c['size']
    for f in ('seed', 'size', 'batch', 'tokens', 'd', 'hidden', 'vocab'):
        number(c, f, positive=True, integer=True)
    if task not in LENGTHS or (model, size) not in MODELS or c['seed'] not in SEEDS:
        raise ValueError(f'不在实验矩阵中: {c}')
    if c['batch'] != 16 or c['d'] != {32: 48, 64: 64}[size]:
        raise ValueError('batch 或 d 与协议不符')
    common = {f: c[f] for f in ('tokens', 'batch', 'd', 'hidden', 'vocab')}
    for f in ('params', 'train_s', 'wall_s', 'rss_kib'):
        common[f] = number(run, f, positive=True, integer=f in ('params', 'rss_kib'))
    common['tokens_s'] = c['tokens'] / common['train_s']
    seen = set()
    for ev in run['eval']:
        length = number(ev, 'length', integer=True)
        if length in seen:
            raise ValueError(f'重复评估 T={length}')
        seen.add(length)
        check_errors(ev['errors'])
        row = dict(common, ms=number(ev, 'ms', positive=True), loss=number(ev, 'loss'),
                   ppl=number(ev, 'ppl'))
        if task == 'synth':
            for metric in ('recall', 'fact', 'source', 'unsupported'):
                row[metric] = number(ev, metric, rate=True)
        yield Key(task, model, size, length), row
    if seen != set(LENGTHS[task]):
        raise ValueError(f'评估长度不符: {seen}')

    unmasked_ms = next(ev['ms'] for ev in run['eval'] if ev['length'] == LENGTHS[task][0])
    scans = {}
    for g in run.get('gates', []):
        tau = number(g, 'tau', rate=True)
        tau = next((x for x in TAUS if abs(tau - x) < 1e-6), tau)
        pair = (g['mode'], tau)
        if pair in scans:
            raise ValueError(f'重复门控条件 {pair}')
        scans[pair] = g
    expected = set(product(MODES, TAUS)) if model == 'morel' else set()
    if set(scans) != expected:
        raise ValueError(f'门控条件不符，缺少或多出: {expected ^ set(scans)}')
    for (mode, tau), g in scans.items():
        row = common.copy()
        for metric in ('ms_dense', 'ms_sparse', 'active_params', 'active', 'saved', 'max_diff',
                       'loss', 'ppl'):
            row[metric] = number(g, metric, positive=metric.startswith('ms_'),
                                 rate=metric in ('active', 'active_params', 'saved'))
        if task == 'synth':
            row['recall'] = number(g, 'recall', rate=True)
        base = scans[mode, 0.]
        row['speedup'] = row['ms_dense'] / row['ms_sparse']
        row['speedup_vs_open'] = base['ms_dense'] / row['ms_sparse']
        row['speedup_vs_unmasked'] = unmasked_ms / row['ms_sparse']
        quality = QUALITY[task]
        row['quality_delta'] = row[quality] - base[quality]
        # V and O, scalar gate, full-vocabulary head and both FFN matrices.
        d, h, v = c['d'], c['hidden'], c['vocab']
        row['dense_flops_per_token'] = 2 * (2*d*d + d + d*v + 2*d*h)
        row['sparse_flops_per_token'] = row['dense_flops_per_token'] - 4*d*h*(1-row['active'])
        yield Key(task, model, size, LENGTHS[task][0], mode, tau), row


def collect(runs):
    groups, files = {}, {}
    grid = {(task, m, size, seed) for task in LENGTHS for m, size in MODELS for seed in SEEDS}
    for name, run in runs:
        try:
            c = run['config']
            uid = (c['task'], c['model'], c['size'], c['seed'])
            if uid in files:
                raise ValueError(f'与 {files[uid][0]} 重复: {uid}')
            for key, row in normalize(run):
                groups.setdefault(key, {})[c['seed']] = row
            files[uid] = (name, run)
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f'{name}: {exc}') from exc
    missing = sorted(grid - files.keys())
    if missing:
        raise ValueError(f'完整性检查失败，收到 {len(files)}/{len(grid)}，缺少 {missing}')
    if len({r['config']['tokens'] for _, r in files.values()}) != 1:
        raise ValueError('训练 token 预算不一致')
    return groups, files


def summarize(groups):
    summary = {}
    constants = ('tokens', 'batch', 'd', 'hidden', 'vocab', 'params')
    for key, rows in groups.items():
        out = dict(key._asdict(), n=len(rows))
        for f in rows[SEEDS[0]]:
            vals = [rows[s][f] for s in SEEDS]
            if f in constants:
                if len(set(vals)) != 1:
                    raise ValueError(f'{key}: {f} 跨种子不一致')
                out[f] = vals[0]
            else:
                out[f + '_mean'], out[f + '_sd'] = mean(vals), stdev(vals)
                if f in ('rss_kib', 'max_diff'):
                    out[f + '_max'] = max(vals)
        summary[key] = out
    return summary


def comparisons(groups):
    for task, metric in QUALITY.items():
        for size, other in ((32, 32), (64, 64), (32, 64)):
            for baseline in ('attn', 'ssm'):
                key = primary(task, 'morel', size)
                ref = primary(task, baseline, other)
                left = {s: row[metric] for s, row in groups[key].items()}
                right = {s: row[metric] for s, row in groups[ref].items()}
                yield dict(task=task, length=key.length, metric=metric, morel_size=size,
                           baseline=baseline, baseline_size=other, **paired(left, right))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def frontier(points, higher):
    """Non-dominated (time, quality) points; break time ties by quality."""
    best = math.inf
    for x, y in sorted(points, key=lambda xy: (xy[0], -xy[1] if higher else xy[1])):
        cost = -y if higher else y
        if cost < best:
            yield x, y
            best = cost


COLORS = {'attn': '#3365a3', 'ssm': '#b45616', 'morel': '#007864'}
MARKERS = {32: 'o', 64: '^'}
GATE_COLORS = {'token': '#3265ad', 'layer': '#b54c36'}


def plot(summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    def panels(rows, title):
        fig, axes = plt.subplots(rows, 2, figsize=(12, 1.7 + 3.45 * rows), squeeze=False)
        fig.suptitle(title, fontsize=16, fontweight='bold', color='#1e3142', y=.98)
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.grid(color='#e4e9ee', linewidth=.8)
            ax.spines[['right', 'top']].set_visible(False)
            ax.spines[['bottom', 'left']].set_color('#c1cbd4')
            ax.tick_params(colors='#405065')
        return fig, axes

    def save(fig, ax, name, columns):
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', frameon=False, ncol=columns)
        fig.tight_layout(rect=(.01, .08, .99, .92), h_pad=1.4, w_pad=2.4)
        fig.savefig(out / f'{name}.png', dpi=165)
        plt.close(fig)

    def curve(ax, x, rows, field, color, marker, label, style='-'):
        ax.errorbar(x, [r[field + '_mean'] for r in rows], yerr=[r[field + '_sd'] for r in rows],
                    color=color, marker=marker, label=label, linestyle=style, linewidth=1.8,
                    capsize=3, elinewidth=1, markersize=6, markeredgecolor='white')

    titles = ('Shakespeare  /  T = 32', 'Key retrieval  /  T = 8')
    ylabels = ('Perplexity (lower is better)', 'Positive recall (higher is better)')
    fig, axes = panels(1, 'Training cost vs. quality    |    Mean ± 1 SD across 3 seeds')
    for j, (task, quality) in enumerate(QUALITY.items()):
        ax, points = axes[0, j], []
        for m, size in product(MAIN, SIZES):
            r = summary[primary(task, m, size)]
            x, y = r['train_s_mean'], r[quality + '_mean']
            points.append((x, y))
            ax.errorbar(x, y, xerr=r['train_s_sd'], yerr=r[quality + '_sd'], fmt=MARKERS[size],
                        capsize=3, elinewidth=1.2, color=COLORS[m], markersize=9,
                        markeredgecolor='white', label=f'{NAMES[m]} {size}k')
        xs, ys = zip(*frontier(points, task == 'synth'))
        ax.plot(xs, ys, '--', color='#687886', label='Pareto', zorder=1,
                marker='o', markersize=14, markerfacecolor='none', linewidth=1.3)
        ax.set(title=titles[j], xlabel='Training time (s)', ylabel=ylabels[j])
        ax.margins(.12)
        if j:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, axes[0, 0], 'quality', 7)

    lengths = LENGTHS['synth']
    fig, axes = panels(2, 'Generalization beyond T = 8    |    Mean ± 1 SD across 3 seeds')
    for j, size in enumerate(SIZES):
        axes[0, j].set_title(f'{size}k parameters')
        for i, (metric, label) in enumerate((('recall', 'Positive recall (higher is better)'),
                                           ('unsupported', 'Non-NONE on missing keys (lower is better)'))):
            ax = axes[i, j]
            for m, symbol in zip(MAIN, ('s', 'D', 'o')):
                rows = [summary[Key('synth', m, size, length)] for length in lengths]
                curve(ax, range(4), rows, metric, COLORS[m], symbol, NAMES[m])
            ax.set_xticks(range(4), lengths)
            ax.set_ylabel(label)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            if i:
                ax.set_xlabel('Sequence length')
    for i in range(2):
        lo, hi = zip(*(a.get_ylim() for a in axes[i]))
        for ax in axes[i]:
            ax.set_ylim(min(lo), max(hi))
    save(fig, axes[0, 0], 'length', 3)

    fig, axes = panels(2, 'MoreL routing    |    Measured speed and quality, mean ± 1 SD')
    for j, (task, quality) in enumerate(QUALITY.items()):
        axes[0, j].set_title(titles[j])
        axes[0, j].axhline(1, linestyle=':', color='#586473')
        axes[0, j].set_ylabel('Speedup: dense / sparse (×)')
        axes[1, j].set(xlabel='Gate threshold', ylabel=ylabels[j])
        if j:
            axes[1, j].yaxis.set_major_formatter(PercentFormatter(1))
        for i, field in enumerate(('speedup', quality)):
            ax = axes[i, j]
            for mode, size in product(MODES, SIZES):
                rows = [summary[Key(task, 'morel', size, LENGTHS[task][0], mode, tau)]
                        for tau in TAUS]
                curve(ax, TAUS, rows, field, GATE_COLORS[mode], MARKERS[size],
                      f'{mode.capitalize()} {size}k', '-' if size == 32 else '--')
            ax.set_xticks(TAUS)
    save(fig, axes[0, 0], 'gate', 4)


def pm(row, field, spec='.2f'):
    return f"{row[field + '_mean']:{spec}} ± {row[field + '_sd']:{spec}}"


def quality_text(task, value, signed=False):
    if task == 'synth':
        return f'{value * 100:+.2f} pp' if signed else f'{value:.2%}'
    return f'{value:+.3f}' if signed else f'{value:.3f}'


def table(header, rows):
    return '\n'.join([f'|{header}|', '|' + '---|' * (header.count('|') + 1)]
                     + ['|' + '|'.join(map(str, row)) + '|' for row in rows])


def overview(summary, files):
    runs = [r for _, r in files.values()]
    train = sum(r['train_s'] for r in runs)
    wall = sum(r['wall_s'] for r in runs)
    peak = max(r['rss_kib'] for r in runs) / 1024**2
    tokens = runs[0]['config']['tokens']
    yield '# MoreL Flash v1：固定训练预算下的质量、长度与执行成本'
    yield (f'核验通过：主实验 36 次、消融 24 次，种子 42、123、2026 各一次；每次 {tokens:,} 输入 '
           f'tokens，B=16。训练时长之和 **{train:.1f} 秒**，各次墙钟之和 **{wall:.1f} 秒**（不等于整轮实际历时），'
           f'最高进程 RSS **{peak:.3f} GiB**（{"低于" if peak < 2.5 else "达到或超过"} 2.5 GiB 目标）。'
           '600 秒是预算冻结前的训练预测阈值，并非实测墙钟上限。')
    yield ('按[运行前约定](../../../docs/protocol.md)，CPU FP32、单块、固定位置编码、同种子共同数据流。'
           'Attention 是单头因果注意力；SSM 是输入依赖的对角递推，并非完整 Mamba；MoreL 用局部卷积、'
           '双 EMA 和软门 FFN。三者经调节 FFN 隐宽匹配参数，不是相同网络或相同计算量。'
           '表图误差为三种子的样本标准差（SD），不是标准误；只在各任务内部比较。')
    spreads = []
    for task, size in product(LENGTHS, SIZES):
        counts = [summary[primary(task, m, size)]['params'] for m in MAIN]
        spreads.append((max(counts) - min(counts)) / min(counts))
    yield (f'主模型同任务同档的最大参数相对极差（极差/最小值）为 {max(spreads):.2%}，'
           f'{"符合" if max(spreads) <= .02 else "超过"} 2% 约定。下表列出实际参数。'
           '吞吐量先按每次训练 tokens/秒计算；评估 ms 是整个留出集纯前向时间，含 logits 拷回，不是单例延迟。')
    yield '## 1. 训练时间和质量'
    yield ('文本为 Tiny Shakespeare 顺序切分后 10% 留出开头的 4096 个目标；'
           '每次 PPL = exp(平均 NLL)，**越低越好**，均匀预测为 65。'
           '合成任务每次固定 512 个查询，正例 Recall 是 384 个已知键中答对的比例，**越高越好**；'
           '若已知查询类型并在对应 4 类均匀猜测，正例期望为 25%，这不考察缺失键识别。')
    yield '![训练时间与质量的样本均值前沿](quality.png)'
    for task, metric in QUALITY.items():
        label, spec = ('文本 T32 · PPL ↓', '.3f') if task == 'text' else ('合成 T8 · Recall ↑', '.2%')
        yield f'### {label}'
        rows, points = [], {}
        for m, size in product(MAIN, SIZES):
            r = summary[primary(task, m, size)]
            name = f'{NAMES[m]} {size}k'
            rows.append((name, r['params'], f"{r['d']}/{r['hidden']}", pm(r, metric, spec),
                         pm(r, 'train_s'), pm(r, 'tokens_s', '.0f'), pm(r, 'ms'),
                         f"{r['rss_kib_max']/1024:.1f}"))
            points[name] = r['train_s_mean'], r[metric + '_mean']
        yield table('模型|参数|d/H|主指标|训练 s|tokens/s|评估 ms|峰值 MiB', rows)
        front = set(frontier(points.values(), task == 'synth'))
        names = '、'.join(name for name, xy in points.items() if xy in front)
        yield f'以训练时间短和质量好为目标，六个均值点中未被支配的是：{names}。误差条未参与前沿筛选，这不是统计优胜声明。'


def comparison_section(stats):
    yield '## 2. 预定的配对比较'
    yield ('差值一律是 **MoreL − 基线**。文本差为 PPL（负值有利），合成差为 Recall 百分点 pp（正值有利）。'
           '95% 参考区间为均差 ± t(0.975, df=2) × 配对差 SD/√3；dz = 均差/差值 SD，'
           'SD 为零时不定义（—），此时退化区间不能表示确定性。p 是以绝对均差为统计量对 8 种符号组合穷举的双侧尾概率，含并列。')
    for task in QUALITY:
        synth = task == 'synth'
        yield '### 合成 T8（pp）' if synth else '### 文本 T32（PPL）'
        subset = [s for s in stats if s['task'] == task]
        unit = 100 if synth else 1
        rows = []
        for s in subset:
            dz = '—' if s['dz'] is None else f"{s['dz']:+.2f}"
            diffs = [f"{s[f'delta_{seed}']*unit:+.3f}" for seed in SEEDS]
            rows.append((f"{s['morel_size']}k", f"{NAMES[s['baseline']]} {s['baseline_size']}k", *diffs,
                         f"{s['delta_mean']*unit:+.3f} ± {s['delta_sd']*unit:.3f}",
                         f"[{s['ci95_low']*unit:+.3f}, {s['ci95_high']*unit:+.3f}]", dz,
                         f"{s['p_exact']:.2f}"))
        yield table('MoreL|基线|42|123|2026|差均值 ± SD|95% 参考区间|dz|p', rows)
        sign = 1 if synth else -1
        same = sum(sign*s['delta_mean'] > 0 for s in subset if s['morel_size'] == s['baseline_size'])
        cross = '，'.join(f"相对 {NAMES[s['baseline']]} 64k 为 {quality_text(task, s['delta_mean'], True)}"
                         for s in subset if s['morel_size'] != s['baseline_size'])
        yield f'同档 4 项比较中有 {same} 项均差方向有利于 MoreL。MoreL 32k 的跨档差值：{cross}。'
    yield ('只有三对，双侧最小 p=0.25。t 区间高度依赖差值分布假设，符号翻转需要零假设下的符号对称性。'
           '这里没有设等价界，不据此判断等价、非劣或多重显著性；种子变化也没有覆盖重新抽取测试集的误差。')


def length_section(summary, groups):
    yield '## 3. 延长输入后能否保留记录？'
    yield ('重用相同记录和查询，只增加固定分隔符。事实与来源分别以 192 个正例为分母；'
           '缺失误答是 128 个缺失例中输出非 NONE 的比例，越低越好；恒答 NONE 可得 0%，但正例 Recall 也为零。')
    yield '![不同长度的正例召回和缺失误答](length.png)'
    rows, failures = [], []
    for m, size in product(MAIN, SIZES):
        name = f'{NAMES[m]} {size}k'
        keys = [Key('synth', m, size, t) for t in LENGTHS['synth']]
        for k in keys:
            r = summary[k]
            scores = [pm(r, f, '.1%') for f in ('recall', 'fact', 'source', 'unsupported')]
            rows.append((name, k.length, *scores, pm(r, 'ms')))
        avg = {k.length: summary[k]['recall_mean'] for k in keys}
        by_seed = [failure_point({k.length: groups[k][seed]['recall'] for k in keys})
                   for seed in SEEDS]
        failures.append((name, *(x or '—' for x in by_seed), failure_point(avg) or '—',
                         f'{100*(avg[64]-avg[8]):+.2f}'))
    yield table('模型|T|Recall ↑|事实 ↑|来源 ↑|缺失误答 ↓|评估 ms', rows)
    yield ('**失效点**是相对同一曲线 T8 正例 Recall 首次下降至少 10 个百分点的观测长度；'
           '分别给出各种子与均值曲线，— 表示本次扫描未触发，不是通过更长上下文的证明。')
    yield table('模型|42|123|2026|均值曲线|T64−T8 (pp)', failures)
    for size in SIZES:
        start, end = (summary[Key('synth', 'morel', size, t)] for t in (8, 64))
        yield (f"MoreL {size}k：正例 Recall 从 {start['recall_mean']:.2%} 到 {end['recall_mean']:.2%}，"
               f"缺失误答从 {start['unsupported_mean']:.2%} 到 {end['unsupported_mean']:.2%}。"
               f"T64 正例均值{('高于' if end['recall_mean'] > .25 else '不高于')}按类型猜测的期望。")
    yield ('低起点会使“未失效”缺乏信息。位置编码外推、分隔符分布与记忆距离同步改变，不能把变化全部归因于遗忘。'
           '固定宽度下 MoreL 的局部和递推混合工作量随 T 线性，但这四个短长度的前向耗时还包含投影与后端开销，不能验证渐近速度。')


def ablation_section(summary):
    yield '## 4. 32k 逐项消融'
    yield ('保留完整模型的 FFN 隐宽。下表差值为 **消融 − 完整 MoreL**，ΔPPL > 0 或 ΔRecall < 0 表示消融后变差。'
           '每个变体重新训练，参数量可随分支移除而改变；不把差值解释成纯模块因果效应。')
    rows = []
    for model in ('morel', *ABLATIONS):
        text = summary[primary('text', model, 32)]
        syn = summary[primary('synth', model, 32)]
        long = summary[Key('synth', model, 32, 64)]
        base_text = summary[primary('text', 'morel', 32)]
        base_syn = summary[primary('synth', 'morel', 32)]
        rows.append((NAMES[model], f"{text['params']}/{syn['params']}", pm(text, 'ppl', '.3f'),
                     f"{text['ppl_mean']-base_text['ppl_mean']:+.3f}", pm(syn, 'recall', '.2%'),
                     f"{100*(syn['recall_mean']-base_syn['recall_mean']):+.2f}",
                     pm(long, 'recall', '.2%'), f"{text['train_s_mean']:.2f}/{syn['train_s_mean']:.2f}"))
    yield table('变体|参数 文/合|文本 PPL|ΔPPL|T8 Recall|Δ pp|T64 Recall|平均训练 s 文/合', rows)
    drops = {}
    for model in ('morel', 'single', 'nomem'):
        drops[model] = 100*(summary[Key('synth', model, 32, 64)]['recall_mean']
                            - summary[primary('synth', model, 32)]['recall_mean'])
    yield (f"T64 相对 T8，双 EMA、仅快 EMA 和去双 EMA 的正例 Recall 分别变化 {drops['morel']:+.2f}、"
           f"{drops['single']:+.2f}、{drops['nomem']:+.2f} pp。比较是否减缓退化还要看两端绝对水平，不能只看降幅。")


def gate_section(summary):
    yield '## 5. 门控：少算矩阵是否节省实际时间？'
    yield ('只看 MoreL 训练长度。token 逐位置决策，layer 按每条序列首位选择是否执行该序列的单层 FFN；'
           '选中后仍乘各位置软门 p。τ=0 全开。密集路径计算全部 FFN 再掩码；稀疏路径先选行、再计算、再散回。'
           '实测倍速是同种子同阈值的密集 ms / 稀疏 ms，**大于 1 才是加速**；另列相对同模式 τ=0 密集路径的倍速和质量变化。'
           '比值先在每个种子内计算再取均值；ΔPPL 越小越好，ΔRecall 单位 pp，越大越好。')
    yield '![门控实测倍速与质量](gate.png)'
    yield ('按 2 FLOP/MAC 计，实际提交的矩阵 FLOPs/位置 = 2(2d² + d + dV + 2dH × FFN 执行率)，'
           '包括 V/O 投影、门、所有位置的输出头和 FFN。表中 kF 为千 FLOPs/位置，节省率相对密集矩阵。'
           '活参为全模型参数按位置折算的活跃比例（仅扣掉未执行 FFN 部分），不是模型存储节省。'
           '非矩阵成本另有查表、归一化、卷积与 EMA、激活、掩码、主机路由、索引与拷贝等，未单独计 FLOPs，'
           '但前向计时包含相应实际开销；这些数不是硬件计数器。')
    all_rows = [r for k, r in summary.items() if k.mode]
    max_diff = max(r['max_diff_max'] for r in all_rows)
    yield (f'密集与稀疏对应输出的最大绝对 logits 差为 {max_diff:.3g}，'
           f'{"低于" if max_diff < 1e-3 else "达到或超过"} 1e−3；这只比较相同掩码下的两种实现，不代表筛选前后质量不变。')
    for task, quality in QUALITY.items():
        text = task == 'text'
        title = '文本 T32' if text else '合成 T8'
        label = 'PPL' if text else 'Recall'
        yield f'### {title}'
        rows, notes = [], []
        for mode, size in product(MODES, SIZES):
            scans = [summary[Key(task, 'morel', size, LENGTHS[task][0], mode, x)] for x in TAUS]
            for r in scans:
                rows.append((f'{mode} {size}k', f"{r['tau']:.2f}", f"{r['active_mean']:.1%}",
                             f"{r['active_params_mean']:.1%}", f"{r['sparse_flops_per_token_mean']/1000:.2f}",
                             f"{r['saved_mean']:.1%}", f"{r['ms_dense_mean']:.2f}/{r['ms_sparse_mean']:.2f}",
                             pm(r, 'speedup', '.3f'), f"{r['speedup_vs_open_mean']:.3f}", pm(r, 'speedup_vs_unmasked', '.3f'),
                             pm(r, quality, '.3f' if text else '.2%'),
                             quality_text(task, r['quality_delta_mean'], True)))
            skip = [r for r in scans[1:] if r['active_mean'] < 1]
            fast = [r for r in skip if r['speedup_mean'] > 1]
            no_drop = sum((1 if text else -1)*r['quality_delta_mean'] <= 0 for r in fast)
            notes.append(f'{mode} {size}k：{len(skip)} 个阈值发生跳过，其中 {len(fast)} 个平均倍速 > 1，'
                         f'这之中有 {no_drop} 个平均质量未下降。')
        yield table(f'模式与档位|τ|FFN|活参|kF|节省|密/稀 ms|倍速 ± SD|对全开倍速|对无掩码软门倍速|{label}|Δ{label}', rows)
        yield '  \n'.join(notes)
    yield ('上述计数是按均值描述扫描现象，不能据此挑选部署阈值或宣称等价。补充列“对无掩码软门倍速”使用未开启路由的原始前向时间除以稀疏时间。每个条件每次运行连续计时三次取中位数，原值见 JSON，'
           '短序列计时易受负载与执行顺序影响；跳过矩阵可能被路由、数据移动和小矩阵效率抵消。')


def error_description(error):
    seq = error['input']
    answer = lambda x: 'NONE' if x == 33 else str(x)
    if len(seq) >= 7 and 17 <= seq[-1] <= 32:
        query = seq[-1] - 17
        kind = '事实' if query < 8 else '来源'
        prompt = f'记录 {seq[:3]}、{seq[3:6]}，填充 {len(seq)-7} 位，查键 {query%8} 的{kind}'
    else:
        prompt = f'输入 {seq}'
    return prompt, answer(error['target']), answer(error['pred'])


def closing(files, directory):
    yield '## 6. 保存的失败案例与局限'
    rows = []
    for m, size, length in product(('morel', 'attn', 'ssm'), SIZES, (8, 64)):
        for seed in SEEDS:
            name, run = files['synth', m, size, seed]
            ev = next(e for e in run['eval'] if e['length'] == length)
            if ev['errors']:
                error = ev['errors'][0]
                rows.append((f'{NAMES[m]} {size}k', length, seed, *error_description(error),
                             f'[{name}](<../{name}>)'))
                break
    if rows:
        yield ('按主模型、规模、T8/T64 依种子顺序取首个有记录的合成错误，不是随机抽样。'
               '记录三元组为键、值、来源的 token ID；预期 NONE 表示键缺失。只以全量指标衡量频率。')
        yield table('模型|T|seed|输入摘要|目标|预测|原文件', rows)
    else:
        yield '合成主模型在 T8、T64 没有保存的失败样本，无法展示个例；未保存不代表无错误。'
    yield ('本次只检验小规模单块模型、一个文本片段和一种封闭合成分布。模型共享输入 token 预算，'
           '但文本逐位监督、合成仅末位监督，不能横向比较两任务的绝对学习效率。'
           '未独立调参；只有三个训练种子，测试查询固定。缺失误答不等于开放域幻觉率，'
           '按位置少算 FFN 也不意味着降低训练成本、峰值内存或自回归部署延迟。结论不能外推到大模型、长文档或其他硬件。')
    if (directory.parent / 'fields' / 'diagnostic.md').is_file() and directory.name == 'full':
        yield '### 事后对照：识别位置捷径'
        yield ('在 T8，末位的三抽头卷积直接看到查询、分隔符和第二条记录的最后字段。'
               '固定训练/留出分区、标签与样本，交换两条记录内部的值与来源并从头训练后，32k MoreL 事实正确率从 9.2% 到 54.9%，'
               '来源从 56.4% 到 14.1%。去掉局部项后两个顺序的两类正确率均落在 56%–59% 之间。'
               '结果与位置偏差相符，但不能排除优化与表征变化。原顺序只复制第二条对应字段、不读键，正例就有 62.5%，缺失误答却达 100%。'
               '因此正例 Recall 不能单独验证键绑定。以种子 42 的第一个已知键错误为例，MoreL 错误拒答，另两个模型均给出了另一条记录的值。'
               '这是观察主结果之后的解释性实验；[逐项统计和 24 次日志](../../fields/diagnostic.md) 不并入正式检验。')
    yield '## 复核入口'
    yield ('从项目根目录重新汇总：\n\n```sh\npy-math/bin/python scripts/report.py '
           + shlex.quote(str(directory)) + '\n```')
    yield ('[配对统计](stats.csv)：12 行，差值方向同上，Recall 使用 0–1 原始尺度，dz 空值表示未定义。'
           '[分组汇总](summary.csv)：按 task、model、size、length、mode、tau 分组，mode 为空是常规评估；'
           '其他行为门控扫描。`_mean`、`_sd`、`_max` 分别为均值、样本 SD、最大值；比率为 0–1，'
           '时间单位见列名。训练统计在同次运行派生的多个评估条件中重复，不得跨长度或阈值累加。')


def markdown(summary, groups, files, stats, directory):
    return '\n\n'.join([*overview(summary, files), *comparison_section(stats),
                        *length_section(summary, groups), *ablation_section(summary),
                        *gate_section(summary), *closing(files, directory)]) + '\n'


def main():
    parser = argparse.ArgumentParser(description='汇总 MoreL Flash 的 60 次正式运行')
    parser.add_argument('directory', type=Path, help='每个 JSON 对应一次运行的目录')
    directory = parser.parse_args().directory
    if not directory.is_dir():
        parser.error(f'找不到目录：{directory}')
    try:
        groups, files = collect(read_runs(directory))
        summary = summarize(groups)
        stats = list(comparisons(groups))
        report = markdown(summary, groups, files, stats, directory)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    out = directory / 'report'
    out.mkdir(exist_ok=True)
    plot(summary, out)
    write_csv(out / 'stats.csv', stats)
    write_csv(out / 'summary.csv', (summary[k] for k in sorted(summary)))
    (out / 'report.md').write_text(report, encoding='utf-8')
    print(f'{len(files)} 次运行；{len(stats)} 组配对；{len(summary)} 个条件。输出目录：{out}')


if __name__ == '__main__':
    main()



