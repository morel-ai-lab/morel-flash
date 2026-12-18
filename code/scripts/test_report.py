"""In-memory unit tests; no experiment files are read or written."""

import math
import unittest
from itertools import product
from pathlib import Path

if __package__:
    from . import report as r
else:
    import report as r


def grid():
    for task, (model, size), seed in product(r.LENGTHS, r.MODELS, r.SEEDS):
        d, vocab = (48 if size == 32 else 64), (65 if task == 'text' else 34)
        cfg = dict(model=model, size=size, task=task, seed=seed, tokens=8192, batch=16,
                   d=d, hidden=128, vocab=vocab)
        ev = [dict(length=t, loss=math.log(4), ppl=4., recall=.5, fact=.25, source=.75,
                   unsupported=0., ms=1., errors=[]) for t in r.LENGTHS[task]]
        gates = []
        if model == 'morel':
            for mode, tau in product(r.MODES, r.TAUS):
                gates.append(dict(mode=mode, tau=.899999976 if tau == .9 else tau,
                                  active=1.-tau, ms_dense=3., ms_sparse=1+r.SEEDS.index(seed),
                                  loss=math.log(4), ppl=4., recall=.5, active_params=1.-.5*tau,
                                  saved=.6*tau, max_diff=0.))
        yield (f'{model}-{task}-{size}-{seed}.json',
               dict(config=cfg, params=size*1000, train_s=5., rss_kib=1024,
                    wall_s=6., eval=ev, gates=gates))


class Statistics(unittest.TestCase):
    def test_paired_aligns_seeds_and_uses_sample_sd(self):
        result = r.paired({123: 2, 42: 10, 2026: 5}, {42: 9, 2026: 2, 123: 0})
        self.assertEqual([result[f'delta_{s}'] for s in r.SEEDS], [1, 2, 3])
        self.assertEqual(result['delta_mean'], 2)
        self.assertEqual(result['delta_sd'], 1)
        self.assertEqual(result['dz'], 2)
        self.assertAlmostEqual(result['ci95_low'], 2 - 4.30265273 / math.sqrt(3))
        self.assertAlmostEqual(result['ci95_high'], 2 + 4.30265273 / math.sqrt(3))
        self.assertEqual(result['p_exact'], .25)
        with self.assertRaises(ValueError):
            r.paired({42: 2, 123: 1}, {42: 3, 2026: 5})

    def test_zero_variance_and_sign_flip_ties(self):
        a = {s: 3.5 for s in r.SEEDS}
        result = r.paired(a, a)
        self.assertIsNone(result['dz'])
        self.assertEqual(result['p_exact'], 1.)
        self.assertEqual(result['ci95_low'], 0.)
        self.assertEqual(r.sign_flip([1, 1, 0]), .5)
        self.assertEqual(r.sign_flip([1, -1, 1]), 1.)
        self.assertEqual(r.sign_flip([-2, -2, -2]), .25)

    def test_length_first_crossing_and_recovery(self):
        self.assertEqual(r.failure_point({8: .7, 16: .6, 32: .8, 64: .3}), 16)
        self.assertEqual(r.failure_point({8: .7, 16: .61, 32: .6, 64: .1}), 32)
        self.assertIsNone(r.failure_point({8: .1, 16: .08, 32: .03, 64: .001}))

    def test_frontier_handles_ties_and_direction(self):
        points = [(1, 2), (1, 3), (2, 2), (4, 4), (3, 1)]
        self.assertEqual(list(r.frontier(points, False)), [(1, 2), (3, 1)])
        self.assertEqual(list(r.frontier(points, True)), [(1, 3), (4, 4)])

    def test_grid_stats_and_ratio_of_paired_times(self):
        groups, files = r.collect(reversed(list(grid())))
        summary = r.summarize(groups)
        self.assertEqual(len(files), 60)
        self.assertEqual(len(summary), 50 + 40)
        key = r.Key('synth', 'morel', 32, 8, 'layer', .9)
        scan = summary[key]
        self.assertAlmostEqual(scan['speedup_mean'], (3 + 1.5 + 1)/3)
        self.assertAlmostEqual(scan['sparse_flops_per_token_mean'],
                               2*(2*48**2 + 48 + 48*34 + 2*48*128*.1))
        stats = list(r.comparisons(groups))
        self.assertEqual(len(stats), 12)
        self.assertEqual(sum(s['morel_size'] != s['baseline_size'] for s in stats), 4)
        self.assertTrue(all(s['delta_mean'] == 0 for s in stats))
        text = r.markdown(summary, groups, files, stats, Path('results/full'))
        self.assertIn('没有保存的失败样本', text)
        self.assertIn('py-math/bin/python scripts/report.py results/full', text)

    def test_cross_size_takes_training_length_and_signed_difference(self):
        groups, _ = r.collect(grid())
        for seed in r.SEEDS:
            groups[r.primary('synth', 'morel', 32)][seed]['recall'] = .25
            groups[r.primary('synth', 'ssm', 64)][seed]['recall'] = .75
        cross = next(s for s in r.comparisons(groups) if s['task'] == 'synth'
                     and s['baseline'] == 'ssm' and s['morel_size'] != s['baseline_size'])
        self.assertEqual(cross['length'], 8)
        self.assertEqual(cross['delta_mean'], -.5)
        self.assertIsNone(cross['dz'])
        self.assertEqual(cross['p_exact'], .25)

    def test_rejects_bad_grid(self):
        runs = list(grid())
        with self.assertRaisesRegex(ValueError, '59/60'):
            r.collect(runs[:-1])
        with self.assertRaisesRegex(ValueError, '重复'):
            r.collect(runs[:-1] + runs[:1])
        runs[0][1]['config']['tokens'] *= 2
        with self.assertRaisesRegex(ValueError, '预算'):
            r.collect(runs)

    def test_rejects_missing_measurement_and_nonfinite(self):
        run = next(v for _, v in grid() if v['gates'] and v['config']['task'] == 'synth')
        run['gates'].pop()
        with self.assertRaisesRegex(ValueError, '门控条件'):
            list(r.normalize(run))
        run['eval'].pop()
        with self.assertRaisesRegex(ValueError, '评估长度'):
            list(r.normalize(run))
        run['eval'][0]['recall'] = math.nan
        with self.assertRaisesRegex(ValueError, 'recall'):
            list(r.normalize(run))

    def test_missing_key_case(self):
        case = {'input': [0, 8, 12, 1, 9, 13, 16, 27], 'target': 33, 'pred': 13}
        description, expected, pred = r.error_description(case)
        self.assertIn('键 2 的来源', description)
        self.assertEqual((expected, pred), ('NONE', '13'))


if __name__ == '__main__':
    unittest.main()
