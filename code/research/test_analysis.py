"""Protocol boundaries, independent scoring and reproducibility checks."""
from copy import deepcopy
import pytest
from research import compare, report, tasks, verify


def test_inclusive_caps_and_strict_seed_gain():
    assert report.screen([.05]*3, .05, 10.5, 10)['passed']
    assert not report.screen([0, .20, .20], .01, 10, 10)['passed']
    assert not report.screen([.04]*3, .01, 10, 10)['passed']
    assert not report.screen([.25]*3, .0501, 10, 10)['passed']
    assert not report.screen([.25]*3, .01, 10.51, 10)['passed']


def test_paired_statistics():
    zeros = dict.fromkeys(report.SEEDS, 0.)
    r = report.paired(zeros, zeros)
    assert r['p'] == 1 and r['dz'] is None
    r = report.paired({2026: 3., 42: 1., 123: 2.}, zeros)
    assert r['p'] == .25 and r['mean'] == 2 and r['sd'] == 1
    assert r['delta_42'] == 1 and r['delta_2026'] == 3
    with pytest.raises(ValueError, match='paired'):
        report.paired({42: 1}, zeros)


def test_independent_audit_rejects_corruption():
    pair = ((1, 8, 12), (7, 11, 15))
    raw = tasks.block(pair, 0)
    verify.pair_file(raw, 8, False)
    wrong = bytearray(raw)
    wrong[8] = 11
    with pytest.raises(ValueError, match='semantic label'):
        verify.pair_file(bytes(wrong), 8, False)
    with pytest.raises(ValueError, match='gap placement'):
        verify.pair_file(tasks.block(pair, 0, 16), 16, True)


def test_replay_ignores_time_but_detects_value_changes(tmp_path, monkeypatch):
    left, right = tmp_path/'a', tmp_path/'b'
    item = {'raw': {'losses': [1.], 'eval': {'t8': {'time_ms': [1,1,1], 'pred': [8], 'nll': [.25]}}}}
    second = deepcopy(item)
    second['raw']['eval']['t8']['time_ms'] = [2,2,2]
    def fixture(path):
        m = dict(config={}, data={}, host={}, binary='test', created=path.name)
        return m, {'case': item if path == left else second}, {}
    monkeypatch.setattr(compare, 'audit', fixture)
    assert not compare.compare(left, right)['mismatches']
    second['raw']['eval']['t8']['pred'][0] = 9
    second['raw']['losses'][0] = .8
    assert compare.compare(left, right)['mismatches'] == [['case','training'],['case','t8','pred']]
    with pytest.raises(ValueError, match='different directories'):
        compare.compare(left, left)
