"""Compare inference and training outputs; don't confuse timing noise with model drift."""
import argparse
import json
from pathlib import Path
from .runner import audit, canonical, digest, require


def compare(left, right):
    require(left.resolve() != right.resolve(), 'need two different directories')
    a, ar, _ = audit(left)
    b, br, _ = audit(right)
    require(a['config'] == b['config'] and a['data'] == b['data'], 'different protocol or inputs')
    require(a['created'] != b['created'], 'not an independent manifest')
    failures = []
    totals = {'steps': 0, 'predictions': 0, 'nll': 0}
    for name, rec in ar.items():
        u, v = rec['raw'], br[name]['raw']
        totals['steps'] += len(u['losses'])
        if u['losses'] != v['losses']:
            failures.append([name, 'training'])
        for tag, x in u['eval'].items():
            y = v['eval'][tag]
            for field, count in [('nll', 'nll'), ('pred', 'predictions')]:
                totals[count] += len(x[field])
                if x[field] != y[field]:
                    failures.append([name, tag, field])
    return dict(runs=len(ar), **totals, manifests=[digest(canonical(z)) for z in (a,b)],
                same_executable=a['binary']==b['binary'], same_host=a['host']==b['host'],
                mismatches=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left', type=Path)
    parser.add_argument('right', type=Path)
    opts = parser.parse_args()
    result = compare(opts.left, opts.right)
    print(json.dumps(result, indent=2))
    raise SystemExit(bool(result['mismatches']))
