"""Run from repo root. No network, no implicit overwriting of formal runs."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import time

BIN = Path('burn-lab/target/release/flash')
DATA = Path('data/tiny.txt')
SHA = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
MODELS = ['attn', 'ssm', 'morel']
ABLATIONS = ['nolocal', 'nomem', 'single', 'nogate']
TASKS = ['text', 'synth']
SEEDS = [42, 123, 2026]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evidence():
    if digest(DATA) != SHA:
        raise ValueError('Tiny Shakespeare SHA256 mismatch')
    paths = [Path('docs/protocol.md'), Path(__file__).relative_to(Path.cwd()),
             Path('burn-lab/Cargo.toml'), Path('burn-lab/Cargo.lock'),
             *sorted(Path('burn-lab/src').rglob('*.rs'))]
    return {str(p): digest(p) for p in paths}


def hardware():
    cpu = next((s.split(':', 1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines()
                if s.startswith('model name')), platform.machine())
    return dict(cpu=cpu, cpus=len(os.sched_getaffinity(0)), system=platform.platform(),
                mem=Path('/proc/meminfo').read_text().splitlines()[0],
                rustc=subprocess.check_output(['rustc', '-V'], text=True).strip(),
                backend='Burn 0.22.1 FP32 Flex CPU', rayon=4)


def run(root, model, task, size, seed, tokens, hashes, pilot=False, resume=False):
    root.mkdir(parents=True, exist_ok=True)
    path = root / f'{task}-{size}-{model}-{seed}.json'
    phase = 'pilot' if pilot else 'eval'
    cmd = list(map(str, (BIN, model, task, size, seed, tokens, phase)))
    if resume and path.exists():
        prev = json.loads(path.read_text())
        if prev['cmd'] != cmd or prev['hashes'] != hashes:
            raise ValueError(f'Incompatible run: {path}')
        return prev
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with tempfile.TemporaryFile() as fp:
        start = time.perf_counter()
        with subprocess.Popen(cmd, env={**os.environ, 'RAYON_NUM_THREADS': '4'}, stdout=fp) as p:
            _, status, ru = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(status)
        wall = time.perf_counter() - start
        if p.returncode:
            raise subprocess.CalledProcessError(p.returncode, cmd)
        fp.seek(0)
        rec = json.load(fp)
    rec.update(wall_s=wall, wait4_kib=ru.ru_maxrss, hardware=hardware(), start_utc=stamp,
               hashes=hashes, data_sha256=SHA, binary_sha256=digest(BIN), cmd=cmd)
    path.write_text(json.dumps(rec, ensure_ascii=False, allow_nan=False, indent=1)+'\n')
    print(f'{path}: {rec["params"]} params, {rec["train_s"]:.3f}s train, '
          f'{wall:.3f}s wall, {rec["rss_kib"]/1024:.1f} MiB', flush=True)
    if ru.ru_maxrss > 2.5*1024**2:
        raise RuntimeError('RSS safety budget exceeded; not starting another job')
    return rec


def experiment_grid():
    for i, seed in enumerate(SEEDS):
        for task in TASKS:
            for size in [32,64]:
                for m in MODELS[i:] + MODELS[:i]:
                    yield m, task, size, seed
            for m in ABLATIONS:
                yield m, task, 32, seed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['smoke','pilot','full'])
    parser.add_argument('--out', type=Path, default=Path('results/reproduction'))
    parser.add_argument('--freeze', type=Path, default=Path('results/freeze.json'))
    args = parser.parse_args()
    hashes = evidence()
    if args.action == 'smoke':
        for task in TASKS:
            for model in MODELS:
                run(args.out,model,task,32,42,1024,hashes)
    elif args.action == 'pilot':
        if args.freeze.exists():
            raise FileExistsError('Use a new --freeze to avoid changing a previous budget')
        seconds = 0.
        for task in TASKS:
            for m in MODELS:
                rec = run(args.out,m,task,64,17,4096,hashes,pilot=True)
                seconds += rec['train_s'] * (6 + (12 if m == 'morel' else 0))
        budget = 131072
        while seconds * budget / 4096 > 600 and budget > 8192:
            budget //= 2
        frozen = dict(tokens=budget, predicted_train_s=seconds*budget/4096, hashes=hashes,
                      pilot_dir=str(args.out), grid=list(experiment_grid()),
                      timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        args.freeze.parent.mkdir(exist_ok=True,parents=True)
        args.freeze.write_text(json.dumps(frozen,indent=2)+'\n')
        print('Frozen:',budget,'tokens, estimate',frozen['predicted_train_s'],'s')
    else:
        frozen = json.loads(args.freeze.read_text())
        if hashes != frozen['hashes'] or frozen['grid'] != [list(x) for x in experiment_grid()]:
            raise ValueError('Protocol or implementation changed; freeze a new experiment')
        for item in frozen['grid']:
            run(args.out,*item,frozen['tokens'],hashes,resume=True)


if __name__ == '__main__':
    main()
