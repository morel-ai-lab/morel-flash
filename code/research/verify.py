"""Independent semantic audit. Parse the delivered bytes, not the generator's labels."""
from collections import Counter
from .runner import require
from .tasks import ROOT, EVAL


def parse(row):
    ctx, query, label = row[:-2], row[-2], row[-1]
    plain = [x for x in ctx if x != 16]
    require(len(plain) == 6 and 17 <= query <= 32, 'layout or query code')
    records = []
    for i in (0, 3):
        key, *attrs = plain[i:i+3]
        value, source = sorted(attrs)
        require(0 <= key < 8 and 8 <= value < 12 and 12 <= source < 16, 'bad record')
        records.append((key, value, source))
    require(all(a != b for a, b in zip(*records)), 'records must differ in every field')
    kind, key = divmod(query - 17, 8)
    answer = next((r[kind+1] for r in records if r[0] == key), 33)
    require(answer == label, 'semantic label mismatch')
    return tuple(sorted(records)), bytes(plain), kind, key, answer


def pair_file(raw, length, gap):
    width = length + 1
    require(len(raw) % (width*24) == 0, 'partial block')
    semantic, normalized, triples = [], [], []
    for offset in range(0, len(raw), width*24):
        layouts = set()
        for group in range(8):
            start = offset + 3*group*width
            rows = [raw[j:j+width] for j in range(start, start+3*width, width)]
            require(len({x[:-2] for x in rows}) == 1, 'different contexts')
            parsed = [parse(row) for row in rows]
            pair, plain, kind, _, _ = parsed[0]
            if group == 0:
                semantic.append(pair)
            require(pair == semantic[-1], 'mixed training block')
            context = (plain[:1] + bytes([16]) + plain[1:4] + bytes([16]) + plain[4:]) if gap else plain
            require(rows[0][:-2] == context + bytes([16])*(length-1-len(context)), 'gap placement')
            require(all(z[2] == kind for z in parsed), 'mixed field queries')
            require(parsed[0][3] == plain[0] and parsed[1][3] == plain[3] and parsed[2][4] == 33,
                    'not a matched triple')
            swap = plain[1] >= 12
            require(swap == (plain[4] >= 12), 'different layouts within example')
            layouts.add((plain[0], swap, kind))
            normalized.extend(plain + row[-2:] for row in rows)
            triples.append((kind,swap,parsed[0][4],parsed[1][4]))
        require(len(layouts) == 8, 'not all layouts are represented')
    return semantic, normalized, triples


def independent(config, runs, data):
    info = {}
    if 'text' in config['tasks']:
        corpus = (ROOT/'data/tiny.txt').read_bytes()
        mapping = {v:i for i,v in enumerate(sorted(set(corpus)))}
        ids = bytes(mapping[c] for c in corpus)
        split = len(ids)*9//10
        for name, raw in data.items():
            if not name.startswith('text'):
                continue
            for j in range(0, len(raw), 64):
                x, y = raw[j:j+32], raw[j+32:j+64]
                require(x[1:] == y[:-1], 'not next-character prediction')
                sample = x + y[-1:]
                if name == 'text32.bin':
                    require(sample == ids[split+j//2:split+j//2+33], 'wrong text holdout')
                else:
                    require(ids.find(sample, 0, split) != -1, 'text training window not in training split')
        info['text_targets'] = len(data['text32.bin'])//2
    if 'pair' not in config['tasks']:
        return info
    hold = None
    checks = 0
    for tag, t in EVAL['pair'].items():
        pairs, rows, triples = pair_file(data[tag+'.bin'], t, tag=='gap16')
        require(len(set(pairs)) == len(pairs) == 64, 'duplicate holdout pair')
        if hold is None:
            hold, reference = set(pairs), rows
        require(rows == reference, 'queries changed across assessments')
        for rec in runs.values():
            if rec['job']['task'] != 'pair':
                continue
            pred = rec['raw']['eval'][tag]['pred']
            n = Counter()
            for i, (kind, swapped, a, b) in enumerate(triples):
                x,y,z = pred[3*i:3*i+3]
                hits = int(x==a) + int(y==b)
                n['both'] += hits==2
                n['with_none'] += hits==2 and z==33
                n['missing_error'] += z!=33
                n['positive'] += hits/2
                n['fact' if kind==0 else 'source'] += hits
                n['swapped' if swapped else 'normal'] += hits
                n['changed'] += x!=y
                n['first'] += x==a
                n['second'] += y==b
            require(all(rec['metrics'][tag][k] == v/len(triples) for k,v in n.items()), 'independent metric mismatch')
            checks += 1
    for seed in config['seeds']:
        train, _, _ = pair_file(data[f'pair-{seed}.bin'],8,False)
        require(not hold.intersection(train), 'semantic leakage')
        info[f'unique_train_pairs_{seed}'] = len(set(train))
    info.update(holdout_pairs=len(hold), independent_evaluations=checks)
    return info
