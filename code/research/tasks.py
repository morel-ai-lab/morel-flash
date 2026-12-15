"""Byte-level, model-independent datasets for MoreL v2. No network or weights."""
from hashlib import sha256
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1]
TEXT_SHA = '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed'
BATCH = 24
EVAL = {'pair': {'t8': 8, 't16': 16, 'gap16': 16, 't32': 32, 't64': 64},
        'text': {'text32': 32}}
TRAIN_T = {'pair': 8, 'text': 32}
VOCAB = {'pair': 34, 'text': 65}


def digest(b):
    return sha256(b).hexdigest()


def partition():
    # Canonicalize before splitting, not after moving the fields or swapping records.
    pairs = [((a,u,p),(b,v,q)) for (a,b),(u,v),(p,q) in product(
        combinations(range(8),2), permutations(range(8,12),2), permutations(range(12,16),2))]
    pairs.sort(key=lambda r: digest(b'morel-v2-holdout:' + bytes(r[0]+r[1])))
    return pairs[64:], pairs[:64]


def block(pair, missing, length=8, gaps=False):
    """Eight triples of queries. Within each triple only the last token varies."""
    if length not in (8,16,32,64) or (gaps and length != 16):
        raise ValueError('unregistered layout')
    if missing in (pair[0][0],pair[1][0]):
        raise ValueError('negative query is present')
    out = bytearray()
    for rev,swap,kind in product((0,1),repeat=3):
        records = pair[::-1] if rev else pair
        context = []
        for key,value,source in records:
            context.append(key)
            if gaps:
                context.append(16)
            context.extend((source,value) if swap else (value,source))
        context.extend([16]*(length-1-len(context)))
        labels = [(r[0], r[1+kind]) for r in records]+[(missing,33)]
        for k,target in labels:
            out.extend(context)
            out.extend([17+8*kind+k,target])
    return bytes(out)


def pair_stream(pairs,rng,n):
    for _ in range(n):
        pair = rng.choice(pairs)
        yield pair,rng.choice([j for j in range(8) if j not in (pair[0][0],pair[1][0])])


def generate(config):
    """Return deterministic in-memory data files keyed by relative filename."""
    files = {}
    tokens = config['tokens']
    if 'pair' in config['tasks']:
        train,test = partition()
        for seed in config['seeds']:
            draws = pair_stream(train, Random(seed ^ 0xBEF0), tokens//(8*BATCH))
            files[f'pair-{seed}.bin'] = b''.join(block(r,k) for r,k in draws)
        rng = Random(255)
        holdout = [(r,rng.choice([j for j in range(8) if j not in (r[0][0],r[1][0])])) for r in test]
        for tag,t in EVAL['pair'].items():
            files[tag+'.bin'] = b''.join(block(r,k,t,tag=='gap16') for r,k in holdout)
    if 'text' in config['tasks']:
        buf = (ROOT/'data/tiny.txt').read_bytes()
        if digest(buf) != TEXT_SHA:
            raise ValueError('Tiny Shakespeare SHA-256 changed')
        ids = {x:i for i,x in enumerate(sorted(set(buf)))}
        encoded = bytes(ids[x] for x in buf)
        cut = len(encoded)*9//10
        def window(i):
            return encoded[i:i+32]+encoded[i+1:i+33]
        for seed in config['seeds']:
            rng = Random(seed ^ 0xA47)
            files[f'text-{seed}.bin'] = b''.join(window(rng.randrange(cut-32)) for _ in range(tokens//32))
        files['text32.bin'] = b''.join(window(cut+i) for i in range(0,4608,32))
    return files


def pair_scores(raw, length, predictions):
    """Index by semantic field even when the records are laid out source-first."""
    width = length+1
    if len(raw) != len(predictions)*width or len(predictions)%24 or not predictions:
        raise ValueError('invalid evaluation size')
    counts = dict(both=0, positive=0, fact=0, source=0, missing_error=0, changed=0,
                  first=0,second=0,normal=0,swapped=0,with_none=0)
    errors = []
    for i in range(0,len(predictions),3):
        rows=[raw[j*width:(j+1)*width] for j in range(i,i+3)]
        a,b,no=rows
        p,q,n=predictions[i:i+3]
        if (not a[:-2]==b[:-2]==no[:-2] or a[-1]==b[-1] or no[-1]!=33
            or len({r[-2] for r in rows})!=3 or any(type(x)!=int or not 0<=x<34 for x in (p,q,n))):
            raise ValueError('bad matched query triple')
        ca,cb = p==a[-1],q==b[-1]
        counts['both'] += ca and cb
        counts['positive'] += ca+cb
        counts['first'] += ca
        counts['second'] += cb
        counts['source' if a[-2]>=25 else 'fact'] += ca+cb
        counts['swapped' if i//6%2 else 'normal'] += ca+cb
        counts['missing_error'] += n!=33
        counts['changed'] += p!=q
        counts['with_none'] += ca and cb and n==33
        if len(errors)<3 and not (ca and cb and n==33):
            errors.append(dict(index=i,context=list(a[:-2]),questions=[r[-2] for r in rows],
                               targets=[r[-1] for r in rows],predictions=[p,q,n]))
    triples = len(predictions)//3
    return {k:v/(triples*(2 if k=='positive' else 1)) for k,v in counts.items()},errors
