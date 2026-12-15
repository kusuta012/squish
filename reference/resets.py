"""V3-2 measurement only. Reset cost (R2/R3) and rounding loss (R6).

Never used for encoding or decoding. Writes JSON to stdout.
"""
import json
import sys
from pathlib import Path
import numpy as np

from . import fixed
from .bpe import BPE
from .coder import encode
from .fixed import Q, TOTAL
from .model import Model
from .prepare import source, quantize, tables, nearest, HASHES, FAST_HASHES, BALANCED_HASHES

ROOT = Path(__file__).parent.parent


def inputs():
    island = (ROOT/'benchmark/island.txt').read_text()
    folder = ROOT/'benchmark/v3/folder'
    return {
        'prose': island,
        'night-train': (ROOT/'public/examples/night-train.txt').read_text(),
        'tide-pool': (ROOT/'public/examples/tide-pool.txt').read_text(),
        'paragraph-x4': (island.split('\n\n')[0]+'\n\n')*4,
        'csv': (folder/'observations/east.csv').read_text(),
        'code': (folder/'src/tides.js').read_text(),
        'json': (folder/'src/tides.json').read_text(),
        'multilingual': (folder/'harbour.txt').read_text(),
        'short': 'Meet me at the pier.',
    }


def token_bytes(bpe, ids):
    escaping = False
    for i in ids:
        if escaping:
            escaping = False
            if i != bpe.escape:
                yield bytes([i])
                continue
        elif i == bpe.escape:
            escaping = True
            yield b''
            continue
        yield bpe.raw[i]


def chunks(bpe, ids, target):
    """Port of src/gpu/chunks.ts."""
    score = []
    for b in token_bytes(bpe, ids):
        last = b[-1] if b else None
        score.append(2 if last in (10, 13) else 1 if last in (46, 33, 63) else 0)
    out, start = [], 0
    while start < len(ids):
        limit = min(start+target, len(ids))
        cut, priority = limit, 0
        if limit < len(ids):
            for i in range(limit, start+int(target*0.75), -1):
                if score[i-1] > priority:
                    priority, cut = score[i-1], i
        out.append(ids[start:cut])
        start = cut
    return out


class Probe:
    """Capture integer logits beside the shipped frequency rows."""
    def __init__(self):
        self.logits = []
        self.original = fixed.frequencies

    def __enter__(self):
        import reference.model as m
        def capture(logits, lut):
            self.logits.append(logits.copy())
            return self.original(logits, lut)
        m.frequencies = capture
        return self

    def __exit__(self, *_):
        import reference.model as m
        m.frequencies = self.original


def rope(mode, positions):
    """Q16 cos and sin rows. Rows 0..511 equal the shipped tables; V4 ships 2,048 rows."""
    size, base = (4, 10000.0) if mode == 'fast' else (32, 160000.) if mode == 'balanced' else (32, 100000.)
    angle = np.outer(np.arange(positions), base**(-np.arange(size)/size))
    return nearest(np.cos(angle)*Q), nearest(np.sin(angle)*Q)


def load(mode, positions=4096):
    fast, balanced = mode == 'fast', mode == 'balanced'
    root = ROOT/'.models'/mode
    lut = tables(fast, balanced)
    cos, sin = rope(mode, positions)
    lut.update(cos=cos, sin=sin)
    w = source(root, FAST_HASHES if fast else BALANCED_HASHES if balanced else HASHES)
    return Model({k: quantize(v) for k, v in w.items()}, lut), BPE(root/'tokenizer.json')


def score(model, context, part):
    """Bits under integer frequencies, float softmax of integer logits, payload."""
    with Probe() as p:
        rows = model.forward(context+part[:-1])[len(context)-1:]
    logits = np.concatenate(p.logits)[len(context)-1:].astype(np.float64)/Q
    idx = np.arange(len(part))
    q = -np.log2(rows[idx, part]/TOTAL).sum()
    lse = np.log(np.exp(logits-logits.max(-1, keepdims=True)).sum(-1))+logits.max(-1)
    ideal = ((lse-logits[idx, part])/np.log(2)).sum()
    return q, ideal, len(encode(part, rows))


def measure(mode, lengths, prefix=(), fixed=False):
    model, bpe = load(mode)
    result = {}
    for name, text in inputs().items():
        ids = bpe.encode(text)
        row = dict(bytes=len(text.encode()), tokens=len(ids))
        for n in lengths:
            if not n:
                parts = [ids]
            elif fixed:
                parts = [ids[i:i+n] for i in range(0, len(ids), n)]
            else:
                parts = chunks(bpe, ids, n)
            q = ideal = payload = 0
            for part in parts:
                a, b, c = score(model, [0, *prefix], part)
                q += a
                ideal += b
                payload += c
            row[str(n or 'whole')] = dict(chunks=len(parts), bits=round(q, 3),
                                          ideal=round(ideal, 3), payload=payload)
        result[name] = row
        print(mode, name, json.dumps(row), file=sys.stderr)
    return result


if __name__ == '__main__':
    args = sys.argv[1:]
    if args[:1] == ['--v3']:
        # V3 chunking: fixed lengths after each model's newest registry prefix.
        from .warm import registry
        out = {}
        for m in args[1:] or ['fast', 'max']:
            prefix = [e for e in registry() if e['mode'] == m][-1]['prefix']
            out[m] = measure(m, [128, 192, 256, 384, 0], prefix, fixed=True)
        print(json.dumps(out, indent=1))
    else:
        modes = args or ['fast', 'max']
        print(json.dumps({m: measure(m, [128, 192, 256, 384, 0]) for m in modes}, indent=1))
