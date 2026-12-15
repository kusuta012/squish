"""V4 golden traces: the contract between the Python reference and the port (T7-T11).

python -m benchmark.v4.golden                 check every fixture; the model part needs .models
python -m benchmark.v4.golden --update        rewrite the fixtures after a deliberate reference change
python -m benchmark.v4.golden --dump DIR      also save the full arrays behind the model digests
python -m benchmark.v4.golden --skip-model    only the parts that need no weights

The fixtures live in tests/reference/golden/v4; README.md there documents every field. A digest is
the first 16 hex digits of SHA-256 over the little-endian C-order bytes of the named arrays.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from reference.coder import END, HALF, QUARTER, _interval, _offset
from reference.fixed import TOTAL
from .ngram import COUNT_LIMIT, MAX_ORDER, ORDERS, SLOT_BITS, TAG_BITS, WAYS
from .probe import half_even, int8_rows
from .results import MINIMUM
from .shared import BoundedTables, SharedMixer, context_hash, measure_shared
from . import sparse

OUT = Path('tests/reference/golden/v4')
MODES = ('fast', 'balanced', 'max')
WINDOW, PINS = 1024, 4
FROZEN = {'fast': dict(cap=32, kv8=False, restart=1020),
          'balanced': dict(cap=48, kv8=True, restart=0),
          'max': dict(cap=32, kv8=True, restart=0)}
SOURCE, SOURCE_BYTES = 'alice29.txt', 32768
# Three uneven streams of 2,200, 2,200 and 2,201 tokens. With BOS and the prefix every stream feeds
# more than 2W positions, so Balanced and Max cross a rebase; Fast restarts twice per stream.
TOKENS, STREAMS = 6601, 3
EXPLICIT = 8  # steps given in full in the mixer section


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def i32(x):
    x = np.asarray(x)
    assert x.size == 0 or (x.min() >= -2**31 and x.max() < 2**31)
    return x.astype('<i4')


def i64(x):
    return np.asarray(x).astype('<i8')


def lcg(seed, n, low, high):
    """Deterministic integers in [low, high) without depending on NumPy's generators."""
    out, s = [], seed
    for _ in range(n):
        s = (s*6364136223846793005+1442695040888963407) % 2**64
        out.append(low+(s >> 11) % (high-low))
    return out


# Model-free contract ----------------------------------------------------------------------------

def rule():
    from .positions import streams_for
    tokens = [1, 127, 128, 255, 256, 1023, 1024, 2047, 2048, 4095, 4096, 4097, 8191, 8192,
              32767, 32768, 49151, 49152, 131072, 204573, 524288]
    split = [(6601, 3), (130, 5), (2049, 2), (204573, 48)]
    return {
        'minimum': {m: MINIMUM[m] for m in MODES},
        'cap': {m: FROZEN[m]['cap'] for m in MODES},
        'streams': {m: [[t, streams_for(t, FROZEN[m]['cap'], MINIMUM[m])] for t in tokens] for m in MODES},
        'split': [[t, s, [(i+1)*t//s-i*t//s for i in range(s)]] for t, s in split],
    }


def int8_case():
    """Rows [row, head, 64]. Row 0 is zero; row 1 has scale 254, so every odd value is a tie in
    x*127/scale; row 2 holds the int32 extremes; row 3 is pseudo-random."""
    dim = 64
    rows = np.zeros((4, 2, dim), np.int64)
    ties = np.array([(2*j+1)*(1 if j % 2 else -1) for j in range(dim)])
    rows[1, 0] = np.clip(ties, -253, 253)
    rows[1, 0, 0] = 254
    rows[1, 1] = -rows[1, 0]
    rows[2, 0] = lcg(1, dim, -2**31+1, 2**31)
    rows[2, 0, 5] = 2**31-1
    rows[2, 1] = lcg(2, dim, -2**31+1, 2**31)
    rows[2, 1, 9] = -2**31+1
    rows[3] = np.array(lcg(3, 2*dim, -40000000, 40000000)).reshape(2, dim)
    x = i32(rows)
    scale = np.maximum(np.abs(x.astype(np.int64)).max(-1, keepdims=True), 1)
    levels = half_even(x.astype(np.int64)*127, scale)
    assert np.abs(levels).max() <= 127
    back = int8_rows(x)
    assert np.array_equal(back, half_even(levels*scale, 127))
    return {'x': x.tolist(), 'scale': scale[..., 0].tolist(), 'levels': levels.tolist(), 'readback': back.tolist(),
            'ties': int(((x.astype(np.int64)*127*2) % (2*scale) == scale).sum())}


def slot_of(tables, history, order):
    index, tag = tables.locate(history, order)
    slot = tables.slots[order].get(index)
    return {'order': order, 'index': index, 'tag': tag,
            'slot': None if slot is None else {'tag': slot[0], 'tokens': list(slot[1]), 'counts': list(slot[2])}}


def tables_case():
    """Scripted BoundedTables updates at the shipped layout: a tag replacement, way eviction,
    counter halving and an order-5 update. Each step lists (history, token, repeat)."""
    probe = BoundedTables()
    first = {}
    a = b = None
    for t in range(65536):
        index, tag = probe.locate((t,), 1)
        if index in first and first[index][1] != tag:
            a, b = first[index][0], t
            break
        first.setdefault(index, (t, tag))
    c, d = 300, 400
    assert len({probe.locate((x,), 1)[0] for x in (a, b, c, d)}) == 3  # a and b share one slot
    script = [
        ('tag replacement', [([a], 7, 3), ([a], 8, 1), ([b], 9, 1)], [([a], 7), ([b], 9)], [([a], 1)]),
        ('way eviction', [([c], 100+j, j % 3+1) for j in range(WAYS)]+[([c], 100+WAYS, 1), ([c], 101+WAYS, 1)],
         [([c], 100), ([c], 101), ([c], 100+WAYS), ([c], 101+WAYS)], [([c], 1)]),
        ('halving', [([d], 200, COUNT_LIMIT), ([d], 201, 3), ([d], 202, 1), ([d], 200, 1)],
         [([d], 200), ([d], 201), ([d], 202)], [([d], 1)]),
        ('all orders', [([1, 2, 3, 4, 5], 6, 2), ([2, 3, 4, 5, 6], 7, 1)],
         [([1, 2, 3, 4, 5], 6), ([9, 2, 3, 4, 5], 6)], [([1, 2, 3, 4, 5], i) for i in range(1, MAX_ORDER+1)]),
    ]
    tables = BoundedTables()
    steps = []
    for name, updates, probes, slots in script:
        before = None
        if name == 'halving':
            for history, token, repeat in updates[:3]:
                for _ in range(repeat):
                    tables.update(tuple(history), token)
            before = slot_of(tables, (d,), 1)
            run = updates[3:]
        else:
            run = updates
        for history, token, repeat in run:
            for _ in range(repeat):
                tables.update(tuple(history), token)
        steps.append({'name': name, 'updates': [list(u) for u in updates],
                      'predict': [[h, t, [list(r) for r in tables.predict(tuple(h), t)]] for h, t in probes],
                      'slots': [slot_of(tables, tuple(h), o) for h, o in slots],
                      **({'before_last': before} if before else {})})
    contexts = [(0,), (1,), (50367,), (65535,), (1, 2), (1, 2, 3), (1, 2, 3, 4), (1, 2, 3, 4, 5),
                (65535,)*5, (12345, 678, 9, 10111, 4242)]
    hashes = []
    for ctx in contexts:
        h = context_hash(ctx, len(ctx))
        hashes.append([list(ctx), h, h >> (32-SLOT_BITS), h & ((1 << TAG_BITS)-1)])
    return {'layout': {'slot_bits': SLOT_BITS, 'ways': WAYS, 'orders': ORDERS, 'max_order': MAX_ORDER,
                       'tag_bits': TAG_BITS, 'count_limit': COUNT_LIMIT},
            'context_hash': hashes, 'collision': [a, b], 'script': steps}


def contract():
    return {'rule': rule(), 'int8': int8_case(), 'tables': tables_case()}


# Mixer replay from the stored observations -------------------------------------------------------

def encode(intervals):
    """reference.coder.encode, from coded intervals instead of frequency rows."""
    lo, hi, pending = 0, END, 0
    bits = bytearray()
    for a, b in intervals:
        lo, hi = _interval(lo, hi, a, b)
        while (off := _offset(lo, hi)) is not None:
            if off == QUARTER:
                pending += 1
            else:
                bits.append(int(off == HALF))
                bits.extend([int(off != HALF)]*pending)
                pending = 0
            lo, hi = 2*(lo-off), 2*(hi-off)+1
    if lo or pending:
        bits.append(1)
    bits.extend([0]*(-len(bits) % 8))
    data = bytes(sum(bits[i+j] << (7-j) for j in range(8)) for i in range(0, len(bits), 8))
    return data.rstrip(b'\0') or b'\0'


def upload_bytes(tables, history):
    """Content of one lane's sparse upload, serialised for the digest only: u16 orders present,
    then per order u16 order, u16 n and n x (u16 token, u16 count). The port may lay it out
    differently; the content must match."""
    out = []
    for i in range(1, MAX_ORDER+1):
        if i > len(history):
            break
        index, tag = tables.locate(history, i)
        slot = tables.slots[i].get(index)
        if slot is not None and slot[0] == tag:
            out.append((i, list(slot[1]), list(slot[2])))
    flat = [len(out)]
    for order, tokens, counts in out:
        flat += [order, len(tokens)]+[v for pair in zip(tokens, counts) for v in pair]
    return np.array(flat, '<u2').tobytes(), out


def mixer(obs, counts, vocab):
    """The 'combined' path of measure_shared, recording what the port must reproduce."""
    mass = TOTAL-vocab
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).tolist()
    tables, mix = BoundedTables(), SharedMixer(mass)
    history = [() for _ in counts]
    intervals = [[] for _ in counts]
    deltas, explicit = [], []
    upload, widest = hashlib.sha256(), 0
    for t in range(max(counts)):
        live = [s for s in range(len(counts)) if t < counts[s]]
        steps = []
        size = 0
        for s in live:
            token, x, y, z, p, q, r = map(int, obs[starts[s]+t])
            lo, hi = p*mass//r, (p+q)*mass//r
            blob, payload = upload_bytes(tables, history[s])
            upload.update(blob)
            size += len(blob)
            rows = tables.predict(history[s], token)
            a, b, _, d = mix.predict(lo, hi, 0., rows)
            coded = (a+token, b+token+1)
            assert 0 <= coded[0] < coded[1] <= TOTAL
            intervals[s].append(coded)
            steps.append((s, token, d))
            if t < EXPLICIT:
                explicit.append({'step': t, 'stream': s, 'token': token, 'biased': [lo, hi],
                                 'upload': [[o, tk, ct] for o, tk, ct in payload],
                                 'rows': [list(row) for row in rows], 'deltas': [list(x) for x in d],
                                 'interval': list(coded)})
        widest = max(widest, size)
        # Barrier: every live stream updates the shared state in stream order.
        for s, token, d in steps:
            mix.update(d)
            deltas.extend(d)
            tables.update(history[s], token)
            history[s] = (*history[s][-4:], token)
    payloads = [encode(v) for v in intervals]
    return {
        'intervals': [digest(i64(v)) for v in intervals],
        'deltas': digest(i64(deltas)),
        'state': [list(r) for r in mix.state[:ORDERS]],
        'upload': {'digest': upload.hexdigest()[:16], 'widest_step_bytes': widest},
        'payloads': [{'bytes': len(p), 'digest': hashlib.sha256(p).hexdigest()[:16], 'head': p[:16].hex()}
                     for p in payloads],
        'explicit': explicit,
    }, intervals


# Model traces (needs .models) --------------------------------------------------------------------

def model_trace(mode, dump=None):
    from . import positions
    from .probe import load
    from .sweep import INPUTS, input_path
    cfg = FROZEN[mode]
    raw = input_path(SOURCE).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INPUTS[SOURCE]
    model, bpe, prefix = load(mode, 2*WINDOW)
    ids = bpe.encode(positions.prefix_text(raw, SOURCE_BYTES))[:TOKENS]
    assert len(ids) == TOKENS
    parts = [ids[i*TOKENS//STREAMS:(i+1)*TOKENS//STREAMS] for i in range(STREAMS)]
    model.pins, model.rolling, model.kv8 = PINS, True, cfg['kv8']
    vocab = len(model.output[0])

    owners = []  # (rows dict, stream); held so identity checks stay exact
    layers = [{} for _ in range(STREAMS)]
    logits_h = [hashlib.sha256() for _ in range(STREAMS)]
    rebase = {}
    saved = {} if dump else None
    original = model.logits

    def kv(rows):
        return {'layers': [digest(i32(rows[i][0]), i32(rows[i][1]), i64(rows[i][2])) for i in sorted(rows)],
                'positions': len(rows[0][2]), 'first': rows[0][2][:PINS+2].tolist(),
                'last': rows[0][2][-2:].tolist()}

    def logits(tokens, trace=None):
        owner = next((s for r, s in owners if r is model.rows), None)
        if owner is None:
            owner = len(owners) % STREAMS  # new caches appear in stream order
            owners.append((model.rows, owner))
        start = model.position
        trace = {}
        out = original(tokens, trace=trace)
        for name, x in trace.items():
            layers[owner].setdefault(name, hashlib.sha256()).update(i32(x).tobytes())
            if saved is not None:
                saved.setdefault(f's{owner}.{name}', []).append(i32(x))
        logits_h[owner].update(i32(out).tobytes())
        if not cfg['restart'] and owner == 0 and start == 2*WINDOW:
            rebase.update(after_block_at=start, **kv(model.rows))
        return out

    biases = hashlib.sha256()
    final_bias = []
    lockstep = positions.lockstep

    def tracked(x, targets, bias, lut, rate, group):
        out = lockstep(x, targets, bias, lut, rate, group)
        biases.update(i32(bias).tobytes())
        final_bias[:] = [bias]
        return out

    model.logits = logits
    positions.lockstep = tracked
    try:
        a = SimpleNamespace(window=WINDOW, restart=cfg['restart'])
        stats, losses, adjusted = positions.score_shared(a, model, prefix, parts, vocab, lambda n: None)
    finally:
        positions.lockstep = lockstep
        del model.logits
    obs = np.concatenate(stats)
    assert np.array_equal(obs[:, 0], ids)
    counts = [len(p) for p in parts]
    ends = {}
    for rows, s in owners:
        ends[s] = rows  # the last cache each stream used
    if dump:
        dump = Path(dump)
        dump.mkdir(parents=True, exist_ok=True)
        np.savez(dump/f'{mode}.npz', obs=obs, bias=final_bias[0],
                 **{k: np.concatenate(v) for k, v in saved.items()})
    lut = model.lut
    record = {
        'mode': mode, 'window': WINDOW, 'pins': PINS, 'kv8': cfg['kv8'], 'restart': cfg['restart'],
        'rate': positions.RATE, 'source': {'input': SOURCE, 'sha256': INPUTS[SOURCE], 'bytes': SOURCE_BYTES},
        'vocab': vocab, 'prefix': list(map(int, prefix)), 'tokens': TOKENS, 'counts': counts,
        'ids': digest(i32(ids)),
        'rope': {'rows': 2*WINDOW, 'cos': digest(i32(lut['cos'][:2*WINDOW])),
                 'sin': digest(i32(lut['sin'][:2*WINDOW]))},
        'layers': [[layers[s][k].hexdigest()[:16] for k in sorted(layers[s])] for s in range(STREAMS)],
        'logits': [h.hexdigest()[:16] for h in logits_h],
        'kv_rebase': rebase or None,
        'kv_end': [kv(ends[s]) for s in range(STREAMS)],
        'bias': {'chain': biases.hexdigest()[:16], 'final': digest(i32(final_bias[0]))},
        'obs': [digest(i64(obs[sum(counts[:s]):sum(counts[:s+1])])) for s in range(STREAMS)],
    }
    data = dict(vocab=vocab, mixed=False, obs=obs, counts=np.array(counts),
                ideal=np.concatenate(losses), adjusted=np.concatenate(adjusted))
    return record, data


# Fixture I/O --------------------------------------------------------------------------------------

def dumps(obj):
    return json.dumps(obj, indent=1, sort_keys=True)+'\n'


def obs_bytes(obs):
    return i64(obs).tobytes()


def load_obs(mode):
    meta = json.loads((OUT/f'{mode}.json').read_text())
    obs = np.frombuffer(gzip.decompress((OUT/f'{mode}.obs.gz').read_bytes()), '<i8').reshape(-1, 7)
    return obs, meta['model']['counts'], meta['model']['vocab'], meta


def write_or_check(path, text, update, problems):
    if update:
        path.write_bytes(gzip.compress(text, mtime=0) if path.suffix == '.gz' else text.encode())
        return
    old = path.read_bytes()
    old = gzip.decompress(old) if path.suffix == '.gz' else old.decode()
    if old != text:
        problems.append(str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--update', action='store_true')
    ap.add_argument('--skip-model', action='store_true')
    ap.add_argument('--dump')
    ap.add_argument('--mode', choices=MODES, action='append')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    problems = []
    write_or_check(OUT/'contract.json', dumps(contract()), a.update, problems)
    for mode in a.mode or MODES:
        if a.skip_model:
            obs, counts, vocab, meta = load_obs(mode)
            record = meta['model']
        else:
            record, data = model_trace(mode, a.dump)
            obs, counts, vocab = data['obs'], record['counts'], record['vocab']
            # The recorded intervals must be the ones every V4 measurement used.
            trace = []
            measure_shared(data, trace=trace, tables=BoundedTables())
            write_or_check(OUT/f'{mode}.obs.gz', obs_bytes(obs), a.update, problems)
        mixed, intervals = mixer(obs, counts, vocab)
        if not a.skip_model:
            reference = [[] for _ in counts]
            for _, s, iv in trace:
                reference[s].append(tuple(iv))
            assert reference == intervals, f'{mode}: mixer replay differs from measure_shared'
        check = sparse.replay(dict(vocab=vocab, obs=obs, counts=np.array(counts)))
        assert check['mismatches'] == 0, f'{mode}: sparse upload replay mismatches'
        write_or_check(OUT/f'{mode}.json', dumps({'model': record, 'mixer': mixed}), a.update, problems)
        print(mode, 'payload bytes', [p['bytes'] for p in mixed['payloads']], flush=True)
    if problems:
        raise SystemExit('reference drift: '+', '.join(problems))
    print('updated' if a.update else 'all golden traces match')


if __name__ == '__main__':
    main()
