"""Bounded-position runs on byte prefixes. One configuration per call.

python -m benchmark.v4.positions --mode max --input alice29.txt --window 1024 --streams 1
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from .probe import load
from .sweep import ROOT, INPUTS, RATE, input_path, observations, loss
from .mix import measure
from .report import estimate
from .ngram import SLOT_BITS, WAYS
LAYOUT = f'{SLOT_BITS}x{WAYS}'  # recorded with every bounded-table result
from .shared import lockstep, measure_shared, BoundedTables

LIMIT = 131072
MIN_TOKENS = 4096  # default minimum tokens per stream for --streams 0

def prefix_text(raw, limit):
    data = raw[:limit] if limit else raw
    # A prefix may end inside a UTF-8 sequence; drop at most three bytes.
    for cut in range(4):
        try:
            return data[:len(data)-cut].decode()
        except UnicodeDecodeError:
            continue
    raise ValueError('not UTF-8')

def name_of(a):
    kind = 'roll' if a.rolling else 'abs'
    restart = f'-r{a.restart}' if a.restart else ''
    shared = '-shared' if a.shared else ''
    kv8 = '-kv8' if a.kv8 else ''
    tables = '-bounded' if a.tables == 'bounded' else ''
    streams = a.streams or f'auto{a.cap}' + (f'm{a.per_stream}' if a.per_stream != MIN_TOKENS else '')
    return f'{a.mode}-{a.input}-{a.limit}-w{a.window}-s{streams}-p{a.pins}-{kind}{restart}{shared}{kv8}{tables}'

def streams_for(tokens, cap, per_stream=MIN_TOKENS):
    """The stream rule: at least per_stream tokens per stream, 1..cap streams."""
    return max(1, min(cap, tokens//per_stream))

def score_streams(a, model, prefix, parts, vocab, report):
    """Each stream in turn with its own bias, resetting KV every a.restart tokens."""
    stats, losses, adjusted = [], [], []
    span = a.restart or max(map(len, parts))
    for part in parts:
        bias = np.zeros(vocab, np.int32)
        for r in range(0, len(part), span):
            piece = part[r:r+span]
            model.reset(a.window)
            inputs = [0, *prefix, *piece[:-1]]
            for i in range(0, len(inputs), 256):
                logits = model.logits(inputs[i:i+256])
                skip = max(0, len(prefix)-i)
                j = max(i-len(prefix), 0)
                targets = piece[j:j+len(logits)-skip]
                rec, ideal, biased = observations(logits[skip:], targets, bias, model.lut, True)
                stats.append(rec)
                losses.append(ideal)
                adjusted.append(biased)
                report(len(targets))
    return stats, losses, adjusted

def score_shared(a, model, prefix, parts, vocab, report):
    """Streams advance together 256 positions at a time, each with its own
    KV cache. The bias is shared in lockstep; see shared.py. With a restart
    period R every stream resets its KV at the same relative offsets, so the
    pieces run one after another and global step order is unchanged."""
    bias = np.zeros(vocab, np.int32)
    stats = [[] for _ in parts]
    losses = [[] for _ in parts]
    adjusted = [[] for _ in parts]
    span = a.restart or max(map(len, parts))
    for p in range(0, max(map(len, parts)), span):
        pieces = [part[p:p+span] for part in parts]
        score_pieces(a, model, prefix, pieces, bias, report, stats, losses, adjusted)
    return ([np.concatenate(v) for v in stats], [np.concatenate(v) for v in losses],
            [np.concatenate(v) for v in adjusted])

def score_pieces(a, model, prefix, parts, bias, report, stats, losses, adjusted):
    caches = []
    for _ in parts:
        model.reset(a.window)
        model.rows = {}
        caches.append([model.rows, 0])
    # A finished stream has no inputs, so it never joins a group.
    inputs = [[0, *prefix, *part[:-1]] if part else [] for part in parts]
    for i in range(0, max(map(len, inputs)), 256):
        skip = max(0, len(prefix)-i)
        j = max(i-len(prefix), 0)
        block, targets = [], []
        for s, part in enumerate(parts):
            if i >= len(inputs[s]):
                block.append(None)
                targets.append([])
                continue
            model.rows, model.position = caches[s]
            logits = model.logits(inputs[s][i:i+256])[skip:]
            caches[s] = [model.rows, model.position]
            targets.append(part[j:j+len(logits)])
            rec, ideal, _ = observations(logits, targets[s], bias, model.lut, False)
            stats[s].append(rec)
            losses[s].append(ideal)
            block.append(logits)
            report(len(targets[s]))
        # Step-major rows: one group per step holding every live stream.
        steps = max(map(len, targets))
        order = [(r, s) for r in range(steps) for s in range(len(parts)) if r < len(targets[s])]
        x = np.stack([block[s][r] for r, s in order])
        block = None
        goal = np.array([targets[s][r] for r, s in order], np.int32)
        out = np.empty((len(order), 3), np.int64)
        live = [sum(r < len(t) for t in targets) for r in range(steps)]
        start = r = 0
        while r < steps:
            # Consecutive steps with the same number of live streams form one call.
            end_step = r
            while end_step < steps and live[end_step] == live[r]:
                end_step += 1
            seg = slice(start, start+(end_step-r)*live[r])
            xs = np.ascontiguousarray(x[seg])
            out[seg] = lockstep(xs, np.ascontiguousarray(goal[seg]), bias, model.lut, RATE, live[r])
            x[seg] = xs
            start, r = seg.stop, end_step
        for s in range(len(parts)):
            rows = [k for k, (r, t) in enumerate(order) if t == s]
            if rows:
                stats[s][-1][:, 4:7] = out[rows]
                adjusted[s].append(loss(x[rows], np.array(targets[s], np.int32)))

def run(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dest = out/(name_of(a)+'.json')
    if dest.exists():
        print('exists', dest.name)
        return json.loads(dest.read_text())
    raw = input_path(a.input).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == INPUTS[a.input]
    text = prefix_text(raw, a.limit)
    size = len(text.encode())
    # Tokens never outnumber bytes, so absolute positions fit size+2048 rows.
    assert a.tables == 'exact' or a.shared, '--tables bounded needs --shared'
    model, bpe, prefix = load(a.mode, 2*a.window if a.rolling else size+2048)
    ids = bpe.encode(text)
    assert bpe.decode(ids) == text
    streams = a.streams or streams_for(len(ids), a.cap, a.per_stream)
    parts = [ids[i*len(ids)//streams:(i+1)*len(ids)//streams] for i in range(streams)]
    model.pins = a.pins
    model.rolling = a.rolling
    model.kv8 = a.kv8
    vocab = len(model.output[0])
    start = last = time.monotonic()
    done = 0
    def report(n):
        nonlocal done, last
        done += n
        if time.monotonic()-last > 60:
            last = time.monotonic()
            print(dest.stem, done, '/', len(ids), round(done/(last-start), 1), 'tok/s', flush=True)
    score = score_shared if a.shared else score_streams
    stats, losses, adjusted = score(a, model, prefix, parts, vocab, report)
    elapsed = time.monotonic()-start
    obs = np.concatenate(stats)
    assert np.array_equal(obs[:, 0], ids)
    counts = np.array(list(map(len, parts)))
    data = dict(vocab=vocab, mixed=False, obs=obs, counts=counts,
                ideal=np.concatenate(losses), adjusted=np.concatenate(adjusted))
    np.savez_compressed(dest.with_suffix('.npz'), **data)
    if a.tables == 'bounded':
        rows = measure_shared(data, tables=BoundedTables(SLOT_BITS, WAYS))
    else:
        rows = measure_shared(data) if a.shared else measure(data)
    cal = json.loads((Path(__file__).parent/'calibration.json').read_text())
    result = dict(mode=a.mode, input=a.input, sha256=INPUTS[a.input], limit=a.limit, bytes=size,
                  tokens=len(ids), window=a.window, streams=streams, pins=a.pins, rolling=a.rolling,
                  restart=a.restart, shared=a.shared, kv8=a.kv8, tables=a.tables, auto=not a.streams,
                  per_stream=a.per_stream if not a.streams else None,
                  tokens_per_stream=len(ids)/streams,
                  rate=RATE, elapsed=round(elapsed, 1),
                  m5_seconds=round(estimate(cal, a.mode, a.window, streams, counts.tolist(), kv8=a.kv8,
                                            restart=a.restart), 1),
                  ngram=LAYOUT if a.tables == 'bounded' else None,
                  bpb={k: {m: v[m]/size for m in v} for k, v in rows.items()},
                  bytes_cdf={k: v['cdf']/8 for k, v in rows.items()})
    tmp = dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(dest)
    print('done', dest.stem, {k: round(v['cdf'], 6) for k, v in result['bpb'].items()},
          round(elapsed, 1), 's', flush=True)
    return result

def rescore(path):
    """Re-measure a saved bounded-table run with the current ngram.py layout (no inference)."""
    path = Path(path)
    r = json.loads(path.read_text())
    if r.get('tables') != 'bounded' or r.get('ngram') == LAYOUT:
        return False
    with np.load(path.with_suffix('.npz')) as f:
        data = {k: f[k] for k in f.files}
    rows = measure_shared(data, tables=BoundedTables(SLOT_BITS, WAYS))
    r.update(ngram=LAYOUT, bpb={k: {m: v[m]/r['bytes'] for m in v} for k, v in rows.items()},
             bytes_cdf={k: v['cdf']/8 for k, v in rows.items()})
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(r, indent=1))
    tmp.replace(path)
    return True

def parser():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['fast', 'balanced', 'max'])
    p.add_argument('--input', required=True, choices=sorted(INPUTS))
    p.add_argument('--window', type=int, required=True, choices=[512, 1024, 2048])
    p.add_argument('--streams', type=int, default=1, help='0: tokens // 4096, at least 1, at most --cap')
    p.add_argument('--cap', type=int, default=32, help='stream cap for --streams 0')
    p.add_argument('--per-stream', type=int, default=MIN_TOKENS, help='minimum tokens per stream for --streams 0')
    p.add_argument('--pins', type=int, default=4, choices=[0, 4])
    p.add_argument('--absolute', dest='rolling', action='store_false')
    p.add_argument('--restart', type=int, default=0, help='reset the neural state every N tokens')
    p.add_argument('--shared', action='store_true', help='share n-gram counts, mixer and bias in lockstep')
    p.add_argument('--kv8', action='store_true', help='store K and V as int8 with a per-head integer scale')
    p.add_argument('--tables', default='exact', choices=['exact', 'bounded'],
                   help='bounded: the fixed-size hashed n-gram tables a decoder allocates (needs --shared)')
    p.add_argument('--limit', type=int, default=LIMIT, help='leading bytes; 0 for the whole file')
    p.add_argument('--out', default=str(ROOT/'positions'))
    p.add_argument('--print-name', action='store_true', help='print the result name and exit')
    return p

if __name__ == '__main__':
    args = parser().parse_args()
    if args.print_name:
        print(name_of(args))
    else:
        run(args)
