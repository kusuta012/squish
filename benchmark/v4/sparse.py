"""Sparse GPU mixing, checked against the reference.

The CPU keeps BoundedTables (benchmark/v4/ngram.py) for orders 1-5 and, per lane per step, uploads only the slot
contents of the lane's live contexts: (order, n, n x (u16 token, u16 count)). The GPU holds order 0
(a full-vocabulary count table, updated from decoded tokens in stream order) and the 7x5 mixer
state, and computes the mixed interval with integer ops only. This replays the 'combined' path of
measure_shared from the payload alone and compares every coded interval and every mixer delta with
the reference, recording the widest intermediate of each kind.

usage: python -m benchmark.v4.sparse NPZ [NPZ ...]   (positions.py traces of --shared --tables bounded runs)
"""
import sys
from collections import defaultdict
import numpy as np
from reference.fixed import TOTAL
from .ngram import MAX_ORDER, ORDERS, SLOT_BITS, WAYS
from .shared import BoundedTables, SharedMixer

widest = defaultdict(int)


def w(name, x):
    assert 0 <= x < 1 << 64, (name, x)
    widest[name] = max(widest[name], x.bit_length())
    return x


def gpu_rows(payload, zero, ztotal, token):
    """Rows rebuilt on the GPU: order 0 from its own table, orders 1-5 from the upload."""
    rows = []
    if ztotal:
        # Fenwick prefix over the vocabulary in WGSL; a direct sum here.
        rows.append((0, w('zero.prefix', int(zero[:token].sum())), int(zero[token]), w('zero.total', ztotal)))
    for order, tokens, counts in payload:
        left = sum(c for t, c in zip(tokens, counts) if t < token)
        count = sum(c for t, c in zip(tokens, counts) if t == token)
        rows.append((order, left, count, w('slot.total', sum(counts))))
    return rows


def gpu_mix(state, mass, low, high, rows):
    """SharedMixer.predict without the float 'ideal' track; every product checked for width."""
    deltas = []
    for i, left, count, total in rows:
        slot = min(4, total.bit_length()-1)
        weight = min(3968, max(2, (state[i][slot]+16)//32))
        a = w('left*mass', left*mass)//total
        b = w('(left+count)*mass', (left+count)*mass)//total
        model = w('model', (4096-weight)*(high-low+1))
        gram = w('gram', weight*(b-a))
        deltas.append((i, slot, w('gram*4096', gram*4096)//w('model+gram', model+gram)-weight))
        low = w('mix.low', (4096-weight)*low+weight*a)//4096
        high = w('mix.high', (4096-weight)*high+weight*b)//4096
    return low, high, deltas


def replay(data, bits=SLOT_BITS, ways=WAYS):
    """Replay one trace both ways; returns symbols, mismatches and upload sizes per step."""
    vocab = int(data['vocab'])
    mass = TOTAL-vocab
    obs = data['obs']
    counts = data['counts'].tolist()
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).tolist()
    ref_tables, ref_mixer = BoundedTables(bits, ways), SharedMixer(mass)
    cpu_tables = BoundedTables(bits, ways)  # the CPU side: orders 1-5 only are read from it
    zero, ztotal = np.zeros(65536, np.int64), 0
    state = [list(r) for r in ref_mixer.state[:ORDERS]]
    history = [() for _ in counts]
    steps = mismatches = 0
    sizes = []
    for t in range(max(counts)):
        live = [s for s in range(len(counts)) if t < counts[s]]
        step_bytes = 0
        done = []
        for s in live:
            token, x, y, z, p, q, r = map(int, obs[starts[s]+t])
            lo, hi = p*mass//r, (p+q)*mass//r
            # Reference.
            rows = ref_tables.predict(history[s], token)
            ra, rb, _, rdeltas = ref_mixer.predict(lo, hi, 0., rows)
            # CPU builds the upload for this lane; the GPU mixes from it.
            payload = []
            for i in range(1, MAX_ORDER+1):
                if i > len(history[s]):
                    break
                index, tag = cpu_tables.locate(history[s], i)
                slot = cpu_tables.slots[i].get(index)
                if slot is not None and slot[0] == tag:
                    payload.append((i, list(slot[1]), list(slot[2])))
            step_bytes += 4+sum(4+4*len(tk) for _, tk, _ in payload)
            ga, gb, gdeltas = gpu_mix(state, mass, lo, hi, gpu_rows(payload, zero, ztotal, token))
            steps += 1
            if (ga, gb) != (ra, rb) or gdeltas != rdeltas:
                mismatches += 1
            done.append((s, token, rdeltas, gdeltas))
        sizes.append(step_bytes)
        # Barrier: updates in stream order 0..S-1 on both sides.
        for s, token, rdeltas, gdeltas in done:
            ref_mixer.update(rdeltas)
            for i, slot, d in gdeltas:
                state[i][slot] = max(0, state[i][slot]+d)
            ref_tables.update(history[s], token)
            cpu_tables.update(history[s], token)
            zero[token] += 1
            ztotal += 1
            history[s] = (history[s]+(token,))[-5:]
    return dict(streams=len(counts), symbols=steps, mismatches=mismatches, upload_max=max(sizes),
                upload_mean=float(np.mean(sizes)))


def main():
    bad = 0
    for path in sys.argv[1:]:
        r = replay(np.load(path))
        bad += r['mismatches']
        print(f"{path.split('/')[-1]}: S={r['streams']} symbols={r['symbols']} mismatches={r['mismatches']} "
              f"upload/step max={r['upload_max']} B mean={r['upload_mean']:.0f} B", flush=True)
    print('widest intermediates (bits):', dict(sorted(widest.items())))
    print('total mismatches:', bad)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
