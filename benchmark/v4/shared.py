"""Adaptation shared by lockstep streams.

At step t every stream predicts with the shared state as it stood after step
t-1; then the observed tokens update that state in stream order 0..S-1. A
decoder holding all streams can therefore rebuild every prediction of step t
before decoding any token of step t. N-gram contexts and coder states stay
per stream; count tables, mixer weights and the logit bias are shared.
"""
import ctypes as ct
from math import log2
import numpy as np
from reference.fixed import TOTAL
from reference.coder import _interval, _offset, END
from .probe import native, ptr, fixed
from .mix import Counts

if native:
    native.lockstep.argtypes = [ct.c_void_p]*5+[ct.c_int]*4
    native.lockstep.restype = None

def lockstep(x, targets, bias, lut, rate, group, lib=native):
    """Rows of x are step-major groups of `group` streams. Returns the biased
    intervals; x receives the biased logits and bias the final state."""
    out = np.empty((len(x), 3), np.int64)
    if lib:
        assert x.flags.c_contiguous and x.dtype == np.int32 and targets.dtype == np.int32
        lib.lockstep(ptr(x), ptr(targets), ptr(bias), ptr(lut['exp']), ptr(out), len(x), x.shape[1], rate, group)
        return out
    for g in range(0, len(x), group):
        rows = range(g, min(g+group, len(x)))
        weights = []
        for i in rows:
            x[i] = fixed.clip(x[i].astype(np.int64)+bias)
            w = fixed.exp_weights(x[i], lut)
            total = int(w.sum())
            out[i] = w[:targets[i]].sum(), w[targets[i]], total
            weights.append((w, total))
        for i, (w, total) in zip(rows, weights):
            threshold = (total//2+rate-1)//rate
            hit = (w >= threshold)
            hit[targets[i]] = True
            step = fixed.divide(w[hit].astype(np.int64)*rate, total)
            b = bias[hit].astype(np.int64)-step+np.where(np.flatnonzero(hit) == targets[i], rate, 0)
            bias[hit] = np.clip(b, -131072, 131072)
    return out

from .ngram import COUNT_LIMIT, FNV, MAX_ORDER, MIX1, MIX2, ORDERS, SEED, SLOT_BITS, TAG_BITS, WAYS

class Tables:
    """Shared continuation counts. Contexts come from each stream's history."""
    def __init__(self):
        self.tables = [{} for _ in range(ORDERS)]

    def predict(self, history, token):
        rows = []
        for i, table in enumerate(self.tables):
            if i > len(history):
                break
            hist = table.get(history[-i:] if i else ())
            if isinstance(hist, int):
                rows.append((i, int(hist < token), int(hist == token), 1))
            elif hist is not None:
                rows.append((i, hist.prefix(token), hist.bins.get(token, 0), hist.total))
        return rows

    def update(self, history, token):
        for i, table in enumerate(self.tables):
            if i > len(history):
                break
            key = history[-i:] if i else ()
            hist = table.get(key)
            if hist is None:
                table[key] = token
            elif isinstance(hist, int):
                table[key] = Counts(hist)
                table[key].add(token)
            else:
                hist.add(token)

M32 = 0xFFFFFFFF

def context_hash(tokens, order):
    """32-bit hash of an order-n context. The slot index uses the top bits
    and the tag the low 16, so they are independent for up to 16 index bits
    above the tag."""
    h = (order*SEED) & M32
    for t in tokens:
        h = ((h ^ t)*FNV) & M32
    h ^= h >> 15
    h = (h*MIX1) & M32
    h ^= h >> 12
    h = (h*MIX2) & M32
    return h ^ (h >> 15)

class BoundedTables:
    """Tables with the fixed memory a decoder can allocate. Order 0 is exact
    (one count per vocabulary entry). Orders 1-5 hash their context into
    2**bits slots per order. A slot holds a 16-bit tag and up to `ways`
    (token, count) entries whose counts stay below 65,536. A tag mismatch
    replaces the slot. A new token in a full slot replaces the entry with
    the smallest count (the first one on ties). Before a count would reach
    65,536 every count in the slot is halved, rounding up. With no
    collisions, evictions or halving this equals Tables exactly."""
    def __init__(self, bits=SLOT_BITS, ways=WAYS):
        self.bits, self.ways = bits, ways
        self.zero = None
        self.slots = [{} for _ in range(ORDERS)]

    def locate(self, history, i):
        h = context_hash(history[-i:], i)
        return h >> (32-self.bits), h & ((1 << TAG_BITS)-1)

    def predict(self, history, token):
        rows = []
        if self.zero is not None:
            hist = self.zero
            rows.append((0, hist.prefix(token), hist.bins.get(token, 0), hist.total))
        for i in range(1, MAX_ORDER+1):
            if i > len(history):
                break
            index, tag = self.locate(history, i)
            slot = self.slots[i].get(index)
            if slot is not None and slot[0] == tag:
                tokens, counts = slot[1], slot[2]
                rows.append((i, sum(c for t, c in zip(tokens, counts) if t < token),
                             sum(c for t, c in zip(tokens, counts) if t == token), sum(counts)))
        return rows

    def update(self, history, token):
        if self.zero is None:
            self.zero = Counts(token)
        else:
            self.zero.add(token)
        for i in range(1, MAX_ORDER+1):
            if i > len(history):
                break
            index, tag = self.locate(history, i)
            slot = self.slots[i].get(index)
            if slot is None or slot[0] != tag:
                self.slots[i][index] = [tag, [token], [1]]
                continue
            tokens, counts = slot[1], slot[2]
            if token in tokens:
                j = tokens.index(token)
                if counts[j] == COUNT_LIMIT:
                    counts[:] = [(c+1)//2 for c in counts]
                counts[j] += 1
            elif len(tokens) < self.ways:
                tokens.append(token)
                counts.append(1)
            else:
                j = counts.index(min(counts))
                tokens[j], counts[j] = token, 1

class MatchModel:
    """Cross-stream match model, in lockstep. One table maps a hash of the
    last 8 symbols of any stream to the position after them. A stream with
    a verified match (at least 8 equal symbols, checked backwards up to 32)
    predicts the symbol at its pointer. The prediction enters the mixer as
    one more row (index 6) with all of its mass on the guess, so the mixer
    learns its weight per match-length bucket like an n-gram order. Pointers
    only read symbols already decoded, and every update happens at the step
    barrier in stream order, so a decoder rebuilds the same predictions.
    Mirrors mixer/mixer.c exactly."""
    def __init__(self, bits=20, minimum=8):
        self.bits, self.minimum = bits, minimum
        self.table = {}

    def start(self, tokens, counts):
        self.tokens = tokens
        self.starts = np.concatenate(([0], np.cumsum(counts))).tolist()
        self.stream_of = np.repeat(np.arange(len(counts)), counts).tolist()
        self.done = [0]*len(counts)
        self.ptr = [0]*len(counts)
        self.length = [0]*len(counts)

    def ready(self, p):
        return p < len(self.tokens) and p-self.starts[self.stream_of[p]] < self.done[self.stream_of[p]]

    def predict(self, s):
        """(guess, length bucket 0-4) or None."""
        if not (self.length[s] and self.ready(self.ptr[s])):
            return None
        return int(self.tokens[self.ptr[s]]), min(4, (self.length[s]-self.minimum)//4)

    def row(self, guess, token):
        """Mixer row (index, left, count, total, slot) for the coded token."""
        g, bucket = guess
        return (6, int(g < token), int(g == token), 1, bucket)

    def key(self, end):
        h = 0x811C9DC5
        for t in self.tokens[end-self.minimum:end]:
            h = ((h ^ int(t))*0x01000193) & M32
        h ^= h >> 16
        h = (h*0x7FEB352D) & M32
        h ^= h >> 15
        return h >> (32-self.bits)

    def update(self, s, token):
        self.done[s] += 1
        if self.length[s] and self.ready(self.ptr[s]) and self.tokens[self.ptr[s]] == token:
            self.ptr[s] += 1
            self.length[s] += 1
        else:
            self.length[s] = 0
        here = self.starts[s]+self.done[s]
        if self.done[s] < self.minimum:
            return
        key = self.key(here)
        c = self.table.get(key, 0)
        self.table[key] = here+1
        if self.length[s] or not c:
            return
        c -= 1
        a, b, n = c, here, 0
        sa, sb = self.starts[self.stream_of[c-1]], self.starts[s]
        while n < 32 and a > sa and b > sb and self.tokens[a-1] == self.tokens[b-1]:
            a, b, n = a-1, b-1, n+1
        if n >= self.minimum:
            self.ptr[s], self.length[s] = c, n

class SharedMixer:
    """Mixer.apply split into a pure prediction and an ordered update."""
    def __init__(self, mass):
        # Rows 0-5 are n-gram orders; row 6 is the match model.
        self.state = [[32*(32 << i)]*5 for i in range(ORDERS)]+[[32*1024]*5]
        self.mass = mass

    def predict(self, low, high, ideal, rows):
        deltas = []
        for i, left, count, total, *slot in rows:
            slot = slot[0] if slot else min(4, total.bit_length()-1)
            score = self.state[i][slot]
            weight = min(3968, max(2, (score+16)//32))
            a, b = left*self.mass//total, (left+count)*self.mass//total
            model = (4096-weight)*(high-low+1)
            gram = weight*(b-a)
            deltas.append((i, slot, (gram*4096)//(model+gram)-weight))
            low = ((4096-weight)*low+weight*a)//4096
            high = ((4096-weight)*high+weight*b)//4096
            ideal = ((4096-weight)*ideal+weight*count/total)/4096
        return low, high, ideal, deltas

    def update(self, deltas):
        for i, slot, d in deltas:
            self.state[i][slot] = max(0, self.state[i][slot]+d)

def measure_shared(data, trace=None, tables=None, match=None):
    """Like mix.measure, with tables, mixers and bias shared across streams."""
    vocab = int(data['vocab'])
    mass = TOTAL-vocab
    obs, raw, biased = data['obs'], data['ideal'], data['adjusted']
    assert not data['mixed'] and len(biased)
    counts = data['counts'].tolist()
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).tolist()
    names = ['base', 'ngram', 'bias', 'combined']
    sums = {name: [0., 0., 0] for name in names}
    tables = Tables() if tables is None else tables
    mixers = {name: SharedMixer(mass) for name in ('ngram', 'combined')}
    history = [() for _ in counts]
    if match is not None:
        match.start(obs[:, 0].tolist(), counts)
    states = {(s, name): (0, END, 0) for s in range(len(counts)) for name in names}
    for t in range(max(counts)):
        live = [s for s in range(len(counts)) if t < counts[s]]
        steps = []
        for s in live:
            index = starts[s]+t
            token, x, y, z, p, q, r = map(int, obs[index])
            base = x*mass//z, (x+y)*mass//z, 2.**-float(raw[index])
            bias = p*mass//r, (p+q)*mass//r, 2.**-float(biased[index])
            rows = tables.predict(history[s], token)
            guess = match.predict(s) if match is not None else None
            coded = {}
            for name in names:
                a, b, prob = bias if name in ('bias', 'combined') else base
                if name in mixers:
                    use = rows+[match.row(guess, token)] if name == 'combined' and guess else rows
                    a, b, prob, deltas = mixers[name].predict(a, b, prob, use)
                    coded[name+'.deltas'] = deltas
                coded[name] = (a+token, b+token+1, prob)
            steps.append((s, token, coded))
        for s, token, coded in steps:
            if trace is not None:
                trace.append((t, s, coded['combined'][:2]))
            for name in names:
                a, b, prob = coded[name]
                assert 0 <= a < b <= TOTAL
                lo, hi, bits = states[s, name]
                lo, hi = _interval(lo, hi, a, b)
                while (sub := _offset(lo, hi)) is not None:
                    lo, hi = 2*(lo-sub), 2*(hi-sub)+1
                    bits += 1
                states[s, name] = (lo, hi, bits)
                sums[name][0] -= log2(prob)
                sums[name][1] += 24-log2(b-a)
        for s, token, coded in steps:
            for name in mixers:
                mixers[name].update(coded[name+'.deltas'])
            tables.update(history[s], token)
            history[s] = (*history[s][-4:], token)
            if match is not None:
                match.update(s, token)
    for (s, name), (lo, hi, bits) in states.items():
        sums[name][2] += bits+32-log2(hi-lo+1)
    return {name: dict(ideal=ideal, cdf=cdf, coded=coded) for name, (ideal, cdf, coded) in sums.items()}
