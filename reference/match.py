"""R1. Causal per-stream dictionary and integer CDF interpolation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from .fixed import TOTAL


class Matcher:
    def __init__(self):
        self.history = []
        self.tables = [{}, {}, {}]
        self.pending = [None]*3
        self.hits = [0]*3
        self.tries = [0]*3

    def step(self, token):
        if not self.history:
            self.history.append(token)  # BOS is not an observed symbol
            return 0, 0, 0
        h = self.history
        h.append(token)
        pos = len(h)-1
        best = (0, 0, 0)
        for j, k in enumerate((4, 8, 16)):
            if self.pending[j] is not None:
                self.tries[j] += 1
                self.hits[j] += int(self.pending[j] == token)
                self.pending[j] = None
            if pos < k:
                continue
            key = tuple(h[-k:])
            end = self.tables[j].get(key)
            self.tables[j][key] = pos
            if end is None:
                continue
            length = k
            while length < min(32, end) and h[end-length] == h[pos-length]:
                length += 1
            guess = self.pending[j] = h[end+1]
            weight = (255 if length >= 32 else 252 if length >= 16 else
                      236 if length >= 8 else 192 if length >= 6 else
                      96 if length >= 5 else 16)
            if self.tries[j] >= 2 and self.hits[j]*4 < self.tries[j]*3:
                weight >>= 2
            best = guess, weight, length
        return best


def mix(row, guess, weight):
    if not weight:
        return row
    # All intermediate products fit u32, even with ~50k vocabulary entries.
    edges = np.cumsum(row.astype(np.int64)-1)*(256-weight) >> 8
    out = 1+np.diff(edges, prepend=0)
    out[guess] += TOTAL-len(row)-edges[-1]
    return out.astype(np.uint32)


def golden():
    from .prepare import shipped
    from .coder import encode, decode
    result = {}
    for mode in ('fast','max','balanced'):
        model, _ = shipped(mode)
        ids = [7,23,0,400,5]*8 + [1,7,23,0,400,9,7,23,0,400,5]
        tokens = [0]+ids[:-1]
        rows = model.forward(tokens)
        matcher = Matcher()
        trace = [matcher.step(token) for token in tokens]
        mixed = np.stack([mix(row,g,w) for row,(g,w,_) in zip(rows,trace)])
        assert (mixed.sum(axis=1) == TOTAL).all() and mixed.min() >= 1
        data = encode(ids,mixed)
        assert decode(data,mixed) == ids
        result[mode] = dict(ids=ids, trace=[list(t) for t in trace], hits=matcher.hits,
                            tries=matcher.tries, payload=data.hex(),
                            fingerprint=hashlib.sha256(mixed.astype('<u4').tobytes()).hexdigest())
    return result


if __name__ == '__main__':
    print(json.dumps(golden(),separators=(',',':')))
