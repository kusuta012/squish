"""R2 warm chunk starts. Each chunk is coded after [BOS, *prefix].

The prefix only extends the language model's context. The R1 match model
still sees [BOS, *chunk], so its positions are chunk-relative.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

from .fixed import TOTAL
from .match import Matcher, mix

REGISTRY = Path(__file__).parent.parent/'golden/registry.json'


def registry():
    return json.loads(REGISTRY.read_text())


def rows(model, prefix, part, mixed=False, cache=None):
    """Frequency rows for every token of part. cache may hold the prefix KV."""
    if cache is not None and prefix:
        if not cache:
            model.forward([0, *prefix[:-1]], cache=cache)
        state = {i: kv for i, kv in cache.items()}
        freq = model.forward([prefix[-1], *part[:-1]], cache=state)
    else:
        freq = model.forward([0, *prefix, *part[:-1]])[len(prefix):]
    if not mixed:
        return freq
    matcher = Matcher()
    trace = [matcher.step(t) for t in [0, *part[:-1]]]
    return np.stack([mix(r, g, w) for r, (g, w, _) in zip(freq, trace)])


def golden():
    from .prepare import shipped
    from .coder import encode, decode
    result = {}
    for entry in registry():
        if not entry['prefix']:
            continue
        mode = entry['mode']
        model, bpe = shipped(mode)
        prefix = entry['prefix']
        assert bpe.encode(entry['text']) == prefix
        ids = bpe.encode('Rain on glass. 🌊 '*4 + 'Rain on glass, again.')
        cases = {}
        for mixed in (False, True):
            freq = rows(model, prefix, ids, mixed)
            assert (freq == rows(model, prefix, ids, mixed, {})).all()
            assert (freq.sum(1) == TOTAL).all() and freq.min() >= 1
            data = encode(ids, freq)
            assert decode(data, freq) == ids
            cases['mixed' if mixed else 'plain'] = dict(
                payload=data.hex(), fingerprint=hashlib.sha256(freq.astype('<u4').tobytes()).hexdigest())
        result[str(entry['index'])] = dict(mode=mode, prefix=prefix, ids=ids, **cases)
    return result


if __name__ == '__main__':
    print(json.dumps(golden(), separators=(',', ':')))
