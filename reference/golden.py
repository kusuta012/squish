"""Export versioned integer tensors and verify the independent test fixtures."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .bpe import BPE
from .coder import encode
from .model import Model
from .prepare import HASHES, FAST_HASHES, BALANCED_HASHES, source, quantize, tables

PROMPT = 'Rain on glass. 🌊'
FIXTURES = Path('golden')


def write_or_check(path, data, update):
    if update:
        path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == '.gz' else data)
    expected = path.read_bytes()
    if path.suffix == '.gz':
        expected = gzip.decompress(expected)
    if data != expected:
        raise ValueError(f'Reference drift in {path}')


def generate(mode, update=False, output=None):
    root = Path('.models')/mode
    fast, balanced = mode == 'fast', mode == 'balanced'
    hashes = FAST_HASHES if fast else BALANCED_HASHES if balanced else HASHES
    weights = {k:quantize(v) for k,v in source(root, hashes).items()}
    lut = tables(fast, balanced)

    tensors = {}
    buf = bytearray()

    def append(name, data):
        tensors[name] = {'offset':len(buf), 'shape':list(data.shape), 'dtype':data.dtype.str}
        buf.extend(data.tobytes())

    for name in sorted(weights):
        t = weights[name]
        if isinstance(t, tuple):
            append(name, t[0])
            append(name + '.scale', t[1])
        else:
            append(name,t)
    lut_start = len(buf)
    for name, t in lut.items():
        append(name,t)
    write_or_check(FIXTURES/f'{mode}.lut', bytes(buf[lut_start:]), update)
    tokenizer = (root/'tokenizer.json').read_bytes()
    digest = hashlib.sha256(buf)
    digest.update(tokenizer)
    model_id = digest.hexdigest()[:16]

    ids = BPE(root/'tokenizer.json').encode(PROMPT)
    trace = {}
    model = Model(weights, lut)
    freq = model.forward([0]+ids[:-1], trace=trace)
    payload = encode(ids, freq)
    if model.decode(payload,len(ids)) != ids:
        raise ValueError('Sequential decode failed')
    layers = np.stack(list(trace.values())).astype('<i4').tobytes()
    rows = freq.astype('<u4').tobytes()
    for ext, data in [('layers', layers), ('freq', rows)]:
        write_or_check(FIXTURES/f'{mode}.{ext}.gz', data, update)
    info = {
        'mode': mode, 'modelId': model_id,
        'modelSha256': hashlib.sha256(buf).hexdigest(),
        'bpeSha256': hashlib.sha256(tokenizer).hexdigest(),
        'text': PROMPT, 'ids': ids, 'payload': payload.hex(),
        'fingerprint': hashlib.sha256(rows).hexdigest(),
        'layers': len(trace), 'width': trace['layer_00'].shape[1], 'vocab': freq.shape[1],
    }
    if balanced:
        # 200 positions cross the 64-position window of the sliding layers.
        long = BPE(root/'tokenizer.json').encode(Path('benchmark/v3/heldout/letter.txt').read_text())[:199]
        rows = model.forward([0]+long).astype('<u4').tobytes()
        info['window'] = {'ids': long, 'fingerprint': hashlib.sha256(rows).hexdigest()}
    meta = (json.dumps(info,indent=2,ensure_ascii=False)+'\n').encode()
    write_or_check(FIXTURES/f'{mode}.json',meta,update)
    if output:
        dest = output/model_id
        dest.mkdir(exist_ok=True, parents=True)
        (dest/'model.bin').write_bytes(buf)
        (dest/'tokenizer.json').write_bytes(tokenizer)
        (dest/'manifest.json').write_text(json.dumps({**info,'tensors':tensors}))
    print(mode,model_id,len(buf),'bytes',info['fingerprint'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--update', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    for mode in ('max','fast','balanced'):
        generate(mode, args.update, args.output)
