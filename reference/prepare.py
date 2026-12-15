"""Offline conversion only. Float values never enter the integer decoder."""
import hashlib
import math
import json
import os
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from .fixed import Q, WEIGHT

REVISION = '93efa2f097d58c2a74874c7e644dbc9b0cee75a2'
BASE = f'https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{REVISION}/'
BPE_SHA256 = '9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c'
HASHES = {
    'model.safetensors': '80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1',
    'tokenizer.json': BPE_SHA256,
    'config.json': '1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843',
}


FAST_REV = 'cf967c0a9a04383db6f7b1108d86b2962634b4ac'
FAST_BASE = f'https://huggingface.co/EleutherAI/pythia-14m/resolve/{FAST_REV}/'
FAST_BPE_SHA256 = '870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2'
FAST_HASHES = {
    'model.safetensors': '116a02532db461f91386a5b20f942ff2c8d4de7341e21b55caafc3d7b25f49a1',
    'tokenizer.json': FAST_BPE_SHA256,
    'config.json': 'f97f966a66c444890ed461fff2a51eefb15d74303df05b948124719f199b0b17',
}


# Balanced: Ettin-32M decoder (MIT). Only a PyTorch zip exists;
# load_torch reads tensors without running pickled code.
BALANCED_REV = 'a6ba5b89e2d8a5b71c819ac6c47ba81423019d3e'
BALANCED_BASE = f'https://huggingface.co/jhu-clsp/ettin-decoder-32m/resolve/{BALANCED_REV}/'
BALANCED_HASHES = {
    'pytorch_model.bin': '290c3336d0662eb9d99d8495af4dd0c6f0158f355ac356b5d0fcdc2d3c86e6db',
    'tokenizer.json': '9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1',
    # The derived tokenizer.json written by balanced_tokenizer.
    'squish': '083ce3a50a2b7cd14ee3ea3b20d7ff8b2379397ecb349a7fd7ccba1f3e3ce58e',
}


# Squish starts every chunk with token 0. Ettin was trained to start with
# [CLS] (50281), so Balanced swaps the two ids in the embedding, the output
# bias and the tokenizer: a relabeling that leaves the model unchanged.
SWAP = (0, 50281)


def balanced_tokenizer(root):
    """Derive tokenizer.json from the pinned upstream file."""
    data = json.loads((root/'upstream/tokenizer.json').read_text())
    a, b = SWAP
    relabel = lambda i: b if i == a else a if i == b else i
    # Upstream repeats its added whitespace tokens as raw vocab strings,
    # outside the byte-level alphabet. They stay available as added tokens.
    from .bpe import BYTE
    data['model']['vocab'] = {k: relabel(i) for k, i in data['model']['vocab'].items() if all(c in BYTE for c in k)}
    for token in data['added_tokens']:
        token['id'] = relabel(token['id'])
    data['post_processor'] = None
    (root/'tokenizer.json').write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')) + '\n')


def verify(path, digest):
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != digest:
            raise ValueError(f'Checkpoint hash mismatch: {path}')


def fetch(root, base=BASE, hashes=HASHES):
    if hashes is BALANCED_HASHES:
        fetch(root/'upstream', base, {k: v for k, v in hashes.items() if k != 'squish'})
        balanced_tokenizer(root)
        verify(root/'tokenizer.json', hashes['squish'])
        return
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in hashes.items():
        dest = root / name
        if dest.is_file():
            verify(dest, digest)
            continue
        temp = dest.with_suffix('.part')
        with urlopen(base + name, timeout=120) as response, temp.open('wb') as out:
            while data := response.read(1 << 20):
                out.write(data)
        verify(temp, digest)
        os.replace(temp, dest)


def source(root, hashes=HASHES):
    if hashes is BALANCED_HASHES:
        for name, digest in hashes.items():
            verify(root/'tokenizer.json' if name == 'squish' else root/'upstream'/name, digest)
        from .torchzip import load_torch
        weights = load_torch(root/'upstream/pytorch_model.bin')
        # The output matrix is tied to the embedding; keep one copy.
        embed = weights['model.embeddings.tok_embeddings.weight']
        assert np.array_equal(weights.pop('decoder.weight'), embed)
        for key in ('model.embeddings.tok_embeddings.weight', 'decoder.bias'):
            weights[key][list(SWAP)] = weights[key][list(SWAP[::-1])]
        # Renamed so it sorts last in model.bin: engines treat offset 0 as
        # no bias.
        weights['output.bias'] = weights.pop('decoder.bias')
        return weights
    result = {}
    with (root / 'model.safetensors').open('rb') as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
        start = f.tell()
        for name, item in header.items():
            if name == '__metadata__':
                continue
            left, right = item['data_offsets']
            f.seek(start + left)
            if item['dtype'] == 'F16':
                arr = np.fromfile(f, '<f2', (right-left)//2).astype('<f4')
                result[name] = arr.reshape(item['shape'])
                continue
            assert item['dtype'] == 'BF16'
            bf = np.fromfile(f, '<u2', (right-left)//2).astype('<u4')
            result[name] = (bf << 16).view('<f4').reshape(item['shape'])
    return result


def shipped(mode, root=Path('.models')):
    """The integer model and tokenizer a mode ships, with shipped tables."""
    from .model import Model
    from .bpe import BPE
    fast, balanced = mode == 'fast', mode == 'balanced'
    hashes = FAST_HASHES if fast else BALANCED_HASHES if balanced else HASHES
    weights = source(root/mode, hashes)
    return Model({k: quantize(v) for k, v in weights.items()}, tables(fast, balanced)), BPE(root/mode/'tokenizer.json')


def nearest(x):
    return (np.sign(x)*np.floor(np.abs(x)+0.5)).astype('<i4')


def quantize(w, bits=8):
    if w.ndim == 1:
        return nearest(w * Q)
    bound = (1 << (bits-1)) - 1
    peak = np.abs(w).max(1).astype(np.float64)
    scale = np.maximum(1, nearest(peak * WEIGHT / bound))
    if int(scale.max()) * w.shape[1] * bound >= (1 << 31) * (WEIGHT//Q):
        raise OverflowError('Projection exceeds fixed point range')
    return np.clip(nearest(w * WEIGHT / scale[:,None]), -bound, bound).astype('i1'), scale


def tables(fast=False, balanced=False):
    z = np.arange(4098)/256
    size, base = (4, 10000.0) if fast else (32, 160000.0) if balanced else (32, 100000.0)
    # Fast and Balanced use GELU: the table holds the normal CDF.
    fast = fast or balanced
    angle = np.outer(np.arange(512), base**(-np.arange(size)/size))
    return {
        'rsqrt': nearest((1 << 30)/np.sqrt(1 + np.arange(3073)/1024)),
        'exp': nearest(np.exp(-z) * (1 << 22)),
        'sigmoid': nearest(Q / (1 + np.exp(-z))) if not fast else nearest(
            Q * np.array([0.5 + 0.5 * math.erf(x / math.sqrt(2)) for x in z])),
        'cos': nearest(np.cos(angle)*Q),
        'sin': nearest(np.sin(angle)*Q),
    }


if __name__ == '__main__':
    fetch(Path('.models/max'))
    fetch(Path('.models/fast'), FAST_BASE, FAST_HASHES)
    fetch(Path('.models/balanced'), BALANCED_BASE, BALANCED_HASHES)
