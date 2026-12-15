"""Offline quality comparison. Never used for encoding or decoding in the app."""
import gzip
import lzma
from pathlib import Path
import time
import numpy as np

from .bpe import BPE
from .prepare import source, quantize, tables
from .model import Model
from .coder import encode, decode
from .fixed import TOTAL


def float_cost(weights, tokens, labels):
    """Independent fp32 teacher-forcing baseline on the original BF16 checkpoint."""
    n = len(tokens)
    embedding = weights['model.embed_tokens.weight']
    x = embedding[tokens]
    theta = np.outer(np.arange(n), 100000.**(-np.arange(32)/32)).astype('f4')
    c, s = np.cos(theta)[:,None], np.sin(theta)[:,None]

    def rope(t):
        a,b = np.split(t,2,-1)
        return np.concatenate([a*c-b*s,b*c+a*s],axis=-1)

    def rms(x, scale):
        return x / np.sqrt((x*x).mean(-1,keepdims=True)+1e-5) * scale

    for i in range(30):
        def get(key):
            return weights[f'model.layers.{i}.{key}.weight']
        h = rms(x, get('input_layernorm'))
        q, k, v = [(h @ get(f'self_attn.{a}_proj').T).reshape(n,-1,64) for a in 'qkv']
        q = rope(q).transpose(1,0,2)
        k = rope(k).repeat(3,axis=1).transpose(1,2,0)
        scores = q @ k / 8
        scores[:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]] = -np.inf
        p = np.exp(scores - scores.max(-1,keepdims=True))
        probs = p / p.sum(-1,keepdims=True)
        mix = probs @ v.repeat(3,axis=1).transpose(1,0,2)
        x = x + mix.transpose(1,0,2).reshape(n,-1) @ get('self_attn.o_proj').T
        h = rms(x,get('post_attention_layernorm'))
        gate = h @ get('mlp.gate_proj').T
        prod = (gate / (1 + np.exp(-gate))) * (h @ get('mlp.up_proj').T)
        x = x + prod @ get('mlp.down_proj').T
    logits = rms(x,weights['model.norm.weight']) @ embedding.T
    logits -= logits.max(-1, keepdims=True)
    return float((np.log(np.exp(logits).sum(-1))-logits[np.arange(n),labels]).sum()/np.log(2))


def main():
    root = Path('.models/max')
    text = Path('benchmark/island.txt').read_bytes()
    assert len(text) == 3000
    bpe = BPE(root/'tokenizer.json')
    ids = bpe.encode(text.decode())
    assert bpe.decode(ids).encode() == text
    print(f'{len(text)} bytes, {len(ids)} tokens')
    for name, compressed in [('gzip', gzip.compress(text, compresslevel=9, mtime=0)),
                             ('xz', lzma.compress(text, preset=9))]:
        print(f'{name} {len(compressed)} bytes, {8*len(compressed)/len(text):.5f} bpb')
    weights = source(root)
    chunks = [ids[i:i+256] for i in range(0,len(ids),256)]
    fbits = sum(float_cost(weights,[0]+chunk[:-1],chunk) for chunk in chunks)
    print(f'float {fbits / len(text):.6f} bpb')
    model = Model({name:quantize(w) for name,w in weights.items()}, tables())
    nbytes = 0
    entropy = 0
    start = time.perf_counter()
    for chunk in chunks:
        freq = model.forward([0]+chunk[:-1])
        entropy -= np.log2(freq[np.arange(len(chunk)),chunk]/TOTAL).sum()
        payload = encode(chunk, freq)
        assert decode(payload,freq) == chunk
        nbytes += len(payload)
        print(f'chunk {len(chunk)} tokens, {len(payload)} bytes')
    print(f'NumPy forward + coder check {time.perf_counter()-start:.3f} s')
    print(f'int8 entropy {entropy/len(text):.6f} bpb, payload {nbytes} bytes, '
          f'{8*nbytes/len(text):.6f} bpb, loss {100*(8*nbytes/fbits-1):.3f}%')
    if 8*nbytes > 1.10*fbits:
        raise SystemExit('M1 quality budget exceeded')


if __name__ == '__main__':
    main()
