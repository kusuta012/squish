"""Integer reference scoring. Run as python -m benchmark.v4.probe from repo root."""
import ctypes as ct
from pathlib import Path
import time
import numpy as np
from reference import model as graph
from reference import fixed, resets
from reference.warm import registry

ROOT = Path('.models/v4')
native_path = ROOT/'kernels.dylib'
if not native_path.exists():
    native_path = ROOT/'kernels.so'
native = ct.CDLL(str(native_path)) if native_path.exists() else None
if native:
    native.projection.argtypes = [ct.c_void_p]*4 + [ct.c_int]*3
    native.projection.restype = None
    native.attend.argtypes = [ct.c_void_p]*5 + [ct.c_int]*7 + [ct.c_void_p]
    native.attend.restype = None

def ptr(x):
    assert x.flags.c_contiguous
    return x.ctypes.data

def half_even(num, den):
    """Integer division rounding half to even; den > 0."""
    q = num // den
    twice = 2*(num - q*den)
    return q + ((twice > den) | ((twice == den) & (q % 2 == 1)))

def int8_rows(x):
    """Store each head's row as int8 with an integer scale equal to its
    largest magnitude; both directions round half to even. Returns the
    values attention reads back."""
    x = x.astype(np.int64)
    scale = np.maximum(np.abs(x).max(-1, keepdims=True), 1)
    return half_even(half_even(x*127, scale)*scale, 127).astype(np.int32)

class Probe(graph.Model):
    def __init__(self, model):
        super().__init__(model.w, model.lut)
        self.packed = {}
        self.window = 512
        self.pins = 0
        self.rolling = False
        self.kv8 = False
        self.rows = {}
        self.position = 0

    def reset(self, window):
        self.window = window
        self.rows.clear()
        self.position = 0

    def linear(self, x, weight):
        if not native:
            return fixed.linear(x, weight)
        w, scale = weight
        n, k = w.shape
        if id(w) not in self.packed:
            padded = np.pad(w, ((0, -n%32), (0, 0)))
            self.packed[id(w)] = padded.reshape(-1, 16, k//4, 4).transpose(0,2,1,3).copy()
        x = np.ascontiguousarray(x, np.int32)
        assert x.shape == (len(x), k) and k%4 == 0 and scale.dtype == np.int32
        out = np.empty((len(x), n), np.int32)
        native.projection(ptr(x), ptr(self.packed[id(w)]), ptr(scale), ptr(out), len(x), n, k)
        return out

    def attend(self, i, q, k, v, start, cache, window=None):
        span = min(window or self.window, self.window)
        pos = np.arange(start, start+len(q))
        if self.kv8:
            # Rows enter the cache as int8, so attention reads them back that way.
            k, v = int8_rows(k), int8_rows(v)
        if i in self.rows:
            old_k, old_v, old_pos = self.rows[i]
            k = np.concatenate((old_k, k))
            v = np.concatenate((old_v, v))
            pos = np.concatenate((old_pos, pos))
        pins = 0 if window else self.pins
        assert 0 <= pins < span-1
        def keep(t):
            if pins and len(t) >= span:
                return np.concatenate((t[:pins], t[1-span+pins:]))
            return t[1-span:].copy()
        self.rows[i] = keep(k), keep(v), keep(pos)
        prior = len(k)-len(q)
        sinks = None
        if self.rolling:
            # Positions relative to a base that advances W at a time keep
            # every rotation inside a 2W-row table. Each query sees its pinned
            # rows directly before the oldest row of its window, so no
            # query-key distance exceeds span-1.
            w = self.window
            base = w*max(0, start//w-1)
            assert base == w*max(0, (start+len(q)-1)//w-1), 'batch crosses a base change'
            q = self.rotate(q, pos[prior:]-base)
            if pins:
                assert np.array_equal(pos[:pins], np.arange(min(pins, len(pos))))
                # Until a window fills, this equals each pinned row's own position.
                virtual = np.maximum(pos[prior:,None]-base-(span-1), 0)+np.arange(pins)
                held = k[:pins]
                if len(held) < pins:
                    held = np.concatenate((held, np.zeros((pins-len(held), *held.shape[1:]), held.dtype)))
                sinks = self.rotate(np.broadcast_to(held[None], (len(q), *held.shape)), virtual)
            rel = pos-base
            # Only pinned rows fall below the base; queries read them from sinks.
            assert (rel[pins:] >= 0).all() and (pins or (rel >= 0).all())
            k = self.rotate(k, np.maximum(rel, 0))
        if not native:
            if pins and (len(k)>span or sinks is not None):
                results=[]
                for j in range(len(q)):
                    end=prior+j+1
                    use=np.r_[:min(pins,end),max(pins,end-span+pins):end]
                    keys=k[use]
                    if sinks is not None:
                        keys=np.concatenate((sinks[j][:min(pins,end)],k[use[min(pins,end):]]))
                    results.append(graph.attention(q[j:j+1],keys,v[use],len(use)-1,self.lut))
                return np.concatenate(results)
            return graph.attention(q, k, v, prior, self.lut, span)
        q, k = [np.ascontiguousarray(t.clip(-128*fixed.Q,128*fixed.Q), np.int32) for t in (q,k)]
        v = np.ascontiguousarray(v, np.int32)
        if sinks is not None:
            sinks = np.ascontiguousarray(sinks.clip(-128*fixed.Q,128*fixed.Q), np.int32)
        n, heads, dim = q.shape
        assert 1 <= span <= 2048 and dim in (32,64)
        out = np.empty((n, heads*dim), np.int32)
        native.attend(ptr(q),ptr(k),ptr(v),ptr(out),ptr(self.lut['exp']),n,heads,k.shape[1],dim,prior,span,pins,
                      None if sinks is None else ptr(sinks))
        return out

    def rotate(self, x, positions):
        cos, sin = self.lut['cos'][positions][...,None,:], self.lut['sin'][positions][...,None,:]
        if self.fast:
            return np.concatenate((graph.rotate(x[...,:8],cos,sin), x[...,8:]), -1)
        return graph.rotate(x,cos,sin)

    def logits(self, tokens, trace=None):
        """trace, if given, receives every layer's output rows (golden.py)."""
        rows, scale = self.embed
        idx = np.asarray(tokens)
        x = fixed.clip(fixed.divide(rows[idx].astype(np.int64)*scale[idx,None], fixed.WEIGHT//fixed.Q))
        pos = slice(self.position,self.position+len(tokens))
        self.position += len(tokens)
        if self.rolling:
            assert 2*self.window <= len(self.lut['cos'])
            # Rotation happens in attend; an identity rotation passes rows through.
            sin = np.zeros((len(tokens), 1, self.lut['sin'].shape[1]), self.lut['sin'].dtype)
            cos = sin+fixed.Q
        else:
            cos, sin = self.lut['cos'][pos,None], self.lut['sin'][pos,None]
            assert self.position <= len(self.lut['cos'])
        run = self.neox if self.fast else self.ettin if self.balanced else self.llama
        original, graph.linear = graph.linear, self.linear
        try:
            h = run(x,cos,sin,pos.start,None,trace)
        finally:
            graph.linear = original
        logits = self.linear(h, self.output)
        if self.balanced:
            logits = fixed.clip(logits.astype(np.int64)+self.w['output.bias'])
        return logits

def load(mode, positions=240000):
    model, bpe = resets.load(mode, positions)
    prefix = next(e['prefix'] for e in reversed(registry()) if e['mode']==mode)
    return Probe(model), bpe, prefix

def check(mode):
    m,bpe,prefix = load(mode,4096)
    ids = [0,*prefix,*bpe.encode((ROOT/'input/alice29.txt').read_bytes()[:7000].decode())]
    original = graph.Model(m.w,m.lut)
    with resets.Probe() as p:
        expected = original.forward(ids[:73])
    logits = np.concatenate([m.logits(ids[:17]),m.logits(ids[17:73])])
    np.testing.assert_array_equal(logits, np.concatenate(p.logits))
    np.testing.assert_array_equal(fixed.frequencies(logits,m.lut),expected)
    print(mode,'verified logits and CDFs')
    m.reset(2048)
    for i in range(0,1536,256):
        start=time.perf_counter()
        out=m.logits(ids[i:i+256])
        print(mode,i,round(time.perf_counter()-start,4),len(out))

if __name__=='__main__':
    for mode in ['fast','balanced','max']:
        check(mode)
