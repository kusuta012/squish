"""Causal Pythia, SmolLM2 and Ettin inference. Only integer arrays are consumed or returned."""
import numpy as np
from .fixed import Q, WEIGHT, clip, divide, linear, norm, exp_weights, silu, frequencies
from .coder import decode


def rotate(x, cos, sin):
    a,b = np.split(x.astype(np.int64), 2, axis=-1)
    return clip(divide(np.concatenate([a*cos-b*sin, b*cos+a*sin], -1), Q))


def attention(q, k, v, start, lut, window=None):
    n = len(q)
    # The three query heads in a group use the same K and V head.
    groups, dim = k.shape[1:]
    query = q.clip(-128*Q,128*Q).reshape(n, groups, -1, dim)
    k = k.clip(-128*Q,128*Q)
    score = np.einsum('bghd,tgd->bght', query, k, dtype=np.int64)
    score = clip(divide(score, 8*Q if dim == 64 else 370728))
    future = np.arange(len(k))[None,:] > start + np.arange(n)[:,None]
    if window:
        # Sliding layers see the query and the window - 1 positions before it.
        future |= np.arange(len(k))[None,:] <= start + np.arange(n)[:,None] - window
    score = np.where(future[:,None,None,:], -(1<<31), score)
    weights = exp_weights(score, lut)
    weights *= ~future[:,None,None,:]
    mixed = np.einsum('bght,tgd->bghd', weights, v, dtype=np.int64)
    return clip(divide(mixed, weights.sum(-1, keepdims=True))).reshape(n,-1)


class Model:
    def __init__(self, weights, lut):
        self.w = weights
        self.lut = lut
        self.fast = 'embed_out.weight' in weights
        self.balanced = 'output.bias' in weights
        self.embed = weights['gpt_neox.embed_in.weight' if self.fast else
                             'model.embeddings.tok_embeddings.weight' if self.balanced else 'model.embed_tokens.weight']
        self.output = weights.get('embed_out.weight', self.embed)

    def forward(self, tokens, trace=None, cache=None):
        start = len(cache[0][0]) if cache else 0
        if not 1 <= len(tokens) <= len(self.lut['cos']) - start:
            raise ValueError('Chunk must have 1..512 positions')
        if min(tokens) < 0 or max(tokens) >= len(self.embed[0]):
            raise ValueError('Unknown token')
        idx = np.asarray(tokens)
        rows, scale = self.embed
        x = clip(divide(rows[idx].astype(np.int64)*scale[idx,None], WEIGHT//Q))
        pos = slice(start, start+len(tokens))
        cos, sin = self.lut['cos'][pos,None], self.lut['sin'][pos,None]

        if self.fast:
            h = self.neox(x, cos, sin, start, cache, trace)
        elif self.balanced:
            h = self.ettin(x, cos, sin, start, cache, trace)
        else:
            h = self.llama(x, cos, sin, start, cache, trace)
        bias = self.w.get('output.bias', 0)
        return np.concatenate([frequencies(clip(linear(h[i:i+16], self.output).astype(np.int64) + bias), self.lut)
                               for i in range(0,len(h),16)])

    def attend(self, i, q, k, v, start, cache, window=None):
        if cache is not None:
            if start:
                k = np.concatenate((cache[i][0], k))
                v = np.concatenate((cache[i][1], v))
            cache[i] = (k, v)
        return attention(q,k,v,start,self.lut,window)

    def neox(self, x, cos, sin, start, cache, trace):
        def ln(x, key):
            centered = clip(x.astype(np.int64) - divide(x.sum(-1,keepdims=True), 128))
            y = norm(centered, self.w[key+'.weight'], self.lut)
            return clip(y.astype(np.int64) + self.w[key+'.bias'])

        def project(x, key):
            y = linear(x, self.w[key+'.weight'])
            return clip(y.astype(np.int64) + self.w[key+'.bias'])

        def partial_rotary(x):
            return np.concatenate((rotate(x[...,:8],cos,sin), x[...,8:]), -1)

        for i in range(6):
            prefix = f'gpt_neox.layers.{i}.'
            h = ln(x, prefix+'input_layernorm')
            packed = project(h, prefix+'attention.query_key_value').reshape(len(x),4,3,32)
            q, k, v = packed.transpose(2,0,1,3)
            a = self.attend(i, partial_rotary(q), partial_rotary(k), v, start, cache)
            attn = project(a, prefix+'attention.dense')
            h = ln(x, prefix+'post_attention_layernorm')
            # The Fast table holds the normal CDF, giving GELU instead of SiLU.
            mid = silu(project(h, prefix+'mlp.dense_h_to_4h'), self.lut)
            x = clip(x.astype(np.int64) + attn + project(mid, prefix+'mlp.dense_4h_to_h'))
            if trace is not None:
                trace[f'layer_{i:02}'] = x
        return ln(x, 'gpt_neox.final_layer_norm')

    def llama(self, x, cos, sin, start, cache, trace):
        for i in range(30):
            prefix = f'model.layers.{i}.'

            def get(key):
                return self.w[prefix + key + '.weight']

            h = norm(x, get('input_layernorm'), self.lut)
            q, k, v = [linear(h, get(f'self_attn.{name}_proj')).reshape(len(x), -1, 64)
                       for name in 'qkv']
            q = rotate(q,cos,sin)
            k = rotate(k,cos,sin)
            attn = self.attend(i,q,k,v,start,cache)
            x = clip(x.astype(np.int64) + linear(attn, get('self_attn.o_proj')))
            h = norm(x, get('post_attention_layernorm'), self.lut)
            gate = silu(linear(h, get('mlp.gate_proj')), self.lut)
            up = linear(h, get('mlp.up_proj'))
            product = clip(divide(gate.astype(np.int64)*up,Q))
            x = clip(x.astype(np.int64) + linear(product, get('mlp.down_proj')))
            if trace is not None:
                trace[f'layer_{i:02}'] = x
        return norm(x, self.w['model.norm.weight'], self.lut)

    def ettin(self, x, cos, sin, start, cache, trace):
        # LayerNorm without bias: centre, then the shared RMS normalization.
        def ln(x, key):
            centered = clip(x.astype(np.int64) - divide(x.sum(-1, keepdims=True), x.shape[-1]))
            return norm(centered, self.w[key+'.weight'], self.lut)

        def gelu(x):
            return silu(x, self.lut)

        x = ln(x, 'model.embeddings.norm')
        for i in range(10):
            prefix = f'model.layers.{i}.'
            h = x if i == 0 else ln(x, prefix+'attn_norm')
            q, k, v = [linear(h, self.w[prefix+f'attn.{name}_proj.weight']).reshape(len(x), -1, 64)
                       for name in 'qkv']
            # Every third layer is global; the others attend to 64 positions.
            attn = self.attend(i, rotate(q,cos,sin), rotate(k,cos,sin), v, start, cache,
                               None if i % 3 == 0 else 64)
            x = clip(x.astype(np.int64) + linear(attn, self.w[prefix+'attn.Wo.weight']))
            value, gate = np.split(linear(ln(x, prefix+'mlp_norm'), self.w[prefix+'mlp.Wi.weight']), 2, -1)
            product = clip(divide(gelu(value).astype(np.int64)*gate, Q))
            x = clip(x.astype(np.int64) + linear(product, self.w[prefix+'mlp.Wo.weight']))
            if trace is not None:
                trace[f'layer_{i:02}'] = x
        h = ln(x, 'model.final_norm')
        return ln(gelu(linear(h, self.w['lm_head.dense.weight'])), 'lm_head.norm')

    def stream(self):
        return Stream(self)

    def decode(self, data, count):
        stream = self.stream()
        history = [0]
        return decode(data, (stream.step(history[-1]) for _ in range(count)), history.append)


class Stream:
    def __init__(self, model):
        self.model = model
        self.cache = {}

    def step(self, token):
        return self.model.forward([token], cache=self.cache)[0]
