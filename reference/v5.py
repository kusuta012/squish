from math import isqrt
import numpy as np
from .coder import END, HALF, QUARTER, _interval, _offset
from .fixed import Q, TOTAL, WEIGHT, clip, divide, exp_weights, norm, silu
from .header5 import CAND_IN, CONTEXT_IN, NET, SPAN, manifest, tables

LOCAL, BLOCK = 64, 64
PINS = {'fast': 24, 'balanced': 4, 'max': 4}
ORDERS, WAYS, SLOT_BITS = 5, 16, 17
ROWS, CHUNK, CLASSES, NEAR, THETA = 8192, 128, 64, 4*Q, 20


def reduce(magnitude, top):
    shift = max(0, int(top).bit_length()-18)
    half = (1 << shift) >> 1
    return (magnitude+half) >> shift, (int(top)+half) >> shift, shift


def levels(row):
    a, top, shift = reduce(np.abs(row.astype(np.int64)), max(1, int(np.abs(row.astype(np.int64)).max())))
    blocks = a.reshape(-1, BLOCK)
    mult = np.maximum(1, -(-64*blocks.max(1)//top))
    level = (blocks*8128+(mult*top)[:, None]//2)//(mult*top)[:, None]
    return (np.sign(row)*level.ravel()).astype(np.int64), mult, top, shift


def linear(x, weight, bias=None):
    w, scale = weight
    out = np.empty((len(x), len(w)), np.int32)
    for i, row in enumerate(x):
        level, mult, top, shift = levels(row)
        acc = w.astype(np.int32) @ (level*np.repeat(mult, BLOCK)).astype(np.int32)
        assert np.abs(acc).max() < 2**31
        unit = divide(acc.astype(np.int64)*scale, 127 << 14)
        out[i] = clip(divide(unit*(top << shift), Q))
    return out if bias is None else clip(out.astype(np.int64)+bias)


def head_levels(x, limit, steps):
    a = np.abs(x.astype(np.int64))
    top = min(limit, max(1, int(a.max())))
    a, small, shift = reduce(np.minimum(a, top), top)
    return np.sign(x).astype(np.int64)*((a*steps+small//2)//small), small << shift


class Body:
    def __init__(self, mode):
        root, meta = manifest(mode)
        self.mode, self.fast, self.balanced = mode, mode == 'fast', mode == 'balanced'
        self.layers, self.vocab, self.width = meta['layers'], meta['vocab'], meta['width']
        data = np.memmap(root/'model.bin', np.uint8, 'r')
        raw = {}
        for name, t in meta['tensors'].items():
            size = int(np.prod(t['shape']))*np.dtype(t['dtype']).itemsize
            raw[name] = np.frombuffer(data[t['offset']:t['offset']+size].tobytes(), t['dtype']).reshape(t['shape'])
        self.w = {k: (v, raw[k+'.scale'].astype(np.int64)) if k+'.scale' in raw else v for k, v in raw.items() if not k.endswith('.scale')}
        self.lut = {k: raw[k] for k in ('rsqrt', 'exp', 'sigmoid')}
        self.head, self.rot = (32, 4) if self.fast else (64, 32)
        self.steps, self.fine = (2032, 4) if self.fast else (127, 0)
        t = tables(mode, {n: np.zeros(s, int) for n, s in NET}).astype(np.int64)
        self.cos, self.sin = t[:2*SPAN*self.rot].reshape(2, SPAN, self.rot)

    def attention(self, layer, q, k, v):
        n, d = len(q), self.head
        q, k, v = [t.reshape(n, -1, d) for t in (q, k, v)]
        kv = k.shape[1]
        kl, ks, vl, vs = np.empty(k.shape, np.int64), np.empty((n, kv), np.int64), np.empty(v.shape, np.int64), np.empty((n, kv), np.int64)
        for t in range(n):
            for h in range(kv):
                kl[t, h], ks[t, h] = head_levels(k[t, h], 1 << 23, self.steps)
                vl[t, h], vs[t, h] = head_levels(v[t, h], 1 << 31, self.steps)
        local = self.balanced and layer % 3
        span, pins = (LOCAL, 0) if local else (SPAN, PINS[self.mode])
        out = np.empty((n, q.shape[1], d), np.int32)
        r = self.rot
        for t in range(n):
            sinks = np.arange(min(pins, t+1))
            window = np.arange(max(pins, t+1-span+pins), t+1)
            at = np.concatenate((sinks, window))
            far = np.concatenate((min(t, span-1)-sinks, t-window))
            a, b = kl[at, :, :r], kl[at, :, r:2*r]
            c, s = self.cos[far][:, None], self.sin[far][:, None]
            drop = 10+self.fine
            half = 1 << drop-1
            keys = np.concatenate(((a*c+b*s+half) >> drop, (b*c-a*s+half) >> drop, kl[at, :, 2*r:]*(16 >> self.fine)), -1)
            for h in range(q.shape[1]):
                g = h//(q.shape[1]//kv)
                level, top = head_levels(q[t, h], 1 << 23, 8128)
                dot = keys[:, g] @ level
                assert np.abs(dot).max() < 2**31
                gain = int(divide(top*(94147 if self.fast else 66572), Q))
                score = clip(divide(divide(dot*ks[at, g], 1 << 23)*gain, 1 << 20))
                weight = exp_weights(score, self.lut)
                total = sum(int(x)*int(y) for x, y in zip(weight, vs[at, g]))
                e = max(0, total.bit_length()-24+self.fine)
                share = (weight*vs[at, g]+((1 << e) >> 1)) >> e
                mix = share @ vl[at, g]
                assert np.abs(mix).max() < 2**31
                inverse = (1 << 60)//(127*int(weight.sum()))
                out[t, h] = clip(divide(mix*inverse, 1 << 60+self.fine-e))
        return out.reshape(n, -1)

    def center(self, x, key):
        mean = divide(x.sum(-1, keepdims=True, dtype=np.int64), self.width)
        return norm(clip(x.astype(np.int64)-mean), self.w[key+'.weight'], self.lut)

    def rows(self, tokens, trace=None):
        w, add = self.w, lambda *t: clip(sum(x.astype(np.int64) for x in t))
        table, scale = w['gpt_neox.embed_in.weight' if self.fast else 'model.embeddings.tok_embeddings.weight' if self.balanced
                         else 'model.embed_tokens.weight']
        ids = np.asarray(tokens)
        x = clip(divide(table[ids].astype(np.int64)*scale[ids, None], WEIGHT//Q))
        if self.balanced:
            x = self.center(x, 'model.embeddings.norm')
        for i in range(self.layers):
            if self.fast:
                p = f'gpt_neox.layers.{i}.'
                def ln(key):
                    return add(self.center(x, p+key), w[p+key+'.bias'])
                def project(h, key):
                    return linear(h, w[p+key+'.weight'], w[p+key+'.bias'])
                packed = project(ln('input_layernorm'), 'attention.query_key_value').reshape(len(x), -1, 3, 32)
                mix = self.attention(i, *(packed[:, :, j].reshape(len(x), -1) for j in range(3)))
                mid = silu(project(ln('post_attention_layernorm'), 'mlp.dense_h_to_4h'), self.lut)
                x = add(x, project(mix, 'attention.dense'), project(mid, 'mlp.dense_4h_to_h'))
            else:
                p = f'model.layers.{i}.'
                normed = self.center if self.balanced else lambda x, key: norm(x, w[key+'.weight'], self.lut)
                names = ('attn_norm', 'attn.{}_proj', 'attn.Wo', 'mlp_norm', 'mlp.Wo') if self.balanced else (
                    'input_layernorm', 'self_attn.{}_proj', 'self_attn.o_proj', 'post_attention_layernorm', 'mlp.down_proj')
                h = x if self.balanced and not i else normed(x, p+names[0])
                mix = self.attention(i, *(linear(h, w[p+names[1].format(c)+'.weight']) for c in 'qkv'))
                x = add(x, linear(mix, w[p+names[2]+'.weight']))
                h = normed(x, p+names[3])
                gate, up = (np.split(linear(h, w[p+'mlp.Wi.weight']), 2, -1) if self.balanced else
                            [linear(h, w[p+f'mlp.{c}_proj.weight']) for c in ('gate', 'up')])
                x = add(x, linear(clip(divide(silu(gate, self.lut).astype(np.int64)*up, Q)), w[p+names[4]+'.weight']))
            if trace is not None:
                trace.append(x)
        if self.fast:
            return add(self.center(x, 'gpt_neox.final_layer_norm'), w['gpt_neox.final_layer_norm.bias'])
        if self.balanced:
            h = self.center(x, 'model.final_norm')
            return self.center(silu(linear(h, w['lm_head.dense.weight']), self.lut), 'lm_head.norm')
        return norm(x, w['model.norm.weight'], self.lut)

    def logits(self, row):
        key = 'embed_out.weight' if self.fast else 'model.embeddings.tok_embeddings.weight' if self.balanced else 'model.embed_tokens.weight'
        return linear(row[None], self.w[key], self.w.get('output.bias'))[0]


class Predictor:
    def __init__(self, body, lanes, net=None):
        self.lut, self.vocab = body.lut, body.vocab
        t = tables(body.mode, net).astype(np.int64)[2*SPAN*body.rot:]
        self.ln_table, t = t[:257], t[257:]
        self.net = {}
        for name, shape in NET:
            size = int(np.prod(shape))
            self.net[name], t = t[:size].reshape(shape), t[size:]
        self.bias, self.count = np.zeros(self.vocab, np.int64), np.zeros(self.vocab, np.int64)
        self.trust = [0]*(ORDERS+1)
        self.grams = [{} for _ in range(ORDERS)]
        self.rows, self.next = [], []
        self.history = [[] for _ in range(lanes)]
        self.seen, self.pending = 0, {}

    def ln(self, x):
        k = int(x).bit_length()-1
        m = (int(x) << 32-k) & 0xffffffff
        i, f = m >> 24, m >> 8 & 65535
        a, b = int(self.ln_table[i]), int(self.ln_table[i+1])
        return k*45426+a+((b-a)*f+32768 >> 16)

    @staticmethod
    def hash(tokens):
        h = len(tokens)*0x9E3779B1 & 0xffffffff
        for t in tokens:
            h = (h ^ t)*0x01000193 & 0xffffffff
        h = (h ^ h >> 15)*0x2C1B3C6D & 0xffffffff
        h = (h ^ h >> 12)*0x297A2D39 & 0xffffffff
        return h ^ h >> 15

    def vote(self, part, whole):
        return self.ln(part*512+(whole >> 1)+1)-self.ln((whole << 9)+1) >> 6

    def softmax(self, y):
        weight = exp_weights(y[None], self.lut)[0]
        return weight, int(weight.sum())

    def score(self, context, cand):
        n, relu = self.net, lambda x: np.maximum(x, 0) >> 12
        h = relu(n['bias1']+n['context'] @ context+n['cand'] @ cand)
        g = relu(n['bias2']+n['mid'] @ h)
        return int(np.clip(int(n['bias3'][0]+n['out'] @ g) >> 12, -12288, 12288))*64

    def predict(self, lane, logits, row):
        level, mult, _, _ = levels(row)
        a = (np.abs(level)*np.repeat(mult, BLOCK)+2) >> 2
        length = max(1, isqrt(int((a*a).sum())))
        unit = np.sign(level)*np.minimum(127, (a*256+length//2)//length)

        y = clip(logits.astype(np.int64)+self.bias).astype(np.int64)
        high = int(y.max())
        weight, total = self.softmax(y)
        total >>= 6
        sharp = self.ln(65536)-self.ln(total)
        cost = ((weight >> 6)*8192+total//2)//total

        found, seen = {}, self.history[lane][-ORDERS:]
        def candidate(t):
            return found.setdefault(int(t), dict(count=[0]*ORDERS, votes=0, best=None))
        totals, used = [0]*ORDERS, [0]*ORDERS
        for k in range(min(ORDERS, len(seen))):
            h = self.hash(seen[-k-1:])
            tag, counts = self.grams[k].get(h >> 32-SLOT_BITS, (None, {}))
            if tag == h & 65535:
                used[k], totals[k] = len(counts), sum(counts.values())
                for t, c in counts.items():
                    candidate(t)['count'][k] = c
        winners = []
        if self.rows:
            near_rows = np.array(self.rows) @ unit
            for c in range(0, len(near_rows), CHUNK):
                j = c+int(np.argmax(near_rows[c:c+CHUNK]))
                if near_rows[j] > 0:
                    winners.append((int(near_rows[j]), self.next[j]))
        near = max((d for d, _ in winners), default=0)
        votes = 0
        for d, t in winners:
            w = int(exp_weights(np.array([[0, d*THETA-near*THETA]]), self.lut)[0, 1]) >> 6
            c = candidate(t)
            votes += w
            c['votes'] += w
            c['best'] = d if c['best'] is None else max(d, c['best'])
        for c in range(CLASSES):
            t = c+CLASSES*int(np.argmax(y[c::CLASSES]))
            if high-y[t] <= NEAR:
                candidate(t)

        context = np.array([sharp >> 6, self.ln(self.seen+1) >> 6, *(self.ln(t+1) >> 6 for t in totals),
                            *(64*u for u in used), near >> 6, *(t >> 6 for t in self.trust)], np.int64)
        assert len(context) == CONTEXT_IN
        final, scores = y.copy(), {}
        for t, c in found.items():
            cand = np.array([-(min(high-int(y[t]), 16*Q) >> 6), self.ln(int(self.count[t])+1) >> 6, *(self.ln(x+1) >> 6 for x in c['count']),
                             (c['votes']*512+(votes >> 1))//votes*2 if votes else 0, self.vote(c['votes'], votes) if votes else -6388,
                             c['best']-near >> 4 if c['votes'] else -2048], np.int64)
            assert len(cand) == CAND_IN
            scores[t] = self.score(context, cand)
            final[t] = clip(y[t]+scores[t])
        weight, total = self.softmax(final)
        drop = max(0, total.bit_length()-32)
        total >>= drop
        k = 7+total.bit_length()
        scale = (TOTAL-self.vocab << k)//total
        cdf = np.array([i+1+((p >> drop)*scale >> k) for i, p in enumerate(np.cumsum(weight).tolist())])
        cdf[-1] = TOTAL
        self.pending[lane] = dict(unit=unit, y=y, high=high, sharp=sharp, cost=cost, found=found, totals=totals, votes=votes)
        return cdf, context, scores

    def learn(self, tokens):
        for lane, x in sorted(tokens.items()):
            p = self.pending.pop(lane)
            c = p['found'].get(x, dict(count=[0]*ORDERS, votes=0))
            model = max(-10*Q, p['sharp']-min(p['high']-int(p['y'][x]), 16*Q))
            source = [max(-6*Q, self.ln(c['count'][k]*1024+1)-self.ln(p['totals'][k]*1024+1024)) if p['totals'][k] else None for k in range(ORDERS)]
            source.append(max(-6*Q, self.vote(c['votes'], p['votes'])*64) if p['votes'] else None)
            for k, l in enumerate(source):
                if l is not None:
                    self.trust[k] += l-model-self.trust[k]+32 >> 6
            seen = self.history[lane]
            for k in range(min(ORDERS, len(seen))):
                h = self.hash(seen[-k-1:])
                slot = self.grams[k].setdefault(h >> 32-SLOT_BITS, [None, {}])
                if slot[0] != h & 65535:
                    slot[:] = [h & 65535, {}]
                counts = slot[1]
                if x in counts:
                    if counts[x] == 65535:
                        for t in counts:
                            counts[t] = (counts[t]+1)//2
                    counts[x] += 1
                elif len(counts) < WAYS:
                    counts[x] = 1
                else:
                    old = min(counts, key=counts.get)
                    slot[1] = {(x if t == old else t): (1 if t == old else n) for t, n in counts.items()}
            seen.append(x)
            self.count[x] += 1
            bonus = np.zeros(self.vocab, np.int64)
            bonus[x] = 8192
            self.bias = np.clip(self.bias+bonus-p['cost'], -2*Q, 2*Q)
            at = self.seen % ROWS
            if at < len(self.rows):
                self.rows[at], self.next[at] = p['unit'], x
            else:
                self.rows.append(p['unit'])
                self.next.append(x)
            self.seen += 1


def encode(body, lanes, prefix, net=None, trace=None):
    rows = [body.rows([0, *prefix, *ids[:-1]])[len(prefix):] for ids in lanes]
    p = Predictor(body, len(lanes), net)
    low, high, follow, bits = 0, END, 0, []
    for t in range(max(map(len, lanes))):
        step = {}
        for s, ids in enumerate(lanes):
            if t >= len(ids):
                continue
            x = ids[t]
            cdf, context, scores = p.predict(s, body.logits(rows[s][t]), rows[s][t])
            a, b = int(cdf[x-1]) if x else 0, int(cdf[x])
            if trace is not None:
                trace.append((s, x, a, b, context, scores))
            low, high = _interval(low, high, a, b)
            while (offset := _offset(low, high)) is not None:
                if offset == QUARTER:
                    follow += 1
                else:
                    bit = int(offset == HALF)
                    bits += [bit]+[1-bit]*follow
                    follow = 0
                low, high = 2*(low-offset), 2*(high-offset)+1
            step[s] = x
        p.learn(step)
    if low or follow:
        bits.append(1)
    bits += [0]*(-len(bits) % 8)
    data = bytes(int(''.join(map(str, bits[i:i+8])), 2) for i in range(0, len(bits), 8)).rstrip(b'\0')
    return data or b'\0'
