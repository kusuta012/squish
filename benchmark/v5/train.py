import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

CONTEXT_IN, CAND_IN, HIDDEN = 19, 10, 32
HELD_OUT = {
    'dev': ['frank.txt', 'german.txt', 'argparse.py', 'asyncio.rst', 'rfc9110.txt', 'progress.md', 'r2.json', 'enwik.xml'],
    'short': ['s-frank.txt', 's-german.txt', 's-argparse.py', 's-asyncio.rst', 's-rfc9110.txt', 's-enwik.xml', 's-letter.txt', 's-chat.txt'],
    'test': ['alice29.txt', 'wiki-2026.txt', 'fr-2026.txt', 'py315.rst']}
LN2 = float(np.log(2))


def read(path, mode):
    b = np.fromfile(path, np.uint8).tobytes()
    head, cost, sharp, context, cand = [], [], [], [], []
    at = 0
    while at < len(b):
        h = np.frombuffer(b, np.int32, 4, at)
        head.append(h)
        cost.append(np.frombuffer(b, np.float32, 2, at+16))
        sharp.append(np.frombuffer(b, np.float32, 1, at+24))
        at += 28
        context.append(np.frombuffer(b, np.int16, CONTEXT_IN, at))
        at += 2*CONTEXT_IN
        cand.append(np.frombuffer(b, np.int16, CAND_IN*h[0], at))
        at += 2*CAND_IN*int(h[0])
    head = np.array(head)
    n = head[:, 0].astype(np.int64)
    return dict(name=path.name[len(mode)+1:-3], n=n, y=head[:, 1].astype(np.int64), cost=np.array(cost)[:, 0],
                sharp=np.concatenate(sharp), context=np.array(context, np.float32)/1024,
                cand=np.concatenate(cand).reshape(-1, CAND_IN).astype(np.float32)/1024, off=np.concatenate(([0], np.cumsum(n))))


class Net(nn.Module):
    def __init__(self, context, cand):
        super().__init__()
        self.register_buffer('sc', context.std(0)+.05)
        self.register_buffer('sx', cand.std(0)+.05)
        self.a, self.b = nn.Linear(CONTEXT_IN, HIDDEN), nn.Linear(CAND_IN, HIDDEN, bias=False)
        self.m, self.o = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, 1)
        with torch.no_grad():
            self.a.bias -= (self.a.weight @ (context.mean(0)/self.sc)) + (self.b.weight @ (cand.mean(0)/self.sx))
            self.o.weight.zero_()
            self.o.bias.zero_()

    def forward(self, context, cand, index):
        h = torch.relu(self.a(context/self.sc)[index]+self.b(cand/self.sx))
        return self.o(torch.relu(self.m(h)))[:, 0].clamp(-12, 12)

    def export(self):
        def q(t, scale):
            return torch.round(t.detach().double()*scale).long().tolist()
        out = dict(context=q(self.a.weight/self.sc, 4096), cand=q(self.b.weight/self.sx, 4096), bias1=q(self.a.bias, 1 << 22),
                   mid=q(self.m.weight, 4096), bias2=q(self.m.bias, 1 << 22), out=q(self.o.weight[0], 4096), bias3=q(self.o.bias, 1 << 22))
        for name in ('context', 'cand', 'mid', 'out'):
            assert np.abs(out[name]).max() < 32768, name
        return out


def costs(net, parts, vocab):
    n = np.concatenate([d['n'][i:j] for d, i, j in parts])
    context = torch.from_numpy(np.concatenate([d['context'][i:j] for d, i, j in parts]))
    cand = torch.from_numpy(np.concatenate([d['cand'][d['off'][i]:d['off'][j]] for d, i, j in parts]))
    y = torch.from_numpy(np.concatenate([d['y'][i:j] for d, i, j in parts]))
    cost = torch.from_numpy(np.concatenate([d['cost'][i:j] for d, i, j in parts]))
    sharp = torch.from_numpy(np.concatenate([d['sharp'][i:j] for d, i, j in parts]))
    start = torch.from_numpy(np.concatenate(([0], np.cumsum(n)[:-1])))
    index = torch.repeat_interleave(torch.arange(len(n)), torch.from_numpy(n))
    g = net(context, cand, index)
    p = torch.exp(sharp[index]+cand[:, 0])
    total = 1+torch.zeros(len(n)).index_add(0, index, p*torch.expm1(g))
    own = torch.where(y >= 0, g[(start+y.clamp(min=0)).clamp(max=len(g)-1)], torch.zeros(()))
    bits = cost-(own-torch.log(total.clamp(min=1e-7)))/LN2
    return -torch.log2(torch.exp2(-bits)*(1-vocab/2**24)+2.**-24)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('features', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--epochs', type=float, default=12)
    p.add_argument('--rate', type=float, default=4e-3)
    p.add_argument('--short', type=int, default=3, help='weight of texts under 1,200 tokens')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--drop', default='', help='feature indices to blank, context 0-18 and candidate 19-28')
    p.add_argument('--final', action='store_true', help='also train on the dev and short texts, never on test')
    a = p.parse_args()
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    vocab = json.loads(Path(f'golden/{a.mode}.json').read_text())['vocab']
    held = HELD_OUT['test'] if a.final else sum(HELD_OUT.values(), [])
    texts = [read(f, a.mode) for f in sorted(a.features.glob(f'{a.mode}-*.f5'))]
    for i in map(int, filter(None, a.drop.split('+'))):
        for d in texts:
            (d['context'][:, i] if i < CONTEXT_IN else d['cand'][:, i-CONTEXT_IN]).fill(0)
    train = [d for d in texts if d['name'] not in held]
    net = Net(torch.from_numpy(np.concatenate([d['context'] for d in train])), torch.from_numpy(np.concatenate([d['cand'][::5] for d in train])))

    def report():
        by = {d['name']: d for d in texts}
        with torch.no_grad():
            for name, files in HELD_OUT.items():
                rows = [(f, by[f]['cost'].sum()/8, sum(float(costs(net, [(by[f], i, min(len(by[f]['n']), i+2048))], vocab).sum())
                                                       for i in range(0, len(by[f]['n']), 2048))/8) for f in files if f in by]
                if rows:
                    b, c = sum(r[1] for r in rows), sum(r[2] for r in rows)
                    print(f'{name:<6}{b:10.0f} -> {c:10.0f} {100*(c/b-1):+.2f}%  ', ' '.join(f'{f} {y:.0f}' for f, x, y in rows), flush=True)
    span, batch = 64, 8
    blocks = [(d, i, min(len(d['n']), i+span)) for d in train for i in range(0, max(1, len(d['n'])-span//2), span)
              for _ in range(a.short if len(d['n']) < 1200 else 1)]
    steps = int(a.epochs*len(blocks)/batch)
    rng = np.random.default_rng(a.seed)
    adam = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(adam, a.rate, total_steps=steps+1, pct_start=.1)
    order, start = [], time.time()
    for _ in range(steps):
        if len(order) < batch:
            order = list(rng.permutation(len(blocks)))
        loss = costs(net, [blocks[order.pop()] for _ in range(batch)], vocab).mean()
        adam.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.)
        adam.step()
        schedule.step()
        with torch.no_grad():
            net.a.weight.clamp_(-7.9*net.sc, 7.9*net.sc)
            net.b.weight.clamp_(-7.9*net.sx, 7.9*net.sx)
    print(f'{a.mode} {len(train)} texts, {sum(len(d["n"]) for d in train):,} tokens, {steps:,} steps, {time.time()-start:.0f} s drop {a.drop}')
    report()
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(net.export(), separators=(',', ':'))+'\n')


if __name__ == '__main__':
    main()
