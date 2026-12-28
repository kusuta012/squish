import argparse
import ctypes as ct
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from reference.bpe import BPE
from reference.header5 import NET, header, manifest, tables
from reference.warm import registry

ROOT = Path('.models/v5')
DIVISOR = {'fast': 5, 'balanced': 8, 'max': 10}
CAP = {'fast': 32, 'balanced': 16, 'max': 16}


def build(mode):
    root, meta = manifest(mode)
    sources = [Path(p) for p in ('wasm/body5.h', 'wasm/predictor5.h', 'wasm/engine5.c', 'benchmark/v5/native.c')]
    text = header(mode, meta)
    key = hashlib.sha256(text.encode()+b''.join(p.read_bytes() for p in sources)).hexdigest()[:12]
    out = ROOT/f'native-{mode}-{key}.dylib'
    if not out.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'model.h').write_text(text)
            part = out.with_suffix(f'.{os.getpid()}')
            subprocess.run([os.environ.get('CC', 'cc'), '-O3', '-march=native', '-std=gnu11', '-shared', '-fPIC', '-Wall',
                            '-Wno-unknown-attributes', '-Wno-ignored-attributes', '-I', tmp, str(sources[-1]), '-lm', '-o', str(part)], check=True)
            part.replace(out)
    return ct.CDLL(str(out))


def pointer(a):
    return a.ctypes.data_as(ct.c_void_p)


class Engine:
    def __init__(self, mode, net=None):
        self.mode = mode
        self.lib = build(mode)
        self.root, self.meta = manifest(mode)
        self.weights = np.memmap(self.root/'model.bin', np.uint8, 'r')
        if net is None and not Path(f'reference/nets5/{mode}.json').exists():
            net = {name: np.zeros(shape, int) for name, shape in NET}
        self.tables = tables(mode, net)
        self.prefix = np.array(next(e['prefix'] for e in reversed(registry()) if e['mode'] == mode), np.uint32)
        self.level_size = self.lib.levels_size()

    def rows(self, ids):
        out = np.zeros((len(ids), self.level_size), np.uint8)
        memory = np.zeros(self.lib.lane_size5(), np.uint8)
        self.lib.lane_rows(pointer(self.weights), pointer(self.tables), pointer(memory), pointer(ids), len(ids),
                           pointer(self.prefix), len(self.prefix), pointer(out))
        return out

    def code(self, ids, counts, rows, features=None):
        payload = np.zeros(4*len(ids)+64, np.uint8)
        bits = np.zeros((len(ids), 2), np.float32)
        counts = np.asarray(counts, np.uint32)
        n = self.lib.code_rows(pointer(self.weights), pointer(self.tables), pointer(ids), pointer(counts), len(counts),
                               pointer(rows), pointer(payload), pointer(bits), str(features).encode() if features else None)
        return payload[:n].tobytes(), bits

    def decode(self, ids, counts, payload):
        counts = np.asarray(counts, np.uint32)
        memory = np.zeros(self.lib.lane_size5()*len(counts), np.uint8)
        data = np.frombuffer(payload, np.uint8)
        return self.lib.decode_file(pointer(self.weights), pointer(self.tables), pointer(ids), pointer(counts), len(counts),
                                    pointer(memory), pointer(self.prefix), len(self.prefix), pointer(data), len(data))


def tokenizer(mode):
    root, _ = manifest(mode)
    return BPE(root/'tokenizer.json')


def split(mode, total, lanes=None):
    s = lanes or max(1, min(CAP[mode], (math.isqrt(total)-16)//DIVISOR[mode]))
    return [(i+1)*total//s-i*total//s for i in range(s)]


engines = {}


def engine(mode):
    if mode not in engines:
        engines[mode] = Engine(mode)
    return engines[mode]


def lane_job(mode, ids, path):
    if not path.exists():
        part = path.with_suffix(f'.{os.getpid()}')
        engine(mode).rows(ids).tofile(part)
        part.replace(path)
    return path


def code_job(mode, name, size, ids, counts, paths, features, decode):
    e = engine(mode)
    rows = np.concatenate([np.fromfile(p, np.uint8).reshape(-1, e.level_size) for p in paths])
    payload, bits = e.code(ids, counts, rows, Path(features)/f'{mode}-{name}.f5' if features else None)
    bad = e.decode(ids, counts, payload) if decode else None
    return dict(mode=mode, file=name, bytes=size, tokens=len(ids), lanes=len(counts), model=round(float(bits[:, 0].sum())/8, 1),
                payload=len(payload), ideal=round(float(bits[:, 1].sum())/8, 1), sha=hashlib.sha256(payload).hexdigest()[:16],
                **({'mismatches': bad} if decode else {}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode')
    p.add_argument('files', nargs='+')
    p.add_argument('--features')
    p.add_argument('--lanes', type=int)
    p.add_argument('--decode', action='store_true')
    p.add_argument('--jobs', type=int, default=8)
    a = p.parse_args()
    build(a.mode)
    bpe = tokenizer(a.mode)
    key = hashlib.sha256(Path('wasm/body5.h').read_bytes()).hexdigest()[:8]
    cache = ROOT/'rows'/f'{a.mode}-{key}'
    cache.mkdir(parents=True, exist_ok=True)
    if a.features:
        Path(a.features).mkdir(parents=True, exist_ok=True)
    start = time.time()
    with ProcessPoolExecutor(a.jobs) as pool:
        work = []
        for f in sorted(map(Path, a.files), key=lambda f: -f.stat().st_size):
            raw = f.read_bytes()
            ids = np.array(bpe.encode(raw.decode()), np.uint32)
            counts = split(a.mode, len(ids), a.lanes)
            at = np.cumsum([0, *counts])
            jobs = [pool.submit(lane_job, a.mode, ids[at[s]:at[s+1]].copy(), cache/f'{f.name}-{len(counts)}-{s}.rows') for s in range(len(counts))]
            work.append((f.name, len(raw), ids, counts, jobs))
        coded = []
        for name, size, ids, counts, jobs in work:
            coded.append(pool.submit(code_job, a.mode, name, size, ids, counts, [j.result() for j in jobs], a.features, a.decode))
        for job in coded:
            print(json.dumps(job.result()), flush=True)
    print(f'{time.time()-start:.1f} s', file=sys.stderr)


if __name__ == '__main__':
    main()
