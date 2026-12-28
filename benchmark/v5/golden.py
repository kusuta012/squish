import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from reference.v5 import Body, encode
from .native import engine, split, tokenizer

OUT = Path('tests/reference/golden/v5')
SOURCE = Path('benchmark/samples/alice29.txt')
CASES = {'fast': [(2300, 2), (3000, 11), (20000, 19), (36000, 32)],
         'balanced': [(1100, 1), (3000, 11), (5000, 2), (18000, 16)], 'max': [(1100, 1), (9000, 2), (9000, 16)]}


def digest(payload):
    return dict(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()[:16])


def native(mode, ids, lanes):
    e, counts = engine(mode), split(mode, len(ids), lanes)
    at = np.cumsum([0, *counts])
    rows = np.concatenate([e.rows(ids[at[s]:at[s+1]].copy()) for s in range(lanes)])
    return e.code(ids, counts, rows)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('modes', nargs='*', default=list(CASES))
    p.add_argument('--update', action='store_true')
    a = p.parse_args()
    for mode in a.modes:
        ids = np.array(tokenizer(mode).encode(SOURCE.read_bytes().decode()), np.uint32)
        out, start = [], time.time()
        for i, (n, lanes) in enumerate(CASES[mode]):
            case = dict(tokens=n, lanes=lanes, **digest(native(mode, ids[:n], lanes)))
            if a.update and not i:
                at = np.cumsum([0, *split(mode, n, lanes)])
                reference = encode(Body(mode), [ids[at[s]:at[s+1]].tolist() for s in range(lanes)], engine(mode).prefix.tolist())
                assert digest(reference) == {k: case[k] for k in ('bytes', 'sha256')}, f'{mode}: the native engine differs from the reference'
            out.append(case)
        path = OUT/f'{mode}.json'
        if a.update:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dict(source=SOURCE.name, cases=out), indent=1)+'\n')
        else:
            assert json.loads(path.read_text())['cases'] == out, f'{mode}: payloads differ from {path}'
        print(mode, out, f'{time.time()-start:.0f} s', flush=True)


if __name__ == '__main__':
    main()
