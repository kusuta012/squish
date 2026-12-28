import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
from benchmark.v5.native import Engine, split
from reference.v5 import WAYS, Body, encode
from reference.warm import registry


class V5Tests(unittest.TestCase):
    def test_reference_reproduces_the_pinned_self_tests(self):
        for mode, pin in json.loads(Path('golden/v5.json').read_text()).items():
            with self.subTest(mode=mode):
                ids = json.loads(Path(f'golden/{mode}.json').read_text())['ids']
                prefix = [e['prefix'] for e in registry() if e['mode'] == mode][-1]
                for name, lanes, steps in (('short', 2, 20), ('long', 4, 264)):
                    if name == 'long' and mode != 'fast':
                        continue
                    text = [[ids[(i+s*i+s) % len(ids)] for i in range(steps)] for s in range(lanes)]
                    self.assertEqual(hashlib.sha256(encode(Body(mode), text, prefix)).hexdigest()[:16], pin[name])

    def test_native_engine_agrees_when_the_tables_overflow(self):
        follow = [1000+17*i for i in range(WAYS+9)]
        ids = np.array([t for i in range(3) for f in follow[i:]+follow[:4] for t in (500, f)]+[500], np.uint32)
        engine, counts = Engine('fast'), split('fast', len(ids), 3)
        self.assertEqual(max(counts)-min(counts), 1)
        parts = np.split(ids, np.cumsum(counts)[:-1])
        native, _ = engine.code(ids, counts, np.concatenate([engine.rows(p.copy()) for p in parts]))
        self.assertEqual(native, encode(Body('fast'), [p.tolist() for p in parts], engine.prefix.tolist()))


if __name__ == '__main__':
    unittest.main()
