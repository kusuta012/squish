from pathlib import Path
import json
import unittest
import numpy as np

from reference.coder import encode, decode
from reference.fixed import TOTAL
from reference.warm import golden, registry


class WarmTest(unittest.TestCase):
    def test_vectors_match_reference(self):
        self.assertEqual(golden(), json.loads(Path('golden/warm.json').read_text()))

    def test_registry_is_append_only(self):
        entries = registry()
        self.assertEqual([e['index'] for e in entries], list(range(len(entries))))
        self.assertEqual([(e['mode'], e['prefix']) for e in entries[:2]], [('fast', []), ('max', [])])
        for e in entries:
            meta = json.loads(Path(f"golden/{e['mode']}.json").read_text())
            self.assertEqual((e['modelId'], e['modelSha256'], e['bpeSha256']),
                             (meta['modelId'], meta['modelSha256'], meta['bpeSha256']))

    def test_short_termination_round_trips(self):
        rng = np.random.default_rng(7)
        row = np.full(4, TOTAL//4, dtype=np.uint32)
        self.assertEqual(encode([], []), b'\0')
        for n in range(1, 200):
            ids = [int(t) for t in rng.integers(0, 4, n)]
            data = encode(ids, [row]*n)
            self.assertTrue(data and (len(data) == 1 or data[-1]))
            self.assertEqual(decode(data, [row]*n), ids)


if __name__ == '__main__':
    unittest.main()
