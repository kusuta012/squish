"""V4 golden traces (benchmark/v4/golden.py), the contract for the port.

The model part needs the weights and takes minutes, so it runs only with SQUISH_V4_GOLDEN_MODELS=1;
`python -m benchmark.v4.golden` checks the same thing from the command line.
"""
import json
import os
import unittest
import numpy as np
from benchmark.v4 import golden, sparse


def plain(obj):
    return json.loads(golden.dumps(obj))


class GoldenTests(unittest.TestCase):
    def test_contract_regenerates(self):
        self.assertEqual(golden.dumps(golden.contract()), (golden.OUT/'contract.json').read_text())

    def test_contract_covers_the_edge_cases(self):
        c = json.loads((golden.OUT/'contract.json').read_text())
        self.assertGreater(c['int8']['ties'], 100)
        names = [s['name'] for s in c['tables']['script']]
        self.assertEqual(names, ['tag replacement', 'way eviction', 'halving', 'all orders'])
        halving = c['tables']['script'][2]
        self.assertEqual(halving['before_last']['slot']['counts'][0], golden.COUNT_LIMIT)
        self.assertEqual(halving['slots'][0]['slot']['counts'], [32769, 2, 1])
        self.assertEqual(c['rule']['split'][0], [6601, 3, [2200, 2200, 2201]])

    def test_mixer_regenerates_from_stored_observations(self):
        for mode in golden.MODES:
            with self.subTest(mode=mode):
                obs, counts, vocab, meta = golden.load_obs(mode)
                ends = np.cumsum([0, *counts])
                self.assertEqual([golden.digest(golden.i64(obs[a:b])) for a, b in zip(ends, ends[1:])],
                                 meta['model']['obs'])
                mixed, _ = golden.mixer(obs, counts, vocab)
                self.assertEqual(plain(mixed), meta['mixer'])
                self.assertEqual(sparse.replay(dict(vocab=vocab, obs=obs, counts=np.array(counts)))['mismatches'], 0)

    def test_streams_end_unevenly_and_models_cross_a_rebase(self):
        for mode in golden.MODES:
            meta = json.loads((golden.OUT/f'{mode}.json').read_text())['model']
            self.assertEqual(meta['counts'], [2200, 2200, 2201])
            if meta['restart']:
                self.assertIsNone(meta['kv_rebase'])
            else:
                rebase = meta['kv_rebase']
                self.assertEqual(rebase['after_block_at'], 2*golden.WINDOW)
                self.assertEqual(rebase['first'][:golden.PINS], list(range(golden.PINS)))
                self.assertEqual(rebase['positions'], golden.WINDOW-1)

    @unittest.skipUnless(os.environ.get('SQUISH_V4_GOLDEN_MODELS'), 'set SQUISH_V4_GOLDEN_MODELS=1 (needs .models)')
    def test_model_traces_regenerate(self):
        for mode in golden.MODES:
            with self.subTest(mode=mode):
                record, data = golden.model_trace(mode)
                obs, _, _, meta = golden.load_obs(mode)
                self.assertEqual(plain(record), meta['model'])
                np.testing.assert_array_equal(data['obs'], obs)


if __name__ == '__main__':
    unittest.main()
