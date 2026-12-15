"""Lockstep shared adaptation: exactness against the per-stream code and
causality, so a decoder can rebuild every step before decoding it."""
import unittest
from unittest.mock import patch
import numpy as np
from benchmark.v4 import shared, sweep
from benchmark.v4.mix import measure
from reference.fixed import TOTAL
from reference.prepare import tables

def observed(rng, counts, vocab=97):
    tokens = rng.integers(0, 12, sum(counts)).astype(np.int32)
    tokens[::5] = rng.integers(0, vocab, len(tokens[::5]))
    logits = rng.integers(-3000000, 3000000, (len(tokens), vocab), dtype=np.int32)
    return tokens, logits

def score(tokens, logits, counts, lut, lib):
    """Per-stream base intervals plus shared lockstep bias, as positions.py does."""
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    order = [(r, s) for r in range(max(counts)) for s in range(len(counts)) if r < counts[s]]
    idx = np.array([starts[s]+r for r, s in order])
    obs = np.zeros((len(tokens), 7), np.int64)
    obs[:, 0] = tokens
    obs[:, 1:4] = sweep.intervals(logits.copy(), tokens, np.zeros(logits.shape[1], np.int32), lut, 0, lib)
    x = np.ascontiguousarray(logits[idx])
    bias = np.zeros(logits.shape[1], np.int32)
    live = [sum(r < c for c in counts) for r in range(max(counts))]
    start = 0
    for n in live:
        seg = slice(start, start+n)
        xs = np.ascontiguousarray(x[seg])
        obs[idx[seg], 4:7] = shared.lockstep(xs, np.ascontiguousarray(tokens[idx[seg]]), bias, lut, sweep.RATE, n, lib)
        start += n
    ideal = np.ones(len(tokens))
    return dict(vocab=logits.shape[1], mixed=False, obs=obs, counts=np.array(counts), ideal=ideal, adjusted=ideal)

class SharedTests(unittest.TestCase):
    def test_one_group_equals_sequential_bias(self):
        rng = np.random.default_rng(3)
        lut = tables()
        tokens, logits = observed(rng, [80])
        for lib in (shared.native, None):
            a, b = logits.copy(), logits.copy()
            bias_a, bias_b = np.zeros(97, np.int32), np.zeros(97, np.int32)
            expected = sweep.intervals(a, tokens, bias_a, lut, sweep.RATE, lib)
            got = shared.lockstep(b, tokens, bias_b, lut, sweep.RATE, 1, lib)
            for u, v in ((expected, got), (a, b), (bias_a, bias_b)):
                np.testing.assert_array_equal(u, v)

    def test_native_matches_numpy_with_ragged_groups(self):
        if not shared.native:
            self.skipTest('no native kernels')
        rng = np.random.default_rng(4)
        lut = tables()
        tokens, logits = observed(rng, [9, 10, 9, 10, 10])
        native = score(tokens, logits, [9, 10, 9, 10, 10], lut, shared.native)
        with patch.object(shared, 'native', None):
            plain = score(tokens, logits, [9, 10, 9, 10, 10], lut, None)
        np.testing.assert_array_equal(native['obs'], plain['obs'])

    def test_single_stream_equals_per_stream_measure(self):
        rng = np.random.default_rng(5)
        tokens, logits = observed(rng, [150])
        data = score(tokens, logits, [150], tables(), shared.native)
        self.assertEqual(shared.measure_shared(data), measure(data))

    def test_no_stream_sees_a_token_of_its_own_step(self):
        rng = np.random.default_rng(6)
        lut = tables()
        counts = [40, 41, 40]
        starts = [0, 40, 81]
        tokens, logits = observed(rng, counts)
        base = score(tokens, logits, counts, lut, shared.native)
        trace = []
        shared.measure_shared(base, trace)
        before = {(t, s): ab for t, s, ab in trace}
        t, s = 20, 1
        changed = tokens.copy()
        changed[starts[s]+t] = (changed[starts[s]+t]+1) % 97
        other = score(changed, logits, counts, lut, shared.native)
        trace = []
        shared.measure_shared(other, trace)
        after = {(u, v): ab for u, v, ab in trace}
        for (u, v), ab in before.items():
            if u < t or (u == t and v != s):
                self.assertEqual(after[u, v], ab, (u, v))
        rows = [starts[v]+t for v in range(3) if v != s]
        np.testing.assert_array_equal(base['obs'][rows], other['obs'][rows])
        self.assertTrue(any(after[u, v] != before[u, v] for u, v in before if u > t))

    def test_unbounded_slots_equal_exact_tables(self):
        rng = np.random.default_rng(11)
        lut = tables()
        counts = [300, 280, 310]
        tokens, logits = observed(rng, counts)
        data = score(tokens, logits, counts, lut, None)
        exact = shared.measure_shared(data)
        self.assertEqual(shared.measure_shared(data, tables=shared.BoundedTables(bits=24, ways=4096)), exact)
        # Few slots and ways force collisions, evictions and different totals.
        small = shared.measure_shared(data, tables=shared.BoundedTables(bits=4, ways=2))
        self.assertNotEqual(small['combined'], exact['combined'])
        self.assertEqual(small['base'], exact['base'])

    def test_sparse_upload_reproduces_every_interval(self):
        from benchmark.v4 import sparse
        rng = np.random.default_rng(12)
        counts = [300, 280, 310]
        tokens, logits = observed(rng, counts)
        data = score(tokens, logits, counts, tables(), None)
        for bits, ways in ((17, 16), (4, 2)):  # the second forces collisions and evictions
            r = sparse.replay(data, bits, ways)
            self.assertEqual((r['symbols'], r['mismatches']), (sum(counts), 0))
            self.assertLessEqual(r['upload_max'], 3*(4+5*(4+4*ways)))

    def test_one_table_layout_everywhere(self):
        import re
        from pathlib import Path
        from benchmark.v4 import ngram
        self.assertEqual(ngram.HEADER.read_text(), ngram.header())
        t = shared.BoundedTables()
        self.assertEqual((t.bits, t.ways, len(t.slots)), (ngram.SLOT_BITS, ngram.WAYS, ngram.ORDERS))
        # Python users take the layout from ngram.py, never from literals.
        for name in ('shared.py', 'positions.py', 'sparse.py'):
            text = (Path(ngram.__file__).parent/name).read_text()
            self.assertIsNone(re.search(r'BoundedTables\((?:bits=)?\d|range\(1, 6\)|0x9E3779B1|= 17, 16', text), name)
        # The WASM mixer agrees until it includes ngram.h itself.
        c = (Path(ngram.__file__).parent/'mixer'/'mixer.c').read_text()
        if 'ngram.h' not in c:
            defs = dict(re.findall(r'#define (BITS|WAYS|ORDERS) (\d+)', c))
            self.assertEqual(defs, {'BITS': str(ngram.SLOT_BITS), 'WAYS': str(ngram.WAYS), 'ORDERS': str(ngram.ORDERS)})

    def test_bounded_slots_halve_and_evict(self):
        t = shared.BoundedTables(bits=8, ways=2)
        history = (5,)
        for token in [7]*65535+[7, 9, 3]:
            t.update(history, token)
        index, tag = t.locate(history, 1)
        self.assertEqual(t.slots[1][index], [tag, [7, 3], [32769, 1]])
        self.assertEqual(t.predict(history, 7)[1], (1, 1, 32769, 32770))

    def test_match_predicts_a_repeat_and_never_reads_ahead(self):
        rng = np.random.default_rng(12)
        piece = rng.integers(0, 90, 40).tolist()
        # Stream 0 repeats itself; streams 1 and 2 copy it in lockstep, so
        # their matching symbols are decoded in the same step and unusable.
        tokens = piece+piece+piece+piece+piece+piece
        counts = [80, 80, 80]
        m = shared.MatchModel()
        m.start(tokens, counts)
        guesses = []
        for t in range(80):
            preds = {s: m.predict(s) for s in range(3)}
            for s, g in preds.items():
                if g is not None:
                    ptr = m.ptr[s]
                    self.assertLess(ptr-m.starts[m.stream_of[ptr]], m.done[m.stream_of[ptr]])
                    guesses.append((s, t, g[0] == tokens[m.starts[s]+t]))
            for s in range(3):
                m.update(s, tokens[m.starts[s]+t])
        own = [ok for s, t, ok in guesses if s == 0]
        self.assertTrue(own and all(own))
        self.assertGreater(len(own), 25)

    def test_match_row_leaves_other_predictors_alone(self):
        rng = np.random.default_rng(13)
        lut = tables()
        counts = [200, 190]
        tokens, logits = observed(rng, counts)
        data = score(tokens, logits, counts, lut, None)
        plain = shared.measure_shared(data, tables=shared.BoundedTables())
        matched = shared.measure_shared(data, tables=shared.BoundedTables(), match=shared.MatchModel(minimum=4))
        for name in ('base', 'ngram', 'bias'):
            self.assertEqual(matched[name], plain[name])

if __name__ == '__main__':
    unittest.main()
