"""Int8 KV cache in the V4 probe: exact rounding and kernel agreement."""
import unittest
from fractions import Fraction
from unittest.mock import patch
import numpy as np
from benchmark.v4 import probe
from reference.model import Model
from reference.prepare import tables

class Kv8Tests(unittest.TestCase):
    def test_half_even_matches_exact_rounding(self):
        rng = np.random.default_rng(8)
        num = np.concatenate((rng.integers(-10**12, 10**12, 5000), [5, -5, 15, -15, 25, -25, 0]))
        den = np.concatenate((rng.integers(1, 10**6, 5000), [10]*6+[7]))
        expected = [round(Fraction(int(a), int(b))) for a, b in zip(num, den)]
        np.testing.assert_array_equal(probe.half_even(num, den), expected)

    def test_rows_keep_int8_levels_per_head(self):
        rng = np.random.default_rng(9)
        x = rng.integers(-2**31+1, 2**31-1, (50, 3, 64), dtype=np.int64).astype(np.int32)
        x[0, 0] = 0
        y = probe.int8_rows(x).astype(np.int64)
        scale = np.maximum(np.abs(x.astype(np.int64)).max(-1, keepdims=True), 1)
        self.assertTrue(np.all(np.abs(y) <= scale))
        levels = probe.half_even(y*127, scale)
        self.assertTrue(np.all(np.abs(levels) <= 127))
        np.testing.assert_array_equal(probe.int8_rows(x), probe.int8_rows(x.copy()))
        self.assertTrue(np.all(y[0, 0] == 0))

    def test_native_matches_numpy_with_int8_cache(self):
        rng = np.random.default_rng(10)
        lut = tables()
        angle = np.outer(np.arange(4096), 100000.**(-np.arange(32)/32))
        lut.update(cos=np.rint(np.cos(angle)*65536).astype(np.int64), sin=np.rint(np.sin(angle)*65536).astype(np.int64))
        model = probe.Probe(Model({'model.embed_tokens.weight': (None, None)}, lut))
        q, k, v = [rng.integers(-10000000, 10000000, (160, h, 64), dtype=np.int32) for h in (9, 3, 3)]
        def run(block):
            model.reset(32)
            model.pins, model.rolling, model.kv8 = 4, True, True
            return np.concatenate([model.attend(0, q[i:i+block], k[i:i+block], v[i:i+block], i, None)
                                   for i in range(0, len(q), block)])
        with patch.object(probe, 'native', None):
            expected = run(1)
        np.testing.assert_array_equal(run(32), expected)
        model.kv8 = False
        model.reset(32)
        plain = np.concatenate([model.attend(0, q[i:i+32], k[i:i+32], v[i:i+32], i, None) for i in range(0, 160, 32)])
        self.assertFalse(np.array_equal(plain, expected))

def rolling_model(window=32):
    lut = tables()
    angle = np.outer(np.arange(4096), 100000.**(-np.arange(32)/32))
    lut.update(cos=np.rint(np.cos(angle)*65536).astype(np.int64), sin=np.rint(np.sin(angle)*65536).astype(np.int64))
    model = probe.Probe(Model({'model.embed_tokens.weight': (None, None)}, lut))
    model.reset(window)
    model.pins, model.rolling, model.kv8 = 4, True, True
    return model


class RebaseTests(unittest.TestCase):
    """The int8 cache holds unrotated rows, so a base change never touches stored values."""
    def setUp(self):
        rng = np.random.default_rng(11)
        self.q, self.k, self.v = [rng.integers(-10000000, 10000000, (200, h, 64), dtype=np.int32) for h in (9, 3, 3)]

    def test_cache_holds_quantized_unrotated_rows_across_rebases(self):
        model = rolling_model()
        for i in range(0, 200, 8):  # W=32: bases change at 64, 96, 128, 160 and 192
            model.attend(0, self.q[i:i+8], self.k[i:i+8], self.v[i:i+8], i, None)
            k, v, pos = model.rows[0]
            np.testing.assert_array_equal(k, probe.int8_rows(self.k[pos]))
            np.testing.assert_array_equal(v, probe.int8_rows(self.v[pos]))
            self.assertEqual(list(pos[:4]), [0, 1, 2, 3])  # sinks stay pinned

    def test_quantizing_before_rotation_is_a_real_choice(self):
        model = rolling_model()
        positions = np.arange(40, 48)
        before = model.rotate(probe.int8_rows(self.k[:8]), positions)
        after = probe.int8_rows(model.rotate(self.k[:8], positions))
        self.assertFalse(np.array_equal(before, after))

    def test_outputs_do_not_depend_on_batching_around_rebases(self):
        def run(block):
            model = rolling_model()
            return np.concatenate([model.attend(0, self.q[i:i+block], self.k[i:i+block], self.v[i:i+block], i, None)
                                   for i in range(0, 192, block)])
        with patch.object(probe, 'native', None):
            one = run(1)
            np.testing.assert_array_equal(run(8), one)
        np.testing.assert_array_equal(run(32), one)


if __name__ == '__main__':
    unittest.main()
