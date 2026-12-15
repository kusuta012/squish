"""Tests for the bounded-position runner and merge. No models needed."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from reference.prepare import tables
from benchmark.v4 import positions, report
from benchmark.v4.sweep import DIGESTS, RATE

def result(**over):
    r = dict(mode='max', input='alice29.txt', sha256=DIGESTS['alice29.txt'], limit=131072, bytes=131072,
             tokens=36000, window=1024, streams=1, pins=4, rolling=True, restart=0, rate=RATE,
             elapsed=1.0, m5_seconds=2.0,
             bpb={k: dict(ideal=0.9, cdf=0.9, coded=0.9) for k in ('base', 'ngram', 'bias', 'combined')},
             bytes_cdf={k: 14745.6 for k in ('base', 'ngram', 'bias', 'combined')})
    r.update(over)
    return r

class Toy:
    """Deterministic stand-in for probe.Probe: logits depend on every token
    since the last reset, so a missed or extra reset changes the result."""
    def __init__(self, vocab=61):
        self.vocab = vocab
        self.lut = tables()
        self.output = [np.zeros(vocab)]
    def reset(self, window):
        self.rows, self.position = {}, 0
    def logits(self, tokens):
        out = []
        for t in tokens:
            self.rows[self.position] = t
            self.position += 1
            h = sum((p+1)*(v+3) for p, v in self.rows.items())
            out.append((np.arange(self.vocab)*7919+h*104729) % 4000003 - 2000000)
        return np.array(out, np.int32)

class PositionsTests(unittest.TestCase):
    def test_shared_single_stream_with_restart_equals_per_stream(self):
        rng = np.random.default_rng(5)
        part = rng.integers(0, 61, 700).tolist()
        for restart in (0, 128, 300):
            a = SimpleNamespace(window=512, restart=restart)
            runs = [f(a, Toy(), [11, 12], [part], 61, lambda n: None)
                    for f in (positions.score_streams, positions.score_shared)]
            for x, y in zip(*runs):
                self.assertTrue(np.array_equal(np.concatenate(x), np.concatenate(y)), restart)

    def test_shared_restart_resets_every_stream(self):
        rng = np.random.default_rng(6)
        parts = [rng.integers(0, 61, n).tolist() for n in (300, 290, 10)]
        a = SimpleNamespace(window=512, restart=100)
        stats, _, _ = positions.score_shared(a, Toy(), [11], parts, 61, lambda n: None)
        # Base intervals (columns 1-3) depend only on the neural state, so each
        # stream must match a lone stream restarted at the same offsets.
        for s, part in enumerate(parts):
            alone, _, _ = positions.score_streams(a, Toy(), [11], [part], 61, lambda n: None)
            self.assertTrue(np.array_equal(stats[s][:, :4], np.concatenate(alone)[:, :4]))
    def test_prefix_stops_at_a_character_boundary(self):
        raw = 'aé€😀'.encode()
        for limit in range(1, len(raw)+1):
            text = positions.prefix_text(raw, limit)
            self.assertTrue(raw.startswith(text.encode()))
            self.assertGreaterEqual(len(text.encode()), limit-3)
        self.assertEqual(positions.prefix_text(raw, 0), raw.decode())

    def test_names_cover_every_axis(self):
        a = positions.parser().parse_args(['--mode', 'fast', '--input', 'book1', '--window', '512',
                                           '--streams', '8', '--absolute', '--restart', '508', '--limit', '0'])
        self.assertEqual(positions.name_of(a), 'fast-book1-0-w512-s8-p4-abs-r508')
        a = positions.parser().parse_args(['--mode', 'max', '--input', 'py315.rst', '--window', '1024',
                                           '--streams', '32', '--shared'])
        self.assertEqual(positions.name_of(a), 'max-py315.rst-131072-w1024-s32-p4-roll-shared')

    def test_auto_streams_and_bounded_tables_are_named(self):
        a = positions.parser().parse_args(['--mode', 'balanced', '--input', 'book1', '--window', '1024', '--streams', '0',
                                           '--cap', '48', '--shared', '--kv8', '--tables', 'bounded', '--limit', '0'])
        self.assertEqual(positions.name_of(a), 'balanced-book1-0-w1024-sauto48-p4-roll-shared-kv8-bounded')
        self.assertEqual([positions.streams_for(n, 32) for n in (0, 4095, 8192, 40000, 10**6)], [1, 1, 2, 9, 32])
        self.assertEqual([positions.streams_for(n, 32, 512) for n in (100, 750, 2700, 8000)], [1, 1, 5, 15])
        a = positions.parser().parse_args(['--mode', 'fast', '--input', 'island.txt', '--window', '1024', '--streams', '0',
                                           '--per-stream', '512', '--shared', '--tables', 'bounded', '--limit', '500'])
        self.assertEqual(positions.name_of(a), 'fast-island.txt-500-w1024-sauto32m512-p4-roll-shared-bounded')

    def test_restart_estimate_charges_each_piece_from_an_empty_cache(self):
        cal = json.loads((Path(report.__file__).parent/'calibration.json').read_text())
        plain = report.estimate(cal, 'fast', 1024, 8, [5000]*8)
        cut = report.estimate(cal, 'fast', 1024, 8, [5000]*8, restart=1020)
        self.assertLess(cut, plain)
        self.assertEqual(report.estimate(cal, 'fast', 1024, 8, [5000]*8, restart=10**6), plain)
        # Restarting at the window costs the same as never restarting within one window.
        self.assertEqual(report.estimate(cal, 'fast', 1024, 8, [1000]*8, restart=1020),
                         report.estimate(cal, 'fast', 1024, 8, [1000]*8))

    def test_merge_flags_duplicates_and_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for i, r in enumerate([result(), result(), result(streams=8), result(streams=8, shared=True)]):
                (tmp/f'a{i}').mkdir()
                (tmp/f'a{i}'/'r.json').write_text(json.dumps(r))
            report.positions([tmp], tmp/'out')
            rows = json.loads((tmp/'out'/'positions.json').read_text())
            self.assertEqual([(r['streams'], r.get('shared', False)) for r in rows], [(1, False), (8, False), (8, True)])
            self.assertIn('| max | 1024 | 8 | 4,500 | per stream | i32 | 4 | roll |', (tmp/'out'/'positions.md').read_text())
            self.assertIn('Duplicate runs', (tmp/'out'/'positions.md').read_text())
            near = result()
            near['bpb']['base']['ideal'] += 1e-15
            (tmp/'a0'/'n.json').write_text(json.dumps(near))
            report.positions([tmp], tmp/'out1')
            bad = result()
            bad['bpb']['combined']['cdf'] += 1e-9
            (tmp/'a0'/'s.json').write_text(json.dumps(bad))
            with self.assertRaises(SystemExit):
                report.positions([tmp], tmp/'out2')
            self.assertIn('Mismatched runs', (tmp/'out2'/'positions.md').read_text())

if __name__ == '__main__':
    unittest.main()
