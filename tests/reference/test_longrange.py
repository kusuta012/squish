from pathlib import Path
import json
import random
import unittest

from reference.longrange import MIN, apply, boundary, golden, parse


class LongRangeTest(unittest.TestCase):
    def test_vectors_match_reference(self):
        self.assertEqual(golden(), json.loads(Path('golden/longrange.json').read_text()))

    def test_parse_rebuilds_on_character_boundaries(self):
        rng = random.Random(11)
        words = ['tide', 'harbour ', 'é', '🌊', '\n', 'the ferry left at seven ', '水', '-']
        for _ in range(200):
            data = ''.join(rng.choice(words) for _ in range(rng.randrange(0, 300))).encode()
            matches, runs = parse(data)
            self.assertEqual(apply(b''.join(runs), matches), data)
            self.assertEqual(len(runs), len(matches) + 1)
            at = 0
            for run, (gap, length, distance) in zip(runs, matches):
                self.assertEqual(len(run), gap)
                at += gap
                self.assertTrue(length >= MIN and 1 <= distance <= at)
                self.assertTrue(boundary(data, at) and boundary(data, at + length))
                at += length
            for run in runs:
                run.decode()


if __name__ == '__main__':
    unittest.main()
