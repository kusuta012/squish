from pathlib import Path
import json
import unittest
import numpy as np

from reference.match import Matcher, mix, golden
from reference.fixed import TOTAL


class MatchTest(unittest.TestCase):
    def test_recent_context_and_per_order_counters(self):
        state = Matcher()
        text = [4,3,2,1,8,4,3,2,1,7,4,3,2,1]
        guesses = [state.step(t) for t in [0]+text]
        self.assertEqual(guesses[9][0], 8)
        self.assertEqual(guesses[-1][0], 7)
        self.assertEqual(state.tries, [1,0,0])
        self.assertEqual(state.hits, [0,0,0])
        state.step(7)
        self.assertEqual(state.hits, [1,0,0])

    def test_overlaps_and_mass(self):
        state = Matcher()
        row = np.array([1, 3, 4, TOTAL-8], dtype=np.uint32)
        for token in [0]+[1]*50:
            predicted, weight, length = state.step(token)
            out = mix(row, predicted, weight)
            self.assertEqual(int(out.sum()), TOTAL)
            self.assertGreaterEqual(int(out.min()), 1)
            if length >= 16:
                self.assertGreater(weight, 240)
        self.assertTrue(all(n>0 for n in state.hits))
        self.assertEqual(state.tries, state.hits)

    def test_frozen_frequencies_and_coder(self):
        self.assertEqual(golden(), json.loads(Path('golden/match.json').read_text()))
