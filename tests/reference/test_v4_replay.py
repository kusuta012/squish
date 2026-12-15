"""Tests for offline payload replay. No model downloads or inference."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from benchmark.v4 import replay
from benchmark.v4.mix import measure


class ReplayTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('node'), 'Node is required for the JS coder')
    def test_adaptive_payloads_match_reference_costs(self):
        # Exercise both CDF endpoints, multiple ranges and repeated contexts.
        ids=[0,1,0,1,3,0,1,0,1,3]*3
        obs=np.array([[t,t,1,4,t*2,2,8] for t in ids],np.int64)
        data=dict(sha=replay.DIGESTS['alice29.txt'],rate=replay.RATE,obs=obs,
                  counts=np.array([10,20]),mixed=False,vocab=4,
                  ideal=np.full(len(ids),2.),adjusted=np.full(len(ids),2.))
        expected=measure(data)
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'small.npz'
            np.savez(path,**data)
            result=replay.replay(path,'alice29.txt')
        self.assertEqual(set(result),set(expected))
        for method,stats in result.items():
            self.assertEqual(len(stats['lengths']),2)
            self.assertAlmostEqual(stats['cdf'],expected[method]['cdf'])
            self.assertEqual(stats['bytes'],sum(stats['lengths']))
        self.assertEqual(result['base'],result['bias'])
        self.assertEqual(result['ngram'],result['combined'])
        self.assertNotEqual(result['base']['sha256'],result['ngram']['sha256'])
