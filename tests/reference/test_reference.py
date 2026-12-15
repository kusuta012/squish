import unittest
from pathlib import Path
import random
import numpy as np

from reference.fixed import divide, frequencies, norm, Q, TOTAL, linear
from reference.prepare import tables, quantize, source
from reference.bpe import BPE
from reference.coder import encode, decode
from reference.model import Model


class Arithmetic(unittest.TestCase):
    def test_rounding(self):
        np.testing.assert_array_equal(divide(np.arange(-5, 6), 2),
                                      [-3,-2,-2,-1,-1,0,1,1,2,2,3])

    def test_norm(self):
        lut = tables()
        x = np.array([[0]*64, [-2*Q,2*Q]*32, [1]*64], dtype=np.int32)
        result = norm(x, np.full(64, Q), lut)
        np.testing.assert_array_equal(result[:, 0], [0,-Q,316])
        self.assertTrue(np.issubdtype(result.dtype, np.signedinteger))

    def test_large_residual(self):
        high = 2**31 - 1
        row = np.array([[-high, high]*288],dtype=np.int32)
        result = norm(row, np.full(576,Q), tables())
        np.testing.assert_array_equal(result[0,:2], [-Q,Q])

    def test_linear(self):
        w = quantize(np.array([[1.,-1.],[0.,0.]]))
        out = linear(np.array([[2*Q,-2*Q],[0,0]]), w)
        np.testing.assert_array_equal(out, [[4*Q,0],[0,0]])

    def test_frequencies(self):
        x = np.zeros((3,49152), dtype=np.int32)
        x[1,7] = 100*Q
        x[2] = np.linspace(-100*Q,100*Q,49152,dtype=np.int32)
        f = frequencies(x, tables())
        self.assertEqual(f.dtype, np.uint32)
        self.assertTrue((f >= 1).all())
        self.assertTrue((f.sum(-1) == TOTAL).all())
        self.assertEqual(f[1,7], TOTAL-49151)
        self.assertEqual(np.ptp(f[0]),1)
        for row, expected in zip(x, f):
            np.testing.assert_array_equal(frequencies(row[None,:], tables())[0], expected)

    def test_coder(self):
        r = random.Random(887)
        for n in (0, 1, 7, 2000):
            fs = [[1, TOTAL-3, 2] if i%2 else [TOTAL//2, TOTAL//2-1, 1] for i in range(n)]
            symbols = [r.randrange(3) for _ in fs]
            self.assertEqual(decode(encode(symbols, fs), fs), symbols)


class Checkpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path('.models/max')
        cls.tokenizer = BPE(cls.root / 'tokenizer.json')

    def test_bytes(self):
        for text in ['', '🦔\u200d🌊\x00', '\r\n \t', 'cafe\u0301', ' café', '١42',
                     '<|endoftext|>', 'हिंदी\ufeff', Path('benchmark/island.txt').read_text()]:
            self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(text)), text)
        self.assertEqual(self.tokenizer.encode('123'), sum(map(self.tokenizer.encode, '123'), []))

    def test_fast_bytes(self):
        fast = BPE(Path('.models/fast/tokenizer.json'))
        for s in ['e\u0301', 'é', '  12', ' '*30, '\ufeff', '🌊', '<|padding|>']:
            self.assertEqual(fast.decode(fast.encode(s)),s)
        self.assertNotEqual(fast.encode('e\u0301'),fast.encode('é'))

    def test_position_and_decode(self):
        weights = source(self.root)
        model = Model({k:quantize(v) for k,v in weights.items()}, tables())
        ids = [0] + self.tokenizer.encode('Rain falls.')
        layers = {}
        f = model.forward(ids[:-1], trace=layers)
        self.assertEqual(f.shape, (len(ids)-1,49152))
        self.assertEqual(len(layers), 30)
        stream = model.stream()
        for i, token in enumerate(ids[:-1]):
            np.testing.assert_array_equal(stream.step(token), f[i])
        data = encode(ids[1:], f)
        got = model.decode(data, len(ids)-1)
        self.assertEqual(got, ids[1:])
