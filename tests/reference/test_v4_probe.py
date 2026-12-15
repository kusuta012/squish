"""Tests for the V4 experiments. No benchmark downloads needed."""
import unittest
from unittest.mock import patch
from collections import Counter
import numpy as np
from benchmark.v4 import probe, sweep
from benchmark.v4.mix import Ngrams, Mixer
from reference.fixed import frequencies, TOTAL
from reference.prepare import tables
from reference.model import Model

class ProbeTests(unittest.TestCase):
    def test_partial_projection_tiles(self):
        rng=np.random.default_rng(17)
        model=probe.Probe(Model({'model.embed_tokens.weight':(None,None)},tables()))
        for rows,cols,width in [(1,1,4),(7,33,32),(32,64,64),(39,49,128)]:
            x=rng.integers(-500000,500000,(rows,width),dtype=np.int32)
            x[0]=0
            w=rng.integers(-127,128,(cols,width),dtype=np.int8)
            scale=rng.integers(1,50000,cols,dtype=np.int32)
            # Cover maximal signed products in consecutive lanes.
            if rows>1:
                x[1]=np.resize([-127,127],width)
                w[0]=x[1]
            weight=(w,scale)
            model.packed.clear()
            np.testing.assert_array_equal(model.linear(x,weight),probe.fixed.linear(x,weight))

    def test_integer_observations(self):
        rng=np.random.default_rng(52)
        logits=rng.integers(-2000000,2000000,(100,257),dtype=np.int32)
        targets=rng.integers(0,257,len(logits),dtype=np.int32)
        lut=tables()
        for rate in (0,sweep.RATE):
            bias=np.zeros(257,np.int32)
            x=logits.copy()
            stats=sweep.intervals(x,targets,bias,lut,rate)
            ref=logits.copy()
            bias2=np.zeros_like(bias)
            plain=sweep.intervals(ref,targets,bias2,lut,rate,None)
            for a,b in ((stats,plain),(bias,bias2),(x,ref)):
                np.testing.assert_array_equal(a,b)
            low,count,total=stats.T
            mass=TOTAL-257
            start=targets+low*mass//total
            end=targets+1+(low+count)*mass//total
            cum=frequencies(x,lut).cumsum(axis=1)
            np.testing.assert_array_equal(end,cum[np.arange(len(x)),targets])
            np.testing.assert_array_equal(start,np.pad(cum,((0,0),(1,0)))[np.arange(len(x)),targets])
            if rate:
                np.testing.assert_array_equal(x[0],logits[0])
                self.assertTrue(np.any(x[1:]!=logits[1:]))

    def test_attention_across_eviction_and_batch_boundaries(self):
        rng=np.random.default_rng(92)
        for dim,heads,groups in [(32,4,4),(64,6,6),(64,9,3)]:
            model=probe.Probe(Model({'model.embed_tokens.weight':(None,None)},tables()))
            q,k,v=[rng.integers(-10000000,10000000,(91,h,dim),dtype=np.int32) for h in (heads,groups,groups)]
            def run(block,pins):
                model.reset(37)
                model.pins=pins
                return np.concatenate([model.attend(0,q[i:i+block],k[i:i+block],v[i:i+block],i,None)
                                       for i in range(0,len(q),block)])
            for pins in (0,4):
                with patch.object(probe,'native',None):
                    expected=run(1,pins)
                for block in (17,91):
                    np.testing.assert_array_equal(run(block,pins),expected)

    def test_rolling_positions_match_absolute_before_the_window_fills(self):
        rng=np.random.default_rng(5)
        lut=tables()
        size=32
        angle=np.outer(np.arange(4096),100000.**(-np.arange(size)/size))
        lut.update(cos=np.rint(np.cos(angle)*65536).astype(np.int64),sin=np.rint(np.sin(angle)*65536).astype(np.int64))
        q,k,v=[rng.integers(-10000000,10000000,(60,h,64),dtype=np.int32) for h in (9,3,3)]
        model=probe.Probe(Model({'model.embed_tokens.weight':(None,None)},lut))
        def run(rolling,block):
            model.reset(64)
            model.pins=4
            model.rolling=rolling
            out=[]
            for i in range(0,len(q),block):
                a,b=(q[i:i+block],k[i:i+block]) if rolling else (model.rotate(q[i:i+block],np.arange(i,i+len(q[i:i+block]))),
                                                                   model.rotate(k[i:i+block],np.arange(i,i+len(k[i:i+block]))))
                out.append(model.attend(0,a,b,v[i:i+block],i,None))
            return np.concatenate(out)
        np.testing.assert_array_equal(run(True,16),run(False,16))

    def test_rolling_sinks_across_eviction_batch_and_base_boundaries(self):
        rng=np.random.default_rng(93)
        lut=tables()
        for fast,dim,heads,groups in [(True,32,4,4),(False,64,9,3)]:
            size=4 if fast else 32
            angle=np.outer(np.arange(4096),10000.**(-np.arange(size)/size))
            lut.update(cos=np.rint(np.cos(angle)*65536).astype(np.int64),sin=np.rint(np.sin(angle)*65536).astype(np.int64))
            weights={'embed_out.weight':(None,None),'gpt_neox.embed_in.weight':(None,None)} if fast else {'model.embed_tokens.weight':(None,None)}
            model=probe.Probe(Model(weights,lut))
            q,k,v=[rng.integers(-10000000,10000000,(200,h,dim),dtype=np.int32) for h in (heads,groups,groups)]
            def run(block,pins):
                model.reset(32)
                model.pins=pins
                model.rolling=True
                return np.concatenate([model.attend(0,q[i:i+block],k[i:i+block],v[i:i+block],i,None)
                                       for i in range(0,len(q),block)])
            for pins in (0,4):
                with patch.object(probe,'native',None):
                    expected=run(1,pins)
                for block in (16,32):
                    np.testing.assert_array_equal(run(block,pins),expected)
            # Distances stay below the window, so a far range scores like a near one.
            self.assertTrue(np.all(np.isfinite(expected)))

    def test_causal_counts(self):
        ids=list(range(100))+[1,3,1,3,7,1,3,1,3,7]*20
        state=Ngrams()
        history=[]
        for token in ids:
            predicted=state.predict_then_update(token)
            expected=[]
            for length in range(6):
                counts=Counter(history[i] for i in range(length,len(history))
                               if history[i-length:i]==history[len(history)-length:])
                if counts:
                    expected.append((length,sum(n for k,n in counts.items() if k<token),
                                     counts[token],sum(counts.values())))
            self.assertEqual(predicted,expected)
            history.append(token)

    def test_mixer_reserves_a_count_per_symbol(self):
        mass=TOTAL-4
        hist=[1,2,0,3]
        prev=0
        for token in range(4):
            rows=[(i,sum(hist[:token]),hist[token],sum(hist)) for i in range(6)]
            a,b,_=Mixer(mass).apply(token*mass//4,(token+1)*mass//4,.25,rows)
            self.assertEqual(prev,a+token)
            self.assertGreater(b+token+1,prev)
            prev=b+token+1
        self.assertEqual(prev,TOTAL)
