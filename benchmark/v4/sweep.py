"""Capture causal integer observations. No stream format or model files change.

Superseded for new decisions by positions.py (rolling positions, shared adaptation, int8, bounded tables);
kept to reproduce ablation.md, which uses absolute positions with pinned rows."""
import argparse
import fcntl
import ctypes as ct
import hashlib
import time
import numpy as np
from .probe import ROOT, native, ptr, load, resets, fixed
from pathlib import Path

DIGESTS = {name: sha for sha,name in (line.split() for line in Path('benchmark/v4/SHA256SUMS').read_text().splitlines())}
RATE = 8192
# Short texts outside the ablation corpus. replay.py and inputs.py iterate DIGESTS only.
EXTRA = {'island.txt': ('438d2d33f62ec920b2b4c04ab9541c0a392e7fd9275101994201114b0a45486a', Path('benchmark/island.txt'))}
INPUTS = {**DIGESTS, **{name: sha for name, (sha, _) in EXTRA.items()}}

def input_path(name):
    return EXTRA[name][1] if name in EXTRA else ROOT/'input'/name
if native:
    native.intervals.argtypes = [ct.c_void_p]*5+[ct.c_int]*3
    native.intervals.restype = None

def intervals(x, targets, bias, lut, rate, lib=native):
    out=np.empty((len(x),3),np.int64)
    if lib:
        lib.intervals(ptr(x),ptr(targets),ptr(bias),ptr(lut['exp']),ptr(out),len(x),x.shape[1],rate)
    else:
        for i,(row,target) in enumerate(zip(x,targets)):
            if rate:
                row[:]=fixed.clip(row.astype(np.int64)+bias)
            w=fixed.exp_weights(row,lut)
            total=int(w.sum())
            out[i]=w[:target].sum(),w[target],total
            if rate:
                bias-=fixed.divide(w*rate,total).astype(np.int32)
                bias[target]+=rate
                np.clip(bias,-131072,131072,out=bias)
    return out

def observations(x, tokens, bias, lut, adaptive):
    targets=np.asarray(tokens,dtype=np.int32)
    assert len(targets)==len(x) and x.dtype==np.int32
    data=np.zeros((len(x),7), np.int64)
    data[:,0]=targets
    data[:,1:4]=intervals(x,targets,bias,lut,0)
    raw=loss(x,targets)
    adjusted=None
    if adaptive:
        data[:,4:7]=intervals(x,targets,bias,lut,RATE)
        adjusted=loss(x,targets)
    return data,raw,adjusted

def loss(x,targets):
    # Offline diagnostics only. Neither predictions nor updates use these values.
    ideal=[]
    for i in range(0,len(x),32):
        logits=x[i:i+32].astype(np.float64)/fixed.Q
        logits-=logits.max(1,keepdims=True)
        actual=logits[np.arange(len(logits)),targets[i:i+32]]
        ideal.append((np.log(np.exp(logits,out=logits).sum(1))-actual)/np.log(2))
    return np.concatenate(ideal)

def repeats(ids):
    seen=set()
    for j in range(len(ids)-31):
        key=tuple(ids[j:j+32])
        if key in seen:
            return True
        seen.add(key)
    return False

def segments(mode,bpe,ids,window,streams):
    if window!=128:
        return [ids[i*len(ids)//streams:(i+1)*len(ids)//streams] for i in range(streams)],False
    parts=[ids[i:i+128] for i in range(0,len(ids),128)]
    if mode=='max' and not any(map(repeats,parts)):
        parts=resets.chunks(bpe,ids,128)
    return parts,any(map(repeats,parts))

def run(mode,model,bpe,prefix,name,window,streams):
    dest=ROOT/('scores' if not model.pins else f'pin{model.pins}')/f'{mode}-{name}-{window}-{streams}.npz'
    adaptive=(streams==1 or model.pins>0) and window!=128
    if dest.exists():
        with np.load(dest) as previous:
            assert str(previous['sha'])==DIGESTS[name] and int(previous['rate'])==RATE
            if not adaptive or ('adjusted' in previous and previous['adjusted'].size):
                return
        print('Adding ideal bias diagnostic',dest.stem,flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    raw=(ROOT/'input'/name).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==DIGESTS[name]
    ids=bpe.encode(raw.decode())
    assert bpe.decode(ids).encode()==raw
    parts,mixed=segments(mode,bpe,ids,window,streams)
    print(dest.stem,len(ids),'tokens',len(parts),'streams',flush=True)
    vocab=len(model.output[0])
    start=last=time.monotonic()
    stats=[]
    losses=[]
    adjusted=[]
    done=0
    for part in parts:
        model.reset(512 if window==128 else window)
        bias=np.zeros(vocab,np.int32)
        inputs=[0,*prefix,*part[:-1]]
        for i in range(0,len(inputs),256):
            logits=model.logits(inputs[i:i+256])
            skip=max(0,len(prefix)-i)
            a=max(i-len(prefix),0)
            targets=part[a:a+len(logits)-skip]
            record,ideal,biased=observations(logits[skip:],targets,bias,model.lut,adaptive)
            if adaptive:
                adjusted.append(biased)
            stats.append(record)
            losses.append(ideal)
            done+=len(targets)
            if time.monotonic()-last>30:
                last=time.monotonic()
                print(dest.stem,done,'/',len(ids),int(done/(last-start)),'tok/s',flush=True)
    elapsed=time.monotonic()-start
    obs=np.concatenate(stats)
    assert np.array_equal(obs[:,0],ids)
    ideal=np.concatenate(losses)
    counts=np.array(list(map(len,parts)))
    if dest.exists():
        with np.load(dest) as previous:
            np.testing.assert_array_equal(previous['obs'],obs)
            np.testing.assert_array_equal(previous['ideal'],ideal)
    tmp=dest.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,obs=obs,ideal=ideal,counts=counts,mixed=mixed,vocab=vocab,size=len(raw),
                        sha=DIGESTS[name],rate=RATE,elapsed=elapsed,
                        adjusted=np.concatenate(adjusted) if adjusted else np.empty(0))
    tmp.replace(dest)
    print('done',dest.stem,round(ideal.sum()/len(raw),6),'ideal bpb',round(elapsed,1),'seconds',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--modes',nargs='+',default=['fast','balanced','max'])
    p.add_argument('--inputs',nargs='+',default=['alice29.txt','wiki-2026.txt','fr-2026.txt','py315.rst','book1'])
    p.add_argument('--windows',nargs='+',type=int,default=[128,512,1024,2048])
    p.add_argument('--streams',type=int,nargs='+',default=[1,8])
    p.add_argument('--pins',type=int,choices=[0,4],default=0)
    args=p.parse_args()
    for mode in args.modes:
        model,bpe,prefix=load(mode,300000)
        model.pins=args.pins
        for name in args.inputs:
            for streams in args.streams:
                for window in args.windows:
                    if (streams==8 or model.pins) and window==128:
                        continue
                    # Multiple local workers may traverse the grid in different orders.
                    with (ROOT/f'{mode}-{name}-{window}-{streams}{"-pin" if model.pins else ""}.lock').open('a') as lock:
                        try:
                            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        run(mode,model,bpe,prefix,name,window,streams)
