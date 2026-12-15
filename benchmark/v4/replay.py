"""Check actual termination and padding with the shipped coder. No inference."""
from pathlib import Path
import json
import subprocess
import numpy as np
from .mix import Mixer, Ngrams
from .sweep import DIGESTS, ROOT, RATE
from reference.fixed import TOTAL

HERE=Path(__file__).parent
PREDICTORS=('base','ngram','bias','combined')

# A decoder only needs the cumulative mass to either side of the observed
# interval to check whether its target lies inside. This is a coder replay,
# not a test that the model independently predicts the same distribution.
JS="""
import {Encoder,Decoder,TOTAL} from './src/coder.ts'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
const counts=JSON.parse(process.argv[1])
const raw=readFileSync(0)
const view=new DataView(raw.buffer, raw.byteOffset,raw.length)
let cursor=0
const results=[]
for(let m=0;m<4;m++){
  const lengths=[],hash=createHash('sha256')
  for(const count of counts){
    const coder=new Encoder()
    const start=cursor
    for(let i=0;i<count;i++,cursor+=8)
      coder.putInterval(view.getUint32(cursor,true),view.getUint32(cursor+4,true))
    const bytes=coder.finish()
    const decoder=new Decoder(bytes)
    for(let j=start;j<cursor;j+=8){
      const a=view.getUint32(j,true),b=view.getUint32(j+4,true)
      const row=Uint32Array.from([a,b-a,TOTAL-b].filter(x=>x>0))
      if(decoder.take(row)!==Number(a!==0))throw Error('Interval replay failed at '+j)
    }
    hash.update(bytes)
    lengths.push(bytes.length)
  }
  results.push({lengths,sha256:hash.digest('hex')})
}
if(cursor!==raw.length)throw Error('Unexpected trailing observations')
console.log(JSON.stringify(results))
"""

def intervals(obs,counts,vocab):
    mass=TOTAL-vocab
    edges=np.empty((4,len(obs),2),dtype='<u4')
    start=0
    for n in counts:
        hist=Ngrams()
        plain,biased=Mixer(mass),Mixer(mass)
        for j in range(start,start+n):
            token,x,y,z,p,q,r=map(int,obs[j])
            rows=hist.predict_then_update(token)
            for idx,left,w,total,mixer in ((0,x,y,z,plain),(2,p,q,r,biased)):
                a,b=left*mass//total,(left+w)*mass//total
                edges[idx,j]=token+a,token+1+b
                # The third argument only tracks ideal probabilities. All
                # decisions and updates depend solely on integer intervals.
                a,b,_=mixer.apply(a,b,0.,rows)
                edges[idx+1,j]=token+a,token+1+b
        start+=n
    assert start==len(obs)
    return edges

def replay(path,name):
    with np.load(path) as data:
        assert str(data['sha'])==DIGESTS[name] and int(data['rate'])==RATE
        assert not data['mixed']
        counts=data['counts'].tolist()
        edges=intervals(data['obs'],counts,int(data['vocab']))
    payloads=json.loads(subprocess.check_output(
        ['node','--input-type=module','-e',JS,json.dumps(counts)],input=edges.tobytes()))
    result={}
    for key,stream,info in zip(PREDICTORS,edges,payloads,strict=True):
        widths=stream[:,1].astype(np.int64)-stream[:,0]
        bits=float((24-np.log2(widths)).sum())
        result[key]=dict(bytes=sum(info['lengths']),cdf=bits,**info)
    return result

def main():
    table={}
    for name in DIGESTS:
        streams=32 if name=='book1' else 8
        path=ROOT/'pin4'/f'max-{name}-1024-{streams}.npz'
        table[name]=replay(path,name)
        print(name,{k:v['bytes'] for k,v in table[name].items()})
    (HERE/'payloads.json').write_text(json.dumps(table,indent=2)+'\n')

if __name__=='__main__':
    main()
