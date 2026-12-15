import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync,readdirSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {openModel} from '../src/wasm.ts'
import {BPE} from '../src/bpe.ts'
import {bytes,compress,restore} from '../src/codec.ts'
import {pack,unpack} from '../src/container.ts'
import {parse,Weaver,MIN,LIMIT} from '../src/longrange.ts'
import {corpus} from './corpus.mjs'

const golden=JSON.parse(readFileSync('golden/longrange.json'))
const hex=data=>Buffer.from(data).toString('hex')
const varint=n=>{const out=[];while(n>=128){out.push(128|(n&127));n=Math.floor(n/128)}out.push(n);return out}
const rebuild=(runs,matches)=>{
  const out=[]
  matches.forEach(({gap,length,distance},i)=>{
    out.push(...runs[i])
    for(let k=0;k<length;k++)out.push(out[out.length-distance])
  })
  out.push(...runs.at(-1))
  return Uint8Array.from(out)
}

test('the parse matches the Python reference and rebuilds every input',()=>{
  const {matches,runs}=parse(bytes(golden.text))
  assert.deepEqual(matches.map(m=>[m.gap,m.length,m.distance]),golden.matches)
  assert.deepEqual(runs.map(hex),golden.runs)
  const tar=spawnSync(process.env.PYTHON||'python3',['benchmark/v3/native.py','tar']).stdout
  const inputs=[tar,readFileSync('benchmark/island.txt'),...corpus().map(bytes),
    ...readdirSync('benchmark/v3/longrange').map(f=>readFileSync('benchmark/v3/longrange/'+f)),
    bytes('x'.repeat(5000)),bytes('ab'.repeat(40)+'é'.repeat(40)+'ab'.repeat(40)+'é'.repeat(40))]
  const script='import sys,json\nfrom reference.longrange import parse\n'+
    'for line in sys.stdin:\n  m,r=parse(bytes.fromhex(line.strip()))\n  print(json.dumps(m))'
  const python=spawnSync(process.env.PYTHON||'python',['-c',script],{input:inputs.map(hex).join('\n')+'\n',encoding:'utf8'})
  assert.equal(python.status,0,python.stderr)
  const expected=python.stdout.trim().split('\n').map(line=>JSON.parse(line))
  inputs.forEach((data,i)=>{
    const {matches,runs}=parse(data)
    assert.deepEqual(matches.map(m=>[m.gap,m.length,m.distance]),expected[i])
    assert.deepEqual(rebuild(runs,matches),new Uint8Array(data))
    for(const run of runs)new TextDecoder('utf-8',{fatal:true}).decode(run)
    assert.ok(matches.every(m=>m.length>=MIN))
  })
  assert.ok(expected.some(m=>m.length>3))
})

for(const mode of ['fast','max','balanced'])test(mode+' writes and reads the golden long-range file on WASM',async()=>{
  const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
  const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
  const tokenizer=new BPE(JSON.parse(read('tokenizer.json')))
  const rt={mode,tokenizer,wasm:await openModel(meta,read('simd.wasm'),read('model.bin'))}
  const vector=golden[mode]
  const shown=[]
  const packet=await compress(rt,golden.text,items=>shown.push(...items),undefined,'auto',{longRange:'always'})
  assert.equal(hex(pack(packet)),vector.file)
  const file=Uint8Array.from(Buffer.from(vector.file,'hex'))
  const parsed=unpack(file)
  assert.equal(file[2],4)
  assert.deepEqual(parsed.matches.map(m=>[m.gap,m.length,m.distance]),golden.matches)
  const restored=[]
  assert.equal(await restore(rt,parsed,items=>restored.push(...items)),golden.text)
  // Both sides show tokens and copies in text order.
  for(const items of [shown,restored]){
    const parts=[...tokenizer.tokenBytes(items.filter(i=>!i.copy).map(i=>i.id))]
    let k=0
    const text=Buffer.concat(items.map(i=>i.copy??parts[k++]))
    assert.equal(text.toString(),golden.text)
    assert.equal(items.filter(i=>i.copy).length,golden.matches.length)
  }
  assert.deepEqual(restored.filter(i=>!i.copy).map(i=>i.id),vector.ids)
  // A plain file wins when the literal stream gains nothing.
  const prose=readFileSync('benchmark/island.txt','utf8').slice(0,600)
  const plain=await compress(rt,prose,()=>{},undefined,'auto',{longRange:false})
  const best=await compress(rt,prose,()=>{})
  assert.ok(pack(best).length<=pack(plain).length)
})

test('version 4 tables are bounded and checked before decoding',()=>{
  const file=Uint8Array.from(Buffer.from(golden.fast.file,'hex'))
  const head=[...file.subarray(0,8)]
  const body=[...file.subarray(8+golden.matches.flatMap(([g,l,d])=>[...varint(g),...varint(l-MIN),...varint(d-1)]).length+1)]
  const v4=(...matches)=>Uint8Array.from([...head,...varint(matches.length),
    ...matches.flatMap(([g,l,d])=>[...varint(g),...varint(l-MIN),...varint(d-1)]),...body])
  assert.deepEqual(unpack(v4(...golden.matches)).matches.length,golden.matches.length)
  for(const bad of [[[0,24,1]],[[5,24,6]],[[1,LIMIT,1]],[[1,30,1],[0,LIMIT-30,1]]])
    assert.throws(()=>unpack(v4(...bad)),/Invalid/)
  assert.throws(()=>unpack(Uint8Array.from([...head,0,...body])),/Invalid/)
  assert.throws(()=>unpack(Uint8Array.from([...head,200])),/Invalid/)
  // Old decoders refuse version 4 by its version byte.
  assert.equal(file[2],4)
})

test('a token crossing a match boundary is rejected',async()=>{
  const meta=JSON.parse(readFileSync('golden/fast.json'))
  const tokenizer=new BPE(JSON.parse(readFileSync('public/models/'+meta.modelId+'/tokenizer.json')))
  const ids=tokenizer.encode('Harbour lighthouse')
  const weave=gap=>{
    const w=new Weaver(tokenizer,[{gap,length:24,distance:1}])
    return [...w.feed(ids.map(id=>({id,freq:1}))),...w.finish()].filter(i=>i.copy)
  }
  const sizes=[...tokenizer.tokenBytes(ids)].map(p=>p.length)
  assert.equal(weave(18).length,1)
  const cut=sizes.findIndex(n=>n>1)
  assert.throws(()=>weave(sizes.slice(0,cut).reduce((a,b)=>a+b,0)+1),/Invalid/)
  assert.throws(()=>weave(19),/Invalid/)
})
