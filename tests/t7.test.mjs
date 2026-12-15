import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync} from 'node:fs'
import {openModel} from '../src/wasm.ts'
import {BPE} from '../src/bpe.ts'
import {compress,bytes} from '../src/codec.ts'
import {smallest,choose} from '../src/container.ts'
import {brotliSource} from '../src/brotli.ts'

brotliSource(async()=>readFileSync('public/brotli.wasm'))
const meta=JSON.parse(readFileSync('golden/fast.json'))
const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
const rt={mode:'fast',tokenizer:new BPE(JSON.parse(read('tokenizer.json'))),wasm:await openModel(meta,read('simd.wasm'),read('model.bin'))}

test('the early-exit selector picks the same file and skips only plain winners',async()=>{
  let seed=3
  const hex=Array.from({length:2000},()=>'0123456789abcdef'[((seed=(Math.imul(seed,1664525)+1013904223)>>>0)>>>16)%16]).join('')
  const story=readFileSync('benchmark/island.txt','utf8')
  const cases=[['',false],['Meet me at the pier.',false],[story,false],[story.slice(0,700).repeat(3),false],
    [hex,true],['x7#Qz!9@pL'.repeat(1),false]]
  for(const [text,skip] of cases){
    const shown=[]
    const {file,skipped}=await choose(rt,text,items=>shown.push(...items))
    assert.deepEqual(file,await smallest(bytes(text),await compress(rt,text,()=>{})))
    assert.equal(skipped,skip,text.slice(0,20))
    if(skip)assert.ok(shown.length<rt.tokenizer.encode(text).length,'stopped before the final chunk')
  }
})

test('an incompressible sample cannot disqualify a prose winner',async()=>{
  const text='vQ~]Z|kW@zF%wG^Hp$' + Array.from({length:80},(_,i)=>' I have '+i+' apples.').join('')
  const full=await smallest(bytes(text),await compress(rt,text,()=>{}))
  const early=await choose(rt,text,()=>{})
  assert.equal(full[2],3)
  assert.equal(early.file.length,full.length)
  assert.deepEqual(early.file,full)
})

test('committed coder bytes are monotone and survive zero-tail trimming',()=>{
  for(const text of ['\0'.repeat(55),'ab'.repeat(70),readFileSync('benchmark/island.txt','utf8')]){
    const ids=rt.tokenizer.encode(text).slice(0,128)
    let floor=0
    const payload=rt.wasm.encode(ids,()=>{
      const now=rt.wasm.committed()
      assert.ok(now>=floor)
      floor=now
    })
    assert.ok(floor>0&&floor<=payload.length)
  }
})

test('out-of-order worker completions stop dispatch without losing a smaller file',async()=>{
  const text='a single line is copied in full.\n'.repeat(60)
  let omitted=0
  const pool={async run(jobs,done,stop){
    for(let i=jobs.length-1;i>=0;i--){
      if(stop()){omitted+=i+1;break}
      const {ids,mixed,prefix}=jobs[i]
      const freq=[]
      const value=rt.wasm.encode(ids,(_,f)=>freq.push(f),mixed,prefix)
      done(i,value,freq)
    }
  }}
  const {file}=await choose({...rt,pool},text,()=>{})
  assert.deepEqual(file,await smallest(bytes(text),await compress(rt,text,()=>{})))
  assert.ok(omitted>0)
})
