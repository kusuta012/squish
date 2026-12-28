import assert from 'node:assert/strict'
import {test} from 'node:test'
import {existsSync,readFileSync} from 'node:fs'
import {openWasm5} from '../src/wasm5.ts'
import {runner5} from '../src/streams5.ts'
import {latest} from '../src/registry.ts'
import {openThreaded} from './v5-thread.mjs'

const meta=mode=>JSON.parse(readFileSync(`golden/${mode}.json`))
const dir=mode=>`public/models/${meta(mode).modelId}/`
const models=['fast','balanced','max'].every(mode=>existsSync(dir(mode)+'v5-workers.wasm'))

let seed=11
const random=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n
function sample(mode,lanes,steps,kind){
  const {vocab,ids}=meta(mode)
  const token={random:()=>random(vocab),repeated:()=>ids[0],highest:()=>vocab-1-random(3),text:i=>ids[i%ids.length]}[kind]
  return Array.from({length:lanes},(_,s)=>Array.from({length:steps-(s%3===2)},(_,i)=>token(i+s)))
}

for(const [mode,threads,cases] of [
  ['fast',6,[[1,12,'random'],[2,12,'highest'],[5,10,'text'],[9,8,'repeated'],[32,4,'random']]],
  ['fast',2,[[3,12,'text'],[16,5,'highest']]],
  ['balanced',4,[[3,6,'random'],[9,4,'text']]],
  ['max',6,[[2,3,'text'],[9,2,'random']]],
]) test(`V5 ${mode} on ${threads} threads codes as on one`,{skip:!models&&'needs python scripts/build-wasm.py --v5'},async()=>{
  const one=openWasm5(new WebAssembly.Module(readFileSync(dir(mode)+'v5.wasm')),readFileSync(dir(mode)+'model.bin'),readFileSync(dir(mode)+'v5.bin'))
  const many=await openThreaded(dir(mode),threads)
  try {
    const [single,pooled]=[one,many.run].map(run=>runner5(meta(mode).vocab,async job=>run(job)))
    for(const [lanes,steps,kind] of cases){
      const tokens=sample(mode,lanes,steps,kind), request={counts:tokens.map(t=>t.length),prefix:latest(mode).prefix}
      const expected=await single({...request,tokens})
      const coded=await pooled({...request,tokens})
      assert.deepEqual(coded.payload,expected.payload,`${lanes} lanes, ${kind}`)
      assert.deepEqual((await pooled({...request,payload:expected.payload})).tokens,tokens,`${lanes} lanes, ${kind}`)
    }
  } finally { await many.close() }
})
