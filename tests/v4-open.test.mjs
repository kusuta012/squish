import assert from 'node:assert/strict'
import {test} from 'node:test'
import {existsSync,readFileSync} from 'node:fs'
import {openV4,check4,pinned,v4Needed,V4Unavailable} from '../src/v4.ts'
import {openWasm4} from '../src/gpu/streams4.ts'

// V4 opens only on WebGPU after its own self-test, and a receiver is
// told which requirement failed. The WASM V4 engine stands in for WebGPU.
const meta=mode=>JSON.parse(readFileSync(`golden/${mode}.json`,'utf8'))
const dir=mode=>`public/models/${meta(mode).modelId}/`
const models=existsSync(dir('fast')+'v4.wasm')&&existsSync(dir('fast')+'rope.bin')
const skip=!models&&'needs public/models/<id>/v4.wasm and rope.bin (scripts/build-wasm.py)'
const read=mode=>async name=>{
  const data=readFileSync(dir(mode)+name)
  return new Uint8Array(data.buffer,data.byteOffset,data.length)
}
const wasm=mode=>async(weights,rope)=>{
  const run=await openWasm4(JSON.parse(readFileSync(dir(mode)+'manifest.json','utf8')),readFileSync(dir(mode)+'v4.wasm'),weights,rope)
  let closed=false
  return {run:async r=>run(r),close(){closed=true},get closed(){return closed}}
}
const base=mode=>({mode,ids:meta(mode).ids,gpuPassed:true,hasWebGPU:true})

test('a browser without WebGPU is told so, before any download',async()=>{
  const reads=[]
  await assert.rejects(openV4({...base('max'),hasWebGPU:false,read:async n=>{reads.push(n)},open:()=>assert.fail()}),
    error=>error instanceof V4Unavailable&&error.reason==='webgpu'&&/does not support WebGPU/.test(error.message))
  assert.deepEqual(reads,[])
  assert.match(v4Needed('webgpu'),/version 5.*opens only in a browser with working WebGPU/)
})

test('a GPU that failed the fingerprint self-test is named as the reason',async()=>{
  await assert.rejects(openV4({...base('fast'),gpuPassed:false,read:()=>assert.fail(),open:()=>assert.fail()}),
    error=>error instanceof V4Unavailable&&error.reason==='selftest'&&/failed Squish’s self-test/.test(error.message))
})

test('the V4 self-test accepts the pinned engine and rejects a wrong one',{skip},async()=>{
  for(const mode of ['fast','balanced']){
    let engine
    const ok=await openV4({...base(mode),read:read(mode),open:async(...a)=>engine=await wasm(mode)(...a)})
    assert.equal(engine.closed,false)
    assert.equal(await check4(mode,meta(mode).ids,ok.run),pinned(mode).check)
  }
  // An engine that computes different numbers (here: Fast weights under
  // the Balanced pins) fails the self-test and is closed.
  let engine
  await assert.rejects(openV4({...base('balanced'),read:async n=>read(n==='rope.bin'?'balanced':'fast')(n),
    open:async(w,r)=>engine=await wasm('fast')(w,(await read('fast')('rope.bin')))}),
    error=>error instanceof V4Unavailable&&error.reason==='selftest')
  assert.equal(engine.closed,true)
  // A damaged RoPE table never reaches the engine.
  await assert.rejects(openV4({...base('fast'),read:async n=>n==='rope.bin'?new Uint8Array(8):read('fast')(n),open:()=>assert.fail()}),
    /rope.bin checksum mismatch/)
})
