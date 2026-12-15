import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync} from 'node:fs'
import {openModel,sha256} from '../src/wasm.ts'

// Balanced layers other than every third attend to the last 64 positions.
// The golden prompt is shorter than that, so check a longer one too.
const meta=JSON.parse(readFileSync('golden/balanced.json'))
const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
for(const flavor of ['engine','simd'])test('balanced '+flavor+' matches Python past the sliding window',async()=>{
  const wasm=await openModel(meta,read(flavor+'.wasm'),read('model.bin'))
  const ids=[0,...meta.window.ids]
  assert.ok(ids.length>2*64)
  const flat=new Uint32Array(ids.length*meta.vocab)
  ids.forEach((t,i)=>flat.set(wasm.step(t,i),i*meta.vocab))
  assert.equal(await sha256(new Uint8Array(flat.buffer)),meta.window.fingerprint)
})

test('V3-3 report: Balanced files on both backends, at least 10% below Fast on prose',async()=>{
  const trial=JSON.parse(readFileSync('benchmark/v3/r3.json'))
  const baseline=JSON.parse(readFileSync('benchmark/v3/baseline.json'))
  const earlier=['r1','r2','r25'].map(name=>JSON.parse(readFileSync('benchmark/v3/'+name+'.json')))
  const {render}=await import('../benchmark/v3/report.mjs')
  assert.equal(trial.manifest,baseline.manifest)
  assert.equal(trial.trial,3)
  const gpu=trial.rows.filter(r=>r.codec==='V3-3-balanced-WebGPU')
  const wasm=trial.rows.filter(r=>r.codec==='V3-3-balanced-WASM')
  const fast=earlier[2].rows.filter(r=>r.codec==='V3-2.5-fast-WebGPU')
  assert.deepEqual(gpu.map(r=>r.case),fast.map(r=>r.case))
  gpu.forEach((row,i)=>{
    assert.equal(wasm[i].sha256,row.sha256)
    assert.ok(row.bytes<=fast[i].bytes,row.case)
    if(row.method==='balanced')assert.equal(row.registry,4)
  })
  const prose=rows=>rows.filter(r=>['prose','night-train','tide-pool'].includes(r.case)).reduce((s,r)=>s+r.bytes,0)
  assert.ok(prose(gpu)<=0.9*prose(fast))
  assert.equal(readFileSync('benchmark/v3/r3.md','utf8'),
    render({...trial,rows:[baseline,...earlier].flatMap(r=>r.rows).concat(trial.rows)}))
})
