import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync} from 'node:fs'
import {openModel,sha256} from '../src/wasm.ts'
import {decode} from '../src/coder.ts'

const vectors=JSON.parse(readFileSync('golden/warm.json'))
const registry=JSON.parse(readFileSync('golden/registry.json'))

test('registry is append-only and pins the shipped models',()=>{
  // Frozen entries. Never edit these; append new ones instead.
  assert.deepEqual(registry.slice(0,2).map(e=>[e.index,e.mode,e.modelId,e.prefix.length]),
    [[0,'fast','b3f753bc77d558f4',0],[1,'max','689600454bf2c914',0]])
  registry.forEach((e,i)=>{
    const meta=JSON.parse(readFileSync('golden/'+e.mode+'.json'))
    assert.equal(e.index,i)
    assert.equal(e.modelId,meta.modelId)
    assert.equal(e.modelSha256,meta.modelSha256)
    assert.equal(e.bpeSha256,meta.bpeSha256)
    assert.ok(e.prefix.length<=32)
  })
})

for(const [index,vector] of Object.entries(vectors))for(const flavor of ['engine','simd']){
  const {mode,prefix,ids}=vector
  test(`${mode} ${flavor} warm start matches Python with a reused prefix cache`,async()=>{
    const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
    assert.deepEqual(registry[index].prefix,prefix)
    const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
    const wasm=await openModel(meta,read(flavor+'.wasm'),read('model.bin'))
    for(const mixed of [false,true]){
      const {payload,fingerprint}=vector[mixed?'mixed':'plain']
      const rows=[]
      const encoded=wasm.encode(ids,undefined,mixed,prefix)
      assert.equal(Buffer.from(encoded).toString('hex'),payload)
      // The second chunk reuses the cached prefix rows; the third follows
      // a cold chunk that overwrote them.
      for(const warm of [true,false]){
        assert.deepEqual(wasm.decode(Buffer.from(payload,'hex'),ids.length,undefined,mixed,prefix),ids)
        if(!warm)continue
        wasm.decode(Buffer.from(vectors[index].plain.payload,'hex'),4,undefined,false,[])
      }
      // Same rows when every position is recomputed from BOS.
      const input=[0,...prefix,...ids.slice(0,-1)]
      input.forEach((id,i)=>{
        const row=wasm.step(id,i,mixed&&i>=prefix.length,prefix.length)
        if(i>=prefix.length)rows.push(row.slice())
      })
      const flat=new Uint32Array(rows.length*meta.vocab)
      rows.forEach((row,i)=>flat.set(row,i*meta.vocab))
      assert.equal(await sha256(new Uint8Array(flat.buffer)),fingerprint)
      assert.deepEqual(decode(Buffer.from(payload,'hex'),rows),ids)
    }
  })
}

test('V3-2 report: v3 files on both backends, never larger than v2, reproducible table',async()=>{
  const trial=JSON.parse(readFileSync('benchmark/v3/r2.json'))
  const baseline=JSON.parse(readFileSync('benchmark/v3/baseline.json'))
  const r1=JSON.parse(readFileSync('benchmark/v3/r1.json'))
  const {render}=await import('../benchmark/v3/report.mjs')
  assert.equal(trial.manifest,baseline.manifest)
  assert.equal(trial.trial,2)
  for(const mode of ['fast','max']){
    const gpu=trial.rows.filter(r=>r.codec==='V3-2-'+mode+'-WebGPU')
    const wasm=trial.rows.filter(r=>r.codec==='V3-2-'+mode+'-WASM')
    const v2=baseline.rows.filter(r=>r.codec==='v2-'+mode+'-WebGPU')
    assert.deepEqual(gpu.map(r=>r.case),v2.map(r=>r.case))
    gpu.forEach((row,i)=>{
      assert.equal(wasm[i].sha256,row.sha256)
      assert.ok(row.bytes<=v2[i].bytes,row.case)
      if(row.method===mode){
        assert.equal(row.format,3)
        assert.equal(row.registry,mode==='fast'?2:3)
        assert.equal(row.chunk,128)
      }
    })
    const total=rows=>rows.reduce((s,r)=>s+r.bytes,0)
    assert.ok(total(gpu)<total(v2))
  }
  assert.equal(readFileSync('benchmark/v3/r2.md','utf8'),render({...trial,rows:[...baseline.rows,...r1.rows,...trial.rows]}))
})
