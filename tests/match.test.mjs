import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync} from 'node:fs'
import {openModel,sha256} from '../src/wasm.ts'
const vectors=JSON.parse(readFileSync('golden/match.json'))
for(const mode of ['fast','max','balanced'])for(const flavor of ['engine','simd']){
  test(mode+' '+flavor+' matches Python R1 rows, interval and sequential decode',async()=>{
    const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
    const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
    const wasm=await openModel(meta,read(flavor+'.wasm'),read('model.bin'))
    const {ids,fingerprint,payload}=vectors[mode]
    const rows=new Uint32Array(ids.length*meta.vocab)
    ids.forEach((_,i)=>{
      const row=wasm.step(i?ids[i-1]:0,i,true)
      assert.ok(row.every(f=>f>=1))
      assert.equal(row.reduce((a,b)=>a+b,0),1<<24)
      rows.set(row,i*meta.vocab)
    })
    assert.equal(await sha256(new Uint8Array(rows.buffer)),fingerprint)
    assert.equal(Buffer.from(wasm.encode(ids,undefined,true)).toString('hex'),payload)
    assert.deepEqual(wasm.decode(Buffer.from(payload,'hex'),ids.length,undefined,true),ids)
  })
}

test('R1 comparison beats raw DEFLATE on the repeated paragraph without a prose regression',async()=>{
  const trial=JSON.parse(readFileSync('benchmark/v3/r1.json'))
  const baseline=JSON.parse(readFileSync('benchmark/v3/baseline.json'))
  const {render}=await import('../benchmark/v3/report.mjs')
  assert.equal(trial.manifest,baseline.manifest)
  assert.equal(trial.trial,1)
  for(const mode of ['fast','max']){
    const rows=trial.rows.filter(r=>r.codec==='V3-1-'+mode+'-WebGPU')
    const original=baseline.rows.filter(r=>r.codec==='v2-'+mode+'-WebGPU')
    assert.deepEqual(rows.map(r=>r.case),original.map(r=>r.case))
    const total=records=>records.reduce((s,r)=>s+r.bytes,0)
    assert.ok(total(rows)<total(original))
    for(const row of rows){
      assert.ok(row.encodeKBps>0&&row.decodeKBps>0)
      if(row.case==='paragraph-x4'){
        assert.equal(row.mixed,true)
        assert.equal(row.method,mode)
        assert.equal(row.bytes,row.neuralBytes)
        assert.ok(row.neuralBytes<row.rawBytes)
      }
      if(['prose','night-train','tide-pool'].includes(row.case)){
        const reference=original.find(r=>r.case===row.case)
        assert.ok(row.neuralBytes<=reference.bytes*1.005)
      }
    }
  }
  assert.equal(readFileSync('benchmark/v3/r1.md','utf8'),render({...trial,rows:[...baseline.rows,...trial.rows]}))
})

test('R1 selection detects strong runs and never labels mixed files as v2',async()=>{
  const {longMatch}=await import('../src/codec.ts')
  const {pack}=await import('../src/container.ts')
  const pattern=Array.from({length:32},(_,i)=>i+1)
  assert.equal(longMatch([...pattern,...pattern]),true)
  assert.equal(longMatch([...pattern,...pattern.slice(1)]),false)
  assert.equal(longMatch(new Array(33).fill(0)),true)
  assert.equal(longMatch(new Array(32).fill(0)),false)
  assert.throws(()=>pack({mode:'fast',mixed:true}),/v2/)
})
