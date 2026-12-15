import {test} from 'node:test'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync} from 'node:fs'
import {gunzipSync} from 'node:zlib'
import {openWasm4, split4} from '../src/gpu/streams4.ts'

const root='tests/reference/golden/v4/'
const read=path=>JSON.parse(readFileSync(path,'utf8'))
const digest=p=>createHash('sha256').update(p).digest('hex').slice(0,16)
test('V4 stream rule matches T6',()=>{
  for (const [mode,rows] of Object.entries(read(root+'contract.json').rule.streams))
    for (const [n,s] of rows) {
      const counts=split4(mode,n)
      assert.equal(counts.length,s)
      assert.equal(counts.reduce((a,b)=>a+b),n)
    }
})
for(const mode of (process.env.SQUISH_V4_MODES??'fast,balanced,max').split(',')){
  test('V4 '+mode+' WASM streams match T6 payloads and restore every token',
    {skip:!process.env.SQUISH_V4_GOLDEN&&'set SQUISH_V4_GOLDEN=1'},async()=>{
    const {model:{counts,prefix},mixer}=read(root+mode+'.json')
    const raw=gunzipSync(readFileSync(root+mode+'.obs.gz'))
    const obs=new BigInt64Array(raw.buffer,raw.byteOffset,raw.length/8)
    let offset=0
    const tokens=counts.map(n=>Array.from({length:n},()=>Number(obs[7*offset++])))
    const dir='public/models/'+read('golden/'+mode+'.json').modelId+'/'
    const wasm='.models/v4/wasm/'+mode+'/'
    const run=await openWasm4(read(dir+'manifest.json'),readFileSync(wasm+'simd.wasm'),
      readFileSync(dir+'model.bin'),readFileSync(wasm+'rope.bin'))
    const {payloads}=run({counts,prefix,tokens})
    assert.deepEqual(payloads.map(p=>[p.length,digest(p)]),mixer.payloads.map(p=>[p.bytes,p.digest]))
    assert.deepEqual(run({counts,prefix,payloads}).tokens,tokens)
  })
}
