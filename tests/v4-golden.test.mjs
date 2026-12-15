// V4 golden traces on the WASM engine. Needs the packed models in public/models, the V4 engines from
// `python scripts/build-wasm.py --v4 .models/v4/wasm` and .models/v4/input/alice29.txt. Slow (minutes),
// so it runs only with SQUISH_V4_GOLDEN=1, optionally SQUISH_V4_MODES=fast,balanced.
import { createHash } from 'node:crypto'
import { existsSync, readFileSync } from 'node:fs'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { BPE } from '../src/bpe.ts'

const MODES=(process.env.SQUISH_V4_MODES??'fast,balanced,max').split(',')
const run=process.env.SQUISH_V4_GOLDEN&&existsSync('.models/v4/input/alice29.txt')

const digest=(...arrays)=>{
  const h=createHash('sha256')
  for(const a of arrays)h.update(new Uint8Array(a.buffer,a.byteOffset,a.byteLength))
  return h.digest('hex').slice(0,16)
}

async function open(mode){
  const meta=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8'))
  const dir=`public/models/${meta.modelId}/`
  const weights=readFileSync(dir+'model.bin'), rope=readFileSync(`.models/v4/wasm/${mode}/rope.bin`)
  const {instance}=await WebAssembly.instantiate(readFileSync(`.models/v4/wasm/${mode}/simd.wasm`))
  const e=instance.exports
  const base=Number(e.__heap_base.value)
  const need=base+weights.length+rope.length-e.memory.buffer.byteLength
  if(need>0)e.memory.grow(Math.ceil(need/65536))
  new Uint8Array(e.memory.buffer,base,weights.length).set(weights)
  new Uint8Array(e.memory.buffer,base+weights.length,rope.length).set(rope)
  const tokenizer=new BPE(JSON.parse(readFileSync(dir+'tokenizer.json','utf8')))
  return {meta,e,tokenizer}
}

for(const mode of MODES){
  test(`V4 ${mode} WASM reproduces the golden layer and logit traces`,{skip:!run&&'set SQUISH_V4_GOLDEN=1'},async()=>{
    const golden=JSON.parse(readFileSync(`tests/reference/golden/v4/${mode}.json`,'utf8')).model
    const {meta,e,tokenizer}=await open(mode)
    const rope=readFileSync(`.models/v4/wasm/${mode}/rope.bin`)
    const rows=rope.length/8  // ints in the cos half
    const table=new Int32Array(rope.buffer,rope.byteOffset,rope.length/4)
    assert.equal(digest(table.subarray(0,rows)),golden.rope.cos)
    assert.equal(digest(table.subarray(rows)),golden.rope.sin)

    const text=new TextDecoder().decode(readFileSync('.models/v4/input/alice29.txt').subarray(0,golden.source.bytes))
    const ids=tokenizer.encode(text).slice(0,golden.tokens)
    assert.equal(digest(Int32Array.from(ids)),golden.ids)
    const S=golden.counts.length, T=golden.tokens
    const parts=Array.from({length:S},(_,i)=>ids.slice(Math.floor(i*T/S),Math.floor((i+1)*T/S)))
    for(let s=0;s<S;s++){
      const layers=Array.from({length:meta.layers},()=>createHash('sha256')), logits=createHash('sha256')
      const span=golden.restart||parts[s].length
      for(let p=0;p<parts[s].length;p+=span){
        const piece=parts[s].slice(p,p+span)
        const inputs=[0,...golden.prefix,...piece.slice(0,-1)]
        inputs.forEach((token,pos)=>{
          e.step(token,pos)
          for(let l=0;l<meta.layers;l++)layers[l].update(new Uint8Array(e.memory.buffer,e.trace(l),meta.width*4))
          logits.update(new Uint8Array(e.memory.buffer,e.scores(),meta.vocab*4))
        })
      }
      assert.deepEqual(layers.map(h=>h.digest('hex').slice(0,16)),golden.layers[s],`stream ${s} layers`)
      assert.equal(logits.digest('hex').slice(0,16),golden.logits[s],`stream ${s} logits`)
    }
  })
}
