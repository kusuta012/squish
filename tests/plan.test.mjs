import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { plan } from '../src/gpu/plan.ts'
import { BPE } from '../src/bpe.ts'
import { chunks } from '../src/gpu/chunks.ts'

for (const mode of ['fast','max','balanced']) {
  const info=JSON.parse(readFileSync('golden/'+mode+'.json'))
  const folder='public/models/'+info.modelId+'/'
  const meta=JSON.parse(readFileSync(folder+'manifest.json'))
  test(`${mode} GPU plan addresses the exact packed matrices`,()=>{
    for (const decoding of [true,false]) {
      const ops=plan(meta,decoding?1:16,256,0,decoding,false)
      assert.equal(ops.filter(o=>o.name==='decodeSymbol').length,Number(decoding))
      assert.equal(ops.at(-1).name,decoding?'decodeSymbol':'frequencies')
      assert.equal(ops.filter(o=>o.name==='rotary').length,meta.layers)
      const matrices=Object.values(meta.tensors).filter(t=>t.dtype==='|i1')
      for (const op of ops) {
        assert.ok(op.params.every(Number.isInteger))
        if(op.name!=='project') continue
        const [,,,,,,cols,rows,offset]=op.params
        const matrix=matrices.find(t=>t.offset===offset*4)
        assert.deepEqual(matrix.shape,[rows,cols])
        assert.ok(Object.values(meta.tensors).some(t=>t.offset===offset*4+cols*rows && t.shape[0]===rows))
      }
    }
  })
  test(`${mode} chunks preserve every token with bounded context`,()=>{
    const tok=new BPE(JSON.parse(readFileSync(folder+'tokenizer.json')))
    for (const text of ['', 'word. '.repeat(400), '🌊'.repeat(400), 'a\x04'.repeat(800),readFileSync('benchmark/island.txt','utf8')]) {
      const ids=tok.encode(text)
      for (const target of [128,256,512]) {
        const blocks=chunks(tok,ids,target)
        assert.deepEqual(blocks.flat(),ids)
        assert.ok(blocks.every(b=>b.length>0&&b.length<=target))
      }
    }
    const ids=tok.encode(' x'.repeat(118)+'.'+' x'.repeat(100))
    const [first]=chunks(tok,ids,128)
    assert.ok(tok.decode(first).endsWith('.'))
  })
}
