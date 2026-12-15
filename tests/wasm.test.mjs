import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import test from 'node:test'
import { gunzipSync } from 'node:zlib'
import { openModel } from '../src/wasm.ts'
import { BPE } from '../src/bpe.ts'
import { encode, decode } from '../src/coder.ts'

for (const mode of ['max','fast']) {
  const meta = JSON.parse(readFileSync(`golden/${mode}.json`))
  const dir = `public/models/${meta.modelId}/`
  const load = async (binary='engine.wasm') => openModel(meta,readFileSync(dir+binary),readFileSync(dir+'model.bin'))
  for (const binary of ['engine.wasm','simd.wasm']) test(`${mode} every ${binary} layer, frequency and payload matches Python`,async () => {
    const model = await load(binary)
    const layers = gunzipSync(readFileSync(`golden/${mode}.layers.gz`))
    const frequencies = gunzipSync(readFileSync(`golden/${mode}.freq.gz`))
    const rows = []
    for (let i=0; i<meta.ids.length; i++) {
      const row = model.step(i === 0 ? 0 : meta.ids[i-1],i)
      for (let j=0; j<meta.layers; j++) {
        const start = (j*meta.ids.length+i)*meta.width*4
        const wanted = layers.subarray(start,start+meta.width*4)
        const got = model.trace(j)
        assert.ok(Buffer.from(got.buffer,got.byteOffset,got.byteLength).equals(wanted),
          `Mismatch at position ${i} layer ${j}`)
      }
      const start = i*meta.vocab*4
      assert.ok(Buffer.from(row.buffer,row.byteOffset,row.byteLength)
        .equals(frequencies.subarray(start,start+meta.vocab*4)),`row ${i}`)
      rows.push(row.slice())
    }
    const payload = model.encode(meta.ids)
    assert.equal(Buffer.from(payload).toString('hex'),meta.payload)
    assert.deepEqual(decode(payload,rows),meta.ids)
    assert.deepEqual(model.decode(encode(meta.ids,rows),meta.ids.length),meta.ids)
  })
  test(`${mode} WASM round trip on unseen inputs`, async () => {
    const model = await load()
    const tokenizer = new BPE(JSON.parse(readFileSync(dir+'tokenizer.json')))
    for (const text of ['', 'Z', '🍐', 'ice\r\n水', '\ufeffe\u0301', '🦋\x04\u{40000}', 'Rain falls twice.']) {
      const ids = tokenizer.encode(text)
      assert.equal(tokenizer.decode(model.decode(model.encode(ids),ids.length)),text)
    }
    assert.throws(()=>model.step(0,512))
    assert.throws(()=>model.step(meta.vocab,0))
  })
}
