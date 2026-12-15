import test from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { gunzipSync } from 'node:zlib'
import { BPE } from '../src/bpe.ts'
import { encode, decode, TOTAL } from '../src/coder.ts'
import { random, corpus } from './corpus.mjs'

function oracle(request) {
  return JSON.parse(execFileSync('python',['-m','tests.oracle'],{
    input: JSON.stringify(request), maxBuffer: 16 << 20,
  }))
}

for (const mode of ['max','fast','balanced']) {
  const tokenizer = new BPE(JSON.parse(readFileSync(`.models/${mode}/tokenizer.json`)))
  test(`${mode} BPE agrees with Python and recovers every byte`, () => {
    const texts = corpus()
    assert.ok(texts.length >= 500)
    const expected = oracle({mode, texts})
    for (const [i,text] of texts.entries()) {
      const ids = tokenizer.encode(text)
      assert.deepEqual(ids,expected[i], `case ${i} ${text.slice(0,40)}`)
      assert.equal(tokenizer.decode(ids),text)
    }
    const line = 'a'.repeat(100000)
    assert.equal(tokenizer.decode(tokenizer.encode(line)),line)
    assert.throws(() => tokenizer.encode('\ud800'))
    assert.throws(() => tokenizer.decode([999999]))
    if (mode === 'max') {
      assert.throws(() => tokenizer.decode([16]))
      assert.throws(() => tokenizer.decode([16,1]))
      assert.deepEqual(tokenizer.encode('\x04<empty_output>'),[16,4,16,16])
    }
  })

  test(`${mode} Node round trip using saved Python frequency rows`, () => {
    const meta = JSON.parse(readFileSync(`golden/${mode}.json`))
    const data = gunzipSync(readFileSync(`golden/${mode}.freq.gz`))
    const flat = new Uint32Array(data.buffer,data.byteOffset,data.byteLength/4)
    const rows = meta.ids.map((_,i)=>flat.subarray(i*meta.vocab,(i+1)*meta.vocab))
    const ids = tokenizer.encode(meta.text)
    assert.deepEqual(ids,meta.ids)
    const payload = encode(ids, rows)
    assert.equal(Buffer.from(payload).toString('hex'), meta.payload)
    assert.equal(tokenizer.decode(decode(payload, rows)),meta.text)
  })
}

test('32-bit arithmetic coder agrees byte for byte with Python on random and skewed distributions', () => {
  const next = random(710)
  const cases = [[[],[]],[[0],[[TOTAL]]],[[0,1],[[1,TOTAL-1],[TOTAL-1,1]]]]
  for (let trial=0; trial<250; trial++) {
    const symbols = [], rows = []
    const n = 1+next(75)
    for (let i=0; i<n; i++) {
      const m = 2+next(45)
      const cuts = new Set([0,TOTAL])
      while (cuts.size <= m) cuts.add(1+next(TOTAL-1))
      const edges = [...cuts].sort((a,b)=>a-b)
      const frequencies = edges.slice(1).map((v,j)=>v-edges[j])
      if (i%4 === 0) {
        frequencies.fill(1)
        frequencies[next(m)] += TOTAL-m
      }
      rows.push(frequencies)
      symbols.push(next(m))
    }
    cases.push([symbols,rows])
  }
  const expected = oracle({cases})
  for (const [i,[ids,rows]] of cases.entries()) {
    const frequencies = rows.map(row=>Uint32Array.from(row))
    const payload = encode(ids, frequencies)
    assert.equal(Buffer.from(payload).toString('hex'),expected[i])
    assert.deepEqual(decode(payload, frequencies),ids)
  }
  assert.throws(()=>encode([1], [Uint32Array.of(TOTAL)]))
  assert.throws(()=>encode([], [Uint32Array.of(TOTAL)]))
  assert.throws(()=>decode(new Uint8Array(), [Uint32Array.of(0,TOTAL)]))
})
