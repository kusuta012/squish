import assert from 'node:assert/strict'
import {test} from 'node:test'
import {readFileSync,readdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {BPE} from '../src/bpe.ts'
import {parse} from '../src/longrange.ts'
import {chunkLength} from '../src/codec.ts'
import {pack} from '../src/container.ts'
import {fastSavings,matchTableBytes,tryLongRange} from '../src/selector.ts'
import {cases,longRangeCases} from '../benchmark/v3/cases.mjs'
import {corpus} from './corpus.mjs'

const modes=['fast','balanced','max']
const tokenizer=mode=>{
  const {modelId}=JSON.parse(readFileSync('golden/'+mode+'.json'))
  return new BPE(JSON.parse(readFileSync('public/models/'+modelId+'/tokenizer.json')))
}
const match=(length,gap=1,distance=1)=>({gap,length,distance})
const file={mode:'fast',registry:2,chunk:128,profile:'share',crc:0,counts:[1],payloads:[Uint8Array.of(1)]}
test('selector charges exact v4 match table bytes across varint boundaries',()=>{
  for(const n of [0,1,127,128,129]){
    const matches=Array.from({length:n},(_,i)=>match(24+127+i,16383+i,128+i))
    assert.equal(matchTableBytes(matches),pack({...file,matches}).length-pack(file).length)
  }
})

test('all modes preserve the decisions on 547 corpus, 13 benchmark and 6 held-out cases',()=>{
  const inputs=[...corpus().map(t=>Buffer.from(t)),...cases().concat(longRangeCases()).map(c=>c.data),
    ...readdirSync('benchmark/v3/heldout').filter(f=>f!=='README.md').map(f=>readFileSync('benchmark/v3/heldout/'+f))]
  assert.equal(inputs.length,566)
  const rows=inputs.map(data=>({data,matches:parse(data).matches}))
  assert.equal(rows.filter(x=>x.matches.length).length,12)
  for(const mode of modes){
    const bpe=tokenizer(mode)
    for(const [i,{data,matches}] of rows.entries())
      assert.equal(tryLongRange(mode,bpe,data,matches),matches.length>0,mode+' case '+i)
  }
})

test('aggregate density catches sparse repeated IDs but skips sparse ordinary prose',()=>{
  const story=readFileSync('benchmark/island.txt','utf8')
  const id=createHash('sha256').update('sample0').digest('hex').slice(0,32)
  for(const mode of modes){
    const bpe=tokenizer(mode)
    for(const [word,expected] of [[id,true],['there was a small boat on the water',false]]){
      const data=Buffer.from('['+word+']'+story+'{'+word+'}')
      const {matches}=parse(data)
      assert.equal(matches.length,1)
      assert.equal(tryLongRange(mode,bpe,data,matches),expected)
    }
  }
})

test('coverage, mean length and total density have separate exact thresholds',()=>{
  const check=(size,length,count=0)=>tryLongRange('max',{encode:()=>Array(count)},new Uint8Array(size),[match(length)])
  assert.equal(check(800,40),false)
  assert.equal(check(800,41),true)
  const coverage=n=>tryLongRange('max',{encode:()=>[]},new Uint8Array(10000),Array.from({length:n},()=>match(30)))
  assert.equal(coverage(49),false)
  assert.equal(coverage(50),true)
  assert.equal(check(10000,48),true)
  assert.equal(check(10000,40,14),false)
  assert.equal(check(10000,40,15),true)
  // A dense span alone does not trigger the shared aggregate rule.
  let calls=0
  assert.equal(tryLongRange('max',{encode:()=>Array(calls++?4:24)},new Uint8Array(8192),[match(40),match(40)]),false)
})

test('only Fast can use savings above 48 bytes, and only with density above 0.45',()=>{
  const data=new Uint8Array(50000)
  // 40-byte matches cost three table bytes each plus one for the count.
  // 10 ordinary and 3 dense yield 70 bytes.
  const decide=(mode,n,k,denseCount=19)=>{
    let i=0
    return tryLongRange(mode,{encode:()=>Array(i++<k?denseCount:8)},data,Array.from({length:n},()=>match(40)))
  }
  assert.ok(fastSavings(40*30,0,91)>48)
  assert.equal(decide('fast',30,0),false)
  assert.equal(decide('fast',13,3,18),false)
  assert.equal(decide('fast',13,3),true)
  assert.equal(decide('balanced',13,3),false)
  assert.equal(decide('max',13,3),false)
  assert.equal(fastSavings(40*17,40,52),48)
  assert.equal(decide('fast',17,1),false)
  assert.equal(decide('fast',18,1),true)
})

test('Desktop Max reaches 384 tokens on long texts while sharing stays at 128',()=>{
  assert.equal(chunkLength(701,'desktop'),128)
  assert.equal(chunkLength(41933,'desktop'),384)
  assert.equal(chunkLength(41933,'share'),128)
})
