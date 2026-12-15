import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { openModel } from '../src/wasm.ts'
import { BPE } from '../src/bpe.ts'
import { fragment, unfragment, unpack, restorePlain } from '../src/container.ts'
import { restore } from '../src/codec.ts'

const links=JSON.parse(readFileSync('tests/fixtures/v2-links.json','utf8'))
const story=readFileSync('benchmark/island.txt','utf8')
const samples={fast:story,max:story,stored:'a',deflate:'Z'.repeat(4096)}
for(const [method,expected] of Object.entries(samples)){
  test('frozen v2 '+method+' link and .sq bytes decode',async()=>{
    const file=unfragment(links[method])
    assert.equal(file[2],2)
    assert.equal(fragment(file),links[method])
    const packet=unpack(file)
    assert.equal(packet.mode??packet.method,method)
    if(packet.mode===null){
      assert.equal(await restorePlain(packet),expected)
      return
    }
    const meta=JSON.parse(readFileSync('golden/'+method+'.json'))
    const get=path=>readFileSync('public/models/'+meta.modelId+'/'+path)
    const tokenizer=new BPE(JSON.parse(get('tokenizer.json')))
    const wasm=await openModel(meta,get('simd.wasm'),get('model.bin'))
    assert.equal(await restore({mode:method,wasm,tokenizer},packet,()=>{}),expected)
  })
}
