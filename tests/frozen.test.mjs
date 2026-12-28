import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { openModel } from '../src/wasm.ts'
import { BPE } from '../src/bpe.ts'
import { fragment, unfragment, unpack, restorePlain } from '../src/container.ts'
import { restore } from '../src/codec.ts'
import { textBytes, textHash } from '../src/links.ts'
import { openWasm4 } from '../src/gpu/streams4.ts'
import { openWasm5 } from '../src/wasm5.ts'
import { runner5 } from '../src/streams5.ts'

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

const newer=JSON.parse(readFileSync('tests/fixtures/v4-v5-links.json','utf8'))
for(const mode of ['fast','balanced','max']){
  test('frozen V4 and V5 '+mode+' links decode',async()=>{
    const meta=JSON.parse(readFileSync('golden/'+mode+'.json')), get=path=>readFileSync('public/models/'+meta.modelId+'/'+path)
    const four=await openWasm4(JSON.parse(get('manifest.json')),get('v4.wasm'),get('model.bin'),get('rope.bin'))
    const five=openWasm5(new WebAssembly.Module(get('v5.wasm')),get('model.bin'),get('v5.bin'))
    const host={mode,tokenizer:new BPE(JSON.parse(get('tokenizer.json'))),v4:async r=>four(r),v5:runner5(meta.vocab,async job=>five(job))}
    for(const [model,version] of [['V4',5],['V5',0x60]]){
      const link=newer[model][mode], file=textBytes(link), packet=unpack(file)
      assert.equal(file[2]&~7||file[2],version)
      assert.equal(textHash(file),link)
      assert.equal(packet.mode,mode)
      assert.equal(await restore(host,packet,()=>{}),story)
    }
  })
}
