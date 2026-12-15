import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync } from 'node:fs'
import { corpus } from './corpus.mjs'
import { bytes, crc32, gzipSize, compress, restore } from '../src/codec.ts'
import { pack, unpack, fragment, unfragment, smallest, restorePlain } from '../src/container.ts'
import { openModel } from '../src/wasm.ts'
import { BPE } from '../src/bpe.ts'
import { deflateRawSync, inflateRawSync, brotliCompressSync, constants } from 'node:zlib'
import { brotliSource } from '../src/brotli.ts'

brotliSource(async()=>readFileSync('public/brotli.wasm'))
const brotli=input=>brotliCompressSync(input,{params:{[constants.BROTLI_PARAM_QUALITY]:11,[constants.BROTLI_PARAM_SIZE_HINT]:input.length}})

const v1=JSON.parse(readFileSync('tests/v1-links.json'))
const edge=['','a','ab','yes','\0','\uFEFF','é','🙂','x'.repeat(65536),'A rainy day. '.repeat(4096),'月'.repeat(10000)]
test('v2 corpus, short strings and long runs stay within both complete-file bounds',async()=>{
  const methods=new Set()
  for(const text of [...corpus(),...edge]){
    const input=bytes(text)
    const data=await smallest(input)
    assert.equal(data[2],2)
    const parsed=unpack(unfragment(fragment(data)))
    assert.equal(parsed.mode,null)
    methods.add(parsed.method)
    assert.equal(await restorePlain(parsed),text)
    assert.ok(data.length<=input.length+8)
    assert.ok(data.length<=await gzipSize(input)+1)
    const raw=deflateRawSync(input)
    const overhead=8+Math.max(1,Math.ceil(Math.log2(input.length+1)/7))
    assert.ok(data.length<=raw.length+overhead)
    assert.ok(data.length<=brotli(input).length+overhead)
    if(parsed.method==='deflate')assert.deepEqual(Uint8Array.from(inflateRawSync(parsed.payload)),input)
    if(input.length<5)assert.equal(data.length,input.length+8)
  }
  assert.deepEqual(methods,new Set(['stored','deflate','brotli']))
})
test('plain methods reject bad CRCs, invalid UTF-8, wrong lengths and damaged streams',async()=>{
  for(const s of ['a','x'.repeat(65536)]){
    const data=await smallest(bytes(s))
    const packet=unpack(data)
    await assert.rejects(restorePlain({...packet,crc:packet.crc^1}),/checksum/i)
    await assert.rejects(restorePlain({...packet,length:packet.length-1}))
    await assert.rejects(restorePlain({...packet,length:packet.length+1}))
    const bad=data.slice()
    bad[3]=77
    assert.throws(()=>unpack(bad),/method/)
    if(packet.method==='deflate')await assert.rejects(restorePlain(unpack(data.slice(0,-1))))
  }
  const invalid=Uint8Array.of(255)
  await assert.rejects(restorePlain({...unpack(await smallest(bytes('x'))),payload:invalid,crc:crc32(invalid)}))
})
for(const mode of ['fast','max'])test(mode+' decodes frozen v1 and chooses the smallest complete candidate',async()=>{
  const old=unpack(unfragment(v1[mode]))
  const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
  const read=name=>readFileSync('public/models/'+meta.modelId+'/'+name)
  const tokenizer=new BPE(JSON.parse(read('tokenizer.json')))
  const wasm=await openModel(meta,read('simd.wasm'),read('model.bin'))
  const rt={mode,tokenizer,wasm}
  const page=readFileSync('benchmark/island.txt','utf8')
  assert.equal(await restore(rt,old,()=>{}),page)
  const picked=[]
  for(const s of [page,'x'.repeat(1024),'','I','hi']){
    const input=bytes(s)
    const model=s===page?old:await compress(rt,s,()=>{})
    const data=await smallest(input,model)
    // A v3 model stream needs at least one token. Empty text is stored.
    const own=model.registry!==undefined&&!model.counts.length?Infinity:pack(model).length
    assert.equal(data.length,Math.min(own,(await smallest(input)).length))
    assert.ok(data.length<=input.length+8&&data.length<=await gzipSize(input)+1)
    const packet=unpack(data)
    picked.push(packet.method??packet.mode)
    assert.equal(packet.mode===null?await restorePlain(packet):await restore(rt,packet,()=>{}),s)
  }
  // v3: the R1 mixer and compact header now beat DEFLATE on the long run.
  assert.deepEqual(picked,[mode,mode,'stored','stored','stored'])
})

test('raw encoding can be unavailable or less efficient than the gzip body',async()=>{
  const Native=globalThis.CompressionStream
  const text='The sea lies still. '.repeat(4000)
  const input=bytes(text)
  const gzip=await gzipSize(input)
  try{
    for(const unavailable of [true,false]){
      let rawCalls=0
      globalThis.CompressionStream=class {
        constructor(format){
          if(format!=='deflate-raw')return new Native(format)
          rawCalls++
          if(unavailable)throw new TypeError('raw unsupported')
          return new TransformStream({
            transform(){},
            flush(controller){controller.enqueue(deflateRawSync(input,{level:0}))},
          })
        }
      }
      const file=await smallest(input)
      assert.equal(rawCalls,1)
      assert.ok(file.length<=gzip+1)
      assert.equal(await restorePlain(unpack(file)),text)
    }
  }finally{globalThis.CompressionStream=Native}
})
