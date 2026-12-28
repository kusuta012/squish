// Compress a text with the WASM backend in Node, decompress it and check the
// round trip. Needs the models from `npm run models` in public/models.
// usage: node example/roundtrip.mjs [fast|balanced|max] [file]
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { openModel } from '../src/wasm.ts'
import { openWasm5 } from '../src/wasm5.ts'
import { runner5 } from '../src/streams5.ts'
import { BPE } from '../src/bpe.ts'
import { brotliSource } from '../src/brotli.ts'
import { choose, unpack, restorePlain } from '../src/container.ts'
import { restore } from '../src/codec.ts'

const mode=process.argv[2]??'fast'
const text=process.argv[3]?readFileSync(process.argv[3],'utf8'):readFileSync('benchmark/island.txt','utf8')

brotliSource(async()=>readFileSync('public/brotli.wasm'))
const meta=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8'))
const read=name=>readFileSync(`public/models/${meta.modelId}/${name}`)
const engine=openWasm5(new WebAssembly.Module(read('v5.wasm')),read('model.bin'),read('v5.bin'))
const rt={mode,tokenizer:new BPE(JSON.parse(read('tokenizer.json'))),wasm:await openModel(meta,read('simd.wasm'),read('model.bin')),
  v5:runner5(meta.vocab,async job=>engine(job))}

const {file}=await choose(rt,text,()=>{})
const packet=unpack(file)
const restored=packet.mode===null?await restorePlain(packet):await restore(rt,packet,()=>{})
assert.equal(restored,text)
const bytes=Buffer.byteLength(text)
console.log(`${mode} (WASM): ${bytes} bytes -> ${file.length} bytes (${packet.mode===null?packet.method:'version '+(packet.v5?6:file[2])}), restored exactly`)
