import assert from 'node:assert/strict'
import test from 'node:test'
import { readFileSync, readdirSync } from 'node:fs'
import { brotliCompressSync, constants } from 'node:zlib'
import { brotliSource, brotliCompress, brotliDecompress } from '../src/brotli.ts'
import { smallest, unpack, restorePlain, BROTLI_LIMIT } from '../src/container.ts'
import { bytes, crc32 } from '../src/codec.ts'
import { corpus } from './corpus.mjs'

brotliSource(async()=>readFileSync('public/brotli.wasm'))
const native=input=>new Uint8Array(brotliCompressSync(input,{params:{
  [constants.BROTLI_PARAM_QUALITY]:11,[constants.BROTLI_PARAM_LGWIN]:22,[constants.BROTLI_PARAM_SIZE_HINT]:input.length}}))
const folder=dir=>readdirSync(dir,{recursive:true,withFileTypes:true}).filter(e=>e.isFile())
  .map(e=>readFileSync(e.parentPath+'/'+e.name))

test('WASM Brotli matches native Brotli-11 byte for byte and round-trips',async()=>{
  const inputs=[...corpus().map(bytes),...folder('benchmark/v3/folder'),...folder('benchmark/v3/heldout'),
    readFileSync('benchmark/island.txt'),bytes('x'.repeat(100000)),Uint8Array.of(0),bytes('🙂'.repeat(999))]
  // Empty input is never offered: the one-shot and streaming encoders
  // write different, equally valid empty streams.
  for(const input of inputs.filter(i=>i.length)){
    const ours=await brotliCompress(input)
    assert.deepEqual(ours,native(input))
    assert.deepEqual(await brotliDecompress(ours,input.length),new Uint8Array(input))
    await assert.rejects(brotliDecompress(ours,input.length-1))
  }
})

test('Brotli files are bounded, checked and rejected by version 2 method rules',async()=>{
  const text='Incoming tide. Outgoing tide.\n'.repeat(128)
  const input=bytes(text)
  const file=await smallest(input)
  // 53 51 02 04 | length | CRC | stream
  assert.deepEqual([...file.subarray(0,4)],[83,81,2,4])
  assert.equal(file.length,4+2+4+native(input).length)
  const packet=unpack(file)
  assert.equal(packet.method,'brotli')
  assert.equal(await restorePlain(packet),text)
  await assert.rejects(restorePlain({...packet,crc:packet.crc^1}),/checksum/i)
  await assert.rejects(restorePlain({...packet,length:packet.length-1}))
  await assert.rejects(restorePlain({...packet,length:packet.length+1}))
  await assert.rejects(restorePlain(unpack(file.slice(0,-1))))
  // Lengths past the limit, and zero, are refused before any allocation.
  const varint=n=>{const out=[];while(n>=128){out.push(128|(n&127));n=Math.floor(n/128)}out.push(n);return out}
  for(const n of [0,BROTLI_LIMIT+1])assert.throws(()=>unpack(Uint8Array.of(83,81,2,4,...varint(n),0,0,0,0,1)),/Invalid/)
  assert.equal(unpack(Uint8Array.of(83,81,2,4,...varint(BROTLI_LIMIT),0,0,0,0,1)).length,BROTLI_LIMIT)
  assert.equal(crc32(input),packet.crc)
})
