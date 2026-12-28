import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdtempSync,readFileSync,readdirSync,existsSync,rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { gzipSync } from 'node:zlib'
import { writeParts } from '../scripts/parts.mjs'
import { cachedReader } from '../src/cache.ts'
import { sha256 } from '../src/wasm.ts'

const base=new URL('https://example.test/models/id/')
const bytes=n=>{let x=1;return Uint8Array.from({length:n},()=>{x=Math.imul(x,48271)>>>0;return (x>>>27)*(x>>>13&1)})}
const image=bytes(300_000)
const digests={'model.bin':await sha256(image)}

async function deploy(part,weights=image){
  const root=mkdtempSync(join(tmpdir(),'squish-parts-'))
  try{
    await writeParts(root,weights,part)
    return Object.fromEntries(readdirSync(root).map(name=>[name,new Uint8Array(readFileSync(join(root,name)))]))
  }finally{rmSync(root,{recursive:true})}
}
function host(files,cut){
  const requests=[]
  const fetcher=async url=>{
    const name=url.href.slice(base.href.length),body=files[name]
    requests.push(name)
    if(!body)return new Response('missing',{status:404})
    let at=0
    const end=name===cut?body.length>>1:body.length
    const stream=new ReadableStream({pull(c){
      if(at<end)c.enqueue(body.slice(at,at=Math.min(end,at+4096)))
      else if(end<body.length)c.error(TypeError('network error'))
      else c.close()
    }})
    return new Response(stream,{headers:name.endsWith('.json')?{'Content-Type':'application/json'}:{}})
  }
  return {fetcher,requests}
}
function storage(){
  const store=new Map()
  return {store,keys:()=>[...store.keys()].map(k=>k.slice(base.href.length)).sort(),open:async()=>({
    match:async key=>store.get(key.href)?.clone(),
    put:async(key,r)=>store.set(key.href,new Response(await r.arrayBuffer())),
    delete:async key=>store.delete(key.href),
  })}
}
const reader=(files,cache,{cut,messages=[]}={})=>{
  const h=host(files,cut)
  return {...h,read:()=>cachedReader(base,digests,cache.open,h.fetcher,s=>messages.push(s))('model.bin')}
}

test('a compressed download gives the exact image and counts downloaded bytes',async()=>{
  for(const part of [70_000,400_000]){
    const files=await deploy(part),cache=storage(),messages=[]
    const count=Math.ceil(image.length/part)
    const {read,requests}=reader(files,cache,{messages})
    assert.deepEqual(await read(),image)
    assert.deepEqual(requests.toSorted(),['gzip.json',...Array.from({length:count},(_,i)=>'model.bin.gz.00'+i)])
    assert.deepEqual(cache.keys(),['model.bin'])
    const packed=JSON.parse(new TextDecoder().decode(files['gzip.json'])).gzip.reduce((a,b)=>a+b)
    assert.ok(packed<image.length*.9)
    assert.ok(messages.includes('Downloading weights once · 100% of '+(packed/1e6).toFixed(1)+' MB'),messages.join('|'))
    const percents=messages.flatMap(m=>m.match(/(\d+)% of/)?.[1]??[]).map(Number)
    assert.deepEqual(percents,percents.toSorted((a,b)=>a-b))
    assert.equal(percents.at(-1),100)
  }
})

test('a corrupted compressed part is named as corruption and never cached',async()=>{
  const files=await deploy(70_000),good=files['model.bin.gz.002']
  const flip=at=>{const b=good.slice();b[at]^=0x55;return b}
  const other=bytes(70_000).reverse()
  const cases={
    header:flip(0),middle:flip(good.length>>1),crc:flip(good.length-6),
    'junk after the end':Uint8Array.from([...good,1,2,3]),
    'valid gzip of other bytes':new Uint8Array(gzipSync(other)),
    'too long once unpacked':new Uint8Array(gzipSync(bytes(70_001))),
  }
  for(const [name,body] of Object.entries(cases)){
    const cache=storage()
    const manifest=JSON.parse(new TextDecoder().decode(files['gzip.json']))
    manifest.gzip[2]=body.length
    const broken={...files,'model.bin.gz.002':body,'gzip.json':new TextEncoder().encode(JSON.stringify(manifest))}
    await assert.rejects(reader(broken,cache).read(),/checksum mismatch/,name)
    assert.ok(!cache.keys().some(k=>k==='model.bin'||k==='model.bin.002'),name)
  }
  await assert.rejects(reader({...files,'model.bin.gz.002':good.slice(0,-9)},storage()).read(),/interrupted/)
})

test('an interrupted compressed download resumes from verified parts',async()=>{
  const files=await deploy(70_000),cache=storage()
  await assert.rejects(reader(files,cache,{cut:'model.bin.gz.004'}).read(),/interrupted/)
  assert.deepEqual(cache.keys(),['model.bin.000','model.bin.001','model.bin.002','model.bin.003'])
  const {read,requests}=reader(files,cache)
  assert.deepEqual(await read(),image)
  assert.deepEqual(requests,['gzip.json','model.bin.gz.004'])
  assert.deepEqual(cache.keys(),['model.bin'])
})

test('plain parts and a whole model.bin load without gzip.json',async()=>{
  const files=await deploy(70_000)
  const plain=Object.fromEntries(Object.entries(files).filter(([name])=>!name.includes('gz')))
  const split=reader(plain,storage())
  assert.deepEqual(await split.read(),image)
  assert.deepEqual(split.requests.slice(0,2),['gzip.json','parts.json'])
  const dev=reader({'model.bin':image},storage())
  assert.deepEqual(await dev.read(),image)
  assert.deepEqual(dev.requests,['gzip.json','parts.json','model.bin'])
})

test('without DecompressionStream the plain parts are used',async()=>{
  const files=await deploy(70_000),saved=globalThis.DecompressionStream
  delete globalThis.DecompressionStream
  try{
    const {read,requests}=reader(files,storage())
    assert.deepEqual(await read(),image)
    assert.ok(requests.includes('parts.json')&&!requests.some(name=>name.includes('gz')))
  }finally{globalThis.DecompressionStream=saved}
})

test('a broken gzip manifest is refused',async()=>{
  const files=await deploy(70_000),good=JSON.parse(new TextDecoder().decode(files['gzip.json']))
  for(const change of [{gzip:undefined},{gzip:[1]},{sha256:undefined},{size:1}]){
    const broken={...files,'gzip.json':new TextEncoder().encode(JSON.stringify({...good,...change}))}
    await assert.rejects(reader(broken,storage()).read(),/Invalid gzip\.json/)
  }
})
