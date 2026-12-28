import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cachedReader } from '../src/cache.ts'
import { sha256 } from '../src/wasm.ts'

test('only verified bytes enter the cache and corrupt hits are replaced',async()=>{
  const bytes=Uint8Array.of(4,8,9)
  let value=null, reads=0
  const cache={match:async()=>value?.clone(),put:async(_,response)=>{value=response},delete:async()=>{value=null}}
  const url=new URL('https://example.test/models/id/')
  // Both manifests fall through to the HTML fallback a static host may serve.
  const read=cachedReader(url,{'model.bin':await sha256(bytes)},async()=>cache,async target=>{
    if(target.href.endsWith('.json'))return new Response('<!doctype html>',{headers:{'Content-Type':'text/html'}})
    reads++
    return new Response(bytes)
  })
  assert.deepEqual(await read('model.bin'),bytes)
  assert.deepEqual(await read('model.bin'),bytes)
  assert.equal(reads,1)
  value=new Response(Uint8Array.of(5))
  assert.deepEqual(await read('model.bin'),bytes)
  assert.equal(reads,2)
  await assert.rejects(cachedReader(url,{'model.bin':'wrong'},async()=>cache,async()=>new Response(bytes))('model.bin'),/checksum/)
  assert.equal(value,null)
})
test('disabled storage and quota errors do not disable inference',async()=>{
  const url=new URL('https://example.test/')
  const fail=async()=>{throw Error('disabled')}
  const fetcher=async()=>new Response('ok')
  for(const store of [fail,async()=>({match:async()=>null,put:fail})]){
    const read=cachedReader(url,{},store,fetcher)
    assert.equal(new TextDecoder().decode(await read('engine.wasm')),'ok')
  }
})
test('the model loader reports transfer progress and checksums before caching',async()=>{
  const data=Uint8Array.of(1,2,3)
  const messages=[]
  const cache={match:async()=>null,put:async()=>messages.push('saved')}
  const read=cachedReader(new URL('https://example.test/'),{'model.bin':await sha256(data)},
    async()=>cache,async()=>new Response(data,{headers:{'Content-Length':'3'}}),s=>messages.push(s))
  assert.deepEqual(await read('model.bin'),data)
  assert.ok(messages.some(m=>m.includes('100%')))
  assert.ok(messages.findIndex(m=>m.includes('checksum'))<messages.indexOf('saved'))
})

test('R1 refreshes WASM without evicting v2 models or using network query strings',async()=>{
  const base=new URL('https://example.test/models/test/')
  const store=new Map([[base+'simd.wasm','old'],[base+'model.bin','existing']])
  const cache={
    match:async key=>store.has(key.href)?new Response(store.get(key.href)):null,
    put:async(key,response)=>store.set(key.href,await response.text()),
  }
  const requests=[]
  const read=cachedReader(base,{},async()=>cache,async url=>{
    requests.push(url.href)
    return new Response('new')
  })
  for(let i=0;i<2;i++){
    assert.equal(new TextDecoder().decode(await read('simd.wasm')),'new')
    assert.equal(new TextDecoder().decode(await read('model.bin')),'existing')
  }
  assert.deepEqual(requests,[base+'simd.wasm'])
  assert.equal(store.get(base+'simd.wasm'),'old')
})

test('split weights download in parallel, join and verify before caching under model.bin',async()=>{
  const data=Uint8Array.from({length:10},(_,i)=>i*7)
  const base=new URL('https://example.test/models/id/')
  const store=new Map()
  const cache={match:async key=>store.get(key.href)?.clone(),put:async(key,r)=>store.set(key.href,r)}
  const host=(files,requests=[])=>async url=>{
    requests.push(url.href.slice(base.href.length))
    const body=files[url.href.slice(base.href.length)]
    if(body===undefined)return new Response('missing',{status:404})
    if(typeof body==='number')return new Response('busy',{status:body})
    return typeof body==='string'?new Response(body,{headers:{'Content-Type':'application/json'}}):new Response(body)
  }
  const files={'parts.json':JSON.stringify({file:'model.bin',size:10,parts:[4,4,2]}),
    'model.bin.000':data.slice(0,4),'model.bin.001':data.slice(4,8),'model.bin.002':data.slice(8)}
  const requests=[],messages=[]
  const read=cachedReader(base,{'model.bin':await sha256(data)},async()=>cache,host(files,requests),s=>messages.push(s))
  assert.deepEqual(await read('model.bin'),data)
  assert.deepEqual(requests.toSorted(),['gzip.json','model.bin.000','model.bin.001','model.bin.002','parts.json'])
  assert.ok(messages.some(m=>m.includes('100% of')))
  assert.deepEqual(new Uint8Array(await store.get(base+'model.bin').clone().arrayBuffer()),data)
  assert.deepEqual(await read('model.bin'),data)
  assert.equal(requests.length,5)
  // Wrong sizes, a failed part, a corrupt join and a broken manifest never reach the cache.
  store.clear()
  const cases=[[{...files,'model.bin.001':data.slice(4,9)},/interrupted/],[{...files,'model.bin.002':data.slice(8,9)},/interrupted/],
    [{...files,'model.bin.001':503},/model\.bin\.001 \(503\)/],[{...files,'model.bin.000':Uint8Array.of(9,9,9,9)},/checksum/],
    [{...files,'parts.json':'{"parts":[4,-1]}'},/Invalid parts/],[{...files,'parts.json':500},/parts\.json \(500\)/]]
  for(const [broken,error] of cases)
    await assert.rejects(cachedReader(base,{'model.bin':await sha256(data)},async()=>cache,host(broken))('model.bin'),error)
  assert.equal(store.size,0)
  // No manifest: the whole file, as on the development server.
  assert.deepEqual(await cachedReader(base,{},async()=>cache,host({'model.bin':data}))('model.bin'),data)
})
