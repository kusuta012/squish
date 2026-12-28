import { test } from 'node:test'
import assert from 'node:assert/strict'
import { cachedReader } from '../src/cache.ts'
import { sha256 } from '../src/wasm.ts'

test('resume verified shards, cap concurrency and replace corrupt cache entries',async()=>{
  const base=new URL('https://example.test/models/id/')
  const data=Uint8Array.from({length:12},(_,i)=>i)
  const slices=Array.from({length:6},(_,i)=>data.slice(i*2,i*2+2))
  const manifest={file:'model.bin',size:12,parts:slices.map(a=>a.length),sha256:await Promise.all(slices.map(sha256))}
  const store=new Map()
  const cache={
    match:async key=>store.get(key.href)?.clone(),
    put:async(key,r)=>store.set(key.href,r),
    delete:async key=>store.delete(key.href),
  }
  const calls=[]
  let active=0,peak=0,broken=true
  const read=cachedReader(base,{'model.bin':await sha256(data)},async()=>cache,async url=>{
    if(url.pathname.endsWith('gzip.json'))return new Response('missing',{status:404})
    if(url.pathname.endsWith('parts.json'))return Response.json(manifest)
    const index=Number(url.pathname.slice(-3))
    calls.push(index)
    peak=Math.max(peak,++active)
    await new Promise(resolve=>setTimeout(resolve,4))
    active--
    if(index===5&&broken)return new Response(Uint8Array.of(1,1))
    return new Response(slices[index])
  })
  await assert.rejects(read('model.bin'),/checksum/)
  assert.equal(peak,4)
  assert.equal(active,0)
  assert.equal(store.size,5)
  assert.ok(!store.has(base+'model.bin'))
  broken=false
  const first=store.keys().next().value
  const corrupt=Number(new URL(first).pathname.slice(-3))
  store.set(first,new Response(Uint8Array.of(0,0)))
  calls.length=0
  assert.deepEqual(await read('model.bin'),data)
  assert.deepEqual(calls.sort(),[corrupt,5])
  assert.deepEqual([...store.keys()],[base+'model.bin'])
  manifest.sha256[0]='bad'
  store.clear()
  calls.length=0
  await assert.rejects(read('model.bin'),/Invalid parts/)
  assert.deepEqual(calls,[])
})
