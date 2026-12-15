import { sha256 } from './wasm.ts'

export const CACHE='squish-models-v1'
export function cachedReader(base:URL,digests:Record<string,string>,
  open=()=>caches.open(CACHE),fetcher=fetch,progress?:(status:string)=>void) {
  return async (name:string)=>{
    const url=new URL(name,base)
    // Preserve cached v2 weights while refreshing the WASM interface.
    const key=name.endsWith('.wasm')?new URL('?abi=3',url):url
    const expected=digests[name]
    const status=name==='model.bin'?progress:undefined
    status?.('Looking for cached weights…')
    const valid=async(data:Uint8Array<ArrayBuffer>)=>!expected||await sha256(data)===expected
    let cache:Cache|undefined
    try {
      cache=await open()
      const hit=await cache.match(key)
      if(hit){
        status?.('Reading cached weights…')
        const data=new Uint8Array(await hit.arrayBuffer())
        if(await valid(data)) return data
        await cache.delete(key)
      }
    } catch { /* Private windows can disable storage. */ }
    status?.('Connecting for a one-time model download…')
    const parts=name==='model.bin'?await partSizes(base,fetcher):null
    const data=parts?await readParts(url,parts,fetcher,status,cache):await readWhole(url,name,fetcher,status)
    status?.('Verifying model checksum…')
    if(!await valid(data)) throw Error(name+' checksum mismatch')
    if(cache)status?.('Saving the verified model for offline use…')
    if(cache)try {
      await cache.put(key,new Response(data))
      // Once the complete verified image is durable, retire its resume data.
      if(parts?.hashes)await Promise.all(parts.sizes.map((_,i)=>cache!.delete(partURL(url,i))))
    } catch { /* Quota exhausted. */ }
    return data
  }
}

// Hosts with a per-file limit serve large weights as model.bin.000, .001…
// listed in parts.json. Without that manifest (development server, older
// deployments) the loader fetches model.bin whole.
async function partSizes(base:URL,fetcher:typeof fetch) {
  const response=await fetcher(new URL('parts.json',base))
  // A missing file may come back as 404 or as an HTML fallback page.
  if(response.status===404||response.ok&&!response.headers.get('Content-Type')?.includes('json'))return null
  if(!response.ok)throw Error('Could not load parts.json ('+response.status+')')
  const {parts:sizes,sha256:hashes,size}=await response.json() as {parts:number[],sha256?:string[],size?:number}
  // Older deployments used 20 MiB shards and only the whole-model hash.
  if(!Array.isArray(sizes)||sizes.length>128||
    !sizes.every(n=>Number.isSafeInteger(n)&&n>0&&n<=(hashes?20_000_000:20*1024*1024))||
    hashes!==undefined&&(!Array.isArray(hashes)||hashes.length!==sizes.length||
      hashes.some(hash=>typeof hash!=='string'||!/^[a-f0-9]{64}$/.test(hash)))||
    sizes.length&&size!==sizes.reduce((a,b)=>a+b,0))throw Error('Invalid parts.json')
  return sizes.length?{sizes,hashes}:null
}
const interrupted=()=>Error('The model download was interrupted. Retry on a stable connection.')

async function readWhole(url:URL,name:string,fetcher:typeof fetch,progress?:(status:string)=>void) {
  const response=await fetcher(url)
  if(!response.ok)throw Error('Could not load '+name+' ('+response.status+')')
  const length=Number(response.headers.get('Content-Length'))
  if(!progress||!response.body)return new Uint8Array(await response.arrayBuffer())
  const known=Number.isSafeInteger(length)&&length>0&&length<=160_000_000&&!response.headers.has('Content-Encoding')
  let shown=''
  if(known){
    const data=new Uint8Array(length)
    const received=await stream(response,data,0,length,n=>report(n))
    if(received!==length)throw interrupted()
    return data
  }
  const chunks:Uint8Array[]=[]
  let offset=0
  const reader=response.body.getReader()
  while(true){
    const {value,done}=await reader.read()
    if(done)break
    chunks.push(value)
    offset+=value.byteLength
    report(offset)
  }
  const result=new Uint8Array(offset)
  offset=0
  for(const chunk of chunks){result.set(chunk,offset);offset+=chunk.length}
  return result
  function report(offset:number){
    const text=known?percent(offset,length):'Downloading weights once · '+(offset/1e6).toFixed(1)+' MB'
    if(text!==shown)progress?.(shown=text)
  }
}

const partURL=(url:URL,i:number)=>new URL(url.href+'.'+String(i).padStart(3,'0'))

// Workers fill disjoint spans of one weight image. Cache a span only after
// its own digest passes. Always check the registry hash of the final image.
async function readParts(url:URL,{sizes,hashes}:{sizes:number[],hashes?:string[]},
                         fetcher:typeof fetch,progress?:(status:string)=>void,cache?:Cache) {
  const total=sizes.reduce((a,b)=>a+b,0)
  if(total>160_000_000)throw Error('Invalid parts.json')
  const data=new Uint8Array(total)
  const received=sizes.map(()=>0)
  let shown='',cursor=0,offset=0
  async function part(i:number,start:number,size:number){
    const key=partURL(url,i),digest=hashes?.[i]
    const span=data.subarray(start,start+size)
    function report(n:number){
      received[i]=n
      const text=percent(received.reduce((a,b)=>a+b,0),total)
      if(text!==shown)progress?.(shown=text)
    }
    if(cache&&digest)try{
      const hit=await cache.match(key)
      if(hit){
        if(await stream(hit,data,start,size,()=>{})===size&&await sha256(span)===digest){
          report(size)
          return
        }
        await cache.delete(key)
      }
    }catch{ /* A cache failure is a miss. */ }
    const response=await fetcher(key)
    if(!response.ok)throw Error('Could not load '+key.pathname.split('/').at(-1)+' ('+response.status+')')
    if(await stream(response,data,start,size,report)!==size)throw interrupted()
    if(digest){
      if(await sha256(span)!==digest)throw Error('Model shard checksum mismatch')
      try{await cache?.put(key,new Response(span))}catch{ /* Resume is optional. */ }
    }
  }
  // Drain in-flight writes before reporting an error to a caller that can retry.
  let failure:unknown
  async function worker(){
    while(!failure&&cursor<sizes.length){
      const i=cursor++,start=offset,size=sizes[i]!
      offset+=size
      try{await part(i,start,size)}catch(e){failure=e??interrupted()}
    }
  }
  await Promise.all(Array.from({length:Math.min(4,sizes.length)},worker))
  if(failure)throw failure
  return data
}
const percent=(offset:number,length:number)=>
  'Downloading weights once · '+Math.floor(100*offset/length)+'% of '+(length/1e6).toFixed(1)+' MB'

// Copy a body into data[start, start+size). Returns the byte count, which
// exceeds size when the body is too long.
async function stream(response:Response,data:Uint8Array,start:number,size:number,onBytes:(n:number)=>void) {
  if(!response.body){
    const bytes=new Uint8Array(await response.arrayBuffer())
    if(bytes.length===size)data.set(bytes,start)
    onBytes(bytes.length)
    return bytes.length
  }
  const reader=response.body.getReader()
  let offset=0
  while(true){
    const {value,done}=await reader.read()
    if(done)break
    if(offset+value.byteLength>size){await reader.cancel();return offset+value.byteLength}
    data.set(value,start+offset)
    offset+=value.byteLength
    onBytes(offset)
  }
  return offset
}
