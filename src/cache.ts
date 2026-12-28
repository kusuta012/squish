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
// listed in parts.json. gzip.json lists the same spans gzipped, for browsers
// that can undo it. Without a manifest (development server, older
// deployments) the loader goes on to the next, then fetches model.bin whole.
async function partSizes(base:URL,fetcher:typeof fetch) {
  const packed=typeof DecompressionStream==='function'?await manifest(base,'gzip.json',fetcher):null
  return packed??manifest(base,'parts.json',fetcher)
}
async function manifest(base:URL,file:string,fetcher:typeof fetch) {
  const response=await fetcher(new URL(file,base))
  // A missing file may come back as 404 or as an HTML fallback page.
  if(response.status===404||response.ok&&!response.headers.get('Content-Type')?.includes('json'))return null
  if(!response.ok)throw Error('Could not load '+file+' ('+response.status+')')
  const {parts:sizes,sha256:hashes,size,gzip}=await response.json() as {parts:number[],sha256?:string[],size?:number,gzip?:number[]}
  const counts=(list:unknown,max:number)=>Array.isArray(list)&&list.every(n=>Number.isSafeInteger(n)&&n>0&&n<=max)
  // Older deployments used 20 MiB shards and only the whole-model hash.
  if(!counts(sizes,hashes?20_000_000:20*1024*1024)||sizes.length>128||
    hashes!==undefined&&(!Array.isArray(hashes)||hashes.length!==sizes.length||
      hashes.some(hash=>typeof hash!=='string'||!/^[a-f0-9]{64}$/.test(hash)))||
    file==='gzip.json'&&(!hashes||!counts(gzip,25*1024*1024)||gzip!.length!==sizes.length)||
    sizes.length&&size!==sizes.reduce((a,b)=>a+b,0))throw Error('Invalid '+file)
  return sizes.length?{sizes,hashes,gzip:file==='gzip.json'?gzip:undefined}:null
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
async function readParts(url:URL,{sizes,hashes,gzip}:{sizes:number[],hashes?:string[],gzip?:number[]},
                         fetcher:typeof fetch,progress?:(status:string)=>void,cache?:Cache) {
  const total=sizes.reduce((a,b)=>a+b,0)
  if(total>160_000_000)throw Error('Invalid parts.json')
  const data=new Uint8Array(total)
  const wire=gzip??sizes,length=wire.reduce((a,b)=>a+b,0)
  const received=sizes.map(()=>0)
  let shown='',cursor=0,offset=0
  async function part(i:number,start:number,size:number){
    const key=partURL(url,i),digest=hashes?.[i]
    const span=data.subarray(start,start+size)
    function report(n:number){
      received[i]=n
      const text=percent(received.reduce((a,b)=>a+b,0),length)
      if(text!==shown)progress?.(shown=text)
    }
    if(cache&&digest)try{
      const hit=await cache.match(key)
      if(hit){
        if(await stream(hit,data,start,size,()=>{})===size&&await sha256(span)===digest){
          report(wire[i]!)
          return
        }
        await cache.delete(key)
      }
    }catch{ /* A cache failure is a miss. */ }
    const source=gzip?partURL(new URL(url.href+'.gz'),i):key
    const response=await fetcher(source)
    if(!response.ok)throw Error('Could not load '+source.pathname.split('/').at(-1)+' ('+response.status+')')
    if(gzip)await gunzip(response,gzip[i]!,data,start,size,report)
    else if(await stream(response,data,start,size,report)!==size)throw interrupted()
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

async function gunzip(response:Response,wire:number,data:Uint8Array,start:number,size:number,onBytes:(n:number)=>void) {
  const reader=response.body!.getReader()
  let received=0,cut=false
  const body=new ReadableStream<Uint8Array<ArrayBuffer>>({
    async pull(controller){
      try{
        const {value,done}=await reader.read()
        if(done){cut=received<wire;controller.close()}
        else{onBytes(received+=value.byteLength);controller.enqueue(value)}
      }catch(e){cut=true;controller.error(e)}
    },
    cancel:reason=>reader.cancel(reason),
  })
  try{
    const plain=new Response(body.pipeThrough(new DecompressionStream('gzip')))
    if(await stream(plain,data,start,size,()=>{})===size&&received===wire)return
  }catch{ }
  throw cut?interrupted():Error('Model shard checksum mismatch')
}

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
