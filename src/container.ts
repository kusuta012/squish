import fast from '../golden/fast.json' with {type:'json'}
import max from '../golden/max.json' with {type:'json'}
import balanced from '../golden/balanced.json' with {type:'json'}
import { bytes, compressBelow, compressedBytes, context, crc32, CHUNKS, type Options, type Packet, type Progress } from './codec.ts'
import { compress5 } from './codec5.ts'
import { split5, TOKENS5 } from './streams5.ts'
import type { Runtime } from './runtime.ts'
import { entry } from './registry.ts'
import { brotliCompress, brotliDecompress } from './brotli.ts'
import { MIN, LIMIT, type Match } from './longrange.ts'
import { Capacity5Error } from './gpu5/capacity.ts'
import { split4 } from './gpu/streams4.ts'
const models={fast,balanced,max}
const invalid=()=>new Error('Invalid or truncated Squish data.')
const idBytes=(id:string)=>id.match(/../g)!.map(s=>parseInt(s,16))
const prefix=[83,81,2]

export interface Plain {
  mode:null
  method:'stored'|'deflate'|'brotli'
  length:number
  crc:number
  payload:Uint8Array<ArrayBuffer>
}
export type Container=Packet|Plain

function integer(out:number[],n:number){
  if(n!==(n>>>0))throw invalid()
  while(n>=128){out.push(128|(n&127));n>>>=7}
  out.push(n)
}
function checksum(out:number[],crc:number){
  for(let shift=0;shift<32;shift+=8)out.push((crc>>>shift)&255)
}

// v3 flags: bits 0-2 registry index (7 = escape to 7 + varint), bit 3
// cut chunks, bit 4 mixer, bits 5-6 chunk length code, bit 7 profile.
// One token total replaces per-chunk counts. Without cuts every chunk but
// the last is full; with cuts each of those stores its shortfall from the
// chunk length before its size. The last payload runs to the end.
// Version 4 (R7) adds the match count and, per match, the literal bytes
// before it, its length minus 24 and its distance minus 1 after the CRC.
function pack3({counts,crc,payloads,mixed,registry,chunk=0,profile,matches=[]}:Packet){
  const code=CHUNKS.indexOf(chunk as typeof CHUNKS[number])
  const reg=registry!
  entry(reg)
  const last=counts.length-1
  if(code<0||last<0||counts.length!==payloads.length||counts.some(n=>!Number.isInteger(n)||n<1||n>chunk))throw invalid()
  const cut=counts.some((n,i)=>i<last&&n!==chunk)
  // The decoder reads entries while the remaining tokens exceed one chunk.
  if(last&&counts[last-1]!+counts[last]!<=chunk)throw invalid()
  check(matches)
  const out=[...prefix.slice(0,2),matches.length?4:3,Math.min(reg,7)|(cut?8:0)|(mixed?16:0)|(code<<5)|(profile==='desktop'?128:0)]
  if(reg>=7)integer(out,reg-7)
  checksum(out,crc)
  if(matches.length){
    integer(out,matches.length)
    for(const {gap,length,distance} of matches){
      integer(out,gap)
      integer(out,length-MIN)
      integer(out,distance-1)
    }
  }
  integer(out,counts.reduce((a,b)=>a+b,0))
  payloads.forEach((data,i)=>{
    if(!data.length||data.length>2048)throw invalid()
    if(i===last)return
    if(cut)integer(out,chunk-counts[i]!)
    integer(out,data.length)
  })
  const result=new Uint8Array(out.length+payloads.reduce((n,d)=>n+d.length,0))
  result.set(out)
  let at=out.length
  for(const data of payloads){result.set(data,at);at+=data.length}
  return result
}

// Every source lies in earlier output and the decoded size stays bounded.
function check(matches:readonly Match[]){
  let at=0
  for(const {gap,length,distance} of matches){
    if(![gap,length,distance].every(Number.isSafeInteger))throw invalid()
    at+=gap
    if(gap<0||length<MIN||distance<1||distance>at)throw invalid()
    at+=length
    if(at>LIMIT)throw invalid()
  }
}

// Version 5 (V4 model): flags hold only the registry index. The stream
// count and lengths follow from the token total (split4); each stream but
// the last stores its byte length, and the last runs to the end.
export const TOKENS4=2**28
function pack5({mode,counts,crc,payloads,registry,matches}:Packet){
  if(registry===undefined||entry(registry).mode!==mode||matches?.length)throw invalid()
  const total=counts.reduce((a,b)=>a+b,0)
  if(!Number.isSafeInteger(total)||total<1||total>TOKENS4)throw invalid()
  const expected=split4(mode,total)
  if(counts.length!==expected.length||counts.some((n,i)=>n!==expected[i])||
     payloads.length!==counts.length||payloads.some(p=>!p.length))throw invalid()
  const out=[...prefix.slice(0,2),5,Math.min(registry,7)]
  if(registry>=7)integer(out,registry-7)
  checksum(out,crc)
  integer(out,total)
  for(const data of payloads.slice(0,-1))integer(out,data.length)
  const result=new Uint8Array(out.length+payloads.reduce((n,d)=>n+d.length,0))
  result.set(out)
  let at=out.length
  for(const data of payloads){result.set(data,at);at+=data.length}
  return result
}

const VERSION6=0x60
const tooMany=(total:number,payload:Uint8Array)=>total>TOKENS5||total>2048*(payload.length+64)
function pack6({mode,counts,crc,payloads,registry,matches}:Packet){
  if(registry===undefined||entry(registry).mode!==mode||matches?.length)throw invalid()
  const total=counts.reduce((a,b)=>a+b,0)
  const payload=payloads[0]
  if(!Number.isSafeInteger(total)||total<1||payloads.length!==1||!payload?.length||tooMany(total,payload))throw invalid()
  const expected=split5(mode,total)
  if(counts.length!==expected.length||counts.some((n,i)=>n!==expected[i]))throw invalid()
  const out=[...prefix.slice(0,2),VERSION6|Math.min(registry,7)]
  if(registry>=7)integer(out,registry-7)
  checksum(out,crc)
  integer(out,total)
  const result=new Uint8Array(out.length+payload.length)
  result.set(out)
  result.set(payload,out.length)
  return result
}

// v2 uses the end of the file as the end of the chunk list.
export function pack(packet:Packet){
  if(packet.v5)return pack6(packet)
  if(packet.v4)return pack5(packet)
  if(packet.registry!==undefined)return pack3(packet)
  const {mode,length,counts,crc,payloads,mixed}=packet
  if(mixed)throw Error('A mixed stream cannot be stored in a v2 file.')
  if(mode==='balanced')throw Error('A v2 file cannot name the Balanced model.')
  if(length===undefined)throw invalid()
  const out=[...prefix,mode==='fast'?2:3,...idBytes(models[mode].modelId)]
  if(counts.length!==payloads.length||(length===0)!==(counts.length===0))throw invalid()
  integer(out,length)
  checksum(out,crc)
  for(const [i,data] of payloads.entries()){
    const n=counts[i]!
    if(n<1||n>512||!data.length||data.length>2048)throw invalid()
    integer(out,n)
    integer(out,data.length)
    out.push(...data)
  }
  return Uint8Array.from(out)
}

// Brotli files allocate their stated length before decoding.
export const BROTLI_LIMIT=1<<27
const methods=['stored','deflate',,,'brotli'] as const
function plain(input:Uint8Array,crc:number,raw?:Uint8Array,method:0|1|4=raw?1:0) {
  const header=[...prefix,method]
  if(raw)integer(header,input.length)
  checksum(header,crc)
  const payload=raw??input
  const out=new Uint8Array(header.length+payload.length)
  out.set(header)
  out.set(payload,header.length)
  return out
}

// A gzip stream also contains raw DEFLATE. Browser encoders can use
// different block boundaries for gzip and deflate-raw. Keep the shorter
// stream to bound the whole file even when the raw encoder does worse.
function gzipBody(gzip:Uint8Array){
  const flags=gzip[3]!
  let i=10
  if(flags&4)i+=2+gzip[i]!+256*gzip[i+1]!
  for(const field of [8,16])if(flags&field){
    const end=gzip.indexOf(0,i)
    if(end<0)throw invalid()
    i=end+1
  }
  if(flags&2)i+=2
  if(i>=gzip.length-8)throw invalid()
  return gzip.subarray(i,-8)
}

export async function smallest(input:Uint8Array<ArrayBuffer>,model?:Packet,gzip?:Uint8Array){
  const crc=crc32(input)
  if(model&&((model.length??input.length)!==input.length||model.crc!==crc))throw invalid()
  let best=await plainFile(input,crc,gzip)
  // A v3 stream needs at least one token; empty text is always stored.
  if(model&&(model.registry===undefined||model.counts.length)){
    const candidate=pack(model)
    if(candidate.length<best.length)best=candidate
  }
  return best
}

// The shipped selector. Plain candidates come first so the neural pass can
// stop once it cannot win; the chosen file is the same as
// smallest(input, compress(...)) would pick.
export async function choose(rt:Runtime,text:string,show:Progress,onCounts?:Parameters<typeof compressBelow>[3],
                             options:Options={},gzip?:Uint8Array){
  const input=bytes(text)
  const plain=await plainFile(input,crc32(input),gzip)
  const model=await compressBelow(rt,text,show,onCounts,plain.length,options)
  // Same rule as smallest: the model file must be strictly smaller.
  const candidate=model&&(model.registry===undefined||model.counts.length)?pack(model):undefined
  let file=candidate&&candidate.length<plain.length?candidate:plain
  // A complete V5 file replaces the winner only when strictly smaller,
  // so ties keep version 3 (or the plain file). Its marks are held back until
  // it wins.
  if(rt.v5&&options.v5!==false&&options.format!==2){
    const v5=await smallerV5(rt,text,file)
    if(v5){
      // The link stays version 3; the smaller file is the download.
      if(options.v5Link===false)return {file,skipped:!model,v5:v5.packed}
      options.restart?.()
      onCounts?.(v5.packet.counts,context(v5.packet))
      show(v5.marks,v5.packet.payloads.reduce((n,p)=>n+p.length,0))
      return {file:v5.packed,skipped:false,v5:undefined}
    }
  }
  return {file,skipped:!model,v5:undefined}
}

// The V5 file of text when strictly smaller than file; none when this device
// lacks the memory for it. Needs rt.loadV5() first.
export async function smallerV5(rt:Pick<Runtime,'mode'|'tokenizer'|'v5'>,text:string,file:Uint8Array){
  const v5=await compress5(rt,text).catch(error=>{
    if(!(error instanceof Capacity5Error))throw error
    return null
  })
  const packed=v5?pack(v5.packet):undefined
  return v5&&packed&&packed.length<file.length?{...v5,packed}:undefined
}

async function plainFile(input:Uint8Array<ArrayBuffer>,crc:number,gzip?:Uint8Array){
  const [gz,raw,br]=await Promise.all([
    gzip??compressedBytes(input,'gzip'),
    compressedBytes(input,'deflate-raw').catch(()=>undefined),
    input.length&&input.length<=BROTLI_LIMIT?brotliCompress(input):undefined,
  ])
  const body=gzipBody(gz)
  const stream=raw&&raw.length<body.length?raw:body
  let best=plain(input,crc,stream)
  // Ties keep DEFLATE, which older versions of Squish can open.
  if(br&&br.length<stream.length)best=plain(input,crc,br,4)
  if(input.length+8<=best.length)best=plain(input,crc)
  return best
}

export function unpack(data:Uint8Array<ArrayBuffer>):Container {
  let pos=0
  function byte(){
    if(pos>=data.length)throw invalid()
    return data[pos++]!
  }
  function readInt(){
    let n=0
    for(let i=0;i<5;i++){
      const b=byte()
      if((i>0&&!b)||(i===4&&b>15))throw invalid()
      n+=(b&127)*2**(7*i)
      if(b<128)return n
    }
    throw invalid()
  }
  function readCRC(){
    let crc=0
    for(let i=0;i<4;i++)crc|=byte()<<(8*i)
    return crc>>>0
  }
  if(byte()!==83||byte()!==81)throw Error('This is not a Squish file.')
  const version=byte()
  if((version&~7)===VERSION6){
    let registry=version&7
    if(registry===7)registry+=readInt()
    const {mode,modelId}=entry(registry)
    if(modelId!==models[mode].modelId)
      throw Error('This text uses a different model version. Open it with the matching version of Squish.')
    const crc=readCRC()
    const total=readInt(), payload=data.subarray(pos)
    if(!total||!payload.length||tooMany(total,payload))throw invalid()
    return {mode,crc,counts:split5(mode,total),payloads:[payload],registry,v5:true}
  }
  if(version===5){
    const flags=byte()
    if(flags&~7)throw Error('Unsupported Squish flags.')
    let registry=flags
    if(registry===7)registry+=readInt()
    const {mode,modelId}=entry(registry)
    if(modelId!==models[mode].modelId)
      throw Error('This text uses a different model version. Open it with the matching version of Squish.')
    const crc=readCRC()
    const total=readInt()
    if(!total||total>TOKENS4)throw invalid()
    const counts=split4(mode,total)
    const sizes:number[]=[]
    for(let i=1;i<counts.length;i++){
      const size=readInt()
      if(!size)throw invalid()
      sizes.push(size)
    }
    const rest=data.length-pos-sizes.reduce((a,b)=>a+b,0)
    if(rest<1)throw invalid()
    sizes.push(rest)
    const payloads=sizes.map(size=>data.subarray(pos,pos+=size))
    return {mode,crc,counts,payloads,registry,v4:true}
  }
  if(version===3||version===4){
    const flags=byte()
    let registry=flags&7
    if(registry===7)registry+=readInt()
    const {mode,modelId}=entry(registry)
    if(modelId!==models[mode].modelId)
      throw Error('This text uses a different model version. Open it with the matching version of Squish.')
    const chunk=CHUNKS[(flags>>5)&3]!
    const cut=!!(flags&8)
    const crc=readCRC()
    const matches:Match[]=[]
    if(version===4){
      const n=readInt()
      // Each match takes at least three bytes.
      if(!n||n>(data.length-pos)/3)throw invalid()
      for(let i=0;i<n;i++)matches.push({gap:readInt(),length:readInt()+MIN,distance:readInt()+1})
      check(matches)
    }
    const total=readInt()
    if(!total)throw invalid()
    const counts:number[]=[],sizes:number[]=[]
    let left=total
    while(left>chunk){
      // Each chunk owns at least one payload byte, bounding the loop.
      if(counts.length>=data.length-pos)throw invalid()
      const n=cut?chunk-readInt():chunk
      if(n<1)throw invalid()
      const size=readInt()
      if(!size||size>2048)throw invalid()
      counts.push(n)
      sizes.push(size)
      left-=n
    }
    if(left<1)throw invalid()
    counts.push(left)
    const rest=data.length-pos-sizes.reduce((a,b)=>a+b,0)
    if(rest<1||rest>2048)throw invalid()
    sizes.push(rest)
    const payloads=sizes.map(size=>data.subarray(pos,pos+=size))
    return {mode,crc,counts,payloads,registry,chunk,profile:flags&128?'desktop':'share',...(flags&16?{mixed:true}:{}),
      ...(matches.length?{matches}:{})}
  }
  if(version!==1&&version!==2)throw Error('Unsupported Squish format version.')
  const method=version===2?byte():undefined
  if(method===0||method===1||method===4){
    const length=method?readInt():data.length-8
    const crc=readCRC()
    if(method&&pos===data.length)throw invalid()
    if(method===4&&(!length||length>BROTLI_LIMIT))throw invalid()
    return {mode:null,method:methods[method]!,length,crc,payload:data.subarray(pos)}
  }
  if(method!==undefined&&method>3)throw Error('Unsupported Squish method.')
  const hash=data.subarray(pos,pos+8)
  pos+=8
  const flags=method===undefined?byte():method-2
  if(flags>1)throw Error('Unsupported Squish flags.')
  const mode=flags?'max':'fast'
  if(!idBytes(models[mode].modelId).every((v,i)=>hash[i]===v))
    throw Error('This text uses a different model version. Open it with the matching version of Squish.')
  const length=readInt()
  const counts:number[]=[],payloads:Uint8Array[]=[]
  let tokens=0
  function count(){
    const n=readInt()
    if(!n||n>512)throw invalid()
    counts.push(n)
    tokens+=n
    if(tokens>2*length)throw invalid()
  }
  if(version===1){
    const n=readInt()
    if(n>(data.length-pos-4)/3)throw invalid()
    for(let i=0;i<n;i++)count()
  }
  const crc=readCRC()
  while(pos<data.length){
    if(version===2)count()
    else if(payloads.length>=counts.length)throw invalid()
    const size=readInt()
    if(!size||size>2048||size>data.length-pos)throw invalid()
    payloads.push(data.subarray(pos,pos+size))
    pos+=size
  }
  if(payloads.length!==counts.length||(length===0)!==(counts.length===0))throw invalid()
  return {mode,length,counts,crc,payloads}
}

export async function restorePlain(packet:Plain){
  const {method,payload,length,crc}=packet
  let data=payload
  if(method==='brotli')data=await brotliDecompress(payload,length)
  if(method==='deflate'){
    // Rebuild the gzip wrapper for browsers that only support gzip.
    // Bound output while reading, without preallocating an untrusted length.
    const trailer:number[]=[]
    checksum(trailer,crc)
    checksum(trailer,length)
    const wrapped=new Blob([Uint8Array.of(31,139,8,0,0,0,0,0,0,255),payload,Uint8Array.from(trailer)])
    const reader=wrapped.stream().pipeThrough(new DecompressionStream('gzip')).getReader()
    const parts:Uint8Array<ArrayBuffer>[]=[]
    let total=0
    try{
      while(true){
        const {value,done}=await reader.read()
        if(done)break
        total+=value.length
        if(total>length){await reader.cancel();throw invalid()}
        parts.push(value)
      }
    }catch{throw Error('Invalid DEFLATE data, length or checksum.')}
    data=new Uint8Array(await new Blob(parts).arrayBuffer())
  }
  if(data.length!==length||crc32(data)!==crc)throw Error('Length or checksum mismatch.')
  return new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(data)
}
export function fragment(bytes:Uint8Array){
  let binary=''
  for(let i=0;i<bytes.length;i+=8192)binary+=String.fromCharCode(...bytes.subarray(i,i+8192))
  return '#'+btoa(binary).replaceAll('+','-').replaceAll('/','_').replace(/=+$/,'')
}
export function unfragment(hash:string){
  if(!/^#[A-Za-z0-9_-]+$/.test(hash)||hash.length%4===2)throw invalid()
  const binary=atob(hash.slice(1).replaceAll('-','+').replaceAll('_','/'))
  const data=Uint8Array.from(binary,c=>c.charCodeAt(0))
  if(fragment(data)!==hash)throw invalid()
  return data
}
