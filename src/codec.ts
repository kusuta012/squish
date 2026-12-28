import type { Mode,Runtime } from './runtime.ts'
import { tryLongRange } from './selector.ts'
import { chunks } from './gpu/chunks.ts'
import { TOTAL } from './coder.ts'
import { entry, latest } from './registry.ts'
import { parse, Weaver, type Item, type Match } from './longrange.ts'
// container.ts imports this module too; pack is only used inside functions.
import { pack } from './container.ts'
import { restore4 } from './codec4.ts'
import { restore5 } from './codec5.ts'

export const CHUNKS=[128,192,256,384] as const
export type Profile='share'|'desktop'
// v3 packets carry a registry index, a fixed chunk length and the receiver
// profile. Their decoded length is implied and verified only by the CRC.
export interface Packet {
  mode:Mode, mixed?:boolean, length?:number, crc:number, counts:number[], payloads:Uint8Array[]
  registry?:number, chunk?:number, profile?:Profile
  // R7: long-range matches; the tokens code only the literal runs.
  matches?:Match[]
  // Version 5: the V4 model codes one contiguous stream per entry of
  // counts (split4), with shared adaptation across streams.
  v4?:true
  v5?:true
}
export type Mark={ id:number, freq:number }
// How every chunk of a packet is modelled: the R1 mixer and the R2 prefix.
// V4 and V5 tokens depend on every earlier token of every stream, so the
// heatmap cannot re-score one of them on its own.
export interface Context { mixed:boolean, prefix:readonly number[], model?:'V4'|'V5' }
export const context=(packet:Packet):Context=>({
  mixed:packet.mixed??false,
  prefix:packet.registry===undefined?[]:entry(packet.registry).prefix,
  ...(packet.v4?{model:'V4'}:packet.v5?{model:'V5'}:{}),
})
export type Progress=(items:Item[],bytes:number)=>void
export const bits=(frequency:number)=>-Math.log2(frequency/TOTAL)
export const bytes=(text:string)=>new TextEncoder().encode(text)

export function crc32(input:Uint8Array) {
  let x=0xffffffff
  for(const value of input) {
    x^=value
    for(let i=0;i<8;i++) x=(x>>>1)^((x&1)?0xedb88320:0)
  }
  return (x^0xffffffff)>>>0
}
export async function compressedBytes(data:Uint8Array<ArrayBuffer>,format:'gzip'|'deflate-raw') {
  const stream=new Blob([data]).stream().pipeThrough(new CompressionStream(format))
  return new Uint8Array(await new Response(stream).arrayBuffer())
}
export async function gzipSize(data:Uint8Array<ArrayBuffer>) {
  return (await compressedBytes(data,'gzip')).length
}

export function alternatives(row:Uint32Array,actual:number) {
  const top:[number,number][]=[]
  for(let i=0;i<row.length;i++){
    const f=row[i]!
    if(i===actual||(top.length===5&&f<=top[4]![1]))continue
    let j=top.length
    while(j&&f>top[j-1]![1])j--
    top.splice(j,0,[i,f])
    if(top.length>5)top.pop()
  }
  return top
}

// Re-score only the hovered token's prefix. Keep memory bounded even on long
// documents, with no UI callbacks during GPU decoding of individual symbols.
export async function inspect(rt:Runtime,before:number[],actual:Mark,{mixed,prefix}:Context={mixed:false,prefix:[]}){
  const input=[0,...prefix,...before]
  const skip=prefix.length
  let row:Uint32Array
  if(rt.gpu)row=(await rt.gpu.score([input],input.length,false,mixed,prefix)).rows[0]!.at(-1)!
  else {
    for(let i=0;i<input.length;i++)row=rt.wasm.step(input[i]!,i,mixed&&i>=skip,skip)
  }
  if(row![actual.id]!==actual.freq)throw Error('Token probability mismatch')
  return alternatives(row!,actual.id)
}
const yieldUI=()=>new Promise(resolve=>setTimeout(resolve,0))
const marks=(ids:number[],freq:number[])=>ids.map((id,i)=>({id,freq:freq[i]!}))

// Only opt a stream set into R1 when it contains a repeat long enough
// for the strongest match bucket. Hashes are an index, never the test.
export function longMatch(ids:readonly number[]){
  const latest=new Map<number,number>()
  for(let i=31;i<ids.length;i++){
    let h=2166136261
    for(let t=i-31;t<=i;t++)h=Math.imul(h^ids[t]!,16777619)
    const prev=latest.get(h)
    if(prev!==undefined){
      let n=0
      while(n<32&&ids[prev-n]===ids[i-n])n++
      if(n===32)return true
    }
    latest.set(h,i)
  }
  return false
}
// Phones decode one step per token of the longest chunk, so `share`
// keeps 128. On desktop, longer chunks lower the reset cost once an input
// has enough chunks to keep every GPU stream busy.
export const STREAMS=32
export function chunkLength(tokens:number,profile:Profile){
  if(profile==='desktop')for(const n of [384,256,192])if(Math.ceil(tokens/n)>=STREAMS)return n
  return 128
}
// restart: the long-range candidate was shown but the plain file won; the
// plain tokens follow from an empty heatmap.
// Default: use the match selector. true compares both model candidates,
// false omits matches, and 'always' forces matches when present (goldens).
// minimum: shortest match the encoder takes (the format allows MIN and up).
// v5: also build a V5 (version 6) candidate when the runtime has V5 open.
// v5Link false: a smaller V5 file is returned beside the winner (for
// the download) instead of replacing it (the link stays version 3).
export interface Options { profile?:Profile, format?:2|3, longRange?:boolean|'always', minimum?:number, restart?:()=>void, v5?:boolean, v5Link?:boolean }
type Counts=(counts:number[],ctx:Context)=>void

export async function compress(rt:Runtime,text:string,show:Progress,onCounts?:Counts,
                               policy:boolean|'auto'='auto',options:Options={}) {
  return (await select(rt,text,show,onCounts,policy,options))!
}

// The caller already holds a plain file of `beat` bytes (stored,
// DEFLATE or Brotli), which wins ties. Returns null when the model file
// cannot be smaller. Estimates only decide how frequently to check.
// The lower bound starts with one byte per stream and grows monotonically
// as streams finish or the WASM coder emits irreversible bits.
export const SAMPLE=16
export async function compressBelow(rt:Runtime,text:string,show:Progress,onCounts:Counts|undefined,
                                    beat:number,options:Options={}) {
  return select(rt,text,show,onCounts,'auto',options,beat)
}

async function select(rt:Runtime,text:string,show:Progress,onCounts:Counts|undefined,
                      policy:boolean|'auto',options:Options,beat?:number) {
  const input=bytes(text)
  const {format=3,longRange,minimum}=options
  if(format!==3)beat=undefined
  const {matches,runs}=format===3&&longRange!==false?parse(input,minimum):{matches:[],runs:[]}
  if(!matches.length||(longRange===undefined&&!tryLongRange(rt.mode,rt.tokenizer,input,matches)))
    return code(rt,input,rt.tokenizer.encode(text),show,onCounts,policy,options,beat)
  // Tokenize each literal run on its own so no token crosses a match.
  const decoder=new TextDecoder('utf-8',{ignoreBOM:true,fatal:true})
  const weaver=new Weaver(rt.tokenizer,matches)
  let size=0
  const far=await code(rt,input,runs.flatMap(run=>rt.tokenizer.encode(decoder.decode(run))),
    (marks,n)=>{size=n;show(weaver.feed(marks as Mark[]),n)},onCounts,policy,options,beat,matches)
  if(far){
    show(weaver.finish(),size)
    far.matches=matches
  }
  if(longRange==='always')return far
  // Keep the plain model file when it is smaller, so text without long
  // repeats never pays for the match table. It must also beat the
  // long-range file, which the exact check may use.
  const shown:Item[]=[]
  let counts:[number[],Context]|undefined
  const near=await code(rt,input,rt.tokenizer.encode(text),items=>shown.push(...items),
    (...args)=>{counts=args},policy,options,beat,undefined,far&&beat!==undefined?Math.min(beat,pack(far).length):beat)
  if(!near||far&&pack(near).length>=pack(far).length)return far
  options.restart?.()
  if(counts)onCounts?.(...counts)
  show(shown,near.payloads.reduce((n,p)=>n+p.length,0))
  return near
}
class Hopeless extends Error {}

async function code(rt:Runtime,input:Uint8Array,ids:number[],show:Progress,onCounts:Counts|undefined,
                    policy:boolean|'auto',{profile='share',format=3}:Options,beat?:number,matches?:Match[],exact=beat){
  const packet:Packet={mode:rt.mode,length:input.length,crc:crc32(input),counts:[],payloads:[]}
  let parts:number[][]
  if(format===2){
    parts=chunks(rt.tokenizer,ids,128)
  }else{
    const chunk=chunkLength(ids.length,profile)
    parts=[]
    for(let i=0;i<ids.length;i+=chunk)parts.push(ids.slice(i,i+chunk))
    // Measured on the V3 benchmark: Max loses more to sentence-split chunk
    // starts than the cut table costs, except on repeated text, where full
    // chunks keep repeats in context. Fast and Balanced do best with full chunks.
    if(rt.mode==='max'&&!parts.some(longMatch))parts=chunks(rt.tokenizer,ids,chunk)
    Object.assign(packet,{registry:latest(rt.mode).index,chunk,profile})
  }
  packet.counts=parts.map(p=>p.length)
  // A v2 file cannot hold mixed streams; pack rejects them.
  const mixed=policy==='auto'?parts.some(longMatch):policy
  if(mixed)packet.mixed=true
  const ctx=context(packet)
  const {prefix}=ctx
  onCounts?.(packet.counts,ctx)
  let size=0
  function add(payload:Uint8Array,values:Mark[]){
    packet.payloads.push(payload)
    size+=payload.length
    show(values,size)
  }
  // The framing of every remaining stream is fixed except for its size
  // varint. At 128 bytes that varint grows by one (payload cap 2048).
  const last=parts.length-1
  const extra=(i:number,n:number)=>Math.max(0,n-1)+Number(i!==last&&n>=128)
  const floor=exact!==undefined&&parts.length?pack({...packet,matches,
    payloads:parts.map(()=>Uint8Array.of(0))}).length:0
  let lower=floor, sampled=0, sampleBits=0, likelyPlain=false
  const count=(freq:number)=>{
    if(exact===undefined||sampled>=SAMPLE)return
    sampleBits+=bits(freq)
    if(++sampled===SAMPLE)likelyPlain=floor+sampleBits*ids.length/(8*SAMPLE)>=exact
  }
  const lost=()=>exact!==undefined&&lower>=exact
  if(lost())return null
  try{
  if(rt.pool){
    let finished=0
    const ready=new Map<number,[Uint8Array,Mark[]]>()
    await rt.pool.run(parts.map(ids=>({ids,mixed,prefix:[...prefix]})),(i,value,freq)=>{
      lower+=extra(i,value.length)
      finished++
      ready.set(i,[value as Uint8Array,marks(parts[i]!,freq)])
      while(ready.has(packet.payloads.length)){
        const j=packet.payloads.length
        add(...ready.get(j)!)
        ready.delete(j)
      }
    },lost)
    if(finished<parts.length)return null
  }else if(rt.gpu){
    for(let start=0;start<parts.length;){
      const span=Math.max(...parts.slice(start,start+64).map(p=>p.length))
      const {streams,scoreRows}=rt.gpu.capacity(span+prefix.length)
      const n=Math.min(streams,Math.floor(scoreRows/span))
      if(!n)throw RangeError("Insufficient GPU memory for one scoring stream")
      const batch=parts.slice(start,start+n)
      const results=await rt.gpu.encodeBatch(batch,mixed,prefix)
      for(const {payload,frequencies} of results){
        const i=packet.payloads.length
        add(payload,marks(parts[i]!,frequencies))
        lower+=extra(i,payload.length)
      }
      start+=batch.length
      if(start<parts.length&&lost())return null
    }
  }else for(const part of parts){
      const values:Mark[]=[]
      await yieldUI()
      let seen=0
      add(rt.wasm.encode(part,(id,freq)=>{
        values.push({id,freq})
        count(freq)
        if(exact!==undefined&&++seen<part.length&&(seen%(likelyPlain?SAMPLE:64)===0||seen===SAMPLE)){
          if(lower+extra(packet.payloads.length,rt.wasm.committed())>=exact)throw new Hopeless()
        }
      },mixed,prefix),values)
    lower+=extra(packet.payloads.length-1,packet.payloads.at(-1)!.length)
    if(packet.payloads.length<parts.length&&lost())return null
  }
  }catch(error){
    if(error instanceof Hopeless)return null
    throw error
  }
  return packet
}

// decoded (V4 and V5): tokens decoded so far across all lanes, for progress.
export async function restore(rt:Runtime,packet:Packet,show:Progress,decoded?:(count:number)=>void) {
  if(packet.v4)return restore4(rt,packet,show,decoded)
  if(packet.v5)return restore5(rt,packet,show,decoded)
  const {counts,payloads}=packet
  if(rt.mode!==packet.mode||counts.length!==payloads.length)throw Error('Wrong model or incomplete data')
  const {mixed,prefix}=context(packet)
  if(counts.some(n=>n+prefix.length>512))throw Error('Wrong model or incomplete data')
  const output:number[]=[]
  const weaver=packet.matches?.length?new Weaver(rt.tokenizer,packet.matches):undefined
  let index=0,visible=0,size=0
  const ready=new Map<number,Mark[]>()
  function flush(){
    while(index<counts.length&&ready.has(index)){
      const values=ready.get(index)!
      const delta=values.slice(visible)
      const complete=values.length===counts[index]
      if(complete)size+=payloads[index]!.length
      if(delta.length){
        output.push(...delta.map(t=>t.id))
        show(weaver?weaver.feed(delta):delta,size)
      }
      if(!complete){visible=values.length;break}
      visible=0
      ready.delete(index++)
    }
  }
  if(rt.gpu){
    await rt.gpu.schedule(counts.map((length,i)=>({length,payload:payloads[i]!,update:(ids,freq)=>{
      if(i>=index){ready.set(i,marks(ids,freq));flush()}
    }})),mixed,prefix)
  }else if(rt.pool){
    await rt.pool.run(payloads.map((data,i)=>({data,count:counts[i]!,mixed,prefix:[...prefix]})),(i,value,freq)=>{
      ready.set(i,marks(value as number[],freq))
      flush()
    })
  }else{
    for(let i=0;i<counts.length;i++){
      await yieldUI()
      const values:Mark[]=[]
      rt.wasm.decode(payloads[i]!,counts[i]!,(id,freq)=>values.push({id,freq}),mixed,prefix)
      ready.set(i,values)
      flush()
    }
  }
  if(index!==counts.length)throw Error('Length or checksum mismatch. This text could not be verified.')
  if(weaver)show(weaver.finish(),size)
  const text=weaver?new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(weaver.bytes()):rt.tokenizer.decode(output)
  const data=bytes(text)
  if(index!==counts.length||(packet.length!==undefined&&data.length!==packet.length)||crc32(data)!==packet.crc)
    throw Error('Length or checksum mismatch. This text could not be verified.')
  return text
}
