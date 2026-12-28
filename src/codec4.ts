import type { BPE } from './bpe.ts'
import { bytes, crc32, type Mark, type Packet } from './codec.ts'
import { split4, type Runner4 } from './gpu/streams4.ts'
import { entry, latest } from './registry.ts'
import type { Mode } from './runtime.ts'

// The V4 model (version 5 files). Streams run in lockstep, so marks arrive
// lane by lane; show them in document order, as each earlier lane completes.
export interface Host4 { mode:Mode, tokenizer:Pick<BPE,'encode'|'decode'>, v4?:Runner4 }
type Show=(marks:Mark[],bytes:number)=>void

export function ordered(counts:number[],show?:Show,decoded?:(count:number)=>void) {
  const lanes=counts.map(()=>[] as Mark[])
  let lane=0, shown=0, total=0
  return {
    lanes,
    add(s:number,id:number,freq:number) {
      lanes[s]!.push({id,freq})
      decoded?.(++total)
      if(!show)return
      const fresh:Mark[]=[]
      while(lane<counts.length){
        fresh.push(...lanes[lane]!.slice(shown))
        shown=lanes[lane]!.length
        if(shown<counts[lane]!)break
        lane++
        shown=0
      }
      if(fresh.length)show(fresh,0)
    },
  }
}

// Returns null for empty text, which is always stored.
export async function compress4(host:Host4,text:string,show?:Show) {
  if(!host.v4)throw Error('V4 is unavailable on this device.')
  const input=bytes(text)
  const ids=host.tokenizer.encode(text)
  if(!ids.length)return null
  const {index,prefix}=latest(host.mode)
  const counts=split4(host.mode,ids.length)
  const tokens:number[][]=[]
  for(let s=0,at=0;s<counts.length;at+=counts[s++]!)tokens.push(ids.slice(at,at+counts[s]!))
  const marks=ordered(counts,show)
  const {payloads}=await host.v4({counts,prefix,tokens,onToken:marks.add})
  const packet:Packet={mode:host.mode,crc:crc32(input),counts,payloads,registry:index,v4:true}
  return {packet,marks:marks.lanes.flat()}
}

export async function restore4(host:Host4,packet:Packet,show?:Show,decoded?:(count:number)=>void) {
  const {mode,counts,payloads,registry}=packet
  if(!packet.v4||registry===undefined||mode!==host.mode||entry(registry).mode!==mode)
    throw Error('Wrong model or incomplete data')
  if(!host.v4)throw Error('This file needs the V4 model, which is unavailable on this device.')
  const marks=ordered(counts,show,decoded)
  const {tokens}=await host.v4({counts,prefix:entry(registry).prefix,payloads,onToken:marks.add})
  const text=host.tokenizer.decode(tokens.flat())
  show?.([],payloads.reduce((n,p)=>n+p.length,0))
  if(crc32(bytes(text))!==packet.crc)throw Error('Length or checksum mismatch. This text could not be verified.')
  return text
}
