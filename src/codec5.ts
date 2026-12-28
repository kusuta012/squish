import type { BPE } from './bpe.ts'
import { bytes, crc32, type Mark, type Packet } from './codec.ts'
import { ordered } from './codec4.ts'
import { entry, latest } from './registry.ts'
import type { Mode } from './runtime.ts'
import { split5, type Runner5 } from './streams5.ts'

export interface Host5 { mode:Mode, tokenizer:Pick<BPE,'encode'|'decode'>, v5?:Runner5 }
type Show=(marks:Mark[],bytes:number)=>void

export async function compress5(host:Host5,text:string,show?:Show) {
  if(!host.v5)throw Error('V5 is unavailable on this device.')
  const input=bytes(text)
  const ids=host.tokenizer.encode(text)
  if(!ids.length)return null
  const {index,prefix}=latest(host.mode)
  const counts=split5(host.mode,ids.length)
  const tokens:number[][]=[]
  for(let s=0,at=0;s<counts.length;at+=counts[s++]!)tokens.push(ids.slice(at,at+counts[s]!))
  const marks=ordered(counts,show)
  const {payload}=await host.v5({counts,prefix,tokens,onToken:marks.add})
  const packet:Packet={mode:host.mode,crc:crc32(input),counts,payloads:[payload],registry:index,v5:true}
  return {packet,marks:marks.lanes.flat()}
}

export async function restore5(host:Host5,packet:Packet,show?:Show,decoded?:(count:number)=>void) {
  const {mode,counts,payloads,registry}=packet
  if(!packet.v5||registry===undefined||mode!==host.mode||entry(registry).mode!==mode)
    throw Error('Wrong model or incomplete data')
  if(!host.v5)throw Error('This file needs the V5 model, which is unavailable on this device.')
  const marks=ordered(counts,show,decoded)
  const {tokens}=await host.v5({counts,prefix:entry(registry).prefix,payload:payloads[0]!,onToken:marks.add})
  const text=host.tokenizer.decode(tokens.flat())
  show?.([],payloads[0]!.length)
  if(crc32(bytes(text))!==packet.crc)throw Error('Length or checksum mismatch. This text could not be verified.')
  return text
}
