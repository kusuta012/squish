import type { BPE } from './bpe.ts'
import type { Mode } from './runtime.ts'
import { MIN, type Match } from './longrange.ts'

// Unsigned base-128 lengths, including one byte for zero. The v4 marker
// replaces the v3 marker, so only the count and triples are additional.
function varintSize(n:number){
  let size=1
  while(n>=128){n>>>=7;size++}
  return size
}
export function matchTableBytes(matches:readonly Match[]){
  if(!matches.length)return 0
  let size=varintSize(matches.length)
  for(const {gap,length,distance} of matches)
    size+=varintSize(gap)+varintSize(length-MIN)+varintSize(distance-1)
  return size
}

// Estimate one bit per ordinary matched byte and four per dense byte.
// This only decides whether to try another candidate. Never rank files
// by this estimate, or use it to skip the plain compression methods.
export function fastSavings(matched:number,dense:number,table:number){
  return Math.floor((matched+3*dense)/8)-table
}

export function tryLongRange(mode:Mode,tokenizer:Pick<BPE,'encode'>,input:Uint8Array,matches:readonly Match[]){
  if(!matches.length)return false
  let matched=0
  for(const match of matches)matched+=match.length
  // Avoid tokenizing large repeated spans when byte coverage suffices.
  if((input.length<8192&&matched*20>input.length)||matched*100>=15*input.length||
     matched>=48*matches.length)return true

  const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true})
  let cursor=0,tokens=0,dense=0
  for(const {gap,length} of matches){
    cursor+=gap
    const count=tokenizer.encode(decoder.decode(input.subarray(cursor,cursor+length))).length
    cursor+=length
    tokens+=count
    if(tokens*20>matched*7)return true // aggregate density > 0.35
    if(count*20>length*9)dense+=length // per-match density > 0.45
  }
  return mode==='fast'&&dense>0&&fastSavings(matched,dense,matchTableBytes(matches))>48
}
