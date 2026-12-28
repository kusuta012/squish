import { Encoder } from './coder.ts'

const RULES={fast:{divisor:5,most:32},balanced:{divisor:8,most:16},max:{divisor:10,most:16}}
export type Mode5=keyof typeof RULES
export const TOKENS5=2**28
export function split5(mode:Mode5,total:number) {
  if (!Number.isSafeInteger(total) || total<1 || total>TOKENS5) throw RangeError('Invalid V5 token count')
  const {divisor,most}=RULES[mode], lanes=Math.max(1,Math.min(most,Math.floor((Math.sqrt(total)-16)/divisor)))
  return Array.from({length:lanes},(_,s)=>Math.floor((s+1)*total/lanes)-Math.floor(s*total/lanes))
}

export type Request5={
  counts:number[]
  prefix:readonly number[]
  onToken?:(lane:number,token:number,freq:number)=>void
} & ({tokens:number[][],payload?:never}|{tokens?:never,payload:Uint8Array})
export type Runner5=(request:Request5)=>Promise<{tokens:number[][],payload:Uint8Array}>

export interface Job5 {
  counts:number[]
  prefix:readonly number[]
  tokens?:readonly number[][]
  payload?:Uint8Array
  onToken:(lane:number,token:number,left:number,right:number)=>void
}

export function runner5(vocab:number,run:(job:Job5)=>Promise<void>):Runner5 {
  return async({counts,prefix,tokens,payload,onToken})=>{
    const invalid=(t:number)=>!Number.isInteger(t)||t<0||t>=vocab, steps=Math.max(...counts)
    if (!counts.length || counts.length>64 || prefix.length>32 || prefix.some(invalid) ||
        counts.some(n=>!Number.isSafeInteger(n)||n<1||n<steps-1) ||
        (tokens?tokens.length!==counts.length||tokens.some((row,s)=>row.length!==counts[s]||row.some(invalid)):!payload.length))
      throw RangeError('Invalid V5 streams')
    const encoder=new Encoder(), result=counts.map(():number[]=>[])
    let left5=counts.reduce((a,b)=>a+b,0)
    await run({counts,prefix,tokens,payload,onToken(lane,token,left,right) {
      if (invalid(token) || tokens&&token!==tokens[lane]![result[lane]!.length]) throw Error('The V5 engine lost synchronization')
      encoder.putInterval(left,right)
      result[lane]!.push(token)
      left5--
      onToken?.(lane,token,right-left)
    }})
    if (left5) throw Error('Incomplete V5 streams')
    const coded=encoder.finish()
    if (payload&&(coded.length!==payload.length||coded.some((b,i)=>b!==payload[i]))) throw Error('Noncanonical V5 payload')
    return {tokens:result,payload:coded}
  }
}
