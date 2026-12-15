import { Decoder, Encoder } from '../coder.ts'
import { sha256, type Metadata } from '../wasm.ts'

export interface Host4 {
  memory:WebAssembly.Memory
  v4Control():number
  v4Reset(lanes:number):void
  v4Predict(mode:number):number
  v4Commit():number
}
interface Model4 extends Host4 {
  __heap_base:WebAssembly.Global
  step(token:number,position:number):number
  v4CacheSize():number
  v4Select(offset:number):void
  v4Start(lanes:number):void
  v4Interval(lane:number):void
  v4FinishStep():number
}

// minimum overrides the frozen tokens-per-stream rule for benchmarks only;
// version 5 files always use the frozen rule.
export function split4(mode:string,total:number,minimum=mode==='fast'?128:mode==='balanced'?1024:4096) {
  if (!Number.isSafeInteger(total) || total<1 || total>=2**30) throw RangeError('Invalid V4 token count')
  const streams=Math.max(1,Math.min(mode==='balanced'?48:32,Math.floor(total/minimum)))
  return Array.from({length:streams},(_,s)=>Math.floor((s+1)*total/streams)-Math.floor(s*total/streams))
}

export type Request4 = {
  counts:number[]
  prefix:readonly number[]
  progress?:(completed:number,total:number)=>void
  // Every coded symbol with its interval width (the heatmap frequency).
  onToken?:(lane:number,token:number,freq:number)=>void
} & ({tokens:number[][],payloads?:never}|{tokens?:never,payloads:Uint8Array[]})

// Runs a whole V4 file: WebGPU (engine run4) or WASM (openWasm4).
export type Runner4=(request:Request4)=>Promise<{tokens:number[][],payloads:Uint8Array[]}>

// Arithmetic state and token history live across model restarts. Encoder
// and decoder both consume only (token, low, high) from each active lane.
export class File4 {
  readonly steps:number
  readonly lanes:number
  readonly restart:number
  readonly tokens:number[][]
  private readonly decoders?:Decoder[]
  private readonly encoders:Encoder[]
  private readonly control:Uint32Array<ArrayBuffer>
  private readonly total:number
  private completed=0

  readonly meta:Metadata
  readonly host:Host4
  readonly request:Request4
  constructor(meta:Metadata, host:Host4, request:Request4) {
    this.meta=meta
    this.host=host
    this.request=request
    const {counts,prefix,tokens,payloads}=request
    this.lanes=counts.length
    this.total=counts.reduce((a,b)=>a+b,0)
    const invalid=(t:number)=>!Number.isInteger(t)||t<0||t>=meta.vocab
    if (!this.lanes || this.lanes>64 || this.total>=2**30 || prefix.length>32 || prefix.some(invalid) ||
        counts.some(n=>!Number.isSafeInteger(n)||n<1) ||
        (tokens ? tokens.length!==this.lanes||tokens.some((row,s)=>row.length!==counts[s]||row.some(invalid))
                : payloads.length!==this.lanes||payloads.some(p=>!p.length)))
      throw RangeError('Invalid V4 streams')
    this.steps=Math.max(...counts)
    this.restart=meta.mode==='fast'?1020:this.steps
    this.tokens=tokens??counts.map(()=>[])
    this.decoders=payloads?.map(p=>new Decoder(p))
    this.encoders=counts.map(()=>new Encoder())
    this.control=new Uint32Array(host.memory.buffer,host.v4Control(),this.lanes)
    this.control.set(counts)
  }

  // Inputs begin with [BOS, ...prefix]. The last prefix row predicts
  // the first symbol and is never fed twice, even for an empty prefix.
  input(s:number,t:number) {
    const i=t%this.restart
    if (i) return this.tokens[s]![t-1]!
    return this.request.prefix.at(-1)??0
  }

  predict(t:number) {
    for (let s=0;s<this.lanes;s++) if (t<this.request.counts[s]!)
      this.control[s]=this.decoders?this.decoders[s]!.point():this.tokens[s]![t]!
    return this.host.v4Predict(this.decoders?2:1)
  }

  accept(t:number,row:Uint32Array,stride:number) {
    for (let s=0;s<this.lanes;s++) {
      if (t>=this.request.counts[s]!) continue
      const i=s*stride, token=row[i]!, lo=row[i+1]!, hi=row[i+2]!
      if (token>=this.meta.vocab) throw Error('Invalid V4 symbol')
      if (this.decoders) {
        this.decoders[s]!.takeInterval(lo,hi)
        this.tokens[s]!.push(token)
      } else if (token!==this.tokens[s]![t]) throw Error('V4 encoder lost synchronization')
      this.encoders[s]!.putInterval(lo,hi)
      this.request.onToken?.(s,token,hi-lo)
      this.control[s]=token
      this.completed++
    }
    this.request.progress?.(this.completed,this.total)
  }

  finish() {
    if (this.completed!==this.total) throw Error('Incomplete V4 streams')
    const payloads=this.encoders.map(e=>e.finish())
    // Zero extension makes truncated and padded representations ambiguous.
    if (this.request.payloads) this.request.payloads.forEach((p,s)=>{
      if (payloads[s]!.length!==p.length||p.some((b,i)=>b!==payloads[s]![i]))
        throw Error('Noncanonical V4 payload')
    })
    return {tokens:this.tokens,payloads}
  }
}

// One instance and one copy of the weights. Extra KV rings are placed
// after the appended RoPE table. Recreate all views after memory growth.
export async function openWasm4(meta:Metadata, binary:Uint8Array<ArrayBuffer>,
                                weights:Uint8Array<ArrayBuffer>,rope:Uint8Array) {
  if (await sha256(weights)!==meta.modelSha256) throw Error('Model checksum mismatch')
  if (rope.length!==2*2048*(meta.mode==='fast'?4:32)*4) throw Error('Invalid V4 RoPE table')
  const {instance}=await WebAssembly.instantiate(binary)
  const e=instance.exports as unknown as Model4
  const base=Number(e.__heap_base.value), extra=base+weights.length+rope.length
  const size=e.v4CacheSize()
  function reserve(end:number) {
    const need=end-e.memory.buffer.byteLength
    if (need>0) e.memory.grow(Math.ceil(need/65536))
  }
  reserve(extra)
  new Uint8Array(e.memory.buffer,base,weights.length).set(weights)
  new Uint8Array(e.memory.buffer,base+weights.length,rope.length).set(rope)

  return function run(request:Request4) {
    const {counts,prefix}=request
    if (counts.length>64) throw RangeError('Too many V4 streams')
    reserve(extra+Math.max(0,counts.length-1)*size)
    const file=new File4(meta,e,request)
    e.v4Start(file.lanes)
    for (let t=0;t<file.steps;t++) {
      file.predict(t)
      for (let s=0;s<file.lanes;s++) {
        if (t>=counts[s]!) continue
        e.v4Select(s?extra+(s-1)*size:0)
        const pos=t%file.restart
        if (!pos) for (let j=0;j<prefix.length;j++) e.step(j?prefix[j-1]!:0,j)
        e.step(file.input(s,t),pos+prefix.length)
        e.v4Interval(s)
      }
      file.accept(t,new Uint32Array(e.memory.buffer,e.v4FinishStep(),file.lanes*3),3)
    }
    return file.finish()
  }
}
