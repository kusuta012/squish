import type { Job5 } from './streams5.ts'
import { Capacity5Error } from './gpu5/capacity.ts'

interface Exports {
  memory:WebAssembly.Memory
  __heap_base:WebAssembly.Global
  v5LaneSize():number
  v5Counts():number
  v5Tokens():number
  v5Edges():number
  v5Open(lanes:number,weights:number,tables:number,memory:number,payload:number,length:number):void
  v5Feed(lane:number,token:number,position:number):void
  v5Code(lane:number):void
  v5Learn():void
}
interface Threaded extends Exports {
  __stack_pointer:WebAssembly.Global
  v5Inputs():number
  v5Step(step:number,prefix:number):void
  v5Serve(thread:number):never
}
export interface Shared5 { memory:WebAssembly.Memory, threads:number }
const align=(n:number)=>Math.ceil(n/16)*16
const STACK=1572864

export function attach5(module:WebAssembly.Module,memory:WebAssembly.Memory,thread:number,base:number) {
  const engine=new WebAssembly.Instance(module,{env:{memory}}).exports as unknown as Threaded
  engine.__stack_pointer.value=base+STACK
  return ()=>engine.v5Serve(thread)
}

export function openWasm5(module:WebAssembly.Module,weights:Uint8Array,tables:Uint8Array,shared?:Shared5) {
  const engine=new WebAssembly.Instance(module,shared&&{env:{memory:shared.memory}}).exports as unknown as Threaded
  const memory=shared?.memory??engine.memory
  const weightsAt=align(Number(engine.__heap_base.value)), tablesAt=align(weightsAt+weights.length), threadsAt=align(tablesAt+tables.length)
  const bases=Array.from({length:shared?shared.threads-1:0},(_,i)=>threadsAt+i*STACK)
  const heap=threadsAt+bases.length*STACK
  function reserve(end:number) {
    const need=end-memory.buffer.byteLength
    if (need>0) try { memory.grow(Math.ceil(need/65536)) }
    catch { throw new Capacity5Error('This file needs more memory than this browser allows. Try another device or browser.') }
  }
  reserve(heap)
  new Uint8Array(memory.buffer).set(weights,weightsAt)
  new Uint8Array(memory.buffer).set(tables,tablesAt)

  function run({counts,prefix,tokens,payload,onToken}:Job5) {
    const lanes=counts.length, steps=Math.max(...counts), stream=heap+lanes*engine.v5LaneSize()
    reserve(stream+(payload?.length??4*counts.reduce((a,b)=>a+b,0)+64))
    if (payload) new Uint8Array(memory.buffer).set(payload,stream)
    const words=new Uint32Array(memory.buffer), out=engine.v5Tokens()/4, edges=engine.v5Edges()/4
    engine.v5Open(lanes,weightsAt,tablesAt,heap,stream,payload?.length??0)
    words.set(counts,engine.v5Counts()/4)
    if (shared) words.set([0,...prefix],engine.v5Inputs()/4)
    const input=(j:number)=>j?prefix[j-1]!:0
    for (let step=0;step<steps;step++) {
      if (shared) engine.v5Step(step,prefix.length)
      for (let s=0;s<lanes;s++) if (step<counts[s]!) {
        if (!shared) {
          if (!step) for (let j=0;j<prefix.length;j++) engine.v5Feed(s,input(j),j)
          engine.v5Feed(s,step?words[out+s]!:input(prefix.length),step+prefix.length)
        }
        if (tokens) words[out+s]=tokens[s]![step]!
        engine.v5Code(s)
        onToken(s,words[out+s]!,words[edges]!,words[edges+1]!)
      }
      engine.v5Learn()
    }
  }
  return Object.assign(run,{bases})
}
