import { sha256, type Metadata, type Engine } from './wasm.ts'

export interface SharedEngine extends Engine {
  __stack_pointer:WebAssembly.Global
  contextSize:()=>number
  attach:(base:number)=>void
}
export type Job = ({ids:number[]} | {data:Uint8Array,count:number}) & {mixed?:boolean,prefix?:number[]}
export interface Init {
  meta:Metadata
  module:WebAssembly.Module
  memory:WebAssembly.Memory
  base:number
}

// One verified, immutable weight image. Each worker gets a private KV cache,
// arithmetic state and stack. Grow only before sharing the memory.
export async function openPool(meta:Metadata,binary:Uint8Array<ArrayBuffer>,weights:Uint8Array<ArrayBuffer>,size:number) {
  if (!Number.isInteger(size)||size<1||size>8) throw new RangeError('Invalid worker count')
  if (await sha256(weights)!==meta.modelSha256) throw new Error('Model checksum mismatch')
  const module=await WebAssembly.compile(binary)
  const memory=new WebAssembly.Memory({initial:8,maximum:8192,shared:true})
  const instance=await WebAssembly.instantiate(module,{env:{memory}})
  const engine=instance.exports as unknown as SharedEngine
  const offset=Number(engine.__heap_base.value)
  const align=(n:number)=>Math.ceil(n/65536)*65536
  const start=align(offset+weights.length)
  const stride=align(engine.contextSize())+262144
  memory.grow((start+stride*size-memory.buffer.byteLength)/65536)
  new Uint8Array(memory.buffer,offset,weights.length).set(weights)
  const workers:Worker[]=[]
  function send(worker:Worker,request:Init|Job){
    return new Promise<{value:number[]|Uint8Array,freq:number[]}>((resolve,reject)=>{
      worker.onmessage=e=>e.data.error?reject(Error(e.data.error)):resolve(e.data)
      worker.onerror=e=>reject(Error(e.message))
      worker.postMessage(request)
    })
  }
  const close=()=>workers.forEach(worker=>worker.terminate())
  try {
    await Promise.all(Array.from({length:size},(_,i)=>{
      const worker=new Worker(new URL('./stream.worker.ts',import.meta.url),{type:'module'})
      workers.push(worker)
      return send(worker,{meta,module,memory,base:start+i*stride+262144})
    }))
  } catch(error) {close();throw error}
  let busy=false
  async function run(jobs:Job[],done?:(i:number,value:number[]|Uint8Array,freq:number[])=>void,stop?:()=>boolean) {
    if(busy) throw Error('Pool in use')
    busy=true
    const results:(number[]|Uint8Array)[]=[]
    let cursor=0
    try {
      await Promise.all(workers.map(async worker=>{
        while(cursor<jobs.length&&!stop?.()) {
          const i=cursor++
          const {value,freq}=await send(worker,jobs[i]!)
          results[i]=value
          done?.(i,value,freq)
        }
      }))
      return results
    } catch(error) {close();throw error}
    finally {busy=false}
  }
  return {run,close}
}
