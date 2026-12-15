import { kvWidth } from './plan.ts'

interface Limits {maxStorageBufferBindingSize:number,maxBufferSize:number}
interface Model {mode:string,layers:number,width:number,vocab:number}

// Limit the working set even if the adapter advertises multi-gigabyte
// buffers. A smaller device may be able to bind just one long stream.
export const budget=384*1024*1024
export function memoryPlan(meta:Model,limits:Limits,positions:number){
  if(!Number.isInteger(positions)||positions<1||positions>512)throw RangeError('Invalid positions')
  const bytes=Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize,budget)
  const kv=positions*meta.layers*kvWidth(meta)*8
  const streams=Math.min(64,Math.floor(bytes/Math.max(kv,meta.vocab*4,12288*4,2316*4,1568*4)))
  if(!(streams>=1))throw RangeError('Insufficient GPU memory for one stream')
  // Scoring materializes a frequency row per position, decoding only one
  // per stream. Keep scoring allocations compact on unified memory.
  const scoreRows=Math.floor(Math.min(bytes,128*1024*1024)/Math.max(meta.vocab*4,12288*4))
  return {streams,kvBytes:streams*kv,scoreRows}
}

// Coalesce callers from different files for one context. Sort within each
// wave to reduce padding and scatter results back into caller order.
export function workQueue<T extends {length:number},R>(limit:number|((longest:number)=>number),
                                                       run:(jobs:T[])=>Promise<R[]>){
  interface Request {job:T,resolve:(value:R)=>void,reject:(err:unknown)=>void}
  let pending:Request[]=[],running=false
  async function drain(){
    while(pending.length){
      const wave=pending.sort((a,b)=>b.job.length-a.job.length)
      pending=[]
      for(let i=0;i<wave.length;){
        let count=0
        try{
          count=typeof limit==='number'?limit:limit(wave[i]!.job.length)
          if(!Number.isInteger(count)||count<1)throw RangeError('Invalid stream limit')
        }catch(error){
          wave[i++]!.reject(error)
          continue
        }
        const batch=wave.slice(i,i+count)
        i+=count
        try{
          const results=await run(batch.map(r=>r.job))
          if(results.length!==batch.length)throw Error('Incomplete GPU batch')
          batch.forEach((r,j)=>r.resolve(results[j]!))
        }catch(error){batch.forEach(r=>r.reject(error))}
      }
    }
    running=false
  }
  return (jobs:T[])=>{
    const results=jobs.map(job=>new Promise<R>((resolve,reject)=>pending.push({job,resolve,reject})))
    if(!running){
      running=true
      queueMicrotask(()=>void drain())
    }
    return Promise.all(results)
  }
}

// V4 keeps the last CACHE-1 positions plus the entire in-flight block.
// K and V have separate scales per 64 components on Balanced and Max.
export function cacheBytes4(meta:Model,streams:number,span:number) {
  const width=kvWidth(meta)
  const words=meta.mode==='fast'?width:17*(width/64)
  return streams*(1023+span)*meta.layers*2*words*4
}

// Never drop a stream to fit a smaller adapter: the stream count is part
// of the coding contract. Shrink teacher forcing to a divisor of 1024.
export class V4CapacityError extends RangeError {}
// WebGPU's default maxStorageBufferBindingSize; many phones report no more.
export const DEFAULT_BINDING=128*1024*1024
// GPU buffer needed to decode a V4 file with this many streams: the KV
// cache and the logits must each fit one binding (block4 with span 1).
export function decodeBytes4(meta:Model,streams:number) {
  return Math.max(cacheBytes4(meta,streams,1),streams*meta.vocab*4)
}

export function block4(meta:Model,limits:Limits,streams:number,decode:boolean) {
  const bytes=Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize,budget)
  for (let span=decode?1:256;span>=1;span/=2) {
    if (cacheBytes4(meta,streams,span)<=bytes &&
        streams*span*meta.vocab*4<=Math.min(bytes,128*1024*1024)) return span
  }
  throw new V4CapacityError('This file uses V4 and needs a larger GPU buffer than this device allows, so it cannot open here. Try another device or browser.')
}
