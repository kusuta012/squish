import { Capacity5Error } from './gpu5/capacity.ts'
import type { Job5 } from './streams5.ts'

export interface Init5 { module:WebAssembly.Module, weights:Uint8Array, tables:Uint8Array, shared?:{memory:WebAssembly.Memory,threads:number} }
export interface Helper5 { module:WebAssembly.Module, memory:WebAssembly.Memory, thread:number, base:number }
export type Order5=Omit<Job5,'onToken'>
type Reply={batch:number[],done?:true,bases?:number[]}|{error:string,capacity:boolean}
type Binary=Uint8Array<ArrayBuffer>

export async function openCPU5(binary:Binary,weights:Binary,tables:Binary,pooled?:()=>Promise<Binary>,
  threads=Math.min(6,navigator.hardwareConcurrency||1)) {
  if (pooled && threads>1 && globalThis.crossOriginIsolated) try {
    return await start(await pooled(),weights,tables,threads)
  } catch(error) { console.warn('Squish V5 workers failed, using one',error) }
  return start(binary,weights,tables,1)
}

function sharedMemory() {
  const create=(maximum:number)=>new WebAssembly.Memory({initial:1024,maximum,shared:true})
  try { return create(16384) } catch { return create(8192) }
}

async function start(binary:Binary,weights:Binary,tables:Binary,threads:number) {
  const module=await WebAssembly.compile(binary)
  const shared=threads>1?{memory:sharedMemory(),threads}:undefined
  const workers:Worker[]=[]
  let dead:Error|undefined, stop:((error:Error)=>void)|undefined, died=()=>{}
  const lost=new Promise<void>(resolve=>{died=resolve})
  function end(error:Error) {
    dead??=error
    workers.forEach(worker=>worker.terminate())
    stop?.(dead)
  }
  const fail=(error:Error)=>{ end(error); died() }
  function spawn() {
    const worker=new Worker(new URL('./cpu5.worker.ts',import.meta.url),{type:'module'})
    workers.push(worker)
    worker.onerror=e=>fail(Error(e.message||'A V5 worker failed'))
    return worker
  }
  function send(worker:Worker,message:Init5|Helper5|Order5,onToken?:Job5['onToken']) {
    return new Promise<number[]|undefined>((resolve,reject)=>{
      if (dead) return reject(dead)
      stop=reject
      worker.onmessage=({data}:MessageEvent<Reply>)=>{
        if ('error' in data) {
          const error=new (data.capacity?Capacity5Error:Error)(data.error)
          return shared&&!data.capacity?fail(error):reject(error)
        }
        try {
          for (let i=0;i<data.batch.length;i+=4) onToken!(data.batch[i]!,data.batch[i+1]!,data.batch[i+2]!,data.batch[i+3]!)
        } catch(error) { return fail(error as Error) }
        if (data.done) resolve(data.bases)
      }
      worker.postMessage(message)
    })
  }
  const close=()=>end(Error('The V5 engine was closed'))
  let main:Worker
  try {
    main=spawn()
    const bases=await send(main,{module,weights,tables,shared})
    for (let i=0;shared&&i<bases!.length;i++) {
      const helper=spawn()
      await send(helper,{module,memory:shared.memory,thread:i+1,base:bases![i]!})
      helper.onmessage=({data})=>fail(Error(data.error))
    }
  } catch(error) { close(); throw error }
  let last:Promise<unknown>=Promise.resolve()
  return {
    run({onToken,...order}:Job5) {
      const next=last.then(async()=>{ await send(main,order,onToken) })
      last=next.catch(()=>{})
      return next
    },
    close,
    lost,
    threads,
  }
}
