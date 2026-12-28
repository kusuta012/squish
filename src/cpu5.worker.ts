import type { Helper5, Init5, Order5 } from './cpu5.ts'
import { Capacity5Error } from './gpu5/capacity.ts'
import { attach5, openWasm5 } from './wasm5.ts'

let engine:ReturnType<typeof openWasm5>
globalThis.onmessage=({data}:MessageEvent<Init5|Helper5|Order5>)=>{
  try {
    let batch:number[]=[], last=performance.now()
    if ('thread' in data) {
      const serve=attach5(data.module,data.memory,data.thread,data.base)
      postMessage({batch,done:true})
      serve()
    } else if ('module' in data) engine=openWasm5(data.module,data.weights,data.tables,data.shared)
    else engine({...data,onToken(...token) {
      batch.push(...token)
      if (performance.now()-last<50) return
      postMessage({batch})
      batch=[]
      last=performance.now()
    }})
    postMessage({batch,done:true,bases:engine.bases})
  } catch(error) { postMessage({error:error instanceof Error?error.message:String(error),capacity:error instanceof Capacity5Error}) }
}
