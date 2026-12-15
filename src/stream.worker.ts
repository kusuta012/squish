import { bindEngine, sha256 } from './wasm.ts'
import type { SharedEngine, Init, Job } from './pool.ts'

let model:ReturnType<typeof bindEngine>
globalThis.onmessage=async({data}:MessageEvent<Init|Job>)=>{
  try {
    if ('module' in data) {
      const {module,memory,meta,base}=data
      const instance=await WebAssembly.instantiate(module,{env:{memory}})
      const engine=instance.exports as unknown as SharedEngine
      engine.__stack_pointer.value=base
      engine.attach(base)
      model=bindEngine(meta,engine)
      const rows=new Uint32Array(meta.ids.length*meta.vocab)
      meta.ids.forEach((_,i)=>rows.set(model.step(i?meta.ids[i-1]!:0,i),i*meta.vocab))
      if(await sha256(new Uint8Array(rows.buffer))!==meta.fingerprint)
        throw Error('Worker fingerprint mismatch')
      globalThis.postMessage({value:[],freq:[]})
    } else {
      const freq:number[]=[]
      const collect=(_:number,f:number)=>freq.push(f)
      const value='ids' in data?model.encode(data.ids,collect,data.mixed,data.prefix):model.decode(data.data,data.count,collect,data.mixed,data.prefix)
      globalThis.postMessage({value,freq})
    }
  } catch(e) {globalThis.postMessage({error:String(e)})}
}
