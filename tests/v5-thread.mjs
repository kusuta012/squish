import {Worker,isMainThread,parentPort,workerData} from 'node:worker_threads'
import {readFileSync} from 'node:fs'
import {attach5,openWasm5} from '../src/wasm5.ts'

if(!isMainThread&&workerData?.thread){
  const {module,memory,thread,base}=workerData
  const serve=attach5(module,memory,thread,base)
  parentPort.postMessage('ready')
  serve()
}

export async function openThreaded(dir,threads){
  const module=new WebAssembly.Module(readFileSync(dir+'v5-workers.wasm'))
  const memory=new WebAssembly.Memory({initial:1024,maximum:16384,shared:true})
  const run=openWasm5(module,readFileSync(dir+'model.bin'),readFileSync(dir+'v5.bin'),{memory,threads})
  const workers=run.bases.map((base,i)=>new Worker(new URL(import.meta.url),{workerData:{module,memory,thread:i+1,base}}))
  await Promise.all(workers.map(w=>new Promise((resolve,reject)=>w.once('message',resolve).once('error',reject))))
  return {run,memory,close:()=>Promise.all(workers.map(w=>w.terminate()))}
}
