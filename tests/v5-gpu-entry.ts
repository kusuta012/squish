import { openV5 } from '../src/v5.ts'
import { openGPU5 } from '../src/gpu5/engine5.ts'
import { openCPU5 } from '../src/cpu5.ts'
import { latest } from '../src/registry.ts'
import type { Manifest } from '../src/gpu/plan.ts'
import type { Mode5 } from '../src/streams5.ts'

interface Job {mode:Mode5, repeat:number, cpu:boolean, cases:{counts:number[],tokens:number[][],payload:string}[]}
const fetchBytes=async(url:string)=>{
  const response=await fetch(url)
  if (!response.ok) throw Error(url+': '+response.status)
  return new Uint8Array(await response.arrayBuffer())
}
const hex=(x:Uint8Array)=>Array.from(x,b=>b.toString(16).padStart(2,'0')).join('')

async function run({mode,repeat,cpu,cases}:Job) {
  const read=(name:string)=>fetchBytes(`/${mode}/${name}`), prefix=latest(mode).prefix
  const meta:Manifest=JSON.parse(new TextDecoder().decode(await read('manifest.json')))
  const openCPU=()=>{ throw Error(mode+': WebGPU failed') }, out:string[]=[]
  const start=performance.now(), v5=await openV5({mode,meta,read,openCPU,openGPU:async(w,t)=>{
    const engine=await openGPU5(meta,w,t)
    engine.device.addEventListener('uncapturederror',e=>console.error('GPU error: '+e.error.message))
    return engine
  }})
  out.push(`self-test ${(performance.now()-start).toFixed(0)} ms, step ${v5.stepMs!.toFixed(2)} ms`)
  try {
    for (const {counts,tokens,payload} of cases) {
      const total=counts.reduce((a,b)=>a+b,0), encode=[], decode=[]
      for (let i=0;i<repeat;i++) {
        const start=performance.now(), coded=await v5.run({counts,prefix,tokens}), middle=performance.now()
        if (hex(coded.payload)!==payload) throw Error(`${mode}: ${total} tokens in ${counts.length} lanes have a different payload`)
        const decoded=await v5.run({counts,prefix,payload:coded.payload})
        if (decoded.tokens.join()!==tokens.join()) throw Error(`${mode}: ${total} tokens in ${counts.length} lanes decode differently`)
        encode.push(middle-start)
        decode.push(performance.now()-middle)
      }
      out.push(`${total} tokens, ${counts.length} lanes, ${payload.length/2} B: encode ${Math.min(...encode).toFixed(0)} ms, decode ${Math.min(...decode).toFixed(0)} ms`)
    }
  } finally { v5.close() }
  if (cpu) {
    const start=performance.now(), worker=await openV5({mode,meta,read,openCPU:openCPU5})
    out.push(`CPU worker self-test ${(performance.now()-start).toFixed(0)} ms, step ${worker.stepMs!.toFixed(2)} ms`)
    worker.close()
  }
  return out
}
Object.assign(globalThis,{runV5:run})
