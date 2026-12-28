import { openGPU, type Manifest } from '../src/gpu/engine.ts'
import { openGPU5 } from '../src/gpu5/engine5.ts'
import { openCPU5 } from '../src/cpu5.ts'
import { runner5 } from '../src/streams5.ts'

type Engine='V5'|'V4'|'CPU'
interface Job {mode:string, engine:Engine, prefix:number[], tokens:number[][], repeat:number}
const read=async(url:string)=>new Uint8Array(await (await fetch(url)).arrayBuffer())
const base64=(p:Uint8Array)=>{ let s=''; for (let i=0;i<p.length;i+=8192) s+=String.fromCharCode(...p.subarray(i,i+8192)); return btoa(s) }

let open:{key:string,code:(job:Job,payloads?:Uint8Array[])=>Promise<{tokens:number[][],payloads:Uint8Array[]}>,close():void}|undefined
async function engine(mode:string,kind:Engine) {
  if (open?.key===mode+kind) return open
  open?.close()
  const get=(name:string)=>read(`/${mode}/${name}`), meta:Manifest=JSON.parse(new TextDecoder().decode(await get('manifest.json')))
  const counts=(job:Job)=>job.tokens.map(t=>t.length)
  if (kind==='V4') {
    const gpu=await openGPU(meta,await get('model.bin'),{rope:await get('rope.bin')}), host=await WebAssembly.compile(await get('v4.wasm'))
    return open={key:mode+kind,close:()=>gpu.close(),
      code:(job,payloads)=>gpu.run4({counts:counts(job),prefix:job.prefix,...(payloads?{payloads}:{tokens:job.tokens})},host)}
  }
  const tables=await get('v5.bin')
  const v5=kind==='CPU'?await openCPU5(await get('v5.wasm'),await get('model.bin'),tables,()=>get('v5-workers.wasm')):
    await openGPU5(meta,await get('model.bin'),new Int32Array(tables.buffer))
  const run=runner5(meta.vocab,job=>v5.run(job))
  return open={key:mode+kind,close:()=>v5.close(),async code(job,payloads) {
    const {tokens,payload}=await run({counts:counts(job),prefix:job.prefix,...(payloads?{payload:payloads[0]!}:{tokens:job.tokens})})
    return {tokens,payloads:[payload]}
  }}
}
async function measure(job:Job) {
  const {code}=await engine(job.mode,job.engine)
  let start=performance.now()
  const {payloads}=await code(job), encodeMs=performance.now()-start, decodeMs:number[]=[]
  for (let r=0;r<job.repeat;r++) {
    start=performance.now()
    const {tokens}=await code(job,payloads)
    decodeMs.push(performance.now()-start)
    if (tokens.some((row,s)=>row.join()!==job.tokens[s]!.join())) throw Error('Decoded tokens differ')
  }
  return {payloads:payloads.map(base64),encodeMs,decodeMs}
}
Object.assign(globalThis,{measure})
