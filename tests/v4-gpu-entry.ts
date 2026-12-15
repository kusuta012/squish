// In-browser half of scripts/v4-gpu.mjs: runs the V4 WebGPU model on the golden streams and returns the
// per-layer and logit digests (first 16 hex digits of SHA-256 over little-endian int32 rows).
import { openGPU, type Manifest } from '../src/gpu/engine.ts'

interface Job {mode:string, model:string, rope:string, manifest:string, streams:number[][][], only:boolean,
  tokens:number[][], prefix:number[], expected:{bytes:number,digest:string}[]}

import { Sha256 } from './sha256.ts'

const bytes=(x:Int32Array)=>new Uint8Array(x.buffer,x.byteOffset,x.byteLength)

async function fetchBytes(url:string) {
  const response=await fetch(url)
  if (!response.ok) throw new Error(url+': '+response.status)
  return new Uint8Array(await response.arrayBuffer())
}

async function runMode(job:Job, status:(s:string)=>void) {
  const meta:Manifest=JSON.parse(new TextDecoder().decode(await fetchBytes(job.manifest)))
  const gpu=await openGPU(meta,await fetchBytes(job.model),{rope:await fetchBytes(job.rope)})
  try {
    const host=await WebAssembly.compile(await fetchBytes('/'+job.mode+'/simd.wasm'))
    const {tokens,prefix}=job, counts=tokens.map(row=>row.length)
    status(job.mode+': encoding V4 streams')
    const start=performance.now()
    const {payloads}=await gpu.run4({counts,prefix,tokens},host)
    const encodeMs=performance.now()-start
    payloads.forEach((p,i)=>{
      const hash=new Sha256()
      hash.update(p)
      const expected=job.expected[i]!
      if(p.length!==expected.bytes||hash.hex()!==expected.digest)
        throw Error(job.mode+' stream '+i+' payload mismatch: '+p.length+' bytes, '+hash.hex())
    })
    status(job.mode+': decoding V4 streams')
    const decodeStart=performance.now()
    const decoded=await gpu.run4({counts,prefix,payloads},host)
    const decodeMs=performance.now()-decodeStart
    tokens.forEach((row,i)=>{
      if(row.some((token,j)=>decoded.tokens[i]![j]!==token)) throw Error(job.mode+' decoded token mismatch')
    })
    if (job.only) return {mode:job.mode,encodeMs,decodeMs}
    const traced=[] as {layers:string[],logits:string}[]
    for (const [s,pieces] of job.streams.entries()) {
      status(`${job.mode} stream ${s}: traced`)
      const layers=Array.from({length:meta.layers},()=>new Sha256()), logits=new Sha256()
      for (const inputs of pieces) {
        await gpu.score4([inputs],true,(start,rows,trace)=>{
          const n=Math.min(256,inputs.length-start), span=Math.min(256,inputs.length)
          logits.update(bytes(rows.subarray(0,n*meta.vocab)))
          for (let l=0;l<meta.layers;l++)
            layers[l]!.update(bytes(trace.subarray(l*span*meta.width,(l*span+n)*meta.width)))
        })
      }
      traced.push({layers:layers.map(h=>h.hex()),logits:logits.hex()})
    }
    // All streams together, one lockstep batch per restart piece: logits only.
    status(`${job.mode}: streams together`)
    const together=job.streams.map(()=>new Sha256())
    for (let p=0;p<job.streams[0]!.length;p++) {
      const inputs=job.streams.map(pieces=>pieces[p]!)
      const span=Math.min(256,Math.max(...inputs.map(x=>x.length)))
      await gpu.score4(inputs,false,(start,rows)=>{
        inputs.forEach((ids,s)=>{
          const n=Math.max(0,Math.min(span,ids.length-start))
          together[s]!.update(bytes(rows.subarray(s*span*meta.vocab,(s*span+n)*meta.vocab)))
        })
      })
    }
    return {mode:job.mode,encodeMs,decodeMs,traced,together:together.map(h=>h.hex())}
  } finally {gpu.close()}
}

const globals=globalThis as typeof globalThis & {v4Jobs:Job[],v4Result?:unknown}
const output=document.querySelector('pre')!
;(async()=>{
  const results=[]
  for (const job of globals.v4Jobs) results.push(await runMode(job,s=>{output.textContent=s}))
  globals.v4Result={results}
})().catch(e=>{globals.v4Result={error:String(e)+'\n'+String(e?.stack??'')}})
