import { openPool } from '../pool.ts'
import { openGPU, type Manifest } from './engine.ts'
import { openModel, sha256 } from '../wasm.ts'
import type { AssetReader } from '../local.ts'

export async function fingerprint(rows: Uint32Array[]) {
  const bytes=new Uint8Array(rows.reduce((n,row)=>n+row.byteLength,0))
  let pos=0
  for (const row of rows) {
    const view=new DataView(bytes.buffer,pos,row.byteLength)
    for (let i=0;i<row.length;i++) view.setUint32(i*4,row[i]!,true)
    pos+=row.byteLength
  }
  return sha256(bytes)
}

export async function selectBackend(meta: Manifest, read:AssetReader,progress?:(s:string)=>void) {
  const weights=await read('model.bin')
  const input=[0,...meta.ids.slice(0,-1)]
  let notice=''
  if (navigator.gpu) {
    let gpu:Awaited<ReturnType<typeof openGPU>>|undefined
    try {
      const start=performance.now()
      progress?.('Preparing WebGPU…')
      gpu=await openGPU(meta,weights)
      progress?.('Checking the WebGPU fingerprint…')
      const result=await gpu.score([input],input.length)
      const hash=await fingerprint(result.rows[0]!)
      if (hash!==meta.fingerprint) throw new Error('WebGPU frequency fingerprint mismatch')
      return {backend:'WebGPU' as const,gpu,hash,ms:performance.now()-start,notice}
    } catch (error) {
      gpu?.close()
      console.warn('Squish WebGPU self-test failed',error)
      notice=String(error)+'. Using WASM.'
    }
  } else notice='Your browser doesn’t support WebGPU, so Squish runs on your CPU. Fast works everywhere; V4 files need WebGPU.'
  const start=performance.now()
  progress?.('Checking the WASM fingerprint…')
  const simd=await read('simd.wasm').catch(()=>null)
  const binary=simd&&WebAssembly.validate(simd)?simd:await read('engine.wasm')
  const wasm=await openModel(meta,binary,weights)
  const hash=await fingerprint(input.map((token,i)=>wasm.step(token,i).slice()))
  if (hash!==meta.fingerprint) throw new Error('WASM frequency fingerprint mismatch. Stopping.')
  let pool:Awaited<ReturnType<typeof openPool>>|undefined
  if (binary===simd && globalThis.crossOriginIsolated && typeof Worker!=='undefined') {
    try {
      progress?.('Checking WASM workers…')
      const count=Math.min(6,navigator.hardwareConcurrency||2)
      pool=await openPool(meta,await read('workers.wasm'),weights,count)
    } catch(error) {
      console.warn('Squish worker self-test failed',error)
      notice+=' Using single-threaded WASM.'
    }
  }
  return {backend:'WASM' as const,wasm,pool,hash,ms:performance.now()-start,notice}
}
