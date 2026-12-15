import fast from '../golden/fast.json'
import max from '../golden/max.json'
import balanced from '../golden/balanced.json'
import { BPE } from './bpe.ts'
import { cachedReader,CACHE } from './cache.ts'
import { selectBackend } from './gpu/selftest.ts'
import { openGPU, type Manifest } from './gpu/engine.ts'
import type { Runner4 } from './gpu/streams4.ts'
import { openV4, V4Unavailable } from './v4.ts'

export const modes = { fast, balanced, max }
export type Mode = keyof typeof modes
export type DeviceCheck = {
  mode:Mode
  backend:'WASM'|'WASM workers'|'WebGPU'
  hash:string
  v4Status:'passed'|'failed'|'not run yet'|'needs WebGPU'
}
export type Runtime = Awaited<ReturnType<typeof startRuntime>>

function baseURL(mode:Mode,base?:string) {
  if(base)return new URL('models/'+modes[mode].modelId+'/',base)
  const root = document.querySelector('#decompress, #bench-page') ? '../' : './'
  return new URL(root+'models/'+modes[mode].modelId+'/',document.baseURI)
}
export async function cached(mode:Mode,base?:string) {
  try {
    const store=await caches.open(CACHE)
    return !!await store.match(new URL('model.bin',baseURL(mode,base)))
  }catch{return false}
}

export function assets(mode: Mode,progress?:(s:string)=>void,base?:string) {
  return cachedReader(baseURL(mode,base),{'model.bin':modes[mode].modelSha256,'tokenizer.json':modes[mode].bpeSha256},undefined,fetch,progress)
}

export async function startRuntime(mode: Mode,progress?:(s:string)=>void,base?:string) {
  const read = assets(mode,progress,base)
  progress?.('Loading the tokenizer…')
  const [manifest,bpe] = await Promise.all([read('manifest.json'),read('tokenizer.json')])
  const expected = modes[mode]
  const {tensors} = JSON.parse(new TextDecoder().decode(manifest)) as Manifest
  const tokenizer = new BPE(JSON.parse(new TextDecoder().decode(bpe)))
  const backend = await selectBackend({...expected,tensors},read,progress)
  // Cache fallback code only for the selected model. The offline shell
  // itself must not request any model assets before phone confirmation.
  if(backend.gpu)await Promise.allSettled(['engine.wasm','simd.wasm','workers.wasm'].map(read))
  // V4 (version 5 files) opens on demand: WebGPU only, after its own
  // self-test. loadV4 throws V4Unavailable naming what the device lacks.
  let engine4:Promise<{run:Runner4,close():void,stepMs:number}>|undefined
  // v4StepMs: one V4 decode step on this device, timed by the V4 self-test.
  const check:DeviceCheck={
    mode,backend:backend.pool?'WASM workers':backend.backend,hash:backend.hash,
    v4Status:!navigator.gpu?'needs WebGPU':backend.gpu?'not run yet':'failed',
  }
  const runtime={ mode,tokenizer,...backend,check,v4:undefined as Runner4|undefined,v4StepMs:undefined as number|undefined,close,loadV4 }
  async function loadV4() {
    engine4??=openV4({mode,ids:expected.ids,gpuPassed:!!backend.gpu,hasWebGPU:!!globalThis.navigator?.gpu,read,
      async open(weights,rope,host) {
        progress?.('Preparing V4 on WebGPU…')
        const gpu=await openGPU({...expected,tensors},weights,{rope})
        return {run:request=>gpu.run4(request,host),close:()=>gpu.close()}
      }})
    // A missing or failed WebGPU is remembered: the device will not change.
    // Anything else (a failed download) may be transient, so the next call retries.
    const engine=await engine4.catch(error=>{
      check.v4Status=error instanceof V4Unavailable&&error.reason==='webgpu'?'needs WebGPU':'failed'
      if(!(error instanceof V4Unavailable))engine4=undefined
      throw error
    })
    check.v4Status='passed'
    runtime.v4StepMs=engine.stepMs
    runtime.v4=engine.run
    return runtime.v4
  }
  function close() {
    backend.gpu?.close()
    backend.pool?.close()
    void engine4?.then(e=>e.close(),()=>{})
  }
  return runtime
}
