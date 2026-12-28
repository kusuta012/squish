import fast from '../golden/fast.json'
import max from '../golden/max.json'
import balanced from '../golden/balanced.json'
import { BPE } from './bpe.ts'
import { cachedReader,CACHE } from './cache.ts'
import { selectBackend } from './gpu/selftest.ts'
import { openGPU, type Manifest } from './gpu/engine.ts'
import type { Runner4 } from './gpu/streams4.ts'
import { openV4, V4Unavailable } from './v4.ts'
import { openGPU5 } from './gpu5/engine5.ts'
import { openCPU5 } from './cpu5.ts'
import { openV5, type V5 } from './v5.ts'
import { Capacity5Error } from './gpu5/capacity.ts'

export const modes = { fast, balanced, max }
export type Mode = keyof typeof modes
export type DeviceCheck = {
  mode:Mode
  backend:'WASM'|'WASM workers'|'WebGPU'
  hash:string
  v5Status:'not run yet'|V5['backend']|'failed'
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

type Backend=Awaited<ReturnType<typeof selectBackend>>

export async function startRuntime(mode: Mode,progress?:(s:string)=>void,base?:string,{reader=false}={}) {
  const read = assets(mode,progress,base)
  progress?.('Loading the tokenizer…')
  const expected = modes[mode]
  const decode=(data:Uint8Array)=>JSON.parse(new TextDecoder().decode(data))
  const meta=read('manifest.json').then(data=>({...expected,tensors:(decode(data) as Manifest).tensors}))
  const tokens=read('tokenizer.json').then(data=>new BPE(decode(data)))
  meta.catch(()=>{}); tokens.catch(()=>{})
  // V4 (version 5 files) opens on demand: WebGPU only, after its own
  // self-test. loadV4 throws V4Unavailable naming what the device lacks.
  let engine4:Promise<{run:Runner4,close():void,stepMs:number}>|undefined
  // v4StepMs: one V4 decode step on this device, timed by the V4 self-test.
  const check={mode,backend:'WASM',hash:'',v5Status:'not run yet'} as DeviceCheck
  const runtime={ mode,tokenizer:undefined as unknown as BPE,full:false,check,
    v4:undefined as Runner4|undefined,v4StepMs:undefined as number|undefined,
    v5:undefined as V5['run']|undefined,v5Info:undefined as V5|undefined,
    stored:undefined as Promise<unknown>|undefined,close,store,loadV3,loadV4,loadV5,decodeV5 } as {
    mode:Mode,tokenizer:BPE,full:boolean,check:DeviceCheck,v4:Runner4|undefined,v4StepMs:number|undefined,
    v5:V5['run']|undefined,v5Info:V5|undefined,stored:Promise<unknown>|undefined,
    close:typeof close,store:typeof store,loadV3:typeof loadV3,loadV4:typeof loadV4,loadV5:typeof loadV5,decodeV5:typeof decodeV5
  } & Backend

  // Fallback code is cached for offline use, only for the selected model and
  // never waited for. The offline shell itself must not request any model
  // assets before phone confirmation.
  function store() {
    return runtime.stored??=Promise.allSettled(['engine.wasm','simd.wasm','workers.wasm'].map(read))
  }
  let backend:Backend|undefined, loading:Promise<void>|undefined, closed=false
  function loadV3(weights?:Promise<Uint8Array<ArrayBuffer>>):Promise<void> {
    return loading??=(async()=>{
      const found=await selectBackend(await meta,weights?name=>name==='model.bin'?weights:read(name):read,progress)
      if(closed){found.gpu?.close();found.pool?.close();return}
      backend=found
      Object.assign(runtime,found,{full:true})
      check.backend=found.pool?'WASM workers':found.backend
      check.hash=found.hash
      if(found.gpu)void store()
    })().catch(error=>{loading=undefined;throw error})
  }
  async function loadV4() {
    await loadV3()
    engine4??=openV4({mode,ids:expected.ids,gpuPassed:!!runtime.gpu,hasWebGPU:!!globalThis.navigator?.gpu,read,
      async open(weights,rope,host) {
        progress?.('Preparing V4 on WebGPU…')
        const gpu=await openGPU(await meta,weights,{rope})
        return {run:request=>gpu.run4(request,host),close:()=>gpu.close()}
      }})
    // A missing or failed WebGPU is remembered: the device will not change.
    // Anything else (a failed download) may be transient, so the next call retries.
    const engine=await engine4.catch(error=>{
      if(!(error instanceof V4Unavailable))engine4=undefined
      throw error
    })
    runtime.v4StepMs=engine.stepMs
    runtime.v4=engine.run
    return runtime.v4
  }
  let engine5:Promise<V5>|undefined
  function watch(engine:V5) {
    void engine.lost?.then(()=>{if(!engine.closed&&runtime.v5Info===engine)engine5=undefined})
    return engine
  }
  function loadV5(opening=false) {
    engine5??=openV5({mode,meta:expected,read,openCPU:openCPU5,writing:!opening,
      openGPU:(backend?backend.gpu:globalThis.navigator?.gpu)?
        async(weights,tables)=>openGPU5(await meta,weights,tables):undefined}).then(watch)
    if(!opening)engine5=engine5.then(async engine=>{
      if(engine.tested)return engine
      const next=await engine.test()
      return next===engine?engine:watch(next)
    })
    return engine5.then(engine=>{
      runtime.v5Info=engine
      check.v5Status=engine.backend
      return runtime.v5=engine.tested?engine.run:async request=>{
        if(!request.tokens)return engine.run(request)
        await loadV5()
        return runtime.v5!(request)
      }
    },error=>{engine5=undefined;runtime.v5=undefined;check.v5Status='failed';throw error})
  }
  async function decodeV5<T>(decode:()=>Promise<T>,restart:()=>void) {
    await loadV5(true)
    const engine=runtime.v5Info!
    try {
      return await decode()
    } catch(error) {
      if(error instanceof Capacity5Error||engine.backend!=='WebGPU')throw error
      if(await Promise.race([engine.lost?.then(()=>true),new Promise<boolean>(done=>setTimeout(done,100,false))]))
        engine5=undefined
      engine.tested=false
      await loadV5().catch(()=>{throw error})
      if(runtime.v5Info===engine)throw error
      restart()
      return decode()
    }
  }
  function close() {
    closed=true
    backend?.gpu?.close()
    backend?.pool?.close()
    void engine4?.then(e=>e.close(),()=>{})
    void engine5?.then(e=>e.close(),()=>{})
  }
  try {
    if(reader) [runtime.tokenizer]=await Promise.all([tokens,loadV5(true)])
    else {
      const weights=read('model.bin')
      weights.catch(()=>{})
      ;[runtime.tokenizer]=await Promise.all([tokens,loadV3(weights)])
    }
  } catch(error) { close(); throw error }
  return runtime
}
