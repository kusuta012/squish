import pins from '../golden/v5.json' with {type:'json'}
import type { Metadata } from './wasm.ts'
import { sha256 } from './wasm.ts'
import { latest } from './registry.ts'
import { runner5, type Job5, type Mode5, type Runner5 } from './streams5.ts'

interface Engine { run:(job:Job5)=>Promise<void>, close():void, lost?:Promise<unknown>, threads?:number }
export interface V5 {
  run:Runner5
  backend:'WebGPU'|'CPU'
  threads:number
  stepMs?:number
  lost?:Promise<unknown>
  close():void
  closed?:boolean
  tested:boolean
  test():Promise<V5>
}

const sample=(ids:readonly number[],lanes:number,steps:number)=>
  Array.from({length:lanes},(_,s)=>Array.from({length:steps},(_,i)=>ids[(i+s*i+s)%ids.length]!))
export const samples=(ids:readonly number[])=>[sample(ids,2,20),sample(ids,4,264)] as const
const digest=async(payload:Uint8Array)=>(await sha256(new Uint8Array(payload))).slice(0,16)
export async function check5(mode:Mode5,tokens:number[][],run:Runner5) {
  const {payload}=await run({counts:tokens.map(t=>t.length),prefix:latest(mode).prefix,tokens})
  return {payload,check:await digest(payload)}
}

async function quickTest(ids:readonly number[],mode:Mode5,run:Runner5) {
  const coded=await check5(mode,samples(ids)[0],run)
  if (coded.check!==pins[mode].short) throw Error('V5 self-test: wrong payload')
  return coded.payload
}
async function selfTest(ids:readonly number[],mode:Mode5,run:Runner5,backend:V5['backend']) {
  const [short,long]=samples(ids), payload=await quickTest(ids,mode,run)
  let best=Infinity
  for (let i=0;i<(backend==='WebGPU'?4:1);i++) {
    const start=performance.now()
    const {tokens}=await run({counts:short.map(t=>t.length),prefix:latest(mode).prefix,payload})
    best=Math.min(best,performance.now()-start)
    if (tokens.join()!==short.join()) throw Error('V5 self-test: wrong text')
  }
  if (backend==='WebGPU' && (await check5(mode,long,run)).check!==pins[mode].long) throw Error('V5 self-test: wrong long payload')
  return best/(short[0]!.length+latest(mode).prefix.length)
}

async function passMark(mode:Mode5) {
  const info=(await globalThis.navigator?.gpu?.requestAdapter())?.info
  const key='squish.v5Passed.'+await sha256(new TextEncoder().encode([pins[mode].tables,pins[mode].short,pins[mode].long,
    globalThis.navigator?.userAgent,info?.vendor,info?.architecture,info?.device,info?.description].join('\n')))
  return {
    get(){try{return localStorage.getItem(key)==='1'}catch{return false}},
    set(){try{localStorage.setItem(key,'1')}catch{}},
    clear(){try{localStorage.removeItem(key)}catch{}},
  }
}

export interface Open5 {
  mode:Mode5
  meta:Pick<Metadata,'ids'|'vocab'>
  read:(name:string)=>Promise<Uint8Array<ArrayBuffer>>
  openGPU?:(weights:Promise<Uint8Array<ArrayBuffer>>,tables:Promise<Int32Array>)=>Promise<Engine>
  openCPU:(binary:Uint8Array<ArrayBuffer>,weights:Uint8Array<ArrayBuffer>,tables:Uint8Array<ArrayBuffer>,
    pooled:()=>Promise<Uint8Array<ArrayBuffer>>)=>Promise<Engine>
  writing?:boolean
}
export async function openV5({mode,meta,read,openGPU,openCPU,writing=true}:Open5):Promise<V5> {
  const tables=read('v5.bin').then(async data=>{
    if (await sha256(data)!==pins[mode].tables) throw Error('v5.bin checksum mismatch')
    return data
  })
  let weights:Promise<Uint8Array<ArrayBuffer>>|undefined=read('model.bin')
  const files=()=>Promise.all([weights??=read('model.bin'),tables])
  files().catch(()=>{})

  async function opened(engine:Engine,backend:V5['backend']) {
    const run=runner5(meta.vocab,engine.run)
    let mark:Awaited<ReturnType<typeof passMark>>|undefined
    const v5:V5={run,backend,threads:backend==='CPU'?engine.threads??1:0,lost:engine.lost,tested:false,
      close(){v5.closed=true;engine.close()},
      async test(){
        try {
          v5.stepMs=await selfTest(meta.ids,mode,run,backend)
          v5.tested=true
          mark?.set()
          return v5
        } catch(error) {
          v5.close()
          mark?.clear()
          if (backend!=='WebGPU') throw error
          console.warn('Squish V5 failed on WebGPU, trying the CPU',error)
          return (await cpu()).test()
        }
      }}
    try {
      await tables
      weights=undefined
      if (backend==='WebGPU') {
        mark=await passMark(mode)
        if (!writing&&!mark.get()) {
          await quickTest(meta.ids,mode,run)
          mark.set()
        }
      }
      return v5
    } catch(error) {
      v5.close()
      mark?.clear()
      throw error
    }
  }
  async function cpu() {
    const [w,t]=await files()
    return opened(await openCPU(await read('v5.wasm'),w,t,()=>read('v5-workers.wasm')),'CPU')
  }
  let v5:V5|undefined
  if (openGPU) try {
    const words=tables.then(t=>new Int32Array(t.buffer,t.byteOffset,t.length/4))
    words.catch(()=>{})
    v5=await opened(await openGPU(weights!,words),'WebGPU')
  } catch(error) {
    await files()
    console.warn('Squish V5 failed on WebGPU, trying the CPU',error)
  }
  v5??=await cpu()
  return writing?v5.test():v5
}
