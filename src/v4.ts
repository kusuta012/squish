import pins from '../golden/v4.json' with {type:'json'}
import type { Runner4 } from './gpu/streams4.ts'
import { latest } from './registry.ts'
import { sha256 } from './wasm.ts'

// V4 (version 5 files) runs only on WebGPU for now. A device can lack
// it in two ways, and a receiver must be told which one applies.
export type Missing='webgpu'|'selftest'
export function v4Needed(reason:Missing) {
  return 'This text was squished with V4 (Squish file version 5), which opens only in a browser with working WebGPU. '+
    (reason==='webgpu'
      ? 'This browser does not support WebGPU. Open the link in a current desktop Chrome or Edge, or in Safari with WebGPU enabled.'
      : 'This browser has WebGPU, but it failed Squish’s self-test on this device, so V4 cannot run here. Try another browser or device.')
}
export class V4Unavailable extends Error {
  readonly reason:Missing
  constructor(reason:Missing) { super(v4Needed(reason)); this.reason=reason }
}

type Mode=keyof typeof pins
// Two lockstep streams over the manifest fingerprint tokens: exercises the
// weights, the window kernels, the int8 cache, the shared tables and the
// coder. Returns the first 16 hex digits of SHA-256 over both payloads.
async function encode4(mode:Mode,ids:readonly number[],run:Runner4) {
  const tokens=[ids.slice(),ids.slice()]
  const {payloads}=await run({counts:tokens.map(t=>t.length),prefix:latest(mode).prefix,tokens})
  const joined=new Uint8Array(payloads.reduce((n,p)=>n+p.length,0))
  let at=0
  for(const p of payloads){joined.set(p,at);at+=p.length}
  return {payloads,check:(await sha256(joined)).slice(0,16)}
}
export async function check4(mode:Mode,ids:readonly number[],run:Runner4) {
  return (await encode4(mode,ids,run)).check
}
// Decoding the self-test payloads back checks the round trip and times
// a lockstep decode step on this device (2 lanes; the fastest of five runs,
// so shader setup and GPU clock ramp-up are excluded). Returns milliseconds per decoded token.
export async function step4(mode:Mode,ids:readonly number[],run:Runner4,payloads:Uint8Array[]) {
  let best=Infinity
  for(let i=0;i<5;i++){
    const start=performance.now()
    const {tokens}=await run({counts:payloads.map(()=>ids.length),prefix:latest(mode).prefix,payloads})
    best=Math.min(best,performance.now()-start)
    if(tokens.some(t=>t.join()!==ids.join()))throw new V4Unavailable('selftest')
  }
  return best/ids.length
}
export const pinned=(mode:Mode)=>pins[mode]

export interface Open4 {
  mode:Mode
  ids:readonly number[]
  gpuPassed:boolean
  hasWebGPU:boolean
  read:(name:string)=>Promise<Uint8Array<ArrayBuffer>>
  open:(weights:Uint8Array<ArrayBuffer>,rope:Uint8Array<ArrayBuffer>,host:WebAssembly.Module)=>Promise<{run:Runner4,close():void}>
}
// Opens the V4 WebGPU engine only after the V3 WebGPU fingerprint passed,
// then requires the pinned V4 self-test result before any file uses it.
export async function openV4({mode,ids,gpuPassed,hasWebGPU,read,open}:Open4) {
  if(!hasWebGPU)throw new V4Unavailable('webgpu')
  if(!gpuPassed)throw new V4Unavailable('selftest')
  const [weights,rope,host]=await Promise.all([read('model.bin'),read('rope.bin'),read('v4.wasm')])
  if(await sha256(rope)!==pins[mode].rope)throw Error('rope.bin checksum mismatch')
  const engine=await open(weights,rope,await WebAssembly.compile(host))
  try {
    const {payloads,check}=await encode4(mode,ids,engine.run)
    if(check!==pins[mode].check)throw new V4Unavailable('selftest')
    return {...engine,stepMs:await step4(mode,ids,engine.run,payloads)}
  } catch(error) {
    engine.close()
    console.warn('Squish V4 self-test failed',error)
    throw error instanceof V4Unavailable?error:new V4Unavailable('selftest')
  }
}
