import { startRuntime, type Mode } from '../src/runtime.ts'
import { choose, unpack, restorePlain } from '../src/container.ts'
import { restore } from '../src/codec.ts'

// ?backend=wasm hides WebGPU so the runtime selects its WASM backend.
if (new URLSearchParams(location.search).get('backend')==='wasm')
  Object.defineProperty(navigator,'gpu',{value:undefined})

const $=<T extends HTMLElement>(id:string)=>document.getElementById(id) as T
const out=$<HTMLOutputElement>('out')
const show=(line:string)=>{out.textContent=line}

async function run() {
  const mode=$<HTMLSelectElement>('mode').value as Mode
  const text=$<HTMLTextAreaElement>('text').value
  const rt=await startRuntime(mode,show,new URL('./',location.href).href)
  try {
    if ($<HTMLInputElement>('v5').checked) await rt.loadV5()
    const {file}=await choose(rt,text,()=>{})
    const packet=unpack(file)
    const restored=packet.mode===null?await restorePlain(packet):await restore(rt,packet,()=>{})
    const ok=restored===text
    const kind=packet.mode===null?packet.method:'version '+(packet.v5?6:file[2])
    const result={ok,mode,backend:packet.mode!==null&&packet.v5?rt.v5Info!.backend:rt.check.backend,input:new TextEncoder().encode(text).length,output:file.length,kind}
    document.body.dataset.result=JSON.stringify(result)
    show(`${ok?'Restored exactly':'MISMATCH'}: ${result.input} bytes -> ${result.output} bytes (${kind}) with ${mode} on ${result.backend}.`)
  } finally {
    rt.close()
  }
}
$<HTMLButtonElement>('run').addEventListener('click',()=>{
  run().catch(error=>{document.body.dataset.result=JSON.stringify({ok:false,error:String(error)});show(String(error))})
})
