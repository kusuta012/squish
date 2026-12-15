import { gpuCheck } from './gpu-check.ts'
import type { Manifest } from '../src/gpu/engine.ts'

const globals=globalThis as typeof globalThis & {assets:Record<string,string[]>,buildId:string}
const output=document.querySelector('pre')!
const link=document.querySelector('a')!
const report={buildId:globals.buildId,browser:navigator.userAgent,results:[] as unknown[],error:''}
const status=(text:string)=>{output.textContent=text}

function reader(mode:string) {
  return async(name:string)=>{
    const chunks=globals.assets[mode+'/'+name]!
    const length=(chunks.length-1)*3*1024*1024+atob(chunks.at(-1)!).length
    const data=new Uint8Array(length)
    let i=0
    for (const chunk of chunks) {
      const part=atob(chunk)
      for(let j=0;j<part.length;j++) data[i++]=part.charCodeAt(j)
    }
    return data
  }
}

async function run() {
  if (!navigator.gpu) throw new Error('WebGPU unavailable')
  for (const mode of ['fast','max','balanced']) {
    status(mode+' · Loading model')
    const read=reader(mode)
    const meta:Manifest=JSON.parse(new TextDecoder().decode(await read('manifest.json')))
    const result=await gpuCheck(meta,read,s=>status(mode+' · '+s))
    report.results.push({mode,...result})
  }
}

run().catch(e=>{
  report.error=String(e)+'\n'+String(e.stack??'')
}).finally(()=>{
  const label=report.error?'Failed':'Passed'
  document.title='Squish GPU · '+label
  output.textContent=label+'\n'+JSON.stringify(report,null,2)
  link.href=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'}))
  link.download='squish-gpu-'+report.buildId+'.json'
  link.hidden=false
  link.click()
})
