import {build} from 'vite'
import {createServer} from 'node:http'
import {spawn} from 'node:child_process'
import {once} from 'node:events'
import {readFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {BPE} from '../src/bpe.ts'
import {latest} from '../src/registry.ts'
import {runner5} from '../src/streams5.ts'
import {openWasm5} from '../src/wasm5.ts'
import {launchChrome} from './chrome.mjs'

const args=process.argv.slice(2), repeat=args.includes('--repeat')?+args[args.indexOf('--repeat')+1]:1
const modes=(args.find(s=>/^(fast|balanced|max)/.test(s))??'fast,balanced,max').split(',')
const built=await build({configFile:false,publicDir:false,logLevel:'error',base:'./',
  build:{write:false,rolldownOptions:{input:'tests/v5-gpu-entry.ts',output:{entryFileNames:'run.js',assetFileNames:'assets/[name]-[hash][extname]'}}}})
const outputs=Object.fromEntries((Array.isArray(built)?built:[built]).flatMap(b=>b.output).map(o=>['/'+o.fileName,o.type==='chunk'?o.code:o.source]))
const text=readFileSync('benchmark/samples/alice29.txt','utf8')
const dirs={}, jobs=[]
for(const mode of modes){
  const {modelId,vocab}=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8')), dir=dirs[mode]=`public/models/${modelId}/`
  const ids=new BPE(JSON.parse(readFileSync(dir+'tokenizer.json','utf8'))).encode(text)
  const cpu=openWasm5(new WebAssembly.Module(readFileSync(dir+'v5.wasm')),readFileSync(dir+'model.bin'),readFileSync(dir+'v5.bin'))
  const run=runner5(vocab,async job=>cpu(job)), cases=[]
  for(const {tokens:n,lanes,bytes,sha256} of JSON.parse(readFileSync(`tests/reference/golden/v5/${mode}.json`,'utf8')).cases){
    if(n>3000&&!args.includes('--long'))continue
    const at=Array.from({length:lanes+1},(_,s)=>Math.floor(s*n/lanes)), counts=at.slice(1).map((x,s)=>x-at[s])
    const tokens=counts.map((c,s)=>ids.slice(at[s],at[s]+c)), {payload}=await run({counts,prefix:latest(mode).prefix,tokens})
    assert.deepEqual([payload.length,createHash('sha256').update(payload).digest('hex').slice(0,16)],[bytes,sha256],`${mode}: the CPU engine differs from the golden`)
    cases.push({counts,tokens,payload:Buffer.from(payload).toString('hex')})
  }
  console.log(mode,'CPU engine matches',cases.length,'goldens')
  jobs.push({mode,repeat,cpu:!args.includes('--deno'),cases})
}
const types={js:'text/javascript',wasm:'application/wasm',json:'application/json'}
const server=createServer((req,res)=>{
  const [,mode,name]=req.url.split('/'), file=dirs[mode]&&dirs[mode]+name
  const body=req.url==='/'?'<!doctype html><title>Squish V5 GPU</title><script type="module" src="/run.js"></script>':req.url==='/jobs.json'?JSON.stringify(jobs):outputs[req.url]??(file&&existsSync(file)?readFileSync(file):undefined)
  res.writeHead(body===undefined?404:200,{'content-type':req.url==='/'?'text/html':types[req.url.split('.').pop()]??'application/octet-stream'}).end(body)
})
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
const url=`http://127.0.0.1:${server.address().port}/`
async function deno(){
  const code='await import(location+"run.js");for(const job of await (await fetch("/jobs.json")).json())for(const line of await runV5(job))console.log(job.mode,line)'
  const [status]=await once(spawn('deno',['eval','--no-lock','--unstable-webgpu','--location',url,code],{stdio:'inherit'}),'close')
  assert.equal(status,0,'Deno failed')
}
async function chrome(){
  const browser=await launchChrome(['--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist'])
  try{
    const page=await browser.newPage()
    page.on('pageerror',e=>console.error(e))
    page.on('console',m=>console.log(m.text()))
    await page.goto(url)
    await page.waitForFunction(()=>globalThis.runV5)
    for(const job of jobs)for(const line of await page.evaluate(job=>globalThis.runV5(job),job))console.log(job.mode,line)
  }finally{await browser.close()}
}
try{ await (args.includes('--deno')?deno():chrome()) }finally{server.close()}
