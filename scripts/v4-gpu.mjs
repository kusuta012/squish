// V4 golden traces on WebGPU. Builds tests/v4-gpu-entry.ts, serves it with the packed models and
// the V4 RoPE tables (`python scripts/build-wasm.py --v4 .models/v4/wasm`) on 127.0.0.1, runs it in
// Chrome and compares every layer and logit digest with tests/reference/golden/v4.
// usage: node scripts/v4-gpu.mjs [fast,balanced,max] [--streams-only]
import { build } from 'vite'
import { createServer } from 'node:http'
import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'
import { BPE } from '../src/bpe.ts'
import { launchChrome } from './chrome.mjs'

const only=process.argv.includes('--streams-only')
const modes=(process.argv.slice(2).find(s=>!s.startsWith('--'))??'fast,balanced,max').split(',')
const [{output:[bundle]}]=await build({
  configFile:false,publicDir:false,logLevel:'error',
  build:{write:false,lib:{entry:'tests/v4-gpu-entry.ts',name:'V4GPU',formats:['iife']}},
})

const goldens={}, jobs=[], files=new Map()
for (const mode of modes) {
  const {model:golden,mixer}=JSON.parse(readFileSync(`tests/reference/golden/v4/${mode}.json`,'utf8'))
  const {modelId}=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8'))
  const tokenizer=new BPE(JSON.parse(readFileSync(`public/models/${modelId}/tokenizer.json`,'utf8')))
  const text=new TextDecoder().decode(readFileSync('.models/v4/input/alice29.txt').subarray(0,golden.source.bytes))
  const ids=tokenizer.encode(text).slice(0,golden.tokens)
  const S=golden.counts.length, T=golden.tokens
  const streams=Array.from({length:S},(_,i)=>{
    const part=ids.slice(Math.floor(i*T/S),Math.floor((i+1)*T/S)), span=golden.restart||part.length, pieces=[]
    for (let p=0;p<part.length;p+=span) pieces.push([0,...golden.prefix,...part.slice(p,Math.min(p+span,part.length)-1)])
    return pieces
  })
  assert.deepEqual(streams.map(s=>s.reduce((n,x)=>n+x.length-1-golden.prefix.length+1,0)),golden.counts)
  files.set(`/${mode}/manifest.json`,`public/models/${modelId}/manifest.json`)
  files.set(`/${mode}/model.bin`,`public/models/${modelId}/model.bin`)
  files.set(`/${mode}/rope.bin`,`.models/v4/wasm/${mode}/rope.bin`)
  files.set(`/${mode}/simd.wasm`,`.models/v4/wasm/${mode}/simd.wasm`)
  const tokens=Array.from({length:S},(_,i)=>ids.slice(Math.floor(i*T/S),Math.floor((i+1)*T/S)))
  jobs.push({mode,only,tokens,prefix:golden.prefix,expected:mixer.payloads,manifest:`/${mode}/manifest.json`,model:`/${mode}/model.bin`,rope:`/${mode}/rope.bin`,streams})
  goldens[mode]=golden
}
const page=`<!doctype html><meta charset="utf-8"><title>Squish V4 GPU</title><pre>Loading…</pre>
<script>globalThis.v4Jobs=${JSON.stringify(jobs)}</script><script src="/run.js"></script>`
const server=createServer((req,res)=>{
  const body=req.url==='/'?page:req.url==='/run.js'?bundle.code:files.has(req.url)?readFileSync(files.get(req.url)):null
  if (body===null) {res.writeHead(404).end();return}
  res.writeHead(200,{'content-type':req.url==='/'?'text/html':req.url.endsWith('.js')?'text/javascript':'application/octet-stream'})
  res.end(body)
})
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
const browser=await launchChrome(['--enable-unsafe-webgpu'])
let failures=0
try {
  const tab=await browser.newPage()
  tab.on('pageerror',e=>console.error(e))
  await tab.goto(`http://127.0.0.1:${server.address().port}/`)
  let last=''
  const result=await (async()=>{
    for (;;) {
      const r=await tab.evaluate(()=>globalThis.v4Result)
      if (r) return r
      const status=await tab.textContent('pre')
      if (status!==last) console.log(last=status)
      await new Promise(r=>setTimeout(r,2000))
    }
  })()
  if (result.error) throw new Error(result.error)
  for (const {mode,traced,together,encodeMs,decodeMs} of result.results) {
    console.log(mode,'T6 payloads and recovered tokens match',{encodeMs,decodeMs})
    if (only) continue
    const golden=goldens[mode]
    traced.forEach(({layers,logits},s)=>{
      const bad=layers.map((d,l)=>d===golden.layers[s][l]?null:l).filter(l=>l!==null)
      const ok=!bad.length&&logits===golden.logits[s]
      if (!ok) failures++
      console.log(mode,'stream',s,ok?'layers and logits match':`MISMATCH layers ${bad.join(',')||'-'} logits ${logits===golden.logits[s]}`)
    })
    together.forEach((d,s)=>{
      if (d!==golden.logits[s]) failures++
      console.log(mode,'stream',s,'in a batch of',together.length,d===golden.logits[s]?'logits match':'logits MISMATCH')
    })
  }
} finally {
  await browser.close()
  server.close()
}
if (failures) {console.error(failures,'mismatches'); process.exit(1)}
console.log('V4 WebGPU matches the selected goldens')
