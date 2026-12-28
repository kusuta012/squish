import {build} from 'vite'
import {createServer} from 'node:http'
import {existsSync,mkdirSync,readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {BPE} from '../src/bpe.ts'
import {crc32} from '../src/codec.ts'
import {pack,unpack} from '../src/container.ts'
import {split4} from '../src/gpu/streams4.ts'
import {split5} from '../src/streams5.ts'
import {latest} from '../src/registry.ts'
import {launchChrome} from './chrome.mjs'

const args=process.argv.slice(2), has=flag=>args.includes(flag), [modes='fast,balanced,max',files]=args.filter(a=>!a.startsWith('--'))
const names=(files??(has('--short')?'story-500.txt=island.txt:500,story.txt=island.txt,wiki-10k.txt=wiki-2026.txt:10240,py-10k.txt=py315.rst:10240,wiki-30k.txt=wiki-2026.txt:30720,py-30k.txt=py315.rst:30720':
  'alice29.txt,wiki-2026.txt,fr-2026.txt,py315.rst')).split(',')
function input(spec){
  const [name,source=name]=spec.split('='), [file,limit]=source.split(':')
  let data=readFileSync(file==='island.txt'?'benchmark/island.txt':'.models/v4/input/'+file).subarray(0,limit?+limit:undefined)
  while(limit&&data.length&&data.toString('utf8').endsWith('\ufffd'))data=data.subarray(0,-1)
  return {name,data,text:new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(data)}
}
const out='.models/v5/files/', dirs={}
mkdirSync(out,{recursive:true})
const built=await build({configFile:false,publicDir:false,logLevel:'error',base:'./',
  build:{write:false,rolldownOptions:{input:'tests/v5-files-entry.ts',output:{entryFileNames:'run.js',assetFileNames:'assets/[name]-[hash][extname]'}}}})
const outputs=Object.fromEntries((Array.isArray(built)?built:[built]).flatMap(b=>b.output).map(o=>['/'+o.fileName,o.type==='chunk'?o.code:o.source]))
const server=createServer((req,res)=>{
  const [,mode,name]=req.url.split('/'), file=dirs[mode]&&dirs[mode]+name
  const body=req.url==='/'?'<!doctype html><title>Squish V5 files</title><script type="module" src="/run.js"></script>':outputs[req.url]??(file&&existsSync(file)?readFileSync(file):undefined)
  res.writeHead(body===undefined?404:200,{'cross-origin-opener-policy':'same-origin','cross-origin-embedder-policy':'require-corp',
    'content-type':req.url==='/'?'text/html':req.url.endsWith('.js')?'text/javascript':'application/octet-stream'}).end(body)
})
await new Promise(resolve=>server.listen(0,'127.0.0.1',resolve))
const browser=await launchChrome(['--enable-unsafe-webgpu','--use-angle=metal','--ignore-gpu-blocklist'])
try{
  const page=await browser.newPage()
  page.setDefaultTimeout(0)
  page.on('pageerror',e=>console.error(e))
  await page.goto(`http://127.0.0.1:${server.address().port}/`)
  await page.waitForFunction(()=>globalThis.measure)
  for(const mode of modes.split(',')){
    const dir=dirs[mode]=`public/models/${JSON.parse(readFileSync(`golden/${mode}.json`,'utf8')).modelId}/`, {index,prefix}=latest(mode)
    const tokenizer=new BPE(JSON.parse(readFileSync(dir+'tokenizer.json','utf8')))
    for(const engine of has('--cpu')?['CPU']:has('--v4')?['V5','V4']:['V5'])for(const {name,data,text} of names.map(input)){
      const ids=tokenizer.encode(text), counts=(engine==='V4'?split4:split5)(mode,ids.length), tokens=[]
      for(let s=0,at=0;s<counts.length;at+=counts[s++])tokens.push(ids.slice(at,at+counts[s]))
      const {payloads,encodeMs,decodeMs}=await page.evaluate(job=>globalThis.measure(job),{mode,engine,prefix,tokens,repeat:has('--short')?3:1})
      const packet={mode,crc:crc32(data),counts,registry:index,[engine==='V4'?'v4':'v5']:true,payloads:payloads.map(p=>new Uint8Array(Buffer.from(p,'base64')))}
      const file=pack(packet), read=unpack(file)
      assert.deepEqual([read.counts,read.crc,read.payloads.map(p=>[...p])],[counts,packet.crc,packet.payloads.map(p=>[...p])])
      assert.equal(tokenizer.decode(tokens.flat()),text)
      const row={engine,mode,file:name,bytes:data.length,tokens:ids.length,lanes:counts.length,fileBytes:file.length,
        sha256:createHash('sha256').update(file).digest('hex'),encodeMs,decodeMs:[...decodeMs].sort((a,b)=>a-b)[decodeMs.length>>1],chrome:browser.version()}
      const to=`${out}${engine}-${mode}-${name}.json`, before=existsSync(to)?JSON.parse(readFileSync(to,'utf8')):{}
      if(before.sha256===row.sha256)for(const k of ['encodeMs','decodeMs'])row[k]=Math.min(row[k],before[k])
      writeFileSync(to,JSON.stringify(row,null,1)+'\n')
      console.log(engine,mode,name,ids.length,'tokens',counts.length,'lanes',file.length,'B, encode',(encodeMs/1000).toFixed(2),'s, decode',(row.decodeMs/1000).toFixed(2),'s')
    }
  }
}finally{await browser.close();server.close()}
