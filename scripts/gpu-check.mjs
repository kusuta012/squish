import { build } from 'vite'
import { createHash } from 'node:crypto'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { join,resolve } from 'node:path'
import { gunzipSync } from 'node:zlib'
import assert from 'node:assert/strict'

const output=resolve('.models/gpu')
mkdirSync(output,{recursive:true})
const [{output:[bundle]}]=await build({
  configFile:false,publicDir:false,logLevel:'error',
  build:{write:false,lib:{entry:'tests/gpu-entry.ts',name:'GPUCheck',formats:['iife']}},
})
const hash=createHash('sha256').update(bundle.code)
const files=[]
const models=[]
for (const mode of ['fast','max','balanced']) {
  const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
  models.push(meta)
  for (const name of ['model.bin','engine.wasm','tokenizer.json','manifest.json','layers.bin']) {
    const data=name==='layers.bin'?gunzipSync(readFileSync('golden/'+mode+'.layers.gz')):
      readFileSync(join('public/models',meta.modelId,name))
    hash.update(data)
    const chunks=[]
    for(let i=0;i<data.length;i+=3<<20) chunks.push(data.subarray(i,i+(3<<20)).toString('base64'))
    const file=mode+'-'+name+'.js'
    files.push(file)
    writeFileSync(join(output,file),`assets['${mode}/${name}']=${JSON.stringify(chunks)}`)
  }
}
const id=hash.digest('hex').slice(0,16)
writeFileSync(join(output,'run.js'),bundle.code)
const html=join(output,'index.html')
writeFileSync(html,`<!doctype html><meta charset="utf-8"><title>Squish GPU · Testing</title>
<style>body{margin:3rem;background:#171719;color:white;font:18px system-ui}a{color:aquamarine}pre{white-space:pre-wrap}</style>
<h1>Squish WebGPU</h1>
<p>Checks every model and measures compression and decoding. The local report downloads when the run finishes.</p>
<a hidden>Save report again</a><pre>Loading…</pre>
<script>globalThis.assets={};globalThis.buildId='${id}'</script>
${[...files,'run.js'].map(s=>'<script src="'+s+'"></script>').join('\n')}`)
console.log('GPU fixture',id,html)
if (process.argv.includes('--verify')) {
  const path=process.env.SQUISH_BROWSER_REPORTS
    ?join(process.env.SQUISH_BROWSER_REPORTS,`squish-gpu-${id}.json`):'benchmark/v3/r3-gpu.json'
  const report=JSON.parse(readFileSync(path))
  assert.equal(report.buildId,id)
  assert.equal(report.error,'')
  assert.equal(report.results.length,3)
  const warm=Object.values(JSON.parse(readFileSync('golden/warm.json')))
  const longrange=JSON.parse(readFileSync('golden/longrange.json'))
  report.results.forEach(({mode,fingerprint,mixedHash,warmHashes,longRange,timings},i)=>{
    const primed=warm.find(v=>v.mode===mode)
    assert.equal(longRange,longrange[mode].sha256)
    assert.deepEqual(warmHashes,[primed.plain.fingerprint,primed.mixed.fingerprint])
    assert.equal(mode,models[i].mode)
    assert.equal(fingerprint,models[i].fingerprint)
    assert.equal(mixedHash,JSON.parse(readFileSync("golden/match.json"))[mode].fingerprint)
    assert.equal(timings.length,5)
    const schedules=[[256,1,16],[256,4,2],[256,4,16],[128,6,16],[512,2,16]]
    assert.deepEqual(timings.map(t=>[t.size,t.streams,t.steps]),schedules)
    assert.ok(timings[2].decodeMs<timings[0].decodeMs,'D1 must improve decode speed')
    assert.ok(timings[2].submits<timings[1].submits,'D2 must reduce submissions')
    assert.equal(timings[0].bytes,timings[1].bytes)
    assert.equal(timings[1].bytes,timings[2].bytes)
    for (const t of timings) {
      assert.equal(t.counts.reduce((a,b)=>a+b,0),mode==='max'?701:702)
      assert.equal(t.bpb,t.bytes*8/3000)
      assert.equal(t.chunkLoss,t.bytes/{fast:442,balanced:359,max:299}[mode]-1)
      assert.ok(t.encodeMs>0 && t.decodeMs>0 && t.bytes>0 && t.submits>0)
      assert.ok(t.counts.every(n=>n>0&&n<=t.size))
    }
    console.table(timings)
  })
}
