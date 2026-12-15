import { verifyRoundTrip } from '../src/local.ts'
import max from '../golden/max.json'
import fast from '../golden/fast.json'
import balanced from '../golden/balanced.json'

const globals = globalThis as typeof globalThis & {
  assets: Record<string,string[]>, buildId: string
}
const output = document.querySelector('pre')!
const prompt = 'Clouds 🌥\r\ne\u0301\x04\u{40000}'

async function run() {
  const results = []
  for (const meta of [fast,max,balanced]) {
    const result = await verifyRoundTrip(meta, async name => {
      const parts = globals.assets[meta.mode+'/'+name]!
      const data = new Uint8Array(parts.reduce((n,s)=>n+atob(s).length,0))
      let index=0
      for (const part of parts) {
        const s=atob(part)
        for (let i=0; i<s.length; i++) data[index++] = s.charCodeAt(i)
      }
      return data
    },prompt)
    results.push(result)
    output.textContent = JSON.stringify(results,null,2)
  }
  const report = {buildId:globals.buildId, browser:navigator.userAgent, results}
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'}))
  link.download = 'squish-'+globals.buildId+'.json'
  link.textContent = 'Save browser test report'
  document.body.append(link)
  output.dataset.passed = globals.buildId
  document.title = 'Squish WASM passed'
}
run().catch(error=>{output.textContent=String(error);document.title='Squish WASM failed'})
