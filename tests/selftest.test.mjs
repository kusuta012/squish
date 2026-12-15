import assert from 'node:assert/strict'
import { test } from 'node:test'
import { readFileSync } from 'node:fs'
import { registerHooks } from 'node:module'

// Load Vite raw shader imports without emulating a GPU.
const hooks=registerHooks({
  load(url,context,next) {
    if (url.endsWith('.wgsl?raw')) return {
      format:'module', shortCircuit:true, source:'export default '+JSON.stringify(readFileSync(new URL(url),'utf8')),
    }
    return next(url,context)
  },
})
const {selectBackend}=await import('../src/gpu/selftest.ts')
hooks.deregister()

for (const mode of ['fast','max','balanced']) {
  const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
  const load=async name=>readFileSync('public/models/'+meta.modelId+'/'+name)
  test(`${mode} verifies WASM fingerprint when WebGPU is unavailable`,async()=>{
    const result=await selectBackend(meta,load)
    assert.equal(result.hash,meta.fingerprint)
    assert.equal(result.backend,'WASM')
    assert.match(result.notice,/WebGPU/)
    assert.ok(result.ms>0)
  })
  test(`${mode} fails closed on fingerprint or model checksum mismatch`,async()=>{
    await assert.rejects(selectBackend({...meta,fingerprint:'wrong'},load),/WASM frequency fingerprint mismatch/)
    await assert.rejects(selectBackend({...meta,modelSha256:'wrong'},load),/checksum mismatch/)
  })
}
