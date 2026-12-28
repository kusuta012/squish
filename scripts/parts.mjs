import { writeFileSync,rmSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join } from 'node:path'
import { promisify } from 'node:util'
import { gzip,gunzipSync } from 'node:zlib'
import assert from 'node:assert/strict'

const PART=20_000_000
const digest=data=>createHash('sha256').update(data).digest('hex')
const suffix=i=>'.'+String(i).padStart(3,'0')

export async function writeParts(root,weights,size=PART) {
  const spans=[]
  for(let i=0;i*size<weights.length;i++)spans.push(weights.subarray(i*size,(i+1)*size))
  const parts=spans.map(span=>span.length),sha256=spans.map(digest)
  const packed=await Promise.all(spans.map(span=>promisify(gzip)(span,{level:9,memLevel:9})))
  packed.forEach((data,i)=>{
    assert.ok(gunzipSync(data).equals(spans[i]))
    writeFileSync(join(root,'model.bin.gz'+suffix(i)),data)
  })
  writeFileSync(join(root,'gzip.json'),JSON.stringify({file:'model.bin',size:weights.length,parts,sha256,gzip:packed.map(data=>data.length)})+'\n')
  const split=spans.length>1
  if(split){
    spans.forEach((span,i)=>writeFileSync(join(root,'model.bin'+suffix(i)),span))
    rmSync(join(root,'model.bin'),{force:true})
  }else writeFileSync(join(root,'model.bin'),weights)
  writeFileSync(join(root,'parts.json'),JSON.stringify({file:'model.bin',size:weights.length,parts:split?parts:[],sha256:split?sha256:[]})+'\n')
  return packed.reduce((n,data)=>n+data.length,0)
}
