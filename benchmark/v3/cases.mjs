import {createHash} from 'node:crypto'
import {readFileSync,readdirSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'

const root=fileURLToPath(new URL('./',import.meta.url))
export const digest=data=>createHash('sha256').update(data).digest('hex')
export const native=(args,input)=>execFileSync(process.env.PYTHON||'python3',[root+'native.py',...args],{input})

export function cases(){
  function single(name,data){
    return {name,data,size:data.length,files:[]}
  }
  const files=readdirSync(root+'folder',{recursive:true,withFileTypes:true})
    .filter(entry=>entry.isFile()).map(entry=>{
      const path=entry.parentPath.slice((root+'folder').length).replace(/^\//,'')
      return (path?path+'/':'')+entry.name
    }).sort().map(path=>{
      const data=readFileSync(root+'folder/'+path)
      return {path,size:data.length,sha256:digest(data)}
    })
  return [
    single('short',Buffer.from('Meet me at the pier.')),
    single('prose',readFileSync(root+'../island.txt')),
    single('night-train',readFileSync(root+'../../public/examples/night-train.txt')),
    single('tide-pool',readFileSync(root+'../../public/examples/tide-pool.txt')),
    single('paragraph-x4',Buffer.from((readFileSync(root+'../island.txt','utf8').split('\n\n')[0]+'\n\n').repeat(4))),
    single('csv',readFileSync(root+'folder/observations/east.csv')),
    single('code',readFileSync(root+'folder/src/tides.js')),
    single('json',readFileSync(root+'folder/src/tides.json')),
    single('multilingual',readFileSync(root+'folder/harbour.txt')),
    single('repeated',Buffer.from('Incoming tide. Outgoing tide.\n'.repeat(128))),
    {name:'folder',files,data:native(['tar']),size:files.reduce((s,f)=>s+f.size,0)},
  ]
}

// V3-2.5 acceptance inputs, outside the frozen manifest. The V3-0 folder
// is the third acceptance input.
export function longRangeCases(){
  const paragraph=readFileSync(root+'longrange/paragraph.txt')
  return [
    {name:'paragraph150-x4',data:Buffer.concat([paragraph,paragraph,paragraph,paragraph]),size:4*paragraph.length,files:[]},
    {name:'notes',data:readFileSync(root+'longrange/notes.md'),size:readFileSync(root+'longrange/notes.md').length,files:[]},
  ]
}

export function summary(size,bytes,encodeMs,decodeMs){
  const median=times=>{
    assert.ok(times.length>0&&times.length%2===1&&times.every(t=>Number.isFinite(t)&&t>0))
    return times.toSorted((a,b)=>a-b)[times.length>>1]
  }
  assert.ok(size>0&&bytes>0)
  return {ratio:size/bytes,bpb:8*bytes/size,encodeKBps:size/median(encodeMs),decodeKBps:size/median(decodeMs)}
}
