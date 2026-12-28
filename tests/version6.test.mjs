import assert from 'node:assert/strict'
import {test} from 'node:test'
import {existsSync,readFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {openModel} from '../src/wasm.ts'
import {openWasm5} from '../src/wasm5.ts'
import {BPE} from '../src/bpe.ts'
import {bytes,compress,crc32,restore} from '../src/codec.ts'
import {compress5} from '../src/codec5.ts'
import {pack,unpack,choose,smallest} from '../src/container.ts'
import {textHash,textBytes} from '../src/links.ts'
import {latest} from '../src/registry.ts'
import {runner5,split5,TOKENS5} from '../src/streams5.ts'
import {openV5,check5,samples} from '../src/v5.ts'
import {Capacity5Error} from '../src/gpu5/capacity.ts'
import {brotliSource} from '../src/brotli.ts'
import pins from '../golden/v5.json' with {type:'json'}

let seed=7
const random=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n
const fake=(mode,total,size=1+random(300))=>({mode,crc:random(2**32),counts:split5(mode,total),registry:latest(mode).index,v5:true,
  payloads:[Uint8Array.from({length:size},()=>random(256))]})
const plain=packet=>({...packet,payloads:packet.payloads.map(p=>[...p])})
const modes=['fast','balanced','max']

test('lanes differ by at most one token and follow the text length',()=>{
  for(const [mode,d,most] of [['fast',5,32],['balanced',8,16],['max',10,16]]){
    const from=S=>(16+d*S)**2
    for(const total of [1,2,from(2)-1,from(2),from(3)-1,from(3),from(3)+1,from(7)+5,from(most)-1,from(most),from(99)+3,TOKENS5]){
      const counts=split5(mode,total), lanes=counts.length
      assert.ok(lanes<=most)
      assert.ok(lanes===1||from(lanes)<=total)
      assert.ok(lanes===most||from(lanes+1)>total)
      assert.equal(counts.reduce((a,b)=>a+b,0),total)
      assert.ok(Math.max(...counts)-Math.min(...counts)<=1)
    }
    for(const total of [0,-1,1.5,TOKENS5+1,NaN])assert.throws(()=>split5(mode,total),RangeError)
  }
})

test('the measurements cut lanes as the app does',()=>{
  const totals=Array.from({length:1300},(_,i)=>[64*i+63,64*i+64]).flat()
  const cases=modes.flatMap(mode=>totals.map(total=>[mode,total]))
  const script='import sys,json\nfrom benchmark.v5.native import split\nprint(json.dumps([split(*c) for c in json.load(sys.stdin)]))'
  const python=spawnSync(process.env.PYTHON||'python',['-c',script],{input:JSON.stringify(cases),encoding:'utf8',maxBuffer:2**24})
  assert.equal(python.status,0,python.stderr)
  assert.deepEqual(JSON.parse(python.stdout),cases.map(c=>split5(...c)))
})

test('version 6 files and their links round-trip',()=>{
  for(const mode of modes)for(const total of [1,2,127,128,8191,8192,500000,TOKENS5]){
    const packet=fake(mode,total,Math.max(3,total>>10)), file=pack(packet)
    assert.deepEqual([...file.subarray(0,3)],[83,81,0x60|latest(mode).index])
    assert.deepEqual(plain(unpack(file)),plain(packet))
    const hash=textHash(file)
    assert.match(hash,{fast:/^#f/,balanced:/^#n/,max:/^#m/}[mode])
    assert.deepEqual(textBytes(hash),file)
  }
})

test('the version 6 header takes eight bytes for a short text',()=>{
  assert.equal(pack(fake('max',100,3)).length,3+4+1+3)
  assert.equal(pack(fake('fast',5000,400)).length,3+4+2+400)
})

test('version 6 rejects malformed files and packets',()=>{
  const packet=fake('balanced',5000), good=pack(packet)
  for(let n=2;n<=9;n++)assert.throws(()=>unpack(good.subarray(0,n)),/Invalid or truncated/,n+' bytes')
  assert.throws(()=>unpack(Uint8Array.of(83,81,0x64,0,0,0,0,0,1)),/Invalid or truncated/)
  assert.throws(()=>unpack(Uint8Array.of(83,81,0x64,0,0,0,0,0x81,0x80,0x80,0x80,1,9)),/Invalid or truncated/)
  const claim=total=>unpack(Uint8Array.of(83,81,0x64,0,0,0,0,total&127|128,total>>7&127|128,total>>14,9))
  assert.equal(claim(2048*65).counts.reduce((a,b)=>a+b),2048*65)
  assert.throws(()=>claim(2048*65+1),/Invalid or truncated/)
  assert.throws(()=>unpack(Uint8Array.of(83,81,0x66,...good.subarray(3))),/newer version/)
  assert.throws(()=>unpack(Uint8Array.of(83,81,0x67,0,...good.subarray(3))),/newer version/)
  assert.throws(()=>unpack(Uint8Array.of(83,81,0x68,...good.subarray(3))))
  const [first,...rest]=packet.counts
  for(const wrong of [{counts:[first+1,...rest]},{counts:[5000]},{payloads:[new Uint8Array(0)]},{payloads:[...packet.payloads,...packet.payloads]},
    {registry:latest('max').index},{registry:undefined},{matches:[{gap:0,length:24,distance:1}]}])
    assert.throws(()=>pack({...packet,...wrong}),/Invalid/)
})

const dir=mode=>'public/models/'+JSON.parse(readFileSync(`golden/${mode}.json`)).modelId+'/'
const read=mode=>async name=>new Uint8Array(readFileSync(dir(mode)+name))
const models=modes.every(mode=>existsSync(dir(mode)+'v5.wasm'))&&existsSync('public/brotli.wasm')
const skip=!models&&'needs public/models (scripts/build-wasm.py) and public/brotli.wasm'
const meta=mode=>JSON.parse(readFileSync(`golden/${mode}.json`))
const engine=mode=>{
  const run=openWasm5(new WebAssembly.Module(readFileSync(dir(mode)+'v5.wasm')),readFileSync(dir(mode)+'model.bin'),readFileSync(dir(mode)+'v5.bin'))
  return async job=>run(job)
}
async function runtime(){
  brotliSource(async()=>readFileSync('public/brotli.wasm'))
  const bytes=name=>readFileSync(dir('fast')+name)
  return {mode:'fast',tokenizer:new BPE(JSON.parse(bytes('tokenizer.json'))),wasm:await openModel(meta('fast'),bytes('simd.wasm'),bytes('model.bin'))}
}
const island=readFileSync('benchmark/island.txt','utf8')

test('V5 beats version 3, and its file restores the text and the marks',{skip},async()=>{
  const rt={...await runtime(),v5:runner5(meta('fast').vocab,engine('fast'))}
  const shown=[], v3=await smallest(bytes(island),await compress(rt,island,()=>{}))
  const {file}=await choose(rt,island,marks=>shown.push(...marks),undefined,{restart:()=>{shown.length=0}})
  assert.equal(file[2],0x62)
  assert.ok(file.length<v3.length,file.length+' against '+v3.length)
  const packet=unpack(file), restored=[]
  assert.equal(packet.crc,crc32(bytes(island)))
  let last=0
  assert.equal(await restore(rt,packet,marks=>restored.push(...marks),n=>{assert.ok(n>=last);last=n}),island)
  assert.deepEqual(restored,shown)
  assert.deepEqual(shown.map(m=>m.id),rt.tokenizer.encode(island))
  const at=file.length-packet.payloads[0].length
  for(const i of [at,at+40,file.length-1]){
    const damaged=Uint8Array.from(file)
    damaged[i]^=1
    await assert.rejects(restore(rt,unpack(damaged),()=>{}),undefined,'byte '+i)
  }
  await assert.rejects(restore(rt,unpack(file.subarray(0,-1)),()=>{}))
  await assert.rejects(restore(rt,unpack(Uint8Array.of(...file,0)),()=>{}),/Noncanonical/)
  await assert.rejects(restore({...rt,v5:undefined},packet,()=>{}),/unavailable/)
})

test('texts in several lanes and every kind of character survive',{skip},async()=>{
  const rt={...await runtime(),v5:runner5(meta('fast').vocab,engine('fast'))}
  for(const [text,lanes] of [['A',1],['\ufeffNo rain. 🍋\r\n水\u0004',1],[(island+"\n").repeat(9),12]]){
    const {packet}=await compress5(rt,text), file=pack(packet)
    assert.equal(packet.counts.length,lanes)
    assert.equal(await restore(rt,unpack(file),()=>{}),text)
  }
})

const sized=(v3,delta)=>async({counts})=>{
  const header=pack({...fake('fast',1),counts,payloads:[Uint8Array.of(1)]}).length-1
  return {tokens:[],payload:new Uint8Array(v3.length+delta-header).fill(1)}
}
test('the selector keeps version 3 on ties and takes a strictly smaller version 6',{skip},async()=>{
  const rt=await runtime(), v3=await smallest(bytes(island),await compress(rt,island,()=>{}))
  assert.equal(v3[2],3)
  for(const [delta,wins] of [[0,false],[-1,true],[1,false]]){
    let restarted=0
    const {file,skipped}=await choose({...rt,v5:sized(v3,delta)},island,()=>{},undefined,{restart:()=>restarted++})
    assert.equal(skipped,false)
    assert.equal(file[2],wins?0x62:3,'delta '+delta)
    assert.equal(file.length,v3.length+(wins?delta:0))
    assert.equal(restarted,wins?1:0)
  }
})

test('with v5Link false the link stays version 3 and the smaller version 6 file comes beside it',{skip},async()=>{
  const rt=await runtime(), v3=await smallest(bytes(island),await compress(rt,island,()=>{}))
  for(const [delta,wins] of [[0,false],[-1,true]]){
    let restarted=0
    const result=await choose({...rt,v5:sized(v3,delta)},island,()=>{},undefined,{v5Link:false,restart:()=>restarted++})
    assert.deepEqual(result.file,v3,'the link keeps version 3')
    assert.equal(restarted,0,'version 3 marks stay on screen')
    assert.equal(result.v5?.[2],wins?0x62:undefined,'delta '+delta)
    if(wins)assert.equal(result.v5.length,v3.length-1)
  }
})

test('only a capacity error preserves the completed older winner',{skip},async()=>{
  const rt=await runtime(), expected=await choose(rt,island,()=>{})
  const run=error=>choose({...rt,v5:async()=>{throw error}},island,()=>{})
  assert.deepEqual(await run(new Capacity5Error()),expected)
  await assert.rejects(run(new Error('coder mismatch')),/coder mismatch/)
})

test('the selector keeps plain files that beat version 6',{skip},async()=>{
  const rt=await runtime(), v5=async()=>({tokens:[],payload:new Uint8Array(100)})
  assert.equal((await choose({...rt,v5},'x7#Qz!9@pL',()=>{})).file[2],2)
  // Empty text is stored without running either model.
  const empty=await choose({...rt,v5:()=>{throw Error('ran')}},'',()=>{})
  assert.deepEqual([...empty.file.subarray(0,4)],[83,81,2,0])
})

test('the runner refuses wrong requests and engines that lose their place',async()=>{
  const good=async({tokens,onToken})=>tokens[0].forEach(t=>onToken(0,t,t*1000,t*1000+1000))
  const ask=(request,run=good)=>runner5(100,run)({counts:[3],prefix:[0],tokens:[[5,6,7]],...request})
  assert.deepEqual((await ask({})).tokens,[[5,6,7]])
  for(const wrong of [{counts:[]},{counts:[0]},{counts:[3,5],tokens:[[1,2,3],[1,2,3,4,5]]},{counts:[2]},{tokens:[[5,6,100]]},{tokens:[[5,6,-1]]},
    {prefix:[100]},{prefix:Array(33).fill(0)},{tokens:undefined,payload:new Uint8Array(0)}])
    await assert.rejects(ask(wrong),RangeError)
  await assert.rejects(ask({},async({onToken})=>onToken(0,9,0,1000)),/synchronization/)
  await assert.rejects(ask({},async({onToken})=>onToken(0,5,0,1000)),/Incomplete/)
})

const opened=mode=>{
  const state={closed:0}
  return Object.assign(state,{open:async()=>({run:engine(mode),close(){state.closed++}})})
}
test('V5 opens on WebGPU, and on the CPU when WebGPU is missing or wrong',{skip},async()=>{
  const base={mode:'fast',meta:meta('fast'),read:read('fast')}, warn=console.warn
  const gpu=opened('fast'), cpu=opened('fast')
  const first=await openV5({...base,openGPU:gpu.open,openCPU:()=>assert.fail()})
  assert.equal(first.backend,'WebGPU')
  first.close()
  assert.equal(gpu.closed,1)
  const second=await openV5({...base,openCPU:cpu.open})
  assert.equal(second.backend,'CPU')
  assert.ok(second.stepMs>0)
  assert.equal(cpu.closed,0)
  console.warn=()=>{}
  try{
    const wrong=opened('balanced')
    assert.equal((await openV5({...base,openGPU:wrong.open,openCPU:cpu.open})).backend,'CPU')
    assert.equal(wrong.closed,1)
    assert.equal((await openV5({...base,openGPU:async()=>{throw Error('lost')},openCPU:cpu.open})).backend,'CPU')
    await assert.rejects(openV5({...base,openGPU:wrong.open,openCPU:wrong.open}),/self-test/)
  }finally{console.warn=warn}
  await assert.rejects(openV5({...base,read:async name=>name==='v5.bin'?new Uint8Array(8):read('fast')(name),openCPU:()=>assert.fail()}),/checksum/)
})

test('a failed download while the GPU opens is one error, not also an unhandled one',{skip},async()=>{
  const late=async(weights,tables)=>{
    await new Promise(resolve=>setTimeout(resolve,20))
    await tables
  }
  const lost=async name=>{ if(name==='v5.bin')throw Error('offline'); return read('fast')(name) }
  await assert.rejects(openV5({mode:'fast',meta:meta('fast'),read:lost,openGPU:late,openCPU:()=>assert.fail()}),/offline/)
})

test('the self-test runs again on request, and only a wrong GPU gives way to the CPU',{skip},async()=>{
  let wrong=false, loads=0
  const counted=async name=>{ if(name==='model.bin')loads++; return read('fast')(name) }
  const openGPU=async()=>({run:job=>engine(wrong?'balanced':'fast')(job),close(){}})
  const first=await openV5({mode:'fast',meta:meta('fast'),read:counted,openGPU,openCPU:opened('fast').open,writing:false})
  assert.equal(first.tested,false)
  for(let i=0;i<2;i++){
    first.tested=false
    assert.equal(await first.test(),first)
    assert.equal(first.tested,true)
  }
  assert.equal(loads,1)
  wrong=true
  const warn=console.warn
  console.warn=()=>{}
  try{
    const next=await first.test()
    assert.deepEqual([next.backend,next.tested,first.closed],['CPU',true,true])
  }finally{console.warn=warn}
  assert.equal(loads,2,'no copy of the weights is kept for the CPU engine')
})

for(const mode of modes)test(mode+' V5 on the CPU reproduces its pinned self-test',{skip},async()=>{
  const {ids,vocab}=meta(mode), [short]=samples(ids)
  assert.equal((await check5(mode,short,runner5(vocab,engine(mode)))).check,pins[mode].short)
})
