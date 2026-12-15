import assert from 'node:assert/strict'
import {test} from 'node:test'
import {existsSync,readFileSync} from 'node:fs'
import {openModel} from '../src/wasm.ts'
import {BPE} from '../src/bpe.ts'
import {bytes,compress,crc32,restore} from '../src/codec.ts'
import {pack,unpack,choose,smallest,TOKENS4} from '../src/container.ts'
import {textHash,textBytes} from '../src/links.ts'
import {latest} from '../src/registry.ts'
import {block4,decodeBytes4,DEFAULT_BINDING,V4CapacityError} from '../src/gpu/planner.ts'
import {split4,openWasm4} from '../src/gpu/streams4.ts'
import {brotliSource} from '../src/brotli.ts'

// Version 5 files hold V4 streams. The layout tests need no model.
let seed=7
const random=n=>(seed=(Math.imul(seed,1664525)+1013904223)>>>0)%n
const fake=(mode,total,size=()=>1+random(300))=>{
  const counts=split4(mode,total)
  return {mode,crc:random(2**32),counts,registry:latest(mode).index,v4:true,
    payloads:counts.map(()=>Uint8Array.from({length:size()},()=>random(256)))}
}
const same=(a,b)=>{
  assert.deepEqual({...a,payloads:a.payloads.map(p=>[...p])},{...b,payloads:b.payloads.map(p=>[...p])})
}

test('version 5 files round-trip every stream split and text link',()=>{
  for(const mode of ['fast','balanced','max'])
    for(const total of [1,2,127,128,129,1023,1024,4096,8191,65536,500000,TOKENS4]){
      const packet=fake(mode,total)
      const file=pack(packet)
      assert.deepEqual([...file.subarray(0,4)],[83,81,5,latest(mode).index])
      same(unpack(file),packet)
      const hash=textHash(file)
      assert.ok(hash.startsWith('#5'))
      assert.deepEqual(textBytes(hash),file)
    }
})

test('version 5 header bytes are minimal',()=>{
  // Magic, flags, CRC, one-byte total, no size table for one stream.
  const packet=fake('max',100,()=>3)
  assert.equal(pack(packet).length,4+4+1+3)
  // Fast at 300 tokens has two streams: one size varint.
  assert.equal(pack(fake('fast',300,()=>200)).length,4+4+2+2+400)
})

test('version 5 rejects malformed files and packets',()=>{
  const good=pack(fake('balanced',5000))
  assert.throws(()=>unpack(Uint8Array.from(good).map((b,i)=>i===3?b|8:b)),/Unsupported Squish flags/)
  // Fast at 300 tokens: two 5-byte streams after an 11-byte header.
  const two=pack(fake('fast',300,()=>5))
  assert.equal(two.length,21)
  assert.throws(()=>unpack(two.subarray(0,16)),/Invalid or truncated/)
  assert.throws(()=>unpack(two.subarray(0,10)),/Invalid or truncated/)
  assert.throws(()=>unpack(Uint8Array.from([...two.subarray(0,10),0,...two.subarray(11)])),/Invalid or truncated/)
  assert.throws(()=>unpack(Uint8Array.of(83,81,5,4,0,0,0,0,0,1)),/Invalid or truncated/)
  // A total above 2^28.
  assert.throws(()=>unpack(Uint8Array.of(83,81,5,4,0,0,0,0,0x81,0x80,0x80,0x80,1,9)),/Invalid or truncated/)
  // The registry entry, not a mode bit, names the model.
  assert.equal(unpack(Uint8Array.from([83,81,5,1,...good.subarray(4)])).mode,'max')
  assert.throws(()=>unpack(Uint8Array.from([83,81,5,6,...good.subarray(4)])),/newer version/)
  const packet=fake('fast',1000)
  assert.throws(()=>pack({...packet,counts:packet.counts.map((n,i,a)=>n+(i===0)-(i===a.length-1))}),/Invalid/)
  assert.throws(()=>pack({...packet,payloads:[new Uint8Array(0),...packet.payloads.slice(1)]}),/Invalid/)
  assert.throws(()=>pack({...packet,registry:latest('max').index}),/Invalid/)
  assert.throws(()=>pack({...packet,matches:[{gap:0,length:24,distance:1}]}),/Invalid/)
})

const meta=JSON.parse(readFileSync('golden/fast.json'))
const read=f=>readFileSync('public/models/'+meta.modelId+'/'+f)
const models=existsSync('public/models/'+meta.modelId+'/simd.wasm')&&existsSync('public/brotli.wasm')
const skip=!models&&'needs the packed Fast model and public/brotli.wasm'
async function runtime(){
  brotliSource(async()=>readFileSync('public/brotli.wasm'))
  return {mode:'fast',tokenizer:new BPE(JSON.parse(read('tokenizer.json'))),wasm:await openModel(meta,read('simd.wasm'),read('model.bin'))}
}

test('the selector keeps version 3 on ties and takes a strictly smaller version 5',{skip},async()=>{
  const rt=await runtime()
  const text=readFileSync('benchmark/island.txt','utf8')
  const v3=await smallest(bytes(text),await compress(rt,text,()=>{}))
  assert.equal(v3[2],3)
  for(const [delta,wins] of [[0,false],[-1,true],[1,false]]){
    let restarted=0
    const v4=async({counts})=>{
      // Size the fake streams so the version 5 file is v3.length+delta.
      const header=pack({mode:'fast',crc:0,counts,registry:latest('fast').index,v4:true,
        payloads:counts.map(()=>Uint8Array.of(1))}).length-counts.length
      const total=v3.length+delta-header
      const payloads=counts.map((_,s)=>new Uint8Array(Math.floor((s+1)*total/counts.length)-Math.floor(s*total/counts.length)).fill(1))
      return {tokens:[],payloads}
    }
    const {file,skipped}=await choose({...rt,v4},text,()=>{},undefined,{restart:()=>restarted++})
    assert.equal(skipped,false)
    assert.equal(file[2],wins?5:3,'delta '+delta)
    assert.equal(file.length,v3.length+(wins?delta:0))
    assert.equal(restarted,wins?1:0)
  }
})

test('with v5Link false the link stays version 3 and the smaller version 5 file comes beside it',{skip},async()=>{
  const rt=await runtime()
  const text=readFileSync('benchmark/island.txt','utf8')
  const v3=await smallest(bytes(text),await compress(rt,text,()=>{}))
  for(const [delta,wins] of [[0,false],[-1,true]]){
    let restarted=0
    const v4=async({counts})=>{
      const header=pack({mode:'fast',crc:0,counts,registry:latest('fast').index,v4:true,
        payloads:counts.map(()=>Uint8Array.of(1))}).length-counts.length
      const total=v3.length+delta-header
      const payloads=counts.map((_,s)=>new Uint8Array(Math.floor((s+1)*total/counts.length)-Math.floor(s*total/counts.length)).fill(1))
      return {tokens:[],payloads}
    }
    const result=await choose({...rt,v4},text,()=>{},undefined,{v5Link:false,restart:()=>restarted++})
    assert.deepEqual(result.file,v3,'the link keeps version 3')
    assert.equal(restarted,0,'version 3 marks stay on screen')
    assert.equal(result.v5?.[2],wins?5:undefined,'delta '+delta)
    if(wins)assert.equal(result.v5.length,v3.length-1)
  }
})

test('low binding limit affects full files even after a passing two-lane probe',()=>{
  const limits={maxBufferSize:256*1024**2,maxStorageBufferBindingSize:128*1024**2}
  for(const [mode,total] of [['fast',2816],['balanced',17408],['max',45056]]){
    const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
    for(const decode of [true,false]){
      assert.ok(block4(meta,limits,2,decode)>0)
      assert.ok(block4(meta,limits,split4(mode,total-1).length,decode)>0)
      assert.throws(()=>block4(meta,limits,split4(mode,total).length,decode),V4CapacityError)
    }
  }
})

test('the GPU buffer need reported before sharing matches decode capacity',()=>{
  const limits={maxBufferSize:256*1024**2,maxStorageBufferBindingSize:DEFAULT_BINDING}
  for(const mode of ['fast','balanced','max']){
    const meta=JSON.parse(readFileSync('golden/'+mode+'.json'))
    for(let streams=1;streams<=48;streams++){
      let fits=true
      try{block4(meta,limits,streams,true)}catch(error){assert.ok(error instanceof V4CapacityError);fits=false}
      assert.equal(decodeBytes4(meta,streams)<=DEFAULT_BINDING,fits,mode+' '+streams)
    }
  }
})

test('only a V4 capacity error preserves the completed older winner',{skip},async()=>{
  const rt=await runtime()
  const text=readFileSync('benchmark/island.txt','utf8')
  const expected=await choose(rt,text,()=>{})
  const run=error=>choose({...rt,v4:async()=>{throw error}},text,()=>{})
  assert.deepEqual(await run(new V4CapacityError()),expected)
  await assert.rejects(run(new Error('coder mismatch')),/coder mismatch/)
})

test('the selector keeps plain files that beat version 5',{skip},async()=>{
  const rt=await runtime()
  const text='x7#Qz!9@pL'
  const v4=async({counts})=>({tokens:[],payloads:counts.map(()=>new Uint8Array(100))})
  const {file}=await choose({...rt,v4},text,()=>{})
  assert.equal(file[2],2)
  // Empty text is stored without running either model.
  const empty=await choose({...rt,v4:()=>{throw Error('ran')}},'',()=>{})
  assert.deepEqual([...empty.file.subarray(0,4)],[83,81,2,0])
})

// End to end on the real V4 WASM engine: compress, pack, unpack, restore.
const wasm4='.models/v4/wasm/fast/'
test('Fast V4 text survives a version 5 file on WASM',
  {skip:(!models||!existsSync(wasm4+'simd.wasm'))&&'needs python scripts/build-wasm.py --v4 .models/v4/wasm'},async()=>{
  const rt=await runtime()
  const run=await openWasm4(JSON.parse(read('manifest.json')),readFileSync(wasm4+'simd.wasm'),read('model.bin'),readFileSync(wasm4+'rope.bin'))
  const host={...rt,v4:async request=>run(request)}
  const text=readFileSync('benchmark/island.txt','utf8')
  const shown=[]
  const {file}=await choose(host,text,marks=>shown.push(...marks),undefined,{restart:()=>{shown.length=0}})
  assert.equal(file[2],5,'V4 should beat V3 on prose')
  const packet=unpack(file)
  assert.equal(packet.counts.length,split4('fast',rt.tokenizer.encode(text).length).length)
  assert.equal(packet.crc,crc32(bytes(text)))
  const restored=[]
  assert.equal(await restore(host,packet,marks=>restored.push(...marks)),text)
  assert.deepEqual(restored,shown)
  assert.deepEqual(shown.map(m=>m.id),rt.tokenizer.encode(text))
  // A damaged stream fails the checksum or the canonical-payload check.
  const damaged=Uint8Array.from(file)
  damaged[damaged.length-2]^=1
  await assert.rejects(restore(host,unpack(damaged),()=>{}))
})
