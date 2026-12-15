import vectors from '../golden/match.json'
import warm from '../golden/warm.json'
import longrange from '../golden/longrange.json'
import { compress, restore, type Packet } from '../src/codec.ts'
import { pack, unpack } from '../src/container.ts'
import type { Runtime } from '../src/runtime.ts'
// Browser acceptance. Independent WASM rows, plus the frozen Python tensors.
import { openGPU, type Manifest } from '../src/gpu/engine.ts'
import { openModel, sha256 } from '../src/wasm.ts'
import { measure } from './gpu-benchmark.ts'
import { checkWide } from './wide.ts'
import { BPE } from '../src/bpe.ts'
import { encode } from '../src/coder.ts'
import type { AssetReader } from '../src/local.ts'

function same(actual: ArrayLike<number>, expected: ArrayLike<number>, where: string) {
  if (actual.length !== expected.length) throw new Error(where+' length mismatch')
  for (let i=0; i<actual.length; i++) {
    if (actual[i] !== expected[i]) throw new Error(
      `${where} at index ${i}: GPU ${actual[i]} expected ${expected[i]}`)
  }
}

export async function gpuCheck(meta: Manifest, read: AssetReader, status: (s:string)=>void) {
  const weights = await read('model.bin')
  const wasm = await openModel(meta, await read('engine.wasm'),weights)
  const tokenizer = new BPE(JSON.parse(new TextDecoder().decode(await read('tokenizer.json'))))
  const gpu = await openGPU(meta,weights)
  const ids = meta.ids
  const input = [0,...ids.slice(0,-1)]
  const reference = (tokens: number[]) => tokens.map((token,i)=>wasm.step(token,i).slice())
  try {
    status('Checking extended integer math')
    await checkWide(gpu.device)
    status('Comparing layer outputs')
    const result = await gpu.score([input],input.length,true)
    const golden = new Int32Array((await read('layers.bin')).buffer)
    same(result.layers,golden,'Python layer trace')
    const rows = result.rows[0]!
    const flat = Uint32Array.from(rows.flatMap(row=>Array.from(row)))
    const fingerprint = await sha256(new Uint8Array(flat.buffer))
    if (fingerprint !== meta.fingerprint) throw new Error('Python fingerprint mismatch')
    const window=(meta as Manifest&{window?:{ids:number[],fingerprint:string}}).window
    if (window) {
      // Balanced sliding layers: positions past 64 drop the oldest keys.
      status('Comparing rows past the sliding window')
      const long=[0,...window.ids]
      const scored=(await gpu.score([long],64)).rows[0]!
      const all=new Uint32Array(scored.length*meta.vocab)
      scored.forEach((row,i)=>all.set(row,i*meta.vocab))
      if (await sha256(new Uint8Array(all.buffer))!==window.fingerprint) throw new Error('Window fingerprint mismatch')
    }
    const compressed = encode(ids,rows)
    same(wasm.decode(compressed,ids.length),ids,'GPU → WASM')
    const packed = wasm.encode(ids)
    same(compressed, packed, 'arithmetic payload')
    const decoded=await gpu.decode([packed],[ids.length],16,(tokens,freq)=>{
      same(freq[0]!,tokens[0]!.map((id,i)=>rows[i]![id]!),'display frequencies')
    })
    same(decoded.tokens[0]!,ids,'WASM → GPU')

    // Check both ends of the CDF and a short final tile. Run the
    // portable head too on hardware that can select the subgroup path.
    const edges=[0,meta.vocab-1,255,256,meta.vocab-2,1]
    const ends=wasm.encode(edges)
    const checkEndpoints=async(engine:typeof gpu)=>{
      const test=await engine.decode(Array(5).fill(ends),Array(5).fill(edges.length),16,undefined,false)
      for(const row of test.tokens)same(row,edges,'CDF first and last symbols')
    }
    await checkEndpoints(gpu)
    if(gpu.groups){
      const portable=await openGPU(meta,weights,{subgroups:false})
      try{
        const scored=(await portable.score([input],input.length)).rows[0]!
        scored.forEach((row,i)=>same(row,rows[i]!,'portable projection'))
        await checkEndpoints(portable)
      }finally{portable.close()}
    }

    let seed = 516
    const next = (max: number) => {
      seed = (Math.imul(seed,1664525)+1013904223)>>>0
      return seed%max
    }
    const alphabet = [...'Rain! blue 🫧 月\n⅓ 42']
    const stream = () => [0,...tokenizer.encode(Array.from({length:28},
      ()=>alphabet[next(alphabet.length)]!).join('')).slice(0,16)]
    for (let trial=0; trial<2; trial++) {
      const prompt = stream()
      const expected = reference(prompt)
      for (const width of [1,...Array.from({length:15},(_,i)=>2+i),prompt.length]) {
        status(`Position invariance, block width ${width}`)
        const block = await gpu.score([prompt],width)
        block.rows[0]!.forEach((row,i)=>same(row,expected[i]!,`block ${width}, token ${i}`))
      }
      for (const n of [1,8,32]) {
        status(`Position invariance, ${n} other streams`)
        const streams = Array.from({length:n},stream)
        const target = next(n+1)
        streams.splice(target,0,prompt)
        const batched = await gpu.score(streams,prompt.length)
        batched.rows[target]!.forEach((row,i)=>same(row,expected[i]!,`batch ${n}, token ${i}`))
      }
    }
    status('Checking R1 mixed frequency rows and arithmetic streams')
    const vector=vectors[meta.mode as keyof typeof vectors]
    const history=[0,...vector.ids.slice(0,-1)]
    const expected=history.map((id,i)=>wasm.step(id,i,true).slice())
    const verified=await gpu.score([history],history.length,false,true)
    const mixedRows=verified.rows[0]!
    const buffer=new Uint32Array(history.length*meta.vocab)
    mixedRows.forEach((row,i)=>buffer.set(row,i*meta.vocab))
    const mixedHash=await sha256(new Uint8Array(buffer.buffer))
    if(mixedHash!==vector.fingerprint)throw Error('R1 Python fingerprint mismatch')
    const payload=encode(vector.ids,mixedRows)
    same(payload,wasm.encode(vector.ids,undefined,true),'R1 GPU → WASM payload')
    same(wasm.decode(payload,history.length,undefined,true),vector.ids,'R1 GPU → WASM decode')
    for(const width of [1,...Array.from({length:15},(_,i)=>2+i),history.length]){
      const block=await gpu.score([history],width,false,true)
      block.rows[0]!.forEach((row,i)=>same(row,expected[i]!,`mixed block ${width}, token ${i}`))
    }
    for(const n of [1,8,32]){
      const inputs=Array.from({length:n},stream)
      const target=next(n+1)
      inputs.splice(target,0,history)
      const batched=await gpu.score(inputs,8,false,true)
      batched.rows[target]!.forEach((row,i)=>same(row,expected[i]!,`mixed batch ${n}, token ${i}`))
      const sequences=inputs.map((ids,i)=>i===target?vector.ids:ids.slice(1))
      const coded=sequences.map(ids=>wasm.encode(ids,undefined,true))
      const decoded=await gpu.decode(coded,sequences.map(ids=>ids.length),16,undefined,true,true)
      sequences.forEach((ids,i)=>same(decoded.tokens[i]!,ids,'R1 WASM → GPU decode '+i))
    }
    status('Checking R2 primed rows, batches and arithmetic streams')
    const primed=Object.values(warm).find(v=>v.mode===meta.mode)!
    const warmHashes:string[]=[]
    for(const mixed of [false,true]){
      const {prefix,ids:chunk}=primed
      const skip=prefix.length
      const golden=primed[mixed?'mixed':'plain']
      const full=[0,...prefix,...chunk.slice(0,-1)]
      const cold=full.map((id,i)=>wasm.step(id,i,mixed&&i>=skip,skip).slice()).slice(skip)
      for(const width of [1,7,chunk.length]){
        const block=await gpu.score([full],width,false,mixed,prefix)
        block.rows[0]!.forEach((row,i)=>same(row,cold[i]!,`primed block ${width}, token ${i}`))
      }
      const scored=(await gpu.score([full],full.length,false,mixed,prefix)).rows[0]!
      const flat=new Uint32Array(scored.length*meta.vocab)
      scored.forEach((row,i)=>flat.set(row,i*meta.vocab))
      const hash=await sha256(new Uint8Array(flat.buffer))
      if(hash!==golden.fingerprint)throw Error('R2 Python fingerprint mismatch')
      warmHashes.push(hash)
      same(encode(chunk,scored),Array.from(golden.payload.match(/../g)!,h=>parseInt(h,16)),'R2 GPU payload')
      for(const n of [1,8,32]){
        const others=Array.from({length:n},()=>[0,...prefix,...stream().slice(1)])
        const target=next(n+1)
        others.splice(target,0,full)
        const batched=await gpu.score(others,8,false,mixed,prefix)
        batched.rows[target]!.forEach((row,i)=>same(row,cold[i]!,`primed batch ${n}, token ${i}`))
        const sequences=others.map(ids=>ids.slice(skip+1).concat(ids===full?[chunk.at(-1)!]:[]))
        const coded=sequences.map(ids=>wasm.encode(ids,undefined,mixed,prefix))
        const decoded=await gpu.decode(coded,sequences.map(ids=>ids.length),16,(tokens,freq)=>{
          if(tokens[target]!.length)same(freq[target]!,tokens[target]!.map((id,i)=>cold[i]![id]!),'primed display frequencies')
        },true,mixed,prefix)
        sequences.forEach((ids,i)=>same(decoded.tokens[i]!,ids,'R2 WASM → GPU decode '+i))
      }
    }
    status('Checking R7 long-range files')
    // The Python golden file must be written and read on WebGPU.
    const rt={mode:meta.mode,tokenizer,gpu,wasm} as unknown as Runtime
    const far=longrange[meta.mode as 'fast'|'max'|'balanced']
    const file=pack(await compress(rt,longrange.text,()=>{},undefined,'auto',{longRange:'always'}))
    same(file,Array.from(far.file.match(/../g)!,h=>parseInt(h,16)),'R7 GPU file')
    const shown:number[]=[]
    const text=await restore(rt,unpack(file) as Packet,items=>{for(const item of items)if(!('copy' in item))shown.push(item.id)})
    if(text!==longrange.text)throw Error('R7 GPU decode mismatch')
    same(shown,far.ids,'R7 GPU literal tokens')
    const longRange=await sha256(file)
    return {fingerprint,mixedHash,warmHashes,longRange,timings:await measure(meta,gpu,tokenizer,status)}
  } finally { gpu.close() }
}
