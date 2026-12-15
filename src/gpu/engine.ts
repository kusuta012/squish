import { block4, cacheBytes4, budget, memoryPlan, workQueue } from './planner.ts'
import { Encoder } from '../coder.ts'
import head from './head.wgsl?raw'
import match from './match.wgsl?raw'
import tile from './tile.wgsl?raw'
import parallel from './parallel.wgsl?raw'
import reciprocal from './reciprocal.wgsl?raw'
import fusion from './fused.wgsl?raw'
import wide from './wide.wgsl?raw'
import model from './model.wgsl?raw'
import distribution from './distribution.wgsl?raw'
import decodeShader from './decode.wgsl?raw'
import divide from './divide.wgsl?raw'
import kv8 from './kv8.wgsl?raw'
import mixer from './mix.wgsl?raw'
import { File4, type Host4, type Request4 } from './streams4.ts'
import window from './window.wgsl?raw'
import { CACHE, constants, kvWidth, plan, plan4, type Manifest } from './plan.ts'
import { sha256 } from '../wasm.ts'
export type { Manifest }

const IO = 1568
const TOKENS = 16
const PAYLOAD = 544
const LIMIT = 512

function allocate(device:GPUDevice, size:number, usage:number) {
  if (size>device.limits.maxBufferSize ||
     ((usage&GPUBufferUsage.STORAGE) && size>device.limits.maxStorageBufferBindingSize))
    throw new RangeError('Batch exceeds GPU buffer limit')
  return device.createBuffer({size:Math.max(4,size),usage})
}

// profile: time every operation of the first step of each submission with
// timestamp queries (measurement only; each one gets its own pass).
// rope: the V4 2,048-row RoPE tables; this engine then runs V4 (score4).
export async function openGPU(meta: Manifest, data:Uint8Array<ArrayBuffer>,
                              {profile=false,subgroups=true,rope=undefined as Uint8Array|undefined}={}) {
  if (await sha256(data)!==meta.modelSha256) throw new Error('Model checksum mismatch')
  const v4=rope?{rope:data.length}:undefined
  if (rope) {
    const joined=new Uint8Array(data.length+rope.length)
    joined.set(data)
    joined.set(rope,data.length)
    data=joined
  }
  const rowWords=v4?16896:12288  // scratch STRIDE in plan.ts
  const adapter = await navigator.gpu?.requestAdapter()
  if (!adapter) throw new Error('WebGPU unavailable')
  if (profile&&!adapter.features.has('timestamp-query')) throw new Error('Timestamp queries unavailable')
  const features:GPUFeatureName[]=profile?['timestamp-query']:[]
  // One complete 32-lane subgroup per workgroup. Other devices use
  // projectTile. The cooperative head only reads the first weight binding.
  const groups=subgroups&&meta.mode!=='fast'&&adapter.features.has('subgroups')&&
    adapter.info.subgroupMinSize===32&&adapter.info.subgroupMaxSize===32
  if(groups)features.push('subgroups')
  const binding=Math.min(budget,adapter.limits.maxStorageBufferBindingSize,adapter.limits.maxBufferSize)
  const device=await adapter.requestDevice({requiredFeatures:features,requiredLimits:{
    maxStorageBufferBindingSize:binding,maxBufferSize:Math.min(budget,adapter.limits.maxBufferSize),
  }})
  const capacity=(positions:number)=>memoryPlan(meta,device.limits,positions)
  const stats={maxStreams:0,steps:0,positions:0,submits:0,scoreStreams:0,scoreSubmits:0}
  const timings=new Map<string,number>()
  const code=[groups?"enable subgroups;":"",constants(meta,v4),wide,model,tile,groups?head:"",parallel,fusion,reciprocal,match,
    distribution,decodeShader,...(v4?[divide,kv8,window]:[''])].join('\n')
  const module=device.createShaderModule({code})
  const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error')
  if (errors.length) {
    device.destroy()
    throw new Error(errors.map(m=>m.lineNum+': '+m.message).join('\n'))
  }

  const layout=device.createBindGroupLayout({entries:Array.from({length:8},(_,binding)=>({
    binding,visibility:GPUShaderStage.COMPUTE,
    buffer:binding===7?{type:'uniform',hasDynamicOffset:true,minBindingSize:48}:
      {type:binding<2?'read-only-storage':'storage'},
  }))})
  const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]})
  const kernels = new Map<string,GPUComputePipeline>()
  const commands=[...plan(meta,1,1,0,true,false,true),...(v4?plan4(meta,1,0,false,false):[])]
  await Promise.all([...new Set([...commands.map(op=>op.name),'projectTile',...(groups?['projectHead']:[])])].map(async entryPoint=>{
    const pipeline=await device.createComputePipelineAsync({layout:pipelineLayout,compute:{module,entryPoint}})
    kernels.set(entryPoint,pipeline)
  }))

  // Split the 135 MB Max file below the default storage binding limit.
  const weights=[data.subarray(0,1<<26),data.subarray(1<<26)].map(bytes=>{
    const buffer=allocate(device,bytes.length,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST)
    if (bytes.length) device.queue.writeBuffer(buffer,0,bytes)
    return buffer
  })

  // KV rows for [BOS, ...prefix minus its last token], one per prefix.
  // Computed once on this device and copied into every stream of a session.
  const primes=new Map<string,GPUBuffer>()

  // window: V4 scoring. Counts may exceed LIMIT; the cache holds CACHE
  // slots per stream, and traces and logits cover one block of span rows.
  function session(counts:number[], span:number, trace:boolean, decoding:boolean, mixed:boolean, prime?:GPUBuffer, primeRows=0,compact=false,
                   window?:{logits:boolean,resident?:boolean}) {
    const cap=window?span:Math.max(...counts)
    if (!counts.length || counts.some(n=>!Number.isInteger(n)||n<1||(!window&&n>LIMIT)) ||
        !Number.isInteger(span)||span<1||span>Math.max(...counts)) throw new RangeError('Invalid GPU batch')
    if (trace && counts.length!==1) throw new RangeError('Trace requires one stream')
    const streams=counts.length, rows=streams*span
    const storage=GPUBufferUsage.STORAGE
    const out=storage|GPUBufferUsage.COPY_SRC
    const kv=kvWidth(meta)
    const traceBytes=trace?meta.layers*cap*meta.width*4:0
    const matchBytes=mixed?streams*2316*4:0
    const buffers=[
      allocate(device,rows*rowWords*4,storage),
      allocate(device,window?cacheBytes4(meta,streams,span):streams*cap*meta.layers*kv*8,out|GPUBufferUsage.COPY_DST),
      allocate(device,rows*meta.vocab*4,out),
      allocate(device,streams*IO*4,out|GPUBufferUsage.COPY_DST),
      allocate(device,traceBytes+matchBytes,out),
    ]
    const freq=buffers[2]!, io=buffers[3]!, layers=buffers[4]!
    const ops=window?plan4(meta,span,0,trace,window.logits):plan(meta,span,cap,0,decoding,trace,mixed)
    const stride=Math.max(256,device.limits.minUniformBufferOffsetAlignment)
    const params=new Uint32Array(ops.length*stride/4)
    ops.forEach((op,i)=>params.set(op.params,i*stride/4))
    if(compact)params[ops.findIndex(op=>op.name==='frequencies')*stride/4+5]=1
    const uniforms=allocate(device,params.byteLength,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST)
    const group=device.createBindGroup({layout,entries:[...weights,...buffers,uniforms].map((buffer,binding)=>({
      binding,resource:{buffer,size:binding===7?48:buffer.size},
    }))})
    const size=window?.resident?4:decoding||compact?io.size:freq.size+traceBytes
    const stage=allocate(device,size,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST)

    function forward(start:number, steps:number, active:number, measure:boolean) {
      for (let i=0; i<ops.length;i++) params[i*stride/4+10]=start
      device.queue.writeBuffer(uniforms,0,params)
      const encoder=device.createCommandEncoder()
      const queries=measure?device.createQuerySet({type:'timestamp',count:2*ops.length}):undefined
      const names:string[]=[]
      let pass=encoder.beginComputePass()
      for (let j=0;j<steps;j++) for (const [i,op] of ops.entries()) {
        const tiled=op.name==='project' && active>=4
        const cooperative=groups&&tiled&&op.params[7]===meta.vocab&&
          op.params[8]!+meta.vocab*meta.width/4<=1<<24
        const name=cooperative?'projectHead':tiled?'projectTile':op.name
        if (queries&&j===0) {
          pass.end()
          pass=encoder.beginComputePass({timestampWrites:{querySet:queries,beginningOfPassWriteIndex:2*i,endOfPassWriteIndex:2*i+1}})
          names.push(op.name==='project'&&op.params[7]===meta.vocab?'output head':name)
        }
        pass.setPipeline(kernels.get(name)!)
        pass.setBindGroup(0,group,[i*stride])
        pass.dispatchWorkgroups(cooperative?Math.ceil(meta.vocab/16):op.groups,tiled?Math.ceil(active/4):active)
        if (queries&&j===0) {pass.end();pass=encoder.beginComputePass()}
      }
      pass.end()
      return {encoder,queries,names}
    }

    async function submit(start:number, steps:number, active=rows) {
      const {encoder,queries,names}=forward(start,steps,active,profile)
      const times=queries?allocate(device,16*ops.length,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC):undefined
      const read=queries?allocate(device,16*ops.length,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST):undefined
      if (queries) {
        encoder.resolveQuerySet(queries,0,2*ops.length,times!,0)
        encoder.copyBufferToBuffer(times!,0,read!,0,times!.size)
      }
      if (decoding||compact) encoder.copyBufferToBuffer(io,0,stage,0,io.size)
      else {
        encoder.copyBufferToBuffer(freq,0,stage,0,freq.size)
        if (trace) encoder.copyBufferToBuffer(layers,0,stage,freq.size,traceBytes)
      }
      device.queue.submit([encoder.finish()])
      await stage.mapAsync(GPUMapMode.READ)
      const result=stage.getMappedRange().slice(0)
      stage.unmap()
      if (read) {
        await read.mapAsync(GPUMapMode.READ)
        const stamps=new BigUint64Array(read.getMappedRange())
        names.forEach((name,i)=>timings.set(name,(timings.get(name)??0)+Number(stamps[2*i+1]!-stamps[2*i]!)/1e6))
        read.unmap()
        for (const buffer of [read,times!,queries!]) buffer.destroy()
      }
      return result
    }
    return {
      submit,
      // V4 operates on device-resident logits, even for single-row
      // decode. A compact block in IO replaces the legacy file layout.
      forward4(start:number) {
        const {encoder}=forward(start,1,rows,false)
        device.queue.submit([encoder.finish()])
      },
      logits:freq,
      initialize(words:Uint32Array<ArrayBuffer>) {
        device.queue.writeBuffer(io,0,words)
        if (!prime || !primeRows) return
        const encoder=device.createCommandEncoder()
        const rowBytes=kv*8
        for (let s=0;s<streams;s++) for (let l=0;l<meta.layers;l++)
          encoder.copyBufferToBuffer(prime,l*primeRows*rowBytes,buffers[1]!,(s*meta.layers+l)*cap*rowBytes,primeRows*rowBytes)
        device.queue.submit([encoder.finish()])
      },
      cache:buffers[1]!,
      close() {for (const b of [...buffers,uniforms,stage]) b.destroy()},
    }
  }

  async function primed(prefix:readonly number[]) {
    const rows=prefix.length
    if (!rows) return undefined
    if (rows>32 || prefix.some(t=>!Number.isInteger(t)||t<0||t>=meta.vocab)) throw new RangeError('Invalid prefix')
    const key=prefix.join(',')
    let buffer=primes.get(key)
    if (buffer) return buffer
    const host=new Uint32Array(IO)
    host[0]=rows
    host.set([0,...prefix.slice(0,-1)],TOKENS)
    const job=session([rows],rows,false,false,false)
    try {
      job.initialize(host)
      await job.submit(0,1)
      buffer=allocate(device,job.cache.size,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC)
      const encoder=device.createCommandEncoder()
      encoder.copyBufferToBuffer(job.cache,0,buffer,0,job.cache.size)
      device.queue.submit([encoder.finish()])
      await device.queue.onSubmittedWorkDone()
    } finally {job.close()}
    primes.set(key,buffer)
    return buffer
  }

  // Each stream holds [0, ...prefix, ...] in its token slots. The match
  // model reads its chunk-relative offset from io word 7.
  function header(host:Uint32Array,base:number,prefix:readonly number[]) {
    host[base+7]=prefix.length
    host.set([0,...prefix],base+TOKENS)
  }

  // Each input is [0, ...prefix, ...tokens]. Rows start at the last prefix
  // token; earlier positions come from the prefix cache.
  async function score(inputs:number[][], block:number, trace=false, mixed=false, prefix:readonly number[]=[]) {
    const skip=prefix.length
    const counts=inputs.map(ids=>ids.length)
    const cap=Math.max(...counts), span=Math.min(block,cap-skip)
    const host=new Uint32Array(inputs.length*IO)
    inputs.forEach((tokens,s)=>{
      if (tokens.some(t=>!Number.isInteger(t)||t<0||t>=meta.vocab)) throw new RangeError('Unknown token')
      if (tokens.length<=skip || tokens[0]!==0 || prefix.some((t,i)=>tokens[i+1]!==t)) throw new RangeError('Missing prefix')
      host[s*IO]=tokens.length
      header(host,s*IO,prefix)
      host.set(tokens,s*IO+TOKENS)
    })
    const prime=await primed(prefix)
    const job=session(counts,span,trace,false,mixed,prime,skip)
    const rows=inputs.map(()=>[] as Uint32Array[])
    let layers: Int32Array<ArrayBuffer> = new Int32Array()
    let submits=0
    try {
      job.initialize(host)
      for (let start=skip;start<cap;start+=span) {
        const result=await job.submit(start,1)
        submits++
        counts.forEach((n,s)=>{
          for (let t=0;t<span && start+t<n;t++) {
            rows[s]!.push(new Uint32Array(result,(s*span+t)*meta.vocab*4,meta.vocab))
          }
        })
        if (trace) layers=new Int32Array(result,inputs.length*span*meta.vocab*4)
      }
      return {rows,layers,submits}
    } finally {job.close()}
  }

  async function decode(payloads:Uint8Array[],counts:number[],batchSteps=16,
                        progress?:(tokens:number[][],frequencies:number[][])=>void,priority=true,mixed=false,
                        prefix:readonly number[]=[]) {
    if (counts.length!==payloads.length || !Number.isInteger(batchSteps) || batchSteps<2)
      throw new RangeError('Invalid decoder schedule')
    const skip=prefix.length
    const host=new Uint32Array(counts.length*IO)
    payloads.forEach((chunk,s)=>{
      if (!chunk.length || chunk.length>2048) throw new RangeError('Invalid coded chunk')
      const b=s*IO
      header(host,b,prefix)
      host[b]=skip+counts[s]!
      host[b+1]=skip
      host[b+3]=0xffffffff
      host[b+5]=32
      host[b+6]=chunk.length
      for (let i=0;i<chunk.length;i++) {
        const offset=b+PAYLOAD+(i>>>2)
        host[offset]=host[offset]! | (chunk[i]!<<(24-(i%4)*8))
      }
      host[b+4]=host[b+PAYLOAD]!
    })
    const cap=Math.max(...counts)
    const prime=await primed(prefix)
    const job=session(counts.map(n=>skip+n),1,false,true,mixed,prime,skip)
    let submits=0, dispatchSteps=0, tokens:number[][]=counts.map(()=>[])
    try {
      job.initialize(host)
      while(tokens.some((ids,i)=>ids.length<counts[i]!)) {
        // Give the first visible stream a two-step head start. Subsequent
        // readbacks include all streams, including the visible one.
        const first=priority && submits===0
        const active=first?1:counts.length
        const left=counts.map((n,i)=>n-tokens[i]!.length)
        const steps=first?Math.min(2,cap):Math.min(batchSteps,Math.max(...left))
        const words=new Uint32Array(await job.submit(0,steps,active))
        dispatchSteps+=steps
        submits++
        tokens=counts.map((n,s)=>{
          const b=s*IO
          if (words[b+1]!==skip+Math.min(tokens[s]!.length+(s<active?steps:0),n)) throw new Error('GPU decoder stalled')
          return Array.from(words.subarray(b+TOKENS+1+skip,b+TOKENS+1+words[b+1]!))
        })
        progress?.(tokens,tokens.map((ids,s)=>{
          const offset=s*IO+1056+skip
          return Array.from(words.subarray(offset,offset+ids.length))
        }))
      }
      stats.maxStreams=Math.max(stats.maxStreams,counts.length)
      stats.steps+=dispatchSteps*counts.length
      stats.positions+=counts.reduce((a,b)=>a+b,0)
      stats.submits+=submits
      return {tokens,submits,dispatchSteps}
    } finally {job.close()}
  }

  // V4 scoring of whole streams in blocks of 256 positions, which never cross
  // a base change. Each input is fed from position 0. onBlock receives the
  // block start, its logits (row s*span+t for stream s) and, with trace (one
  // stream only), its layer outputs [layer][t][width].
  async function score4(inputs:number[][], trace:boolean,
                        onBlock:(start:number,logits:Int32Array,layers:Int32Array)=>void, block=256) {
    if (!v4) throw new Error('Not a V4 engine')
    const counts=inputs.map(ids=>ids.length), longest=Math.max(...counts)
    const span=Math.min(block,longest)
    const base=(pos:number)=>pos>=2*CACHE?CACHE*(Math.floor(pos/CACHE)-1):0
    for (let start=0;start<longest;start+=span)
      if (base(start)!==base(Math.min(start+span,longest)-1)) throw new RangeError('Blocks must not cross a base change')
    if (trace && inputs.length!==1) throw new RangeError('Trace requires one stream')
    const job=session(counts,span,trace,false,false,undefined,0,false,{logits:true})
    try {
      for (let start=0;start<longest;start+=span) {
        const host=new Uint32Array(inputs.length*IO)
        inputs.forEach((ids,s)=>{
          if (ids.some(t=>!Number.isInteger(t)||t<0||t>=meta.vocab)) throw new RangeError('Unknown token')
          host[s*IO]=ids.length
          host.set(ids.slice(start,start+span),s*IO+TOKENS)
        })
        job.initialize(host)
        const result=await job.submit(start,1)
        const logits=new Int32Array(result,0,inputs.length*span*meta.vocab)
        onBlock(start,logits,trace?new Int32Array(result,logits.byteLength):new Int32Array())
      }
    } finally {job.close()}
  }

  // One WASM host per file, without a second copy of the model weights.
  // Only candidate rows and compact mixer results cross the CPU/GPU boundary.
  async function run4(request:Request4, hostModule:WebAssembly.Module) {
    if (!v4) throw Error('Not a V4 engine')
    const {counts,prefix,payloads}=request
    const host=(await WebAssembly.instantiate(hostModule)).exports as unknown as Host4
    const file=new File4(meta,host,request)
    const {lanes,steps,restart}=file
    host.v4Reset(lanes)
    // A block never exceeds the longest stream (with its prefix) or a restart.
    const span=Math.min(block4(meta,device.limits,lanes,!!payloads),prefix.length+Math.min(restart,steps))
    const job=session(counts.map(n=>n+prefix.length),span,false,false,false,undefined,0,false,
      {logits:true,resident:true})
    const owned:GPUBuffer[]=[]
    const buffer=(bytes:number,usage:number)=>{
      const b=allocate(device,bytes,usage)
      owned.push(b)
      return b
    }
    let adapt:Awaited<ReturnType<typeof createLockstep4>>|undefined
    try {
      const row=4*meta.vocab, storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST
      const cdf=buffer(lanes*row,storage)
      const state=buffer((60+1+meta.vocab+1)*4,storage)
      const read=buffer(span*lanes*15*4,GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ)
      device.queue.writeBuffer(state,0,BigUint64Array.from({length:30},(_,i)=>BigInt(1024<<Math.floor(i/5))))
      adapt=await createLockstep4(device,module,weights,cdf,meta.vocab,lanes,rowWords)
      const shader=device.createShaderModule({code:wide+'\n'+mixer})
      async function kernel(entryPoint:string,buffers:(GPUBuffer|null)[]) {
        const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module:shader,entryPoint}})
        const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
          entries:buffers.flatMap((buffer,binding)=>buffer?[{binding,resource:{buffer}}]:[])})
        return (pass:GPUComputePassEncoder,count:number)=>{
          pass.setPipeline(pipeline)
          pass.setBindGroup(0,group)
          pass.dispatchWorkgroups(count)
        }
      }
      const mix=[adapt.input,adapt.output,state]
      const predict=await kernel('mixPredict',[cdf,...mix])
      const commit=await kernel('mixCommit',[null,...mix])
      const io=new Uint32Array(lanes*IO)
      for (let base=0;base<steps;base+=restart) {
        const end=prefix.length+Math.min(restart,steps-base)
        for (let pos=0;pos<end;pos+=span) {
          for (let s=0;s<lanes;s++) {
            const length=Math.min(restart,Math.max(0,counts[s]!-base))
            const n=length?prefix.length+length:0
            io[s*IO]=n
            for (let j=pos;j<Math.min(pos+span,n);j++) {
              io[s*IO+TOKENS+j-pos]=j<prefix.length ? (j?prefix[j-1]!:0) :
                file.input(s,base+j-prefix.length)
            }
          }
          job.initialize(io)
          job.forward4(pos)
          const first=Math.max(prefix.length,pos), count=Math.min(pos+span,end)-first
          if (count<=0) continue
          const start=base+first-prefix.length
          for (let j=0;j<count;j++) {
            const ptr=file.predict(start+j)
            adapt.upload(new Uint32Array(host.memory.buffer,ptr,82*lanes))
            const enc=device.createCommandEncoder()
            for (let s=0;s<lanes;s++)
              enc.copyBufferToBuffer(job.logits,(s*span+first+j-pos)*row,cdf,s*row,row)
            const pass=enc.beginComputePass()
            adapt.prepare(pass)
            predict(pass,lanes)
            commit(pass,1)
            adapt.commit(pass)
            pass.end()
            enc.copyBufferToBuffer(adapt.output,0,read,j*adapt.output.size,adapt.output.size)
            device.queue.submit([enc.finish()])
            // Encoding already knows the whole block. Only decoding has
            // to await the selected symbols before updating the tables.
            if (!payloads) host.v4Commit()
          }
          await read.mapAsync(GPUMapMode.READ,0,count*adapt.output.size)
          try {
            const results=new Uint32Array(read.getMappedRange(0,count*adapt.output.size))
            for (let j=0;j<count;j++) file.accept(start+j,results.subarray(j*15*lanes),15)
          } finally { read.unmap() }
          if (payloads) host.v4Commit()
        }
      }
      return file.finish()
    } finally {
      adapt?.close()
      for (const buffer of owned) buffer.destroy()
      job.close()
    }
  }

  // One compact readback per batch. Never allocate a vocabulary-sized
  // array on the CPU for every position.
  async function encodeBatch(parts:number[][],mixed:boolean,prefix:readonly number[]){
    const skip=prefix.length
    const counts=parts.map(ids=>ids.length+skip)
    const span=Math.max(...counts)-skip
    const host=new Uint32Array(parts.length*IO)
    parts.forEach((ids,i)=>{
      const b=i*IO
      host[b]=counts[i]!
      header(host,b,prefix)
      host.set(ids,b+TOKENS+skip+1)
    })
    const prime=await primed(prefix)
    const job=session(counts,span,false,false,mixed,prime,skip,true)
    try{
      job.initialize(host)
      const out=new Uint32Array(await job.submit(skip,1))
      stats.scoreStreams=Math.max(stats.scoreStreams,parts.length)
      stats.scoreSubmits++
      return parts.map((ids,i)=>{
        const b=i*IO+skip
        const encoder=new Encoder()
        const frequencies=ids.map((_,j)=>{
          const left=out[b+PAYLOAD+j]!,freq=out[b+1056+j]!
          encoder.putInterval(left,left+freq)
          return freq
        })
        return {payload:encoder.finish(),frequencies}
      })
    }finally{job.close()}
  }

  type Stream={length:number,payload:Uint8Array,update:(ids:number[],freq:number[])=>void}
  const queues=new Map<string,(jobs:Stream[])=>Promise<void[]>>()
  function schedule(jobs:Stream[],mixed:boolean,prefix:readonly number[]){
    const key=Number(mixed)+':'+prefix.join(',')
    let run=queues.get(key)
    if(!run){
      run=workQueue<Stream,void>(n=>capacity(prefix.length+n).streams,async batch=>{
        await decode(batch.map(s=>s.payload),batch.map(s=>s.length),16,(ids,freq)=>{
          ids.forEach((row,i)=>batch[i]!.update(row,freq[i]!))
        },batch.length<16,mixed,prefix)
        return batch.map(()=>undefined)
      })
      queues.set(key,run)
    }
    return run(jobs)
  }

  return {device,score,score4,run4,decode,timings,groups,stats,schedule,capacity,encodeBatch,close:()=>{
    for (const buffer of primes.values()) buffer.destroy()
    device.destroy()
  }}
}

// Per-file V4 adaptation buffers. Use the model's shader module and weight
// bindings. The caller owns logits (one compact row per stream), which
// becomes the inclusive CDF consumed by mixPredict. No full row readback.
export async function createLockstep4(device:GPUDevice, module:GPUShaderModule,
                                      weights:readonly GPUBuffer[], logits:GPUBuffer,
                                      vocab:number, lanes:number, rowWords:number) {
  if (!Number.isInteger(lanes) || lanes<1 || lanes>64 || weights.length!==2 ||
      logits.size<4*vocab*lanes) throw new RangeError('Invalid V4 distribution batch')
  // Eight storage bindings including the two model partitions. No KV or
  // trace buffers are needed during adaptation.
  const bindings=[0,1,2,4,5,7,8,9,10]
  const layout=device.createBindGroupLayout({entries:bindings.map(binding=>({
    binding,visibility:GPUShaderStage.COMPUTE,
    buffer:{type:binding===7?'uniform':binding<2||binding>=9?'read-only-storage':'storage'},
  }))})
  const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]})
  const grid=Math.ceil(vocab/64), parts=Math.ceil(vocab/256/64)
  const stages=[
    ['applyBias4',grid],['maxima',parts],['weights',parts],['prefixes',parts],
    ['biasCosts4',grid],['frequencies',parts],['commitBias4',grid],
  ] as const
  const kernels=await Promise.all(stages.map(([entryPoint])=>
    device.createComputePipelineAsync({layout:pipelineLayout,compute:{module,entryPoint}})))

  const storage=GPUBufferUsage.STORAGE
  const owned:GPUBuffer[]=[]
  function words(n:number,usage=storage) {
    const buffer=allocate(device,4*n,usage)
    owned.push(buffer)
    return buffer
  }
  function close() {for (const buffer of owned) buffer.destroy()}
  try {
    const scratch=words(lanes*rowWords)
    const io=words(lanes*IO,storage|GPUBufferUsage.COPY_DST)
    const params=words(12,GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST)
    const bias=words((1+lanes)*vocab,storage|GPUBufferUsage.COPY_SRC)
    const input=words(82*lanes,storage|GPUBufferUsage.COPY_DST)
    const output=words(15*lanes,storage|GPUBufferUsage.COPY_SRC)
    // These are single-position distribution rows, independent of model
    // position and restart. Retired lanes are ignored at both commits.
    const rows=new Uint32Array(lanes*IO)
    for (let s=0;s<lanes;s++) rows[s*IO]=1
    device.queue.writeBuffer(io,0,rows)
    device.queue.writeBuffer(params,0,new Uint32Array([1,1,0,0,0,0,0,0,0,0,0,1]))
    const buffers=[...weights,scratch,logits,io,params,bias,input,output]
    const group=device.createBindGroup({layout,entries:bindings.map((binding,i)=>({
      binding,resource:{buffer:buffers[i]!},
    }))})
    function dispatch(pass:GPUComputePassEncoder,i:number,count:number) {
      pass.setPipeline(kernels[i]!)
      pass.setBindGroup(0,group)
      pass.dispatchWorkgroups(stages[i]![1],count)
    }
    return {
      input,output,bias,close,
      // May overlap CPU prediction. Both phases operate on the same bias
      // snapshot until mixPredict has selected every live token.
      prepare(pass:GPUComputePassEncoder) {
        for (let i=0;i<stages.length-1;i++) dispatch(pass,i,lanes)
      },
      // Pass a view at v4Predict's returned address. Submit any preceding
      // step before overwriting the one reusable candidate buffer.
      upload(candidates:Uint32Array<ArrayBuffer>) {
        if (candidates.byteLength!==input.size) throw new RangeError('Invalid V4 candidate upload')
        device.queue.writeBuffer(input,0,candidates)
      },
      commit(pass:GPUComputePassEncoder) {dispatch(pass,stages.length-1,1)},
    }
  } catch (error) {
    close()
    throw error
  }
}
