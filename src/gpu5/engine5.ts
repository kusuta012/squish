import wide from './wide5.wgsl?raw'
import body from './body5.wgsl?raw'
import predict from './predict5.wgsl?raw'
import type { Manifest } from '../gpu/plan.ts'
import type { Job5 } from '../streams5.ts'
import { Capacity5Error } from './capacity.ts'

const SPAN=1024, LOCAL=64, RING=64, ACT=1084*4
const LN=257, NET_ROWS=[[32,19],[32,10],[1,32],[32,32],[1,32],[1,32],[1,1]] as const

type Usage='uniform'|'read'|'write'
const BINDINGS:Record<string,[number,Usage]>={
  op:[0,'uniform'],job:[1,'uniform'],now:[2,'read'],state:[2,'write'],matrix:[3,'read'],embedding:[3,'read'],aux:[4,'read'],
  act:[5,'write'],x:[6,'write'],y:[7,'write'],keys:[8,'write'],vals:[9,'write'],scales:[10,'write'],query:[11,'write'],
  share:[12,'write'],tokens:[13,'write'],turns:[14,'read'],logits:[15,'write'],peaks:[16,'write'],bias:[17,'write'],
  lane:[18,'write'],run:[19,'write'],before:[20,'write'],grams:[21,'write'],tally:[22,'write'],cache:[23,'write'],
  payload:[24,'read'],results:[25,'write'],net:[26,'uniform'],
}
const KERNELS:Record<string,string>={
  embed:'op embedding aux x tokens',
  normalize:'op aux act x y',
  activate:'aux act y',
  project:'op matrix aux act y',
  project8:'op job matrix aux act y',
  remember:'op job now y keys vals scales query',
  score:'op job now keys scales query share turns',
  weigh:'op job now aux scales query share',
  blend:'op job now vals query share y',
  head:'op job now embedding aux act logits peaks bias',
  head8:'op job now embedding aux act logits peaks bias',
  survey:'aux logits peaks lane',
  search:'job now act cache lane',
  propose:'now aux logits lane grams tally net',
  crest:'logits peaks',
  stack:'aux logits peaks run before',
  chainBlocks:'lane before',
  lookup:'job now tokens lane run before results',
  decode:'job state tokens lane run before payload results',
  observe:'job now aux act logits lane tally cache',
  learn:'job lane grams',
  adapt:'job aux logits bias lane',
  finish:'job state lane tally peaks',
  advance:'state',
}
interface Command {
  label:string, kernel:string, constants?:Record<string,number>, op?:number[]
  size:[number,number,number]
}

function shape(meta:Manifest) {
  const fast=meta.mode==='fast', balanced=meta.mode==='balanced', {width,layers,vocab}=meta
  return {fast,balanced,width,layers,vocab,head:fast?32:64,kv:fast?128:balanced?width:192,
    mid:fast?512:balanced?1152:1536,inner:fast?512:balanced?576:1536,rot:fast?4:32,pins:fast?24:4}
}
type Shape=ReturnType<typeof shape>
const local=(s:Shape,layer:number)=>s.balanced&&layer%3!==0

function rowsPerLane(s:Shape,span:number) {
  let n=0
  for (let l=0;l<s.layers;l++) n+=(local(s,l)?LOCAL:SPAN)+span-1
  return n
}
const valueBytes=(s:Shape)=>s.kv*(s.fast?2:1)

function pack(meta:Manifest,data:Uint8Array|undefined,tables:Int32Array) {
  const s=shape(meta), t=meta.tensors, {width,fast,balanced}=s
  data??=new Uint8Array(Math.max(...Object.values(t).map(({offset,shape})=>offset+4*shape.reduce((a,b)=>a*b,1))))
  if ((data.byteOffset&3)!==0) data=data.slice()
  const words=(name:string)=>{
    const {offset,shape:dims}=t[name]!
    return new Int32Array(data!.buffer as ArrayBuffer,data!.byteOffset+offset,dims.reduce((a,b)=>a*b,1))
  }
  const matrix=(name:string)=>{
    const {offset,shape:[rows=0,cols=0]}=t[name]!
    return {rows,cols,data:data!.subarray(offset,offset+rows*cols),scale:words(name+'.scale')}
  }
  const aux:Int32Array[]=[new Int32Array(4)]
  let auxAt=4, blockAt=0, embedAt=0
  const keep=(a:Int32Array)=>{ aux.push(a); auxAt+=a.length; return auxAt-a.length }
  const blocks:{at:number,data:Uint8Array}[]=[], embeds:typeof blocks=[]
  const project=(...names:string[])=>{
    const parts=names.map(matrix), op={weights:blockAt/16,scales:auxAt,cols:parts[0]!.cols,rows:0,bias:0}
    for (const part of parts) {
      blocks.push({at:blockAt,data:part.data})
      blockAt+=part.data.length
      keep(part.scale)
      op.rows+=part.rows
    }
    return op
  }
  const embedding=(name:string)=>{
    const m=matrix(name), op={weights:embedAt/16,scales:keep(m.scale)}
    embeds.push({at:embedAt,data:m.data})
    embedAt+=m.data.length
    return op
  }
  const luts={RSQ:keep(words('rsqrt')),EXP:keep(words('exp')),SIG:keep(words('sigmoid')),LN:0}
  const turnWords=SPAN*s.rot
  luts.LN=keep(tables.subarray(2*turnWords,2*turnWords+LN))
  const turns=Uint32Array.from({length:turnWords},(_,i)=>(tables[i]!&65535)|(tables[turnWords+i]!<<16))
  const net:number[]=[]
  let at=2*turnWords+LN
  const parts=NET_ROWS.map(([rows,cols])=>{
    const out:number[]=[]
    for (let r=0;r<rows;r++) for (let c=0;c<Math.ceil(cols/4)*4;c++) out.push(c<cols?tables[at++]!:0)
    return out
  })
  for (const part of parts) net.push(...part)
  const norm=(name:string)=>({gain:keep(words(name+'.weight')),bias:fast?keep(words(name+'.bias')):0})
  const layers=Array.from({length:s.layers},(_,i)=>{
    const p=(fast?'gpt_neox':'model')+'.layers.'+i+'.'
    if (balanced) return {
      norm:i?norm(p+'attn_norm'):undefined, qkv:project(p+'attn.q_proj.weight',p+'attn.k_proj.weight',p+'attn.v_proj.weight'),
      out:project(p+'attn.Wo.weight'), post:norm(p+'mlp_norm'), up:project(p+'mlp.Wi.weight'), down:project(p+'mlp.Wo.weight'),
    }
    if (!fast) return {
      norm:norm(p+'input_layernorm'), qkv:project(p+'self_attn.q_proj.weight',p+'self_attn.k_proj.weight',p+'self_attn.v_proj.weight'),
      out:project(p+'self_attn.o_proj.weight'), post:norm(p+'post_attention_layernorm'),
      up:project(p+'mlp.gate_proj.weight',p+'mlp.up_proj.weight'), down:project(p+'mlp.down_proj.weight'),
    }
    const name=p+'attention.query_key_value', m=matrix(name+'.weight'), bias=words(name+'.bias'), h=s.head
    const order=Array.from({length:3*width},(_,r)=>{
      const j=r%width
      return Math.floor(j/h)*3*h+Math.floor(r/width)*h+j%h
    })
    const sorted=new Uint8Array(m.data.length)
    order.forEach((from,to)=>sorted.set(m.data.subarray(from*width,(from+1)*width),to*width))
    const qkv={weights:blockAt/16,scales:keep(Int32Array.from(order,r=>m.scale[r]!)),cols:width,rows:3*width,
      bias:keep(Int32Array.from(order,r=>bias[r]!))}
    blocks.push({at:blockAt,data:sorted})
    blockAt+=sorted.length
    const biased=(q:string)=>({...project(q+'.weight'),bias:keep(words(q+'.bias'))})
    return {
      norm:norm(p+'input_layernorm'), qkv, out:biased(p+'attention.dense'), post:norm(p+'post_attention_layernorm'),
      up:biased(p+'mlp.dense_h_to_4h'), down:biased(p+'mlp.dense_4h_to_h'),
    }
  })
  const embed=embedding(fast?'gpt_neox.embed_in.weight':balanced?'model.embeddings.tok_embeddings.weight':'model.embed_tokens.weight')
  const head={...(fast?embedding('embed_out.weight'):embed),bias:balanced?keep(words('output.bias')):0}
  const last=fast?norm('gpt_neox.final_layer_norm'):norm(balanced?'model.final_norm':'model.norm')
  const prediction=balanced?{first:norm('model.embeddings.norm'),dense:project('lm_head.dense.weight'),norm:norm('lm_head.norm')}:undefined
  const flat=new Int32Array(auxAt)
  let to=0
  for (const a of aux) { flat.set(a,to); to+=a.length }
  return {s,luts,turns,net:Int32Array.from(net),layers,embed,head,last,prediction,aux:flat,blocks,blockBytes:blockAt,embeds,embedBytes:embedAt}
}
type Packed=ReturnType<typeof pack>

function source(p:Packed) {
  const {s,luts}=p
  const values={WIDTH:s.width,VOCAB:s.vocab,HEAD:s.head,KV:s.kv,MID:s.mid,ROT:s.rot,Y:yWords(s),RING,...luts}
  return [`const FAST=${s.fast};`,`const BALANCED=${s.balanced};`,
    ...Object.entries(values).map(([k,v])=>`const ${k}=${v}u;`),
    wide,body,predict].join('\n')
}
const yWords=(s:Shape)=>s.fast?s.mid+s.width:Math.max(s.width+2*s.kv,2*s.inner)

function bodyPlan(p:Packed,rows:number,span:number):Command[] {
  const {s}=p, out:Command[]=[]
  const heads=s.width/s.head, kvHeads=s.kv/s.head
  let base=0
  const norm=(n:{gain:number,bias:number},constants:Record<string,number>)=>
    out.push({label:'normalize',kernel:'normalize',constants,op:[0,0,n.gain,n.bias],size:[1,rows,1]})
  const project=(label:string,m:{weights:number,scales:number,bias:number,cols:number,rows:number},to=0)=>{
    const {kernel,constants,size}=product(m.cols,m.rows,rows)
    out.push({label,kernel:'project'+kernel,constants,size,op:[m.weights,m.scales,0,m.bias,to]})
  }
  const activate=(cols:number,gate:number)=>out.push({label:'activate',kernel:'activate',constants:{COLS:cols,GATE:gate},size:[1,rows,1]})
  out.push({label:'embed',kernel:'embed',op:[p.embed.weights,p.embed.scales],size:[Math.ceil(s.width/256),rows,1]})
  if (p.prediction) norm(p.prediction.first,{KEEP:1})
  p.layers.forEach((layer,l)=>{
    if (layer.norm) norm(layer.norm,l?{ADD:1}:{})
    const near=local(s,l), reach=near?LOCAL:SPAN, slots=reach+span-1
    const cache=[0,0,0,0,0,base,slots,near?0:s.pins,reach]
    base+=slots
    project('project qkv',layer.qkv)
    out.push({label:'remember',kernel:'remember',op:cache,size:[1,rows,1]})
    const groups=slots>128?2:1
    out.push({label:'score',kernel:'score',op:cache,constants:{GROUPS:groups},size:[groups,rows,kvHeads]})
    out.push({label:'weigh',kernel:'weigh',op:cache,size:[heads,rows,1]})
    out.push({label:'blend',kernel:'blend',op:cache,size:[heads,rows,1]})
    activate(s.width,0)
    project('project out',layer.out,s.fast?s.mid:0)
    norm(layer.post,s.fast?{}:{ADD:1})
    project('project up',layer.up)
    activate(s.inner,s.fast?1:2)
    project('project down',layer.down)
  })
  norm(p.last,p.prediction?{ADD:1}:{ADD:1,FINAL:1})
  if (p.prediction) {
    project('project dense',p.prediction.dense)
    norm(p.prediction.norm,{ACTIVATE:1,FINAL:1})
  }
  return out
}
function product(cols:number,matrixRows:number,rows:number) {
  const blocks=cols/64, tile=rows>=4, parts=tile?blocks%3?Math.min(4,blocks):3:blocks>9?blocks/3:blocks, per=Math.floor((tile?64:256)/parts)
  return {kernel:tile?'8':'',constants:{COLS:cols,ROWS:matrixRows,PARTS:parts,PER:per},
    size:[Math.ceil(matrixRows/per),tile?Math.ceil(rows/8):rows,1] as [number,number,number]}
}
function stepPlan(p:Packed,lanes:number,decoding:boolean):Command[] {
  const {s}=p, {kernel,...head}=product(s.width,s.vocab,lanes), parts=Math.ceil(s.vocab/256)
  const op=(kernel:string,x=1,y=1):Command=>({label:kernel,kernel,size:[x,y,1]})
  return [
    {label:'head',kernel:'head'+kernel,...head,op:[p.head.weights,p.head.scales,0,p.head.bias]},
    op('survey',1,lanes),op('search',64,Math.ceil(lanes/8)),op('propose',1,lanes),op('crest',Math.ceil(s.vocab/1024),lanes),
    op('stack',parts,lanes),op('chainBlocks',1,lanes),
    decoding?op('decode'):op('lookup',1,lanes),
    op('observe',1,lanes),op('learn',5),op('adapt',Math.ceil(s.vocab/64)),op('finish'),
  ]
}

export async function openGPU5(meta:Manifest,data:Uint8Array|Promise<Uint8Array>,tables:Int32Array|Promise<Int32Array>,{profile=false}={}) {
  const adapter=await navigator.gpu?.requestAdapter()
  if (!adapter) throw Error('WebGPU unavailable')
  const limit=Math.min(1<<29,adapter.limits.maxStorageBufferBindingSize,adapter.limits.maxBufferSize)
  const device=await adapter.requestDevice({requiredFeatures:profile?['timestamp-query']:[],
    requiredLimits:{maxStorageBufferBindingSize:limit,maxBufferSize:limit}})
  const failed=(error:unknown):never=>{ device.destroy(); throw error }
  const table=await Promise.resolve(tables).catch(failed), layout=pack(meta,undefined,table)
  const module=device.createShaderModule({code:source(layout)})
  const layouts=new Map(Object.entries(KERNELS).map(([name,list])=>[name,device.createBindGroupLayout({
    entries:list.split(' ').map(b=>{
      const [binding,usage]=BINDINGS[b]!
      return {binding,visibility:GPUShaderStage.COMPUTE,
        buffer:{type:usage==='uniform'?'uniform':usage==='read'?'read-only-storage':'storage'} as const}
    })})]))
  const pipelines=new Map<string,Promise<GPUComputePipeline>>()
  function pipeline({kernel,constants}:Command) {
    const key=kernel+JSON.stringify(constants??{})
    let found=pipelines.get(key)
    if (!found) {
      found=device.createComputePipelineAsync({label:key,layout:device.createPipelineLayout({bindGroupLayouts:[layouts.get(kernel)!]}),
        compute:{module,entryPoint:kernel,constants}})
      pipelines.set(key,found)
    }
    return found
  }
  const compiled=(async()=>{
    const errors=(await module.getCompilationInfo()).messages.filter(m=>m.type==='error')
    if (errors.length) throw Error(errors.map(m=>m.lineNum+': '+m.message).join('\n'))
    await Promise.all([1,8].flatMap(n=>[...bodyPlan(layout,n,1),...stepPlan(layout,n,true),...stepPlan(layout,n,false)]).concat(
      {label:'advance',kernel:'advance',size:[1,1,1]}).map(pipeline))
  })()
  compiled.catch(()=>{})
  const p=pack(meta,await Promise.resolve(data).catch(failed),table), {s}=p
  const storage=GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST|GPUBufferUsage.COPY_SRC
  function allocate(size:number,usage=storage) {
    if (size>limit) throw new Capacity5Error('This file needs a larger GPU buffer than this device allows. Try another device or browser.')
    return device.createBuffer({size:Math.max(16,Math.ceil(size/16)*16),usage})
  }
  function upload(size:number,parts:{at:number,data:ArrayBufferView}[],usage?:number) {
    const buffer=allocate(size,usage)
    for (const {at,data} of parts) device.queue.writeBuffer(buffer,at,data.buffer as ArrayBuffer,data.byteOffset,data.byteLength)
    return buffer
  }
  const uniform=GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST
  const fixed:Record<string,GPUBuffer>={
    matrix:upload(p.blockBytes,p.blocks),
    embedding:upload(p.embedBytes,p.embeds),
    aux:upload(p.aux.byteLength,[{at:0,data:p.aux}]),
    turns:upload(p.turns.byteLength,[{at:0,data:p.turns}]),
    net:upload(p.net.byteLength,[{at:0,data:p.net}],uniform),
  }
  p.blocks.length=p.embeds.length=0
  await compiled.catch(failed)
  layout.blocks.length=layout.embeds.length=0

  const timings=new Map<string,number>()
  async function run({counts,prefix,onToken,tokens,payload}:Job5) {
    const lanes=counts.length, steps=Math.max(...counts), skip=prefix.length
    if (!lanes || lanes>64 || counts.some(n=>!Number.isInteger(n)||n<1||n<steps-1) || !tokens===!payload)
      throw RangeError('Invalid V5 lanes')
    const target=s.fast?2048:s.balanced?1024:256
    let span=payload?1:Math.max(1,Math.min(RING,steps,Math.floor(target/lanes)))
    while (span>1 && lanes*rowsPerLane(s,span)*valueBytes(s)>limit) span>>=1
    const rows=lanes*span, kvRows=rowsPerLane(s,span), keys=SPAN+span-1, heads=s.width/s.head
    const owned:GPUBuffer[]=[]
    const own=(size:number,usage=storage)=>{ const b=allocate(size,usage); owned.push(b); return b }
    let waiting:Promise<void>=Promise.resolve()
    device.pushErrorScope('out-of-memory')
    let scope=true
    const allocated=async()=>{
      scope=false
      if (await device.popErrorScope())
        throw new Capacity5Error('The GPU ran out of memory for this file. Close other tabs, or try another device or browser.')
    }
    try {
      const b:Record<string,GPUBuffer>={...fixed,
        job:own(96*3,uniform),state:own(64),tokens:own(rows*8),
        act:own(rows*ACT),x:own(rows*s.width*4),y:own(rows*yWords(s)*4),
        keys:own(lanes*kvRows*valueBytes(s)),vals:own(lanes*kvRows*valueBytes(s)),scales:own(lanes*kvRows*2*(s.kv/s.head)*4),
        query:own(rows*(s.width/4+2*heads)*16),share:own(rows*heads*keys*4),
        logits:own(lanes*s.vocab*4),run:own(lanes*s.vocab*4),peaks:own(lanes*8),bias:own(s.vocab*4),lane:own(lanes*7544),
        before:own(lanes*2048),grams:own(5*131072*17*4),tally:own((s.vocab+8192)*4),cache:own(8192*s.width),
        payload:own(payload?payload.length+4:4),results:own(RING*lanes*16),
      }
      b.now=b.state!
      await allocated()
      const list=new Uint32Array(8+64)
      list.set([lanes,span,kvRows,keys,steps,+!!payload,payload?.length??0,skip])
      list.set(counts,8)
      device.queue.writeBuffer(b.job!,0,list)
      const state=new Uint32Array(16)
      state[5]=0xffffffff
      if (payload) {
        const big=new Uint8Array(b.payload!.size), words=new Uint32Array(big.length/4)
        big.set(payload)
        const view=new DataView(big.buffer)
        for (let i=0;i<words.length;i++) words[i]=view.getUint32(4*i)
        device.queue.writeBuffer(b.payload!,0,words)
        state[6]=words[0]!
        state[7]=32
      }
      device.queue.writeBuffer(b.state!,0,state)

      const plans={body:bodyPlan(p,rows,span),step:stepPlan(p,lanes,!!payload),
        advance:[{label:'advance',kernel:'advance',size:[1,1,1]} as Command]}
      const all=[...plans.body,...plans.step,...plans.advance]
      const align=Math.max(48,device.limits.minUniformBufferOffsetAlignment)/4
      const words=new Uint32Array(align*all.length)
      all.forEach((c,i)=>words.set(c.op??[],i*align))
      b.op=own(words.byteLength,uniform)
      device.queue.writeBuffer(b.op,0,words)
      const ready=await Promise.all(all.map(async(c,i)=>({...c,pipeline:await pipeline(c),
        group:device.createBindGroup({layout:layouts.get(c.kernel)!,entries:KERNELS[c.kernel]!.split(' ').map(name=>({
          binding:BINDINGS[name]![0],resource:name==='op'?{buffer:b.op!,offset:i*align*4,size:48}:{buffer:b[name]!}}))})})))
      const at={body:ready.slice(0,plans.body.length),step:ready.slice(plans.body.length,-1),advance:ready.slice(-1)}

      let queries:GPUQuerySet|undefined, resolve:GPUBuffer|undefined, names:string[]=[]
      if (profile) {
        queries=device.createQuerySet({type:'timestamp',count:4096})
        resolve=own(4096*8,GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC)
      }
      function record(encoder:GPUCommandEncoder,commands:typeof ready) {
        let pass=profile?undefined:encoder.beginComputePass()
        for (const c of commands) {
          if (profile) {
            const q=2*names.length
            pass=encoder.beginComputePass(q<4096?{timestampWrites:{querySet:queries!,beginningOfPassWriteIndex:q,endOfPassWriteIndex:q+1}}:{})
            if (q<4096) names.push(c.label)
          }
          pass!.setPipeline(c.pipeline)
          pass!.setBindGroup(0,c.group)
          pass!.dispatchWorkgroups(...c.size)
          if (profile) pass!.end()
        }
        if (!profile) pass!.end()
      }
      const stages:GPUBuffer[]=[]
      async function finish(encoder:GPUCommandEncoder,from:number,to:number) {
        const stage=stages.pop()??own(RING*lanes*16,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST)
        encoder.copyBufferToBuffer(b.results!,0,stage,0,stage.size)
        const labels=names
        let times:GPUBuffer|undefined
        if (profile) {
          times=own(4096*8,GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST)
          encoder.resolveQuerySet(queries!,0,2*labels.length,resolve!,0)
          encoder.copyBufferToBuffer(resolve!,0,times,0,16*labels.length)
          names=[]
        }
        device.queue.submit([encoder.finish()])
        await stage.mapAsync(GPUMapMode.READ)
        const got=new Uint32Array(stage.getMappedRange())
        for (let step=from;step<to;step++) for (let lane=0;lane<lanes;lane++) if (step<counts[lane]!) {
          const i=4*(step%RING*lanes+lane)
          onToken(lane,got[i]!,got[i+1]!,got[i+2]!)
        }
        stage.unmap()
        stages.push(stage)
        if (times) {
          await times.mapAsync(GPUMapMode.READ)
          const t=new BigUint64Array(times.getMappedRange())
          labels.forEach((name,i)=>timings.set(name,(timings.get(name)??0)+Number(t[2*i+1]!-t[2*i]!)/1e6))
          times.destroy()
        }
      }

      async function submit(encoder:GPUCommandEncoder,from:number,to:number) {
        const before=waiting
        waiting=finish(encoder,from,to)
        waiting.catch(()=>{})
        await before
      }

      const input=(j:number)=>j?prefix[j-1]!:0
      for (let pos=0;pos<skip;pos+=span) {
        const feed=new Uint32Array(rows)
        for (let lane=0;lane<lanes;lane++) for (let t=0;t<span&&pos+t<skip;t++) feed[lane*span+t]=input(pos+t)
        device.queue.writeBuffer(b.tokens!,0,feed)
        device.queue.writeBuffer(b.state!,4,Uint32Array.of(pos))
        const encoder=device.createCommandEncoder()
        record(encoder,at.body)
        device.queue.submit([encoder.finish()])
      }
      names=[]
      if (payload) {
        device.queue.writeBuffer(b.tokens!,0,new Uint32Array(rows).fill(input(skip)))
        device.queue.writeBuffer(b.state!,4,Uint32Array.of(skip))
        let size=profile?1:2
        for (let step=0;step<steps;) {
          const from=step, to=Math.min(steps,step+size), encoder=device.createCommandEncoder(), start=performance.now()
          for (;step<to;step++) {
            record(encoder,at.body)
            record(encoder,at.step)
          }
          await submit(encoder,from,to)
          const ms=performance.now()-start
          if (!profile && ms<30 && size<RING/2) size*=2
        }
      } else {
        for (let from=0;from<steps;from+=span) {
          const to=Math.min(steps,from+span), words=new Uint32Array(2*rows)
          for (let lane=0;lane<lanes;lane++) for (let t=0;t<span;t++) {
            const i=from+t, row=lane*span+t
            words[row]=i?tokens![lane]![i-1]??0:input(skip)
            words[rows+row]=tokens![lane]![i]??0
          }
          device.queue.writeBuffer(b.tokens!,0,words)
          device.queue.writeBuffer(b.state!,0,Uint32Array.of(from,from+skip,0))
          const encoder=device.createCommandEncoder()
          record(encoder,at.body)
          for (let i=from;i<to;i++) record(encoder,at.step)
          await submit(encoder,from,to)
        }
      }
      await waiting
    } finally {
      if (scope) void allocated().catch(()=>{})
      for (const buffer of owned) buffer.destroy()
    }
  }
  return {run,timings,device,lost:device.lost,close:()=>device.destroy()}
}
