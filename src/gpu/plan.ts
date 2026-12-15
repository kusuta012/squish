import type { Metadata } from '../wasm.ts'

export interface Manifest extends Metadata {
  tensors: Record<string,{offset:number, shape:number[], dtype:string}>
}
export interface Dispatch {
  name: string
  groups: number
  params: number[]
}

// K/V width per position: Fast 128, Max 192 (grouped), Balanced 384.
export const kvWidth=(meta:{mode:string,width:number})=>meta.mode==='fast'?128:meta.mode==='balanced'?meta.width:192
// V4 appends its 2,048-row RoPE tables after the
// weights at byte offset `rope` and scores up to 1,024 keys per head.
export const CACHE=1024
export function constants(meta: Manifest, v4?: {rope:number}) {
  const fast = meta.mode === 'fast', balanced = meta.mode === 'balanced'
  // Scratch words per row: x 0, h 576, q 1152, k KOFF, v 1920, mixed 2112,
  // attention output 2688, MLP 3264 with the up half at UP.
  const values: Record<string,number> = {
    WIDTH: meta.width, LAYERS: meta.layers, VOCAB: meta.vocab,
    HEAD: fast ? 32 : 64, KV: kvWidth(meta), ROT: fast ? 4 : 32,
    GROUP: fast || balanced ? 1 : 3, KOFF: balanced ? 1536 : 1728, UP: balanced ? 3840 : 4800,
    // Scratch words per row; per-head attention weights start at SCORES and
    // the distribution pass uses AUX onwards.
    STRIDE: v4 ? 16896 : 12288, SCORES: 6784, AUX: v4 ? 16000 : 11400,
  }
  const fields = {
    RSQ:'rsqrt', SIG:'sigmoid', EXP_LUT:'exp', COS_LUT:'cos', SIN_LUT:'sin',
    EMBED: fast?'gpt_neox.embed_in.weight':balanced?'model.embeddings.tok_embeddings.weight':'model.embed_tokens.weight',
  }
  for (const [key,name] of Object.entries(fields)) values[key]=meta.tensors[name]!.offset/4
  if (v4) Object.assign(values,{CACHE,PINS:4,COS_LUT:v4.rope/4,SIN_LUT:v4.rope/4+2*CACHE*values.ROT!})
  return 'const FAST='+fast+';\nconst BALANCED='+balanced+';\nconst V4='+!!v4+';\n'+
    Object.entries(values).map(([k,v])=>'const '+k+'='+v+'u;').join('\n')
}

// Each operation receives an immutable, dynamically aligned uniform slice.
export function plan(meta: Manifest, span: number, cap: number, start: number, decode: boolean, trace: boolean, mixed=false) {
  if (meta.mode === 'balanced') return balancedPlan(meta, span, cap, start, decode, trace, mixed)
  const fast = meta.mode === 'fast'
  const {width, vocab, tensors} = meta
  const commands: Dispatch[] = []
  const grid = (n: number) => Math.ceil(n/64)
  let prefix = '', layer=0
  const op = (name:string, groups:number, src=0, dst=0, cols=0, rows=0, matrix=0, bias=0) => {
    commands.push({name,groups,params:[span,cap,layer,+trace,src,dst,cols,rows,matrix,bias,start,+decode]})
  }
  const bias = (name:string) => (tensors[prefix+name+'.bias']?.offset ?? 0)/4
  const norm = (name:string) => op('prepareRow',1,576,0,width,0,tensors[prefix+name+'.weight']!.offset/4,bias(name))
  const quant = (src:number, cols=width) => op('prepareRow',1,src,0,cols)
  const project = (name:string, dst:number) => {
    const tensor = tensors[prefix+name+'.weight']!
    const [rows,cols] = tensor.shape as [number,number]
    op('project',grid(rows),0,dst,cols,rows,tensor.offset/4,bias(name))
  }
  op('embed',grid(width))
  for (;layer<meta.layers;layer++) {
    prefix=(fast?'gpt_neox':'model')+'.layers.'+layer+'.'
    norm('input_layernorm')
    if (fast) project('attention.query_key_value',1152)
    else {
      project('self_attn.q_proj',1152)
      project('self_attn.k_proj',1728)
      project('self_attn.v_proj',1920)
    }
    op('rotary',grid(width+(fast?128:192)))
    op('parallelScores',fast?4:9)
    op('mixValues',grid(width))
    quant(2112)
    project(fast?'attention.dense':'self_attn.o_proj',2688)
    if (!fast) op('residual',grid(width),2688)
    norm('post_attention_layernorm')
    project(fast?'mlp.dense_h_to_4h':'mlp.gate_proj',3264)
    if (!fast) project('mlp.up_proj',4800)
    const mid=fast?512:1536
    quant(3264,mid)
    project(fast?'mlp.dense_4h_to_h':'mlp.down_proj',576)
    op('residual',grid(width),576)
  }
  prefix=''
  norm(fast?'gpt_neox.final_layer_norm':'model.norm')
  project(fast?'embed_out':'model.embed_tokens',0)
  if(mixed)op('matchRows',1,trace?meta.layers*cap*meta.width:0)
  for (const name of ['maxima','weights','prefixes','frequencies'])
    op(name,grid(Math.ceil(vocab/256)),Number(mixed&&name==='frequencies'))
  if (decode) op('decodeSymbol',1)
  return commands
}

// V4 keeps K/V unrotated (int8 readback for Balanced and Max) and rotates in
// the score kernel. With logits=true the plan stops at the output logits.
export function plan4(meta: Manifest, span: number, start: number, trace: boolean, logits: boolean) {
  const kernels:Record<string,string>={rotary:'rotary4',parallelScores:'parallelScores4',mixValues:'mixValues4'}
  const heads=2*kvWidth(meta)/(meta.mode==='fast'?32:64)
  return plan(meta,span,span,start,false,trace).flatMap(op=>{
    if (logits && ['maxima','weights','prefixes','frequencies'].includes(op.name)) return []
    const renamed={...op,name:kernels[op.name]??op.name}
    if (meta.mode==='max') {
      // Three queries per KV head. Normalize the shared score pass
      // independently per query before the grouped value reduction.
      const groups=kvWidth(meta)/64
      if (op.name==='parallelScores')
        return [{...op,name:'groupedScores4',groups:groups*(CACHE/64)},renamed]
      if (op.name==='mixValues') return [{...op,name:'groupedValues4',groups}]
    }
    return op.name==='rotary'&&meta.mode!=='fast'?[renamed,{...op,name:'quantizeKV',groups:heads}]:[renamed]
  })
}

// Balanced (Ettin-32M): embedding norm, no attention norm in layer 0,
// separate Q/K/V, GeGLU with one 1,152-row projection, and a prediction
// head (dense, GELU, norm) before the tied output with a bias.
function balancedPlan(meta: Manifest, span: number, cap: number, start: number, decode: boolean, trace: boolean, mixed: boolean) {
  const {width, vocab, tensors} = meta
  const commands: Dispatch[] = []
  const grid = (n: number) => Math.ceil(n/64)
  let prefix = '', layer=0
  const op = (name:string, groups:number, src=0, dst=0, cols=0, rows=0, matrix=0, bias=0) => {
    commands.push({name,groups,params:[span,cap,layer,+trace,src,dst,cols,rows,matrix,bias,start,+decode]})
  }
  const weight = (name:string) => tensors[prefix+name+'.weight']!.offset/4
  // rows=1 stores the normalized row in place of x as well.
  const norm = (name:string, store=0) => op('prepareRow',1,576,0,width,store,weight(name))
  const project = (name:string, dst:number, bias=0) => {
    const tensor = tensors[prefix+name+'.weight']!
    const [rows,cols] = tensor.shape as [number,number]
    op('project',grid(rows),0,dst,cols,rows,tensor.offset/4,bias)
  }
  op('embed',grid(width))
  prefix='model.'
  norm('embeddings.norm',1)
  for (;layer<meta.layers;layer++) {
    prefix='model.layers.'+layer+'.'
    if (layer) norm('attn_norm')
    else op('prepareRow',1,0,0,width)
    project('attn.q_proj',1152)
    project('attn.k_proj',1536)
    project('attn.v_proj',1920)
    op('rotary',grid(2*width))
    op('parallelScores',width/64)
    op('mixValues',grid(width))
    op('prepareRow',1,2112,0,width)
    project('attn.Wo',2688)
    op('residual',grid(width),2688)
    norm('mlp_norm')
    project('mlp.Wi',3264)
    op('prepareRow',1,3264,0,576)
    project('mlp.Wo',576)
    op('residual',grid(width),576)
  }
  prefix='model.'
  norm('final_norm')
  prefix='lm_head.'
  project('dense',0)
  op('activate',grid(width))
  norm('norm')
  prefix=''
  project('model.embeddings.tok_embeddings',0,tensors['output.bias']!.offset/4)
  if(mixed)op('matchRows',1,trace?meta.layers*cap*meta.width:0)
  for (const name of ['maxima','weights','prefixes','frequencies'])
    op(name,grid(Math.ceil(vocab/256)),Number(mixed&&name==='frequencies'))
  if (decode) op('decodeSymbol',1)
  return commands
}
