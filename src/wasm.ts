export interface Metadata {
  mode: string
  modelId: string
  modelSha256: string
  bpeSha256: string
  width: number
  vocab: number
  layers: number
  ids: number[]
  fingerprint: string
}

export interface Engine {
  memory: WebAssembly.Memory
  __heap_base: WebAssembly.Global
  step: (token: number, position: number) => number
  mix: (token:number, position:number) => void
  trace: (layer: number) => number
  begin: (bytes: number) => void
  symbol: (token: number) => number
  buffer: () => number
  committed?: () => number
  finish: () => number
}

export async function sha256(data: Uint8Array<ArrayBuffer>) {
  const hash = await crypto.subtle.digest('SHA-256', data)
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2,'0')).join('')
}

export async function openModel(meta: Metadata, wasm: Uint8Array<ArrayBuffer>, weights: Uint8Array<ArrayBuffer>) {
  if (await sha256(weights) !== meta.modelSha256) throw new Error('Model checksum mismatch')
  const {instance} = await WebAssembly.instantiate(wasm)
  const engine = instance.exports as unknown as Engine
  const offset = Number(engine.__heap_base.value)
  const memory = engine.memory
  memory.grow(Math.ceil((offset+weights.byteLength-memory.buffer.byteLength)/65536))
  new Uint8Array(memory.buffer,offset,weights.byteLength).set(weights)
  return bindEngine(meta,engine)
}

export function bindEngine(meta:Metadata,engine:Engine) {
  const memory=engine.memory
  const buffer = new Uint8Array(memory.buffer,engine.buffer(),2048)

  // KV rows 0..primed.length hold [BOS, ...primed] until a step overwrites one.
  let primed:readonly number[]=[]
  let primedRows=0

  // Views returned by step and trace are valid until the next inference step.
  // The match model sees chunk-relative positions, so a priming prefix
  // only changes the language model's context.
  function step(token: number, position: number, mixed=false, offset=0) {
    if (!Number.isInteger(position) || position < 0 || position >= 512 ||
        !Number.isInteger(token) || token < 0 || token >= meta.vocab)
      throw new RangeError('Invalid token or position')
    if (position<primedRows) primedRows=0
    const pointer=engine.step(token,position)
    if(mixed)engine.mix(token,position-offset)
    return new Uint32Array(memory.buffer,pointer,meta.vocab)
  }

  // Run [BOS, ...prefix] once. Later chunks start at the last prefix token.
  function prime(prefix: readonly number[]) {
    const n=prefix.length
    if (primedRows===n && primed.every((t,i)=>t===prefix[i]) && primed.length===n) return
    for (let i=0;i<n;i++) step(i?prefix[i-1]!:0,i)
    primed=prefix.slice()
    primedRows=n
  }

  type Observe=(id:number,freq:number)=>void
  function run(count: number, data?: Uint8Array, ids?: readonly number[],observe?:Observe,mixed=false,prefix:readonly number[]=[]) {
    const n=prefix.length
    if (!Number.isInteger(count) || count < 0 || count+n > 512) throw new RangeError('Invalid chunk size')
    if (data) {
      if (!data.length || data.length > buffer.length) throw new RangeError('Invalid payload length')
      buffer.set(data)
    }
    prime(prefix)
    engine.begin(data?.length ?? 0)
    let token = n ? prefix[n-1]! : 0
    const result: number[] = []
    for (let i=0; i<count; i++) {
      const row=step(token,n+i,mixed,n)
      token = engine.symbol(ids?.[i] ?? 0)
      observe?.(token,row[token]!)
      result.push(token)
    }
    return result
  }

  return {
    step,
    committed:()=>engine.committed?.()??0,
    trace(layer: number) {
      if (!Number.isInteger(layer) || layer < 0 || layer >= meta.layers)
        throw new RangeError('Invalid layer')
      return new Int32Array(memory.buffer,engine.trace(layer),meta.width)
    },
    encode(ids: readonly number[],observe?:Observe,mixed=false,prefix:readonly number[]=[]) {
      run(ids.length,undefined,ids,observe,mixed,prefix)
      return buffer.slice(0,engine.finish())
    },
    decode(data: Uint8Array, count: number,observe?:Observe,mixed=false,prefix:readonly number[]=[]) {
      return run(count,data,undefined,observe,mixed,prefix)
    },
  }
}
