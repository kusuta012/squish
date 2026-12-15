import { BPE } from './bpe.ts'
import { openModel, sha256, type Metadata } from './wasm.ts'

export type AssetReader = (name: string) => Promise<Uint8Array<ArrayBuffer>>

export async function loadBackend(meta: Metadata, read: AssetReader) {
  const [binary, weights, data] = await Promise.all(
    [read('engine.wasm'), read('model.bin'), read('tokenizer.json')])
  if (await sha256(data) !== meta.bpeSha256) throw new Error('Tokenizer checksum mismatch')
  const tokenizer = new BPE(JSON.parse(new TextDecoder().decode(data)))
  const model = await openModel(meta,binary,weights)
  return {tokenizer, model}
}

export async function verifyRoundTrip(meta: Metadata, read: AssetReader, text: string) {
  const {tokenizer, model} = await loadBackend(meta,read)
  const ids = tokenizer.encode(text)
  const decoded: number[] = []
  let bytes = 0
  let encodeMs = 0, decodeMs = 0
  for (let i=0; i<ids.length; i+=256) {
    const part = ids.slice(i,i+256)
    const start = performance.now()
    const payload = model.encode(part)
    const split = performance.now()
    decoded.push(...model.decode(payload,part.length))
    const end = performance.now()
    encodeMs += split-start
    decodeMs += end-split
    bytes += payload.length
  }
  const output = tokenizer.decode(decoded)
  if (output !== text || ids.some((id,i)=>id!==decoded[i]))
    throw new Error('WASM round trip failed')
  return { mode: meta.mode, tokens: ids.length, bytes, encodeMs, decodeMs, output }
}
