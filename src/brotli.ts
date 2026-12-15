// Brotli 1.2.1 compiled to freestanding WASM (wasm/brotli). Browsers offer
// no Brotli streams, so Squish ships its own. The module is fetched on first
// use and its bump allocator is reset by every call.
interface Exports {
  memory:WebAssembly.Memory
  input(n:number):number
  output():number
  compress(data:number,n:number,quality:number,lgwin:number):number
  decompress(data:number,n:number,cap:number):number
}
let module:Promise<Exports>|undefined
let source:()=>Promise<BufferSource>=async()=>{
  const root=document.querySelector('#decompress')?'../':'./'
  const response=await fetch(new URL(root+'brotli.wasm',document.baseURI))
  if(!response.ok)throw Error('Brotli is unavailable.')
  return response.arrayBuffer()
}
// Tests and tools load the module from disk.
export function brotliSource(load:()=>Promise<BufferSource>){source=load;module=undefined}
function instance(){
  module??=source().then(b=>WebAssembly.instantiate(b)).then(r=>r.instance.exports as unknown as Exports)
  module.catch(()=>{module=undefined})
  return module
}
function put(x:Exports,data:Uint8Array){
  const at=x.input(data.length)
  if(!at)throw Error('Out of memory')
  new Uint8Array(x.memory.buffer,at,data.length).set(data)
  return at
}
// Quality 11 and a 4 MiB window, as the command line tool uses by default.
export async function brotliCompress(data:Uint8Array){
  const x=await instance()
  const n=x.compress(put(x,data),data.length,11,22)
  if(!n)throw Error('Brotli compression failed')
  return new Uint8Array(x.memory.buffer,x.output(),n).slice()
}
// Decodes at most `cap` bytes; corrupt input or more output fails.
export async function brotliDecompress(data:Uint8Array,cap:number){
  const x=await instance()
  const n=x.decompress(put(x,data),data.length,cap)
  if(n<0)throw Error('Invalid Brotli data or length.')
  return new Uint8Array(x.memory.buffer,x.output(),n).slice()
}
