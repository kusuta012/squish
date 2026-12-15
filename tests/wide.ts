import wide from '../src/gpu/wide.wgsl?raw'

// Validate the shader on values straddling 16-, 31-, 32- and 63-bit boundaries.
export async function checkWide(device: GPUDevice) {
  const module = device.createShaderModule({code: wide+`
    @group(0) @binding(0) var<storage,read_write> data:array<u32>;
    @compute @workgroup_size(64)
    fn check(@builtin(global_invocation_id) id:vec3u) {
      let i=id.x*8u;
      if i>=arrayLength(&data) { return; }
      let a=data[i];
      let b=data[i+1u];
      let c=data[i+2u];
      let p=product(a,b);
      data[i+3u]=p.x;
      data[i+4u]=p.y;
      let q=quotient(p,small(c));
      data[i+5u]=q.x;
      data[i+6u]=q.y;
      data[i+7u]=u32(divideSigned(signedProduct(i32(a),i32(b)),c));
    }`})
  const pipeline = await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'check'}})
  const cases = [0,1,2,32768,65535,65536,65537,0x7fffffff,0x80000000,0xffff0001,0xffffffff]
  const inputs: number[] = [], expected: number[] = []
  for (const a of cases) for (const b of cases) for (const c of cases.slice(1)) {
    const p = BigInt(a)*BigInt(b), q = p/BigInt(c)
    const s = BigInt(a|0)*BigInt(b|0)
    const v = Number((s+(s<0n?-1n:1n)*(BigInt(c)/2n))/BigInt(c))
    inputs.push(a,b,c,0,0,0,0,0)
    expected.push(a,b,c,Number(p&0xffffffffn),Number(p>>32n),Number(q&0xffffffffn),
      Number(q>>32n),Math.min(2147483647,Math.max(-2147483647,v))>>>0)
  }
  const size = inputs.length*4
  const storage = device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC|GPUBufferUsage.COPY_DST})
  const read = device.createBuffer({size,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ})
  device.queue.writeBuffer(storage,0,Uint32Array.from(inputs))
  const group = device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[{binding:0,resource:{buffer:storage}}]})
  const cmd = device.createCommandEncoder()
  const pass = cmd.beginComputePass()
  pass.setPipeline(pipeline)
  pass.setBindGroup(0,group)
  pass.dispatchWorkgroups(Math.ceil(inputs.length/512))
  pass.end()
  cmd.copyBufferToBuffer(storage,0,read,0,size)
  device.queue.submit([cmd.finish()])
  await read.mapAsync(GPUMapMode.READ)
  const out = new Uint32Array(read.getMappedRange())
  try {
    for (const [i,v] of expected.entries()) {
      if (out[i]!==v) throw new Error(`wide arithmetic ${i}: ${out[i]} != ${v}`)
    }
  } finally {
    read.unmap()
    read.destroy()
    storage.destroy()
  }
}
