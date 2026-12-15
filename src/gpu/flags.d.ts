// TypeScript's DOM library exposes the WebGPU flag types but omits these
// namespace objects on versions that do not include the WebGPU constants.
declare const GPUBufferUsage: Readonly<Record<'STORAGE'|'COPY_SRC'|'COPY_DST'|'UNIFORM'|'MAP_READ'|'QUERY_RESOLVE', number>>
declare const GPUShaderStage: {readonly COMPUTE: number}
declare const GPUMapMode: {readonly READ: number}
