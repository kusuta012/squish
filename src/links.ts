import {fragment,unfragment} from './container.ts'

// Old full-file links always start with U (the high six bits of 'S').
// One URL character now carries the constant part of the binary header.
// Keep the checksum, model flags and payload verbatim.
const headers:Record<string,number[]>={
  s:[83,81,2,0], d:[83,81,2,1], b:[83,81,2,4],
  '3':[83,81,3], '4':[83,81,4], '5':[83,81,5],
  f:[83,81,0x62], n:[83,81,0x64], m:[83,81,0x63],
}
export function textHash(file:Uint8Array){
  for(const [tag,header] of Object.entries(headers)){
    if(header.every((byte,i)=>file[i]===byte))
      return '#'+tag+fragment(file.subarray(header.length)).slice(1)
  }
  return fragment(file)
}
export function textBytes(hash:string){
  const header=headers[hash[1]!]
  if(!hash.startsWith('#')||!header)return unfragment(hash)
  const body=unfragment('#'+hash.slice(2))
  const file=new Uint8Array(header.length+body.length)
  file.set(header)
  file.set(body,header.length)
  return file
}
