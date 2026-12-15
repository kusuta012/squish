import entries from '../golden/registry.json' with {type:'json'}

// Frozen and append-only. An index names a model (pinned by full hashes)
// and the priming prefix its chunks start after. Never edit or reorder.
export interface Entry {
  index:number
  mode:'fast'|'balanced'|'max'
  modelId:string
  modelSha256:string
  bpeSha256:string
  text:string
  prefix:number[]
}
export const registry=entries as Entry[]

// New files use the newest entry for the selected model.
export function latest(mode:Entry['mode']) {
  return registry.filter(e=>e.mode===mode).at(-1)!
}
export function entry(index:number) {
  const found=registry[index]
  if(!found||found.index!==index)throw Error('This file needs a newer version of Squish (unknown model registry entry).')
  return found
}
