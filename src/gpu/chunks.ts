import type { BPE } from '../bpe.ts'

// Cuts are token offsets. Only interpret UTF-8 and byte escapes after all
// chunks have been reassembled, since a hard cut can split either.
export function chunks(tokenizer:BPE, ids:readonly number[], target:number) {
  if (!Number.isInteger(target) || target<1 || target>512) throw new RangeError('Bad chunk size')
  const boundaries=Array.from(tokenizer.tokenBytes(ids),bytes=>{
    const last=bytes.at(-1)
    if (last===10 || last===13) return 2
    return last===46 || last===33 || last===63 ? 1 : 0
  })
  const result:number[][]=[]
  for (let start=0;start<ids.length;) {
    const limit=Math.min(start+target,ids.length)
    let cut=limit, priority=0
    if (limit<ids.length) {
      for (let i=limit;i>start+Math.floor(target*0.75);i--) {
        const score=boundaries[i-1]!
        if (score>priority) {
          priority=score
          cut=i
        }
      }
    }
    result.push(ids.slice(start,cut))
    start=cut
  }
  return result
}
