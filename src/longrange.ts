// R7 long-range layer, mirroring reference/longrange.py. Long byte matches
// are coded as back-references; literal runs go through the neural coder.
import type { BPE } from './bpe.ts'
import type { Mark } from './codec.ts'

export const MIN=24
const BUCKETS=1<<16,DEPTH=64
// Largest decoded size a long-range file may claim.
export const LIMIT=1<<27
export interface Match { gap:number, length:number, distance:number }
// A copied span shown in the heatmap. It has no token or probability.
export interface Copy { copy:Uint8Array }
export type Item=Mark|Copy

function bucket(data:Uint8Array,i:number){
  let h=2166136261
  for(let k=i;k<i+MIN;k++)h=Math.imul(h^data[k]!,16777619)
  return ((h^(h>>>16))&(BUCKETS-1))>>>0
}
const boundary=(data:Uint8Array,i:number)=>i===data.length||(data[i]!&0xc0)!==0x80

// Greedy longest match over a hash chain; ties keep the nearest source.
export function parse(data:Uint8Array,minimum=MIN){
  if(minimum<MIN)throw RangeError('Matches are at least '+MIN+' bytes')
  const n=data.length
  const head=new Int32Array(BUCKETS).fill(-1),prev=new Int32Array(n).fill(-1)
  const insert=(i:number)=>{
    if(i+MIN>n)return
    const b=bucket(data,i)
    prev[i]=head[b]!
    head[b]=i
  }
  const matches:Match[]=[],runs:Uint8Array[]=[]
  let start=0,i=0
  while(i+minimum<=n){
    let best=0,distance=0
    if(boundary(data,i)){
      for(let j=head[bucket(data,i)]!,depth=0;j>=0&&depth<DEPTH;j=prev[j]!,depth++){
        let length=0
        while(i+length<n&&data[j+length]===data[i+length])length++
        while(length&&!boundary(data,i+length))length--
        if(length>best){best=length;distance=i-j}
      }
    }
    if(best>=minimum){
      runs.push(data.subarray(start,i))
      matches.push({gap:i-start,length:best,distance})
      for(let k=i;k<i+best;k++)insert(k)
      i=start=i+best
    }else insert(i++)
  }
  runs.push(data.subarray(start))
  return {matches,runs}
}

const invalid=()=>Error('Invalid long-range data.')
// Rebuilds output in order as literal tokens arrive, inserting each copy
// as soon as the literal bytes before it are complete. Rejects tokens that
// cross a run boundary, so the heatmap and the file always agree.
export class Weaver {
  private out=new Uint8Array(1024)
  private size=0
  private literal=0
  private next=0
  private boundary:number
  private pending:number|undefined
  private tokenizer:BPE
  private matches:readonly Match[]
  constructor(tokenizer:BPE,matches:readonly Match[]){
    this.tokenizer=tokenizer
    this.matches=matches
    this.boundary=matches[0]?.gap??Infinity
  }
  private push(data:Uint8Array){
    if(this.size+data.length>LIMIT)throw invalid()
    if(this.size+data.length>this.out.length){
      const grown=new Uint8Array(Math.min(LIMIT,Math.max(2*this.out.length,this.size+data.length)))
      grown.set(this.out.subarray(0,this.size))
      this.out=grown
    }
    this.out.set(data,this.size)
    this.size+=data.length
  }
  private copies(items:Item[]){
    while(this.literal===this.boundary){
      const {length,distance}=this.matches[this.next++]!
      if(distance>this.size)throw invalid()
      const start=this.size
      this.push(new Uint8Array(length))
      for(let k=start;k<start+length;k++)this.out[k]=this.out[k-distance]!
      items.push({copy:this.out.slice(start,start+length)})
      this.boundary=this.next<this.matches.length?this.literal+this.matches[this.next]!.gap:Infinity
    }
  }
  feed(marks:readonly Mark[]){
    const items:Item[]=[]
    const ids=marks.map(t=>t.id)
    const skip=this.pending===undefined?0:1
    if(skip)ids.unshift(this.pending!)
    let index=0
    for(const part of this.tokenizer.tokenBytes(ids,true)){
      if(index>=skip){
        this.push(part)
        this.literal+=part.length
        if(this.literal>this.boundary)throw invalid()
        items.push(marks[index-skip]!)
        this.copies(items)
      }
      this.pending=part.length===0?ids[index]:undefined
      index++
    }
    return items
  }
  finish(){
    const items:Item[]=[]
    this.copies(items)
    if(this.next<this.matches.length||this.pending!==undefined)throw invalid()
    return items
  }
  bytes(){return this.out.subarray(0,this.size)}
}
