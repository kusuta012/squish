import assert from 'node:assert/strict'
import {test} from 'node:test'
import {memoryPlan,workQueue} from '../src/gpu/planner.ts'

const fast={mode:'fast',layers:6,width:128,vocab:50304}
const max={mode:'max',layers:30,width:576,vocab:49152}
const limits={maxStorageBufferBindingSize:384<<20,maxBufferSize:512<<20}

test('GPU planner bounds every stream allocation and balances long windows',()=>{
  assert.equal(memoryPlan(fast,limits,130).streams,64)
  const wide=memoryPlan(max,limits,130)
  assert.ok(wide.streams>=32&&wide.streams<=64)
  for(const n of [128,260,400,512]){
    const {streams,kvBytes}=memoryPlan(max,limits,n)
    assert.equal(kvBytes,streams*n*30*192*8)
    assert.ok(kvBytes<=limits.maxStorageBufferBindingSize)
  }
  const small=memoryPlan(max,{...limits,maxBufferSize:32<<20},256)
  assert.equal(small.streams,2)
  assert.throws(()=>memoryPlan(max,{...limits,maxStorageBufferBindingSize:1024},512),/stream/)
  for(const bad of [0,513,NaN,-1])assert.throws(()=>memoryPlan(max,limits,bad))
})

test('queue schedules jobs across files by length and restores original order',async()=>{
  const calls=[]
  const submit=workQueue(3,async jobs=>{
    calls.push(jobs.map(j=>j.id))
    return jobs.map(j=>j.id)
  })
  const ordered=await Promise.all([[2,6],[4,1,5],[3]].map(file=>submit(file.map(id=>({id,length:id})))))
  assert.deepEqual(ordered,[[2,6],[4,1,5],[3]])
  assert.deepEqual(calls,[[6,5,4],[3,2,1]])
})

test('an unsupported stream fails without stalling the other files',async()=>{
  const run=workQueue(n=>n>1?0:1,async jobs=>jobs)
  await assert.rejects(run([{length:2}]),/limit/)
  assert.deepEqual(await run([{length:1}]),[{length:1}])
})
