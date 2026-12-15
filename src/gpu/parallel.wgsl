// One workgroup per query/head. Causal keys are independent. Every lane
// participates in reductions, including the padded lanes in short streams.
var<workgroup> scoresLocal:array<i32,512>;
// Balanced layers other than every third see the last 64 positions.
fn windowStart(count:u32) -> u32 {
  if BALANCED && p.layer%3u!=0u && count>64u { return count-64u; }
  return 0u;
}
var<workgroup> aggregate:array<i32,64>;
@compute @workgroup_size(64)
fn parallelScores(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
  let b=group.y*STRIDE;
  let h=group.x;
  let offset=b+SCORES+512u*h;
  let count=select(0u,position(group.y)+1u,activeRow(group.y));
  let first=windowStart(count);
  var high=-2147483647i;
  for(var t=first+lane;t<count;t+=64u){
    var acc=small(0u);
    let k=cacheIndex(group.y,t)+(h/GROUP)*HEAD;
    for(var j=0u;j<HEAD;j++){
      acc=plus(acc,signedProduct(scratch[b+1152u+h*HEAD+j],kv[k+j]));
    }
    var score=0i;
    if FAST {score=divideSigned(acc,370728u);}
    else {score=roundShift(acc,19u);}
    high=max(high,score);
    scoresLocal[t]=score;
  }
  aggregate[lane]=high;
  workgroupBarrier();
  for(var delta=32u;delta>0u;delta=delta>>1u){
    if lane<delta {aggregate[lane]=max(aggregate[lane],aggregate[lane+delta]);}
    workgroupBarrier();
  }
  high=aggregate[0];
  workgroupBarrier();
  var total=0u;
  for(var t=first+lane;t<count;t+=64u){
    let weight=table(EXP_LUT,u32(high)-u32(scoresLocal[t]));
    scratch[offset+t]=weight;
    total+=u32(weight);
  }
  aggregate[lane]=i32(total);
  workgroupBarrier();
  for(var delta=32u;delta>0u;delta=delta>>1u){
    if lane<delta {aggregate[lane]=i32(u32(aggregate[lane])+u32(aggregate[lane+delta]));}
    workgroupBarrier();
  }
  if lane==0u {scratch[b+PEAK+1u+h]=aggregate[0];}
}
