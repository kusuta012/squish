// V4 attention over a 1,024-position window with 4 pinned sinks
// (tests/reference/golden/v4). K and V enter the
// cache unrotated, in a ring after the sinks (see slots()); Balanced
// and Max keep each head's row as packed int8. Queries and window keys
// rotate relative to a base that advances CACHE positions at a time, so no
// rotation exceeds 2*CACHE-1. Sinks rotate per query as if they sat directly
// before the oldest window row. Balanced layers other than every third see
// the last 64 positions and no sinks.
var<workgroup> scores4:array<i32,1024>;

// A block of span rows writes all its keys before any of them attends, so
// the ring keeps CACHE-1+span slots: the oldest row the first query needs
// survives the newest row of the block. Decoding (span 1) uses CACHE.
fn slots() -> u32 { return CACHE-1u+p.span; }
fn slot(pos:u32) -> u32 { return select(PINS+(pos-PINS)%(slots()-PINS),pos,pos<PINS); }
const HEAD_WORDS4=select(KV8_HEAD_WORDS,HEAD,FAST);
const KV_WORDS4=(KV/HEAD)*HEAD_WORDS4;
fn readKV4(base:u32,d:u32) -> i32 {
  if FAST { return kv[base+d]; }
  return kv8Read(base,d);
}
fn cacheSlot(row:u32,pos:u32) -> u32 { return (((row/p.span)*LAYERS+p.layer)*slots()+slot(pos))*KV_WORDS4*2u; }
fn ropeBase(pos:u32) -> u32 { return select(0u,CACHE*(pos/CACHE-1u),pos>=2u*CACHE); }

struct Keys { sinks:u32, first:u32, count:u32, virt:u32, base:u32 }
fn keysFor(pos:u32) -> Keys {
  let local=BALANCED && p.layer%3u!=0u;
  let span=select(CACHE,64u,local);
  let pins=select(PINS,0u,local);
  let base=ropeBase(pos);
  let sinks=min(pins,pos+1u);
  let first=max(pins,select(0u,pos+1u+pins-span,pos+1u+pins>span));
  let inWindow=select(0u,pos+1u-first,first<=pos);
  let virt=select(0u,pos-base-(span-1u),pos-base>span-1u);
  return Keys(sinks,first,sinks+inWindow,virt,base);
}
// Cache position and rotation row of key j: sinks first, then the window.
fn keyAt(k:Keys,j:u32) -> vec2u {
  if j<k.sinks { return vec2u(j,k.virt+j); }
  let t=k.first+j-k.sinks;
  return vec2u(t,t-k.base);
}
fn clampKey(x:i32) -> i32 { return clamp(x,-8388608i,8388608i); }

@compute @workgroup_size(64)
fn rotary4(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH+KV || !activeRow(id.y) {return;}
  let b=id.y*STRIDE;
  let pos=position(id.y);
  if id.x>=WIDTH {
    if !FAST {return;}
    let i=id.x-WIDTH;
    let c=cacheSlot(id.y,pos);
    kv[c+i]=scratch[b+KOFF+i];
    kv[c+KV+i]=scratch[b+1920u+i];
    return;
  }
  let j=id.x%HEAD;
  if j>=ROT && j<2u*ROT {return;}
  let at=b+1152u+id.x;
  let rel=pos-ropeBase(pos);
  var a=scratch[at];
  var z=0i;
  if j<ROT {
    let c=val(COS_LUT+rel*ROT+j);
    let s=val(SIN_LUT+rel*ROT+j);
    let v=scratch[at+ROT];
    z=roundShift(plus(signedProduct(a,s),signedProduct(v,c)),16u);
    a=roundShift(minus(signedProduct(a,c),signedProduct(v,s)),16u);
  }
  scratch[at]=clampKey(a);
  if j<ROT {scratch[at+ROT]=clampKey(z);}
}

// Quantize directly from projection scratch. No intermediate i32 K/V
// write may touch the compact cache, even for the last head of a block.
@compute @workgroup_size(64)
fn quantizeKV(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
  let offset=select(KOFF,1920u,group.x>=KV/HEAD)+(group.x%(KV/HEAD))*HEAD;
  let base=cacheSlot(group.y,position(group.y))+group.x*HEAD_WORDS4;
  kv8WriteHead(base,lane,scratch[group.y*STRIDE+offset+lane],activeRow(group.y));
}

// Max has three query heads per KV head. Fan a full window out over
// 16 workgroups and rotate each key just once for the three dot products.
// Both operands are clamped to +/-2^23. Splitting at bit 12 lets us
// accumulate all 64 products before doing any two-word arithmetic:
// low <= 64*4095^2, |cross| <= 128*4095*2048, |high| <= 64*2048^2.
fn parts4(x:i32,y:i32) -> vec3i {
  let xl=x&4095i;
  let yl=y&4095i;
  let xh=x>>12u;
  let yh=y>>12u;
  return vec3i(xl*yl,xl*yh+xh*yl,xh*yh);
}
fn finishDot4(sum:vec3i) -> i32 {
  let mid=shiftLeft(extend(sum.y),12u);
  let high=shiftLeft(extend(sum.z),24u);
  return roundShift(plus(extend(sum.x),plus(mid,high)),19u);
}

@compute @workgroup_size(64)
fn groupedScores4(@builtin(global_invocation_id) id:vec3u) {
  let j=id.x%CACHE;
  let keys=keysFor(position(id.y));
  if j>=keys.count || !activeRow(id.y) {return;}
  let head=id.x/CACHE;
  let b=id.y*STRIDE;
  let at=keyAt(keys,j);
  let k=cacheSlot(id.y,at.x)+head*HEAD_WORDS4;
  let q=b+1152u+head*GROUP*HEAD;
  var x=vec3i(0i);
  var y=vec3i(0i);
  var z=vec3i(0i);
  for(var d=0u;d<ROT;d++){
    let c=val(COS_LUT+at.y*ROT+d);
    let s=val(SIN_LUT+at.y*ROT+d);
    let a=readKV4(k,d);
    let v=readKV4(k,d+ROT);
    let ra=clampKey(roundShift(minus(signedProduct(a,c),signedProduct(v,s)),16u));
    let rz=clampKey(roundShift(plus(signedProduct(a,s),signedProduct(v,c)),16u));
    let i=q+d;
    x+=parts4(scratch[i],ra)+parts4(scratch[i+ROT],rz);
    y+=parts4(scratch[i+HEAD],ra)+parts4(scratch[i+HEAD+ROT],rz);
    z+=parts4(scratch[i+2u*HEAD],ra)+parts4(scratch[i+2u*HEAD+ROT],rz);
  }
  let offset=b+SCORES+CACHE*head*GROUP+j;
  scratch[offset]=finishDot4(x);
  scratch[offset+CACHE]=finishDot4(y);
  scratch[offset+2u*CACHE]=finishDot4(z);
}

@compute @workgroup_size(64)
fn parallelScores4(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
  let b=group.y*STRIDE;
  let h=group.x;
  let offset=b+SCORES+CACHE*h;
  let keys=keysFor(position(group.y));
  let count=select(0u,keys.count,activeRow(group.y));
  let q=b+1152u+h*HEAD;
  var high=-2147483647i;
  for(var j=lane;j<count;j+=64u){
    if GROUP==3u {
      let score=scratch[offset+j];
      high=max(high,score);
      scores4[j]=score;
      continue;
    }
    let at=keyAt(keys,j);
    let k=cacheSlot(group.y,at.x)+(h/GROUP)*HEAD_WORDS4;
    var acc=small(0u);
    for(var d=0u;d<ROT;d++){
      let c=val(COS_LUT+at.y*ROT+d);
      let s=val(SIN_LUT+at.y*ROT+d);
      let a=readKV4(k,d);
      let v=readKV4(k,d+ROT);
      let ra=clampKey(roundShift(minus(signedProduct(a,c),signedProduct(v,s)),16u));
      let rz=clampKey(roundShift(plus(signedProduct(a,s),signedProduct(v,c)),16u));
      acc=plus(acc,plus(signedProduct(scratch[q+d],ra),signedProduct(scratch[q+d+ROT],rz)));
    }
    for(var d=2u*ROT;d<HEAD;d++){
      acc=plus(acc,signedProduct(scratch[q+d],clampKey(readKV4(k,d))));
    }
    var score=0i;
    if FAST {score=divideSigned(acc,370728u);}
    else {score=roundShift(acc,19u);}
    high=max(high,score);
    scores4[j]=score;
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
  for(var j=lane;j<count;j+=64u){
    let weight=table(EXP_LUT,u32(high)-u32(scores4[j]));
    scratch[offset+j]=weight;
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

fn attentionMean(sum:Wide,den:u32) -> i32 {
  if den==0u { return roundShift(sum,32u); }
  return divideSigned(sum,den);
}

@compute @workgroup_size(64)
fn mixValues4(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH || !activeRow(id.y) {return;}
  let b=id.y*STRIDE;
  let h=id.x/HEAD;
  let offset=b+SCORES+CACHE*h;
  let keys=keysFor(position(id.y));
  var acc=small(0u);
  for(var j=0u;j<keys.count;j++){
    let t=keyAt(keys,j).x;
    acc=plus(acc,signedProduct(scratch[offset+j],readKV4(cacheSlot(id.y,t)+KV_WORDS4+(h/GROUP)*HEAD_WORDS4,id.x%HEAD)));
  }
  scratch[b+2112u+id.x]=attentionMean(acc,u32(scratch[b+PEAK+1u+h]));
}

// A value is shared by the same three heads. Stripes sum disjoint keys
// in two-word precision, with only one division per output at the end.
var<workgroup> sums4:array<Wide,768>;
fn weighted4(w:i32,v:i32) -> Wide {
  // Attention weights are nonnegative. Sign-extend v above bit 31.
  let p64=product(u32(w),u32(v));
  return Wide(p64.x,p64.y-select(0u,u32(w),v<0i));
}
@compute @workgroup_size(256)
fn groupedValues4(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
  let b=group.y*STRIDE;
  let h=group.x*GROUP;
  let offset=b+SCORES+CACHE*h;
  let keys=keysFor(position(group.y));
  let count=select(0u,keys.count,activeRow(group.y));
  let head=KV_WORDS4+group.x*HEAD_WORDS4;
  var x=small(0u);
  var y=small(0u);
  var z=small(0u);
  // One stripe per sink. Subsequent keys advance by four ring slots.
  let base=cacheSlot(group.y,0u)+head;
  let stripe=lane/HEAD;
  var t=slot(keys.first+stripe);
  for(var j=stripe;j<count;j+=4u){
    let k=base+select(t,stripe,j<PINS)*(KV_WORDS4*2u);
    if j>=PINS {
      t+=4u;
      if t>=slots() { t-=slots()-PINS; }
    }
    let v=readKV4(k,lane%HEAD);
    x=plus(x,weighted4(scratch[offset+j],v));
    y=plus(y,weighted4(scratch[offset+CACHE+j],v));
    z=plus(z,weighted4(scratch[offset+2u*CACHE+j],v));
  }
  sums4[lane]=x;
  sums4[lane+256u]=y;
  sums4[lane+512u]=z;
  workgroupBarrier();
  if lane<3u*HEAD && count>0u {
    let i=(lane/HEAD)*256u+lane%HEAD;
    let sum=plus(plus(sums4[i],sums4[i+64u]),plus(sums4[i+128u],sums4[i+192u]));
    scratch[b+2112u+h*HEAD+lane]=attentionMean(sum,u32(scratch[b+PEAK+1u+h+lane/HEAD]));
  }
}
