// One 64-lane workgroup per independent position. Keep reductions in
// workgroup memory. The inclusive range of the whole sum fits signed 64 bits.
var<workgroup> partial:array<Wide,64>;
var<workgroup> maxima64:array<u32,64>;
var<workgroup> values:array<i32,1536>;
var<workgroup> normShift:u32;
var<workgroup> inverse:i32;

fn reduceTotal(lane:u32,value:Wide) -> Wide {
  partial[lane]=value;
  workgroupBarrier();
  for(var delta=32u;delta>0u;delta=delta>>1u) {
    if lane<delta { partial[lane]=plus(partial[lane],partial[lane+delta]); }
    workgroupBarrier();
  }
  let answer=partial[0];
  workgroupBarrier();
  return answer;
}
fn reducePeak(lane:u32,value:u32) -> u32 {
  maxima64[lane]=value;
  workgroupBarrier();
  for(var delta=32u;delta>0u;delta=delta>>1u) {
    if lane<delta { maxima64[lane]=max(maxima64[lane],maxima64[lane+delta]); }
    workgroupBarrier();
  }
  let answer=maxima64[0];
  workgroupBarrier();
  return answer;
}

@compute @workgroup_size(64)
fn prepareRow(@builtin(local_invocation_index) lane:u32,@builtin(workgroup_id) group:vec3u) {
  let b=group.y*STRIDE;
  var localPeak=1u;
  if p.matrix!=0u {
    var mean=0i;
    if FAST || BALANCED {
      var sum=small(0u);
      for(var i=lane;i<WIDTH;i+=64u){sum=plus(sum,extend(scratch[b+i]));}
      mean=divideSigned(reduceTotal(lane,sum),WIDTH);
    }
    for(var i=lane;i<WIDTH;i+=64u){
      let x=clip64(minus(extend(scratch[b+i]),extend(mean)));
      values[i]=x;
      localPeak=max(localPeak,u32(abs(x)));
    }
    let m=reducePeak(lane,localPeak);
    let d=1u<<(max(26u,32u-countLeadingZeros(m))-26u);
    var squares=small(0u);
    for(var i=lane;i<WIDTH;i+=64u){
      let x=values[i];
      let reduced=sign(x)*i32((u32(abs(x))+d/2u)/d);
      values[i]=reduced;
      squares=plus(squares,signedProduct(reduced,reduced));
    }
    let ss=reduceTotal(lane,squares);
    if lane==0u {
      let ms=plus(quotient(plus(ss,small(WIDTH/2u)),small(WIDTH)),small((42950u+d*d/2u)/(d*d)));
      let e=topBit(ms)&0xfffffffeu;
      let shift=e-10u;
      let index=shiftRight(ms,shift).x;
      let frac=minus(ms,shiftLeft(small(index),shift));
      let left=val(RSQ+index-1024u);
      let right=val(RSQ+index-1023u);
      inverse=left-roundShift(times(frac,u32(left-right)),shift);
      normShift=14u+e/2u;
    }
    workgroupBarrier();
    localPeak=1u;
    for(var i=lane;i<WIDTH;i+=64u){
      let unit=roundShift(signedProduct(values[i],inverse),normShift);
      var h=fixedMul(unit,val(p.matrix+i));
      if FAST {h=clip64(plus(extend(h),extend(val(p.bias+i))));}
      values[i]=h;
      if p.rows!=0u {scratch[b+i]=h;}
      localPeak=max(localPeak,u32(abs(h)));
    }
  } else {
    for(var i=lane;i<p.cols;i+=64u) {
      var value=scratch[b+p.src+i];
      if p.src==3264u {
        value=activation(value);
        if !FAST { value=fixedMul(value,scratch[b+UP+i]); }
      }
      values[i]=value;
      localPeak=max(localPeak,u32(abs(value)));
    }
  }
  let peak=reducePeak(lane,localPeak);
  if lane==0u {scratch[b+PEAK]=i32(peak);}
  for(var j=lane;j<p.cols/4u;j+=64u){
    var packedWord=0u;
    for(var i=0u;i<4u;i++){
      let x=values[j*4u+i];
      var a=0i;
      if peak<=33554431u { a=sign(x)*i32((u32(abs(x))*127u+peak/2u)/peak); }
      else { a=divideSigned(signedProduct(x,127i),peak); }
      packedWord|=(u32(a)&255u)<<(i*8u);
    }
    scratch[b+PACK+j]=i32(packedWord);
  }
}
