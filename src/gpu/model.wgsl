// Model-specific constants and byte offsets are generated from the manifest.
// Every dispatch has one y row per (stream, position), independent of x tiling.
struct Params {
  span:u32, cap:u32, layer:u32, capture:u32,
  src:u32, dst:u32, cols:u32, rows:u32,
  matrix:u32, bias:u32, start:u32, decoding:u32,
}
@group(0) @binding(0) var<storage,read> wa:array<u32>;
@group(0) @binding(1) var<storage,read> wb:array<u32>;
@group(0) @binding(2) var<storage,read_write> scratch:array<i32>;
@group(0) @binding(3) var<storage,read_write> kv:array<i32>;
@group(0) @binding(4) var<storage,read_write> distribution:array<u32>;
@group(0) @binding(5) var<storage,read_write> io:array<u32>;
@group(0) @binding(6) var<storage,read_write> layers:array<i32>;
@group(0) @binding(7) var<uniform> p:Params;

const PACK=6336u;
const PEAK=6720u;
const IO_STRIDE=1568u;
const TOKENS=16u;
const PAYLOAD=544u;
const MASS=16777216u;

fn word(i:u32) -> u32 {
  if i < 16777216u { return wa[i]; }
  return wb[i-16777216u];
}
fn val(i:u32) -> i32 { return bitcast<i32>(word(i)); }
fn streamBase(row:u32) -> u32 { return (row/p.span)*IO_STRIDE; }
fn position(row:u32) -> u32 {
  if p.decoding!=0u { return io[streamBase(row)+1u]; }
  return p.start+row%p.span;
}
fn activeRow(row:u32) -> bool { return position(row)<io[streamBase(row)]; }
fn cacheIndex(row:u32,pos:u32) -> u32 {
  return (((row/p.span)*LAYERS+p.layer)*p.cap+pos)*KV*2u;
}
fn table(offset:u32,z:u32) -> i32 {
  let i=offset+(min(z,1048576u)>>8u);
  let left=val(i);
  let delta=(val(i+1u)-left)*i32(min(z,1048576u)&255u);
  return left+(delta+sign(delta)*128i)/256i;
}
fn activation(x:i32) -> i32 {
  let a=table(SIG,u32(abs(x)));
  return fixedMul(x,select(a,65536i-a,x<0i));
}

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH || !activeRow(id.y) { return; }
  // V4 scoring uploads only the tokens of the current block.
  let token=io[streamBase(id.y)+TOKENS+position(id.y)-select(0u,p.start,V4&&p.decoding==0u)];
  let offset=token*WIDTH+id.x;
  let w=extractBits(val(EMBED+offset/4u),8u*(offset%4u),8u);
  let scale=val(EMBED+WIDTH*VOCAB/4u+token);
  scratch[id.y*STRIDE+id.x]=roundShift(signedProduct(w,scale),8u);
}

@compute @workgroup_size(64)
fn project(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=p.rows || !activeRow(id.y) { return; }
  let b=id.y*STRIDE;
  let words=p.cols/4u;
  let offset=p.matrix+id.x*words;
  var acc=0i;
  for(var j=0u;j<words;j++){
    acc+=dot4I8Packed(word(offset+j),u32(scratch[b+PACK+j]));
  }
  storeProjection(id,acc);
}
fn storeProjection(id:vec3u,acc:i32) {
  let b=id.y*STRIDE;
  let words=p.cols/4u;
  let scale=val(p.matrix+p.rows*words+id.x);
  // The quotient fits 31 bits. Divide by 2^8 then 127, flooring once
  // after adding half of 32512 to the unsigned product.
  let numerator=shiftRight(plus(product(u32(abs(acc)),u32(scale)),small(16256u)),8u);
  let hi=numerator.y;
  let mid=(hi<<16u)|(numerator.x>>16u);
  let unit=((mid/127u)<<16u)+(((mid%127u)<<16u)+(numerator.x&65535u))/127u;
  var value=fixedMul(sign(acc)*i32(unit),scratch[b+PEAK]);
  if p.bias!=0u {value=clip64(plus(extend(value),extend(val(p.bias+id.x))));}
  if p.rows==VOCAB {
    distribution[id.y*VOCAB+id.x]=u32(value);
  } else if FAST && p.rows==3u*WIDTH {
    let group=id.x/(3u*HEAD);
    let part=(id.x/HEAD)%3u;
    let base=select(1152u,select(1728u,1920u,part==2u),part!=0u);
    scratch[b+base+group*HEAD+id.x%HEAD]=value;
  } else {
    scratch[b+p.dst+id.x]=value;
  }
}

@compute @workgroup_size(64)
fn rotary(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH+KV || !activeRow(id.y) {return;}
  let b=id.y*STRIDE;
  let key=id.x>=WIDTH;
  let i=select(id.x,id.x-WIDTH,key);
  let base=b+select(1152u,KOFF,key);
  let j=i%HEAD;
  let pos=position(id.y);
  if key { kv[cacheIndex(id.y,pos)+KV+i]=scratch[b+1920u+i]; }
  if j>=ROT && j<2u*ROT {return;}
  var a=scratch[base+i];
  var z=0i;
  if j<ROT {
    let c=val(COS_LUT+pos*ROT+j);
    let s=val(SIN_LUT+pos*ROT+j);
    let v=scratch[base+i+ROT];
    z=roundShift(plus(signedProduct(a,s),signedProduct(v,c)),16u);
    a=roundShift(minus(signedProduct(a,c),signedProduct(v,s)),16u);
  }
  a=clamp(a,-8388608i,8388608i);
  z=clamp(z,-8388608i,8388608i);
  if key {
    kv[cacheIndex(id.y,pos)+i]=a;
    if j<ROT {kv[cacheIndex(id.y,pos)+i+ROT]=z;}
  } else {
    scratch[base+i]=a;
    if j<ROT {scratch[base+i+ROT]=z;}
  }
}

@compute @workgroup_size(64)
fn mixValues(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH || !activeRow(id.y) {return;}
  let b=id.y*STRIDE;
  let h=id.x/HEAD;
  let offset=b+SCORES+512u*h;
  var acc=small(0u);
  let end=position(id.y);
  for(var t=windowStart(end+1u);t<=end;t++){
    let j=cacheIndex(id.y,t)+KV+(h/GROUP)*HEAD+id.x%HEAD;
    acc=plus(acc,signedProduct(scratch[offset+t],kv[j]));
  }
  scratch[b+2112u+id.x]=divideSigned(acc,u32(scratch[b+PEAK+1u+h]));
}

@compute @workgroup_size(64)
fn residual(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH || !activeRow(id.y) {return;}
  let b=id.y*STRIDE+id.x;
  var x=plus(extend(scratch[b]),extend(scratch[b+p.src]));
  if FAST { x=plus(x,extend(scratch[b+2688u])); }
  scratch[b]=clip64(x);
  if p.capture!=0u && p.src==576u {
    layers[(p.layer*p.cap+position(id.y)-select(0u,p.start,V4))*WIDTH+id.x]=scratch[b];
  }
}

// Balanced prediction head: GELU in place on x.
@compute @workgroup_size(64)
fn activate(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH || !activeRow(id.y) {return;}
  scratch[id.y*STRIDE+id.x]=activation(scratch[id.y*STRIDE+id.x]);
}
