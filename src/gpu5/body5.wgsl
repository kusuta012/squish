struct Op {
  weights:u32,
  scales:u32,
  gain:u32,
  bias:u32,
  out:u32,
  base:u32,
  slots:u32,
  pins:u32,
  reach:u32,
}
struct Job {
  lanes:u32, span:u32, kvRows:u32, keys:u32,
  steps:u32, decoding:u32, bytes:u32, skip:u32,
  counts:array<vec4u,16>,
}
struct State {
  step:u32, pos:u32, t:u32, seen:u32,
  low:u32, high:u32, code:u32, bit:u32,
  trust:array<i32,6>,
}
@group(0) @binding(0) var<uniform> op:Op;
@group(0) @binding(1) var<uniform> job:Job;
@group(0) @binding(2) var<storage,read> now:State;
@group(0) @binding(3) var<storage,read> weights:array<vec4u>;
@group(0) @binding(4) var<storage,read> aux:array<i32>;
@group(0) @binding(5) var<storage,read_write> act:array<vec4u>;
@group(0) @binding(5) var<storage,read_write> actOut:array<u32>;
@group(0) @binding(6) var<storage,read_write> x:array<vec4i>;
@group(0) @binding(7) var<storage,read_write> y:array<vec4i>;
@group(0) @binding(7) var<storage,read_write> yOut:array<i32>;
@group(0) @binding(8) var<storage,read_write> keys:array<vec4u>;
@group(0) @binding(8) var<storage,read_write> keysOut:array<u32>;
@group(0) @binding(9) var<storage,read_write> vals:array<vec4u>;
@group(0) @binding(9) var<storage,read_write> valsOut:array<u32>;
@group(0) @binding(10) var<storage,read_write> scales:array<u32>;
@group(0) @binding(11) var<storage,read_write> query:array<vec4i>;
@group(0) @binding(12) var<storage,read_write> share:array<i32>;
@group(0) @binding(13) var<storage,read_write> tokens:array<u32>;
@group(0) @binding(14) var<storage,read> turns:array<vec4u>;

const KVHEADS=KV/HEAD;
const HEADS=WIDTH/HEAD;
const GROUP=HEADS/KVHEADS;
const KVW=select(KV/4u,KV/2u,FAST);
const FINE=select(0u,4u,FAST);
const LEVELS=127u<<FINE;
const MULT=768u;
const PEAK=792u;
const UNIT=796u;
const ACT=1084u;
const GAIN=WIDTH/4u;
const MIX=GAIN+HEADS;
const QUERY=MIX+HEADS;

fn unpack(w:u32) -> vec4i { return vec4i(vec4u(w<<24u,w<<16u,w<<8u,w))>>vec4u(24u); }
fn pack(v:vec4i) -> u32 {
  let b=vec4u(v)&vec4u(255u);
  return b.x|(b.y<<8u)|(b.z<<16u)|(b.w<<24u);
}
fn mags(v:vec4i) -> vec4u { return vec4u(abs(v)); }
fn peakOf(v:vec4i) -> u32 { let m=mags(v); return max(max(m.x,m.y),max(m.z,m.w)); }
fn adds(a:vec4i,b:vec4i) -> vec4i {
  let s=a+b;
  let overflow=((a^s)&(b^s))<vec4i(0);
  return select(max(s,vec4i(-2147483647)),select(vec4i(2147483647),vec4i(-2147483647),a<vec4i(0)),overflow);
}
fn divideSmall(n:Wide,d:u32) -> Wide {
  let a=((n.y%d)<<16u)|(n.x>>16u);
  let b=((a%d)<<16u)|(n.x&65535u);
  return Wide(((a/d)<<16u)|(b/d),n.y/d);
}
fn decay(z:u32) -> u32 {
  let i=min(z>>8u,4096u);
  let a=u32(aux[EXP+i]);
  if i==4096u { return a; }
  return a-(((a-u32(aux[EXP+i+1u]))*(z&255u)+128u)>>8u);
}
fn activation(v:i32) -> i32 {
  let a=min(mag(v),1048576u);
  let l=aux[SIG+(a>>8u)];
  let f=l+(((aux[SIG+(a>>8u)+1u]-l)*i32(a&255u)+128i)>>8u);
  return mulQ(v,select(f,65536i-f,v<0i));
}
fn activations(v:vec4i) -> vec4i {
  return vec4i(activation(v.x),activation(v.y),activation(v.z),activation(v.w));
}
fn ordered(v:i32) -> u32 { return bitcast<u32>(v)^0x80000000u; }
fn signedOf(v:u32) -> i32 { return bitcast<i32>(v^0x80000000u); }

@compute @workgroup_size(64)
fn embed(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=WIDTH/4u { return; }
  let token=tokens[id.y];
  let scale=aux[op.scales+token];
  let w=unpack(weights[op.weights+token*(WIDTH/16u)+id.x/4u][id.x%4u]);
  x[id.y*(WIDTH/4u)+id.x]=vec4i(scaled(w.x,scale,8u),scaled(w.y,scale,8u),scaled(w.z,scale,8u),scaled(w.w,scale,8u));
}

const WG=select(256u,64u,FAST);
var<private> own:array<vec4i,2>;
var<workgroup> tops:array<atomic<u32>,32>;
var<workgroup> sums:array<atomic<u32>,6>;
fn quantize(l:u32,row:u32,cols:u32,unit:bool) {
  let n=cols/4u;
  for(var i=l;i<n;i+=WG) { atomicMax(&tops[i/16u],peakOf(own[i/WG])); }
  workgroupBarrier();
  var top=1u;
  for(var i=0u;i<cols/64u;i++) { top=max(top,atomicLoad(&tops[i])); }
  let shift=max(bits(small(top)),18u)-18u;
  let half=(1u<<shift)>>1u;
  let peak=(top+half)>>shift;
  let base=row*ACT;
  var squares=0u;
  var part:array<vec4u,2>;
  for(var i=l;i<n;i+=WG) {
    let v=own[i/WG];
    let mult=multiplierOf(i/16u,shift,peak);
    let d=mult*peak;
    let level=(((mags(v)+half)>>vec4u(shift))*8128u+d/2u)/d;
    let f=select(vec4f(level),-vec4f(level),v<vec4i(0));
    actOut[base+2u*i]=pack2x16float(f.xy);
    actOut[base+2u*i+1u]=pack2x16float(f.zw);
    if unit {
      let a=(level*mult+2u)>>vec4u(2u);
      part[i/WG]=a;
      squares+=dot(a,a);
    }
  }
  if l<cols/64u { actOut[base+MULT+l]=multiplierOf(l,shift,peak); }
  if l==0u { actOut[base+PEAK]=peak<<shift; }
  if unit {
    atomicAdd(&sums[5],squares);
    workgroupBarrier();
    let sum=atomicLoad(&sums[5]);
    var length=0u;
    for(var b=32768u;b>0u;b>>=1u) { if (length+b)*(length+b)<=sum { length+=b; } }
    length=max(1u,length);
    for(var i=l;i<n;i+=WG) {
      let a=min((part[i/WG]*256u+length/2u)/length,vec4u(127u));
      let f=select(vec4f(a),-vec4f(a),own[i/WG]<vec4i(0));
      actOut[base+UNIT+2u*i]=pack2x16float(f.xy);
      actOut[base+UNIT+2u*i+1u]=pack2x16float(f.zw);
    }
  }
}
fn multiplierOf(b:u32,shift:u32,peak:u32) -> u32 {
  let most=(atomicLoad(&tops[b])+((1u<<shift)>>1u))>>shift;
  return max(1u,(64u*most+peak-1u)/peak);
}

override ADD=false;
override ACTIVATE=false;
override KEEP=false;
override FINAL=false;
@compute @workgroup_size(WG)
fn normalize(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  const N=WIDTH/4u;
  let row=w.y;
  let at=row*N;
  let start=row*(Y/4u);
  var lo=0u;
  var hi=0u;
  for(var i=l;i<N;i+=WG) {
    var v:vec4i;
    if ACTIVATE { v=activations(y[start+i]); } else { v=x[at+i]; }
    if ADD {
      if FAST {
        let a=y[start+MID/4u+i];
        let b=y[start+i];
        for(var c=0u;c<4u;c++) {
          let s=plus(plus(Wide(u32(v[c]),u32(v[c]>>31u)),Wide(u32(a[c]),u32(a[c]>>31u))),Wide(u32(b[c]),u32(b[c]>>31u)));
          let negative=i32(s.y)<0i;
          v[c]=signed(select(s,minus(small(0u),s),negative),negative);
        }
      } else { v=adds(v,y[start+i]); }
      x[at+i]=v;
    }
    own[i/WG]=v;
    if FAST||BALANCED {
      let u=vec4u(ordered(v.x),ordered(v.y),ordered(v.z),ordered(v.w));
      lo+=dot(u&vec4u(65535u),vec4u(1u));
      hi+=dot(u>>vec4u(16u),vec4u(1u));
    }
  }
  var mean=0i;
  if FAST||BALANCED {
    atomicAdd(&sums[0],lo);
    atomicAdd(&sums[1],hi);
    workgroupBarrier();
    let h=atomicLoad(&sums[1]);
    let s=minus(plus(small(atomicLoad(&sums[0])),Wide(h<<16u,h>>16u)),product(0x80000000u,WIDTH));
    let negative=i32(s.y)<0i;
    let m=plus(select(s,minus(small(0u),s),negative),small(WIDTH/2u));
    mean=signed(divideSmall(m,WIDTH),negative);
  }
  var top=1u;
  for(var i=l;i<N;i+=WG) {
    let v=adds(own[i/WG],vec4i(-mean));
    own[i/WG]=v;
    top=max(top,peakOf(v));
  }
  atomicMax(&tops[30],top);
  workgroupBarrier();
  let shift=max(bits(small(atomicLoad(&tops[30]))),26u)-26u;
  let d=1u<<shift;
  var square=small(0u);
  for(var i=l;i<N;i+=WG) {
    let v=own[i/WG];
    let m=(mags(v)+(d>>1u))>>vec4u(shift);
    own[i/WG]=select(vec4i(m),-vec4i(m),v<vec4i(0));
    square=plus(plus(square,product(m.x,m.x)),plus(plus(product(m.y,m.y),product(m.z,m.z)),product(m.w,m.w)));
  }
  atomicAdd(&sums[2],square.x&0xffffffu);
  atomicAdd(&sums[3],right(square,24u).x&0xffffffu);
  atomicAdd(&sums[4],square.y>>16u);
  workgroupBarrier();
  let total=plus(plus(small(atomicLoad(&sums[2])),left(small(atomicLoad(&sums[3])),24u)),left(small(atomicLoad(&sums[4])),48u));
  let ms=plus(divideSmall(plus(total,small(WIDTH/2u)),WIDTH),small((42950u+d*d/2u)/(d*d)));
  let e=(bits(ms)-1u)&0xfffffffeu;
  let index=right(ms,e-10u).x;
  let rest=minus(ms,left(small(index),e-10u));
  let near=aux[RSQ+index-1024u];
  let drop=u32(near-aux[RSQ+index-1023u]);
  let part=product(rest.x,drop);
  let inverse=near-i32(right(plus(Wide(part.x,part.y+rest.y*drop),left(small(1u),e-11u)),e-10u).x);
  for(var i=l;i<N;i+=WG) {
    var v=own[i/WG];
    for(var c=0u;c<4u;c++) {
      v[c]=mulQ(scaled(v[c],inverse,14u+e/2u),aux[op.gain+4u*i+c]);
      if FAST { v[c]=add(v[c],aux[op.bias+4u*i+c]); }
    }
    own[i/WG]=v;
    if KEEP { x[at+i]=v; }
  }
  quantize(l,row,WIDTH,FINAL);
}

override GATE=0u;
override COLS=64u;
override ROWS=64u;
@compute @workgroup_size(WG)
fn activate(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let start=w.y*(Y/4u);
  for(var i=l;i<COLS/4u;i+=WG) {
    var v=y[start+i];
    if GATE>0u { v=activations(v); }
    if GATE==2u {
      let u=y[start+COLS/4u+i];
      v=vec4i(mulQ(v.x,u.x),mulQ(v.y,u.y),mulQ(v.z,u.z),mulQ(v.w,u.w));
    }
    own[i/WG]=v;
  }
  quantize(l,w.y,COLS,false);
}

fn along(p:vec4f,q:vec4f,v:vec4u) -> f32 {
  return dot(p,vec4f(unpack2x16float(v.x),unpack2x16float(v.y)))+dot(q,vec4f(unpack2x16float(v.z),unpack2x16float(v.w)));
}
fn settle(acc:i32,scale:i32,peak:u32) -> i32 {
  let m=right(plus(product(mag(acc),u32(scale)),small(127u<<13u)),14u);
  let unit=divideSmall(m,127u).x;
  return signed(right(plus(product(unit,peak),small(32768u)),16u),acc<0i);
}
fn multiplier(a:u32,b:u32) -> i32 { return i32(act[a+MULT/4u+b/4u][b%4u]); }
override PARTS=1u;
override PER=64u;
var<workgroup> piece:array<i32,256>;
fn single(l:u32,r:u32,a:u32) {
  var acc=0i;
  if l/PARTS<PER && r<ROWS {
    let w=op.weights+r*(COLS/16u);
    for(var b=l%PARTS;b<COLS/64u;b+=PARTS) {
      var s=0f;
      for(var i=0u;i<4u;i++) {
        let v=weights[w+4u*b+i];
        let j=a+8u*b+2u*i;
        s+=along(vec4f(unpack(v.x)),vec4f(unpack(v.y)),act[j]);
        s+=along(vec4f(unpack(v.z)),vec4f(unpack(v.w)),act[j+1u]);
      }
      acc+=i32(s)*multiplier(a,b);
    }
  }
  piece[l]=acc;
}
fn joinSingle(l:u32) -> i32 {
  var acc=0i;
  for(var i=0u;i<PARTS;i++) { acc+=piece[l*PARTS+i]; }
  return acc;
}
var<workgroup> pieces:array<array<vec4i,2>,64>;
fn eight(l:u32,r:u32,a:u32,d:u32) {
  var acc=array<vec4i,2>();
  if l/PARTS<PER && r<ROWS {
    let w=op.weights+r*(COLS/16u);
    for(var b=l%PARTS;b<COLS/64u;b+=PARTS) {
      var s=vec4f(0);
      var t=vec4f(0);
      for(var i=0u;i<8u;i++) {
        let v=weights[w+4u*b+i/2u];
        let half=select(v.xy,v.zw,(i&1u)!=0u);
        let p=vec4f(unpack(half.x));
        let q=vec4f(unpack(half.y));
        let j=a+8u*b+i;
        s+=vec4f(along(p,q,act[j]),along(p,q,act[j+d]),along(p,q,act[j+2u*d]),along(p,q,act[j+3u*d]));
        t+=vec4f(along(p,q,act[j+4u*d]),along(p,q,act[j+5u*d]),along(p,q,act[j+6u*d]),along(p,q,act[j+7u*d]));
      }
      acc[0]+=vec4i(s)*vec4i(multiplier(a,b),multiplier(a+d,b),multiplier(a+2u*d,b),multiplier(a+3u*d,b));
      acc[1]+=vec4i(t)*vec4i(multiplier(a+4u*d,b),multiplier(a+5u*d,b),multiplier(a+6u*d,b),multiplier(a+7u*d,b));
    }
  }
  pieces[l]=acc;
}
fn joinEight(l:u32) -> array<vec4i,2> {
  var acc=array<vec4i,2>();
  for(var i=0u;i<PARTS;i++) {
    acc[0]+=pieces[l*PARTS+i][0];
    acc[1]+=pieces[l*PARTS+i][1];
  }
  return acc;
}
fn projected(acc:i32,r:u32,a:u32) -> i32 {
  let v=settle(acc,aux[op.scales+r],act[a+PEAK/4u].x);
  if op.bias==0u { return v; }
  return add(v,aux[op.bias+r]);
}
@compute @workgroup_size(256)
fn project(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let a=w.y*(ACT/4u);
  single(l,w.x*PER+l/PARTS,a);
  workgroupBarrier();
  let r=w.x*PER+l;
  if l<PER && r<ROWS { yOut[w.y*Y+op.out+r]=projected(joinSingle(l),r,a); }
}
@compute @workgroup_size(64)
fn project8(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  eight(l,w.x*PER+l/PARTS,w.y*8u*(ACT/4u),ACT/4u);
  workgroupBarrier();
  let r=w.x*PER+l;
  if l>=PER || r>=ROWS { return; }
  var acc=joinEight(l);
  for(var i=0u;i<8u;i++) {
    let row=w.y*8u+i;
    if row<job.lanes*job.span { yOut[row*Y+op.out+r]=projected(acc[i/4u][i%4u],r,row*(ACT/4u)); }
  }
}

@compute @workgroup_size(64)
fn remember(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  const Q=HEAD/4u;
  const N=(WIDTH+2u*KV)/4u;
  let start=w.y*(Y/4u);
  for(var i=l;i<N;i+=64u) { atomicMax(&tops[i/Q],peakOf(y[start+i])); }
  workgroupBarrier();
  let pos=now.pos+w.y%job.span;
  let slot=select(op.pins+(pos-op.pins)%(op.slots-op.pins),pos,pos<op.pins);
  let at=(w.y/job.span)*job.kvRows+op.base+slot;
  for(var i=l;i<N;i+=64u) {
    let h=i/Q;
    let top=limited(h);
    let shift=max(bits(small(top)),18u)-18u;
    let half=(1u<<shift)>>1u;
    let peak=(top+half)>>shift;
    let v=y[start+i];
    let a=(min(mags(v),vec4u(top))+half)>>vec4u(shift);
    let m=(a*select(LEVELS,8128u,h<HEADS)+peak/2u)/peak;
    let level=select(vec4i(m),-vec4i(m),v<vec4i(0));
    if h<HEADS {
      let high=(level+64i)>>vec4u(7u);
      query[w.y*QUERY+i]=(high<<vec4u(16u))|((level-128i*high)&vec4i(65535i));
      continue;
    }
    let key=h<HEADS+KVHEADS;
    let j=i-WIDTH/4u-select(KV/4u,0u,key);
    if FAST {
      let lo=(u32(level.x)&65535u)|(u32(level.y)<<16u);
      let hi=(u32(level.z)&65535u)|(u32(level.w)<<16u);
      if key { keysOut[at*KVW+2u*j]=lo; keysOut[at*KVW+2u*j+1u]=hi; }
      else { valsOut[at*KVW+2u*j]=lo; valsOut[at*KVW+2u*j+1u]=hi; }
    } else if key { keysOut[at*KVW+j]=pack(level); }
    else { valsOut[at*KVW+j]=pack(level); }
  }
  if l<HEADS+2u*KVHEADS {
    let top=limited(l);
    let shift=max(bits(small(top)),18u)-18u;
    let scale=((top+((1u<<shift)>>1u))>>shift)<<shift;
    if l<HEADS { query[w.y*QUERY+GAIN+l]=vec4i(scaled(i32(scale),select(66572i,94147i,FAST),16u),0i,0i,0i); }
    else { scales[at*2u*KVHEADS+l-HEADS]=scale; }
  }
}
fn limited(h:u32) -> u32 {
  let top=max(1u,atomicLoad(&tops[h]));
  return select(top,min(top,1u<<23u),h<HEADS+KVHEADS);
}

const NONE=0xffffffffu;
fn phaseOf(pos:u32) -> u32 {
  if pos<op.pins { return 0u; }
  return (pos-op.pins)%(op.slots-op.pins);
}
fn away(s:u32,pos:u32,phase:u32) -> u32 {
  if s>pos { return NONE; }
  if s<op.pins { return min(pos,op.reach-1u)-s; }
  let i=s-op.pins;
  let d=select(phase-i,phase+(op.slots-op.pins)-i,i>phase);
  return select(NONE,d,d<op.reach-op.pins && d+op.pins<=pos);
}
fn halves(a:u32,b:u32) -> vec4i { return vec4i(vec4u(a<<16u,a,b<<16u,b))>>vec4u(16u); }

override GROUPS=2u;
var<workgroup> asked:array<array<vec4f,2>,GROUP*HEAD/4u>;
@compute @workgroup_size(128)
fn score(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  const T=ROT/4u;
  const H=HEAD/4u;
  let pos=now.pos+w.y%job.span;
  if l<GROUP*H {
    let v=query[w.y*QUERY+w.z*GROUP*H+l];
    asked[l]=array(vec4f(v>>vec4u(16u)),vec4f((v<<vec4u(16u))>>vec4u(16u)));
  }
  workgroupBarrier();
  let phase=phaseOf(pos);
  let base=(w.y/job.span)*job.kvRows+op.base;
  for(var s=w.x*128u+l;s<min(op.slots,pos+1u);s+=128u*GROUPS) {
    let far=away(s,pos,phase);
    if far==NONE { continue; }
    let k=(base+s)*(KVW/4u)+w.z*4u;
    var high=array<f32,GROUP>();
    var low=array<f32,GROUP>();
    for(var i=0u;i<T;i++) {
      let cs=turns[far*T+i];
      let c=vec4i(cs<<vec4u(16u))>>vec4u(16u);
      let n=vec4i(cs)>>vec4u(16u);
      var u:vec4f;
      var v:vec4f;
      if FAST {
        let a=halves(keys[k].x,keys[k].y);
        let b=halves(keys[k].z,keys[k].w);
        u=vec4f((a*c+b*n+8192i)>>vec4u(14u));
        v=vec4f((b*c-a*n+8192i)>>vec4u(14u));
      } else {
        let a=vec4f(unpack(keys[k+i/4u][i%4u]));
        let b=vec4f(unpack(keys[k+2u+i/4u][i%4u]));
        let f=vec4f(c);
        let g=vec4f(n);
        u=floor((a*f+b*g+512f)*0.0009765625f);
        v=floor((b*f-a*g+512f)*0.0009765625f);
      }
      for(var h=0u;h<GROUP;h++) {
        high[h]+=dot(asked[h*H+i][0],u)+dot(asked[h*H+T+i][0],v);
        low[h]+=dot(asked[h*H+i][1],u)+dot(asked[h*H+T+i][1],v);
      }
    }
    if FAST {
      for(var i=1u;i<4u;i++) {
        let e=keys[k+i];
        let u=vec4f(halves(e.x,e.y));
        let v=vec4f(halves(e.z,e.w));
        high[0]+=dot(asked[2u*i][0],u)+dot(asked[2u*i+1u][0],v);
        low[0]+=dot(asked[2u*i][1],u)+dot(asked[2u*i+1u][1],v);
      }
    }
    let scale=i32(scales[(base+s)*2u*KVHEADS+w.z]);
    for(var g=0u;g<GROUP;g++) {
      let h=w.z*GROUP+g;
      let sum=i32(high[g])*128i+i32(low[g]);
      share[(w.y*HEADS+h)*job.keys+s]=scaled(scaled(sum,scale,23u),query[w.y*QUERY+GAIN+h].x,20u);
    }
  }
}

@compute @workgroup_size(128)
fn weigh(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let pos=now.pos+w.y%job.span;
  let phase=phaseOf(pos);
  let n=min(op.slots,pos+1u);
  let start=(w.y*HEADS+w.x)*job.keys;
  let row=((w.y/job.span)*job.kvRows+op.base)*2u*KVHEADS+KVHEADS+w.x/GROUP;
  var score:array<u32,10>;
  var top=0u;
  for(var s=l;s<n;s+=128u) {
    let v=select(0u,ordered(share[start+s]),away(s,pos,phase)!=NONE);
    score[s/128u]=v;
    top=max(top,v);
  }
  atomicMax(&tops[0],top);
  workgroupBarrier();
  top=atomicLoad(&tops[0]);
  var part:array<Wide,10>;
  var sum=0u;
  var total=small(0u);
  for(var s=l;s<n;s+=128u) {
    let v=score[s/128u];
    if v==0u { continue; }
    let a=decay(top-v);
    let m=product(a,scales[row+s*2u*KVHEADS]);
    part[s/128u]=m;
    sum+=a;
    total=plus(total,m);
  }
  atomicAdd(&sums[0],sum&65535u);
  atomicAdd(&sums[1],sum>>16u);
  atomicAdd(&sums[2],total.x&0xffffffu);
  atomicAdd(&sums[3],right(total,24u).x&0xffffffu);
  atomicAdd(&sums[4],total.y>>16u);
  workgroupBarrier();
  total=plus(plus(small(atomicLoad(&sums[2])),left(small(atomicLoad(&sums[3])),24u)),left(small(atomicLoad(&sums[4])),48u));
  let e=max(bits(total),24u-FINE)-(24u-FINE);
  let half=select(small(0u),left(small(1u),e-1u),e>0u);
  for(var s=l;s<n;s+=128u) {
    share[start+s]=i32(right(plus(part[s/128u],half),e).x);
  }
  if l==0u {
    let hi=atomicLoad(&sums[1]);
    let whole=plus(small(atomicLoad(&sums[0])),Wide(hi<<16u,hi>>16u));
    let d=plus(product(whole.x,127u),Wide(0u,whole.y*127u));
    query[w.y*QUERY+MIX+w.x]=vec4i(i32(e),bitcast<i32>(quotient(Wide(0u,1u<<28u),d).x),0i,0i);
  }
}

const SPLIT=select(12u,10u,FAST);
const BATCH=select(32u,8u,FAST);
var<workgroup> stripe:array<array<vec4i,4>,128>;
@compute @workgroup_size(128)
fn blend(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let n=min(op.slots,now.pos+w.y%job.span+1u);
  let start=(w.y*HEADS+w.x)*job.keys;
  let at=((w.y/job.span)*job.kvRows+op.base)*(KVW/4u)+(w.x/GROUP)*4u+l%4u;
  var sum:array<vec4i,4>;
  for(var first=l/4u;first<n;first+=32u*BATCH) {
    var high=array<vec4f,4>();
    var low=array<vec4f,4>();
    for(var s=first;s<min(n,first+32u*BATCH);s+=32u) {
      let a=share[start+s];
      if a==0i { continue; }
      let f=f32(a>>SPLIT);
      let g=f32(a&i32((1u<<SPLIT)-1u));
      let v=vals[at+s*(KVW/4u)];
      if FAST {
        let p=vec4f(halves(v.x,v.y));
        let q=vec4f(halves(v.z,v.w));
        high[0]+=f*p; low[0]+=g*p;
        high[1]+=f*q; low[1]+=g*q;
      } else {
        for(var c=0u;c<4u;c++) {
          let p=vec4f(unpack(v[c]));
          high[c]+=f*p;
          low[c]+=g*p;
        }
      }
    }
    for(var c=0u;c<HEAD/16u;c++) { sum[c]+=vec4i(high[c])*i32(1u<<SPLIT)+vec4i(low[c]); }
  }
  stripe[l]=sum;
  workgroupBarrier();
  if l>=HEAD/4u { return; }
  const P=HEAD/16u;
  var total=vec4i(0);
  for(var i=0u;i<32u;i++) { total+=stripe[4u*i+l/P][l%P]; }
  let info=query[w.y*QUERY+MIX+w.x];
  let shift=60u+FINE-u32(info.x);
  let inverse=bitcast<u32>(info.y);
  for(var c=0u;c<4u;c++) {
    let m=plus(product(mag(total[c]),inverse),left(small(1u),shift-1u));
    total[c]=signed(right(m,shift),total[c]<0i);
  }
  y[w.y*(Y/4u)+w.x*(HEAD/4u)+l]=total;
}
