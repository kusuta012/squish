const ORDERS=5u;
const WAYS=16u;
const SLOTS=131072u;
const GRAM=1u+WAYS;
const ROWS5=8192u;
const CHUNK=128u;
const CHUNKS=ROWS5/CHUNK;
const CLASSES=64u;
const NEAR=262144u;
const THETA=20u;
const CANDS=ORDERS*WAYS+CHUNKS+CLASSES;
const BLOCKS=(VOCAB+255u)/256u;
const TOTAL=16777216u;

struct Cand { token:u32, logit:i32, votes:u32, count:array<u32,ORDERS> }
struct Lane {
  history:array<u32,ORDERS>, size:u32,
  hash:array<u32,ORDERS>, token:u32,
  total:array<u32,ORDERS>, cached:u32,
  gain:array<i32,ORDERS+1>,
  sum:u32, sharp:i32, high:i32, drop:u32, scale:u32, shift:u32,
  classLogit:array<i32,CLASSES>, classToken:array<u32,CLASSES>,
  similar:array<u32,CHUNKS>,
  cand:array<Cand,CANDS>,
}
const UNSEEN=2147483647i;
@group(0) @binding(2) var<storage,read_write> state:State;
@group(0) @binding(15) var<storage,read_write> logits:array<i32>;
@group(0) @binding(16) var<storage,read_write> peaks:array<atomic<u32>>;
@group(0) @binding(17) var<storage,read_write> bias:array<i32>;
@group(0) @binding(18) var<storage,read_write> lane:array<Lane>;
@group(0) @binding(19) var<storage,read_write> run:array<vec4u>;
@group(0) @binding(20) var<storage,read_write> before:array<vec2u>;
@group(0) @binding(21) var<storage,read_write> grams:array<u32>;
@group(0) @binding(22) var<storage,read_write> tally:array<u32>;
@group(0) @binding(22) var<storage,read_write> tallies:array<atomic<u32>>;
@group(0) @binding(23) var<storage,read_write> cache:array<vec4u>;
@group(0) @binding(24) var<storage,read> payload:array<u32>;
@group(0) @binding(25) var<storage,read_write> results:array<vec4u>;
@group(0) @binding(26) var<uniform> net:array<vec4i,537>;
const N_CONTEXT=0u;
const N_CAND=160u;
const N_BIAS1=256u;
const N_MID=264u;
const N_BIAS2=520u;
const N_OUT=528u;
const N_BIAS3=536u;

fn live(s:u32) -> bool { return s<job.lanes && now.step<job.counts[s/4u][s%4u]; }
fn liveNow(s:u32) -> bool { return s<job.lanes && state.step<job.counts[s/4u][s%4u]; }
fn ln(v:u32) -> i32 {
  let k=31u-countLeadingZeros(v);
  let m=(v<<(31u-k))<<1u;
  let a=aux[LN+(m>>24u)];
  let d=u32(aux[LN+(m>>24u)+1u]-a);
  return i32(k*45426u)+a+i32((d*((m>>8u)&65535u)+32768u)>>16u);
}

var<workgroup> best:array<atomic<u32>,8>;
fn deliver(acc:i32,r:u32,a:u32,s:u32,i:u32) {
  let v=add(projected(acc,r,a),bias[r]);
  logits[s*VOCAB+r]=v;
  atomicMax(&best[i],ordered(v));
}
@compute @workgroup_size(256)
fn head(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let a=(w.y*job.span+now.t)*(ACT/4u);
  single(l,w.x*PER+l/PARTS,a);
  workgroupBarrier();
  let r=w.x*PER+l;
  if l<PER && r<ROWS { deliver(joinSingle(l),r,a,w.y,0u); }
  workgroupBarrier();
  if l==0u { atomicMax(&peaks[2u*w.y],atomicLoad(&best[0])); }
}
@compute @workgroup_size(64)
fn head8(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let a=(w.y*8u*job.span+now.t)*(ACT/4u);
  let d=job.span*(ACT/4u);
  eight(l,w.x*PER+l/PARTS,a,d);
  workgroupBarrier();
  let r=w.x*PER+l;
  if l<PER && r<ROWS {
    var acc=joinEight(l);
    for(var i=0u;i<min(8u,job.lanes-w.y*8u);i++) { deliver(acc[i/4u][i%4u],r,a+i*d,w.y*8u+i,i); }
  }
  workgroupBarrier();
  if l<8u && w.y*8u+l<job.lanes { atomicMax(&peaks[2u*(w.y*8u+l)],atomicLoad(&best[l])); }
}

var<workgroup> leadLogit:array<vec4i,256>;
var<workgroup> leadToken:array<vec4u,256>;
@compute @workgroup_size(256)
fn survey(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let start=w.y*VOCAB;
  let high=atomicLoad(&peaks[2u*w.y]);
  var logit=vec4i(-2147483647);
  var token=vec4u(NONE);
  var sum=0u;
  for(var i=(l/16u)*64u+(l%16u)*4u;i<VOCAB;i+=1024u) {
    let v=vec4i(logits[start+i],logits[start+i+1u],logits[start+i+2u],logits[start+i+3u]);
    let better=(v>logit)|(token==vec4u(NONE));
    logit=select(logit,v,better);
    token=select(token,vec4u(i,i+1u,i+2u,i+3u),better);
    sum+=decay(high-ordered(v.x))+decay(high-ordered(v.y))+decay(high-ordered(v.z))+decay(high-ordered(v.w));
  }
  leadLogit[l]=logit;
  leadToken[l]=token;
  atomicAdd(&sums[0],sum&65535u);
  atomicAdd(&sums[1],sum>>16u);
  workgroupBarrier();
  if l>=64u { return; }
  let q=l/4u;
  let c=l%4u;
  logit.x=leadLogit[q][c];
  token.x=leadToken[q][c];
  for(var o=q+16u;o<256u;o+=16u) {
    let t=leadToken[o][c];
    let v=leadLogit[o][c];
    if t!=NONE && (v>logit.x || (v==logit.x && t<token.x)) { logit.x=v; token.x=t; }
  }
  lane[w.y].classLogit[l]=logit.x;
  lane[w.y].classToken[l]=token.x;
  if l==0u {
    let hi=atomicLoad(&sums[1]);
    let total=right(plus(small(atomicLoad(&sums[0])),Wide(hi<<16u,hi>>16u)),6u).x;
    lane[w.y].sum=total;
    lane[w.y].sharp=ln(65536u)-ln(total);
    lane[w.y].high=signedOf(high);
  }
}

@compute @workgroup_size(128)
fn search(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let j=w.x*CHUNK+l;
  if j<now.seen {
    let a=(w.y*8u*job.span+now.t)*(ACT/4u)+UNIT/4u;
    let d=job.span*(ACT/4u);
    var s=vec4f(0);
    var t=vec4f(0);
    for(var i=0u;i<WIDTH/8u;i++) {
      let v=cache[j*(WIDTH/16u)+i/2u];
      let half=select(v.xy,v.zw,(i&1u)!=0u);
      let p=vec4f(unpack(half.x));
      let q=vec4f(unpack(half.y));
      s+=vec4f(along(p,q,act[a+i]),along(p,q,act[a+d+i]),along(p,q,act[a+2u*d+i]),along(p,q,act[a+3u*d+i]));
      if job.lanes>4u { t+=vec4f(along(p,q,act[a+4u*d+i]),along(p,q,act[a+5u*d+i]),along(p,q,act[a+6u*d+i]),along(p,q,act[a+7u*d+i])); }
    }
    for(var i=0u;i<8u;i++) {
      let v=select(s[i%4u],t[i%4u],i>=4u);
      if v>0f { atomicMax(&best[i],(u32(v)<<7u)|(127u-l)); }
    }
  }
  workgroupBarrier();
  if l<8u && w.y*8u+l<job.lanes { lane[w.y*8u+l].similar[w.x]=atomicLoad(&best[l]); }
}

fn hashed(s:u32,order:u32) -> u32 {
  var h=order*0x9E3779B1u;
  let size=lane[s].size;
  for(var i=order;i>0u;i--) { h=(h^lane[s].history[size-i])*0x01000193u; }
  h^=h>>15u; h*=0x2C1B3C6Du;
  h^=h>>12u; h*=0x297A2D39u;
  return h^(h>>15u);
}
fn vote(part:u32,whole:u32) -> i32 { return (ln(part*512u+(whole>>1u)+1u)-ln((whole<<9u)+1u))>>6u; }

var<workgroup> token:array<u32,CANDS>;
var<workgroup> value:array<u32,CANDS>;
var<workgroup> total:array<atomic<u32>,6>;
var<workgroup> used:array<u32,ORDERS>;
var<workgroup> near:atomic<u32>;
var<workgroup> context:array<vec4i,8>;
@compute @workgroup_size(256)
fn propose(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let s=w.y;
  var similar=0u;
  if l<CANDS {
    token[l]=NONE;
    if l<ORDERS*WAYS {
      let k=l/WAYS;
      let i=l%WAYS;
      if k<lane[s].size {
        let h=hashed(s,k+1u);
        let at=(k*SLOTS+(h>>15u))*GRAM;
        let first=grams[at];
        if (first&65535u)==(h&65535u) {
          let n=first>>16u;
          if i==0u { used[k]=n; }
          if i<n {
            let entry=grams[at+1u+i];
            token[l]=entry&65535u;
            value[l]=entry>>16u;
            atomicAdd(&total[k],entry>>16u);
          }
        }
        if i==0u { lane[s].hash[k]=h; }
      }
    } else if l<ORDERS*WAYS+CHUNKS {
      let c=l-ORDERS*WAYS;
      let key=lane[s].similar[c];
      if key!=0u {
        similar=key>>7u;
        token[l]=tally[VOCAB+c*CHUNK+127u-(key&127u)];
        atomicMax(&near,similar);
      }
    } else {
      let c=l-ORDERS*WAYS-CHUNKS;
      if u32(lane[s].high)-u32(lane[s].classLogit[c])<=NEAR { token[l]=lane[s].classToken[c]; }
    }
  }
  workgroupBarrier();
  let closest=atomicLoad(&near);
  if similar!=0u {
    let a=decay((closest-similar)*THETA)>>6u;
    value[l]=a;
    atomicAdd(&total[5],a);
  }
  workgroupBarrier();
  if l<8u {
    var f:array<i32,20>;
    f[0]=lane[s].sharp>>6u;
    f[1]=ln(now.seen+1u)>>6u;
    for(var k=0u;k<ORDERS;k++) {
      f[2u+k]=ln(atomicLoad(&total[k])+1u)>>6u;
      f[7u+k]=i32(used[k]*64u);
    }
    f[12]=i32(closest>>6u);
    for(var k=0u;k<=ORDERS;k++) { f[13u+k]=now.trust[k]>>6u; }
    var c=net[N_BIAS1+l];
    for(var r=0u;r<4u;r++) {
      for(var i=0u;i<5u;i++) { c[r]+=dot(net[N_CONTEXT+(4u*l+r)*5u+i],vec4i(f[4u*i],f[4u*i+1u],f[4u*i+2u],f[4u*i+3u])); }
    }
    context[l]=c;
  }
  if l<ORDERS { lane[s].total[l]=atomicLoad(&total[l]); }
  let votes=atomicLoad(&total[5]);
  if l==ORDERS { lane[s].cached=votes; }
  workgroupBarrier();
  if l>=CANDS { return; }
  let t=token[l];
  lane[s].cand[l].token=NONE;
  if t==NONE { return; }
  var count:array<u32,ORDERS>;
  var mine=0u;
  var top=0u;
  for(var i=0u;i<ORDERS*WAYS+CHUNKS;i++) {
    if token[i]!=t { continue; }
    if i<l { return; }
    if i<ORDERS*WAYS { count[i/WAYS]=value[i]; }
    else {
      mine+=value[i];
      top=max(top,lane[s].similar[i-ORDERS*WAYS]>>7u);
    }
  }
  let y=logits[s*VOCAB+t];
  var a:vec4i;
  var b=vec4i(0);
  var c=vec4i(0,-6388,-2048,0);
  a=vec4i(-i32(min(u32(lane[s].high)-u32(y),1048576u)>>6u),ln(tally[t]+1u)>>6u,ln(count[0]+1u)>>6u,ln(count[1]+1u)>>6u);
  b=vec4i(ln(count[2]+1u)>>6u,ln(count[3]+1u)>>6u,ln(count[4]+1u)>>6u,0);
  if votes!=0u {
    b.w=i32((mine*512u+(votes>>1u))/votes)*2i;
    c.x=vote(mine,votes);
  } else { c.x=-6388i; }
  c.y=select(-2048i,(i32(top)-i32(closest))>>4u,mine!=0u);
  c.z=0i;
  var h:array<vec4i,8>;
  for(var q=0u;q<8u;q++) {
    var v=context[q];
    for(var r=0u;r<4u;r++) {
      let n=N_CAND+(4u*q+r)*3u;
      v[r]+=dot(net[n],a)+dot(net[n+1u],b)+dot(net[n+2u],c);
    }
    h[q]=max(v,vec4i(0))>>vec4u(12u);
  }
  var out=net[N_BIAS3].x;
  for(var q=0u;q<8u;q++) {
    var v=net[N_BIAS2+q];
    for(var r=0u;r<4u;r++) {
      for(var i=0u;i<8u;i++) { v[r]+=dot(net[N_MID+(4u*q+r)*8u+i],h[i]); }
    }
    out+=dot(net[N_OUT+q],max(v,vec4i(0))>>vec4u(12u));
  }
  lane[s].cand[l]=Cand(t,y,mine,count);
  logits[s*VOCAB+t]=add(y,clamp(out>>12u,-12288i,12288i)*64i);
}

@compute @workgroup_size(64)
fn crest(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let i=w.x*1024u+l;
  var top=0u;
  for(var j=i;j<min(VOCAB,(w.x+1u)*1024u);j+=64u) { top=max(top,ordered(logits[w.y*VOCAB+j])); }
  atomicMax(&best[0],top);
  workgroupBarrier();
  if l==0u { atomicMax(&peaks[2u*w.y+1u],atomicLoad(&best[0])); }
}

var<workgroup> carry:array<u32,64>;
@compute @workgroup_size(64)
fn stack(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let high=atomicLoad(&peaks[2u*w.y+1u]);
  let i=w.x*256u+4u*l;
  var v=vec4u(0u);
  for(var c=0u;c<4u;c++) {
    if i+c<VOCAB { v[c]=decay(high-ordered(logits[w.y*VOCAB+i+c])); }
  }
  v=vec4u(v.x,v.x+v.y,v.x+v.y+v.z,v.x+v.y+v.z+v.w);
  carry[l]=v.w;
  workgroupBarrier();
  for(var d=1u;d<64u;d<<=1u) {
    if (l&d)!=0u { carry[l]+=carry[(l&~(2u*d-1u))|(d-1u)]; }
    workgroupBarrier();
  }
  let base=carry[l]-v.w;
  if i<VOCAB { run[(w.y*VOCAB+i)/4u]=v+base; }
  if l==63u { before[w.y*256u+w.x]=vec2u(carry[63]&65535u,carry[63]>>16u); }
}

var<workgroup> chain:array<vec2u,64>;
@compute @workgroup_size(64)
fn chainBlocks(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  var own:array<vec2u,4>;
  var sum=vec2u(0u);
  for(var c=0u;c<4u;c++) {
    own[c]=sum;
    if 4u*l+c<BLOCKS { sum+=before[w.y*256u+4u*l+c]; }
  }
  chain[l]=sum;
  workgroupBarrier();
  for(var d=1u;d<64u;d<<=1u) {
    if (l&d)!=0u { chain[l]+=chain[(l&~(2u*d-1u))|(d-1u)]; }
    workgroupBarrier();
  }
  let base=chain[l]-sum;
  for(var c=0u;c<4u;c++) { before[w.y*256u+4u*l+c]=joined(base+own[c]); }
  if l==0u {
    let all=joined(chain[63]);
    let drop=max(bits(all),32u)-32u;
    let kept=right(all,drop).x;
    let shift=7u+bits(small(kept));
    lane[w.y].drop=drop;
    lane[w.y].shift=shift;
    lane[w.y].scale=quotient(left(small(TOTAL-VOCAB),shift),small(kept)).x;
  }
}
fn joined(v:vec2u) -> Wide { return plus(small(v.x),Wide(v.y<<16u,v.y>>16u)); }

fn edgeAt(s:u32,i:u32,weight:Wide) -> u32 {
  if i==VOCAB-1u { return TOTAL; }
  return i+1u+right(product(right(weight,lane[s].drop).x,lane[s].scale),lane[s].shift).x;
}
fn edgeOf(s:u32,i:u32) -> u32 {
  let j=s*VOCAB+i;
  return edgeAt(s,i,plus(before[s*256u+i/256u],small(run[j/4u][j%4u])));
}

@compute @workgroup_size(1)
fn lookup(@builtin(workgroup_id) w:vec3u) {
  let s=w.y;
  if !live(s) { return; }
  let t=tokens[job.lanes*job.span+s*job.span+now.t];
  lane[s].token=t;
  var a=0u;
  if t>0u { a=edgeOf(s,t-1u); }
  results[now.step%RING*job.lanes+s]=vec4u(t,a,edgeOf(s,t),0u);
}

var<workgroup> range:vec4u;
var<workgroup> later:array<atomic<u32>,128>;
fn above(edge:u32) -> bool {
  return less(small(range.z-range.x),right(plus(product(range.y-range.x,edge),small(edge)),24u));
}
fn nextBit() -> u32 {
  let i=state.bit;
  state.bit=i+1u;
  if i/8u>=job.bytes { return 0u; }
  return (payload[i/32u]>>(31u-i%32u))&1u;
}
@compute @workgroup_size(256)
fn decode(@builtin(local_invocation_index) l:u32) {
  if l==0u { range=vec4u(state.low,state.high,state.code,0u); }
  workgroupBarrier();
  for(var s=0u;s<job.lanes;s++) {
    if l+1u<BLOCKS && above(edgeAt(s,l*256u+255u,before[s*256u+l+1u])) { atomicMax(&later[2u*s],BLOCKS-1u-l); }
    workgroupBarrier();
    let i=(BLOCKS-1u-atomicLoad(&later[2u*s]))*256u+l;
    if i<VOCAB && above(edgeOf(s,i)) { atomicMax(&later[2u*s+1u],VOCAB-1u-i); }
    workgroupBarrier();
    if l==0u && liveNow(s) {
      let t=VOCAB-1u-atomicLoad(&later[2u*s+1u]);
      var a=0u;
      if t>0u { a=edgeOf(s,t-1u); }
      let b=edgeOf(s,t);
      let span=range.y-range.x;
      var low=range.x+right(plus(product(span,a),small(a)),24u).x;
      var high=range.x+right(plus(product(span,b),small(b)),24u).x-1u;
      var code=range.z;
      loop {
        var offset=0u;
        if high<0x80000000u { offset=0u; }
        else if low>=0x80000000u { offset=0x80000000u; }
        else if low>=0x40000000u && high<0xC0000000u { offset=0x40000000u; }
        else { break; }
        code=(code-offset)*2u+nextBit();
        low=(low-offset)*2u;
        high=(high-offset)*2u+1u;
      }
      range=vec4u(low,high,code,0u);
      lane[s].token=t;
      tokens[s]=t;
      results[state.step%RING*job.lanes+s]=vec4u(t,a,b,0u);
    }
    workgroupBarrier();
  }
  if l==0u {
    state.low=range.x;
    state.high=range.y;
    state.code=range.z;
  }
}

var<workgroup> found:atomic<u32>;
@compute @workgroup_size(256)
fn observe(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let s=w.y;
  let t=lane[s].token;
  if l<CANDS && lane[s].cand[l].token!=NONE {
    let c=lane[s].cand[l].token;
    logits[s*VOCAB+c]=lane[s].cand[l].logit;
    if c==t { atomicStore(&found,l+1u); }
  }
  let at=(now.seen+s)%ROWS5;
  if l<WIDTH/16u {
    let i=(w.y*job.span+now.t)*(ACT/4u)+UNIT/4u+2u*l;
    cache[at*(WIDTH/16u)+l]=vec4u(packed(act[i].xy),packed(act[i].zw),packed(act[i+1u].xy),packed(act[i+1u].zw));
  }
  if l==0u { tally[VOCAB+at]=t; }
  workgroupBarrier();
  if l>ORDERS { return; }
  let c=atomicLoad(&found);
  var y=0i;
  if c!=0u { y=lane[s].cand[c-1u].logit; } else { y=logits[s*VOCAB+t]; }
  let model=max(lane[s].sharp-i32(min(u32(lane[s].high)-u32(y),1048576u)),-655360i);
  var gain=UNSEEN;
  if l<ORDERS {
    let n=lane[s].total[l];
    var mine=0u;
    if c!=0u { mine=lane[s].cand[c-1u].count[l]; }
    if n!=0u { gain=max(ln(mine*1024u+1u)-ln(n*1024u+1024u),-393216i)-model; }
  } else if lane[s].cached!=0u {
    var mine=0u;
    if c!=0u { mine=lane[s].cand[c-1u].votes; }
    gain=max(vote(mine,lane[s].cached)*64i,-393216i)-model;
  }
  lane[s].gain[l]=gain;
}

fn packed(v:vec2u) -> u32 { return pack(vec4i(vec4f(unpack2x16float(v.x),unpack2x16float(v.y)))); }

var<workgroup> place:array<u32,64>;
@compute @workgroup_size(64)
fn learn(@builtin(local_invocation_index) l:u32,@builtin(workgroup_id) w:vec3u) {
  let k=w.x;
  let mine=l<job.lanes && k<lane[l].size;
  if mine { place[l]=lane[l].hash[k]>>15u; } else { place[l]=NONE; }
  workgroupBarrier();
  if !mine { return; }
  for(var s=0u;s<l;s++) { if place[s]==place[l] { return; } }
  let at=(k*SLOTS+place[l])*GRAM;
  for(var s=l;s<job.lanes;s++) {
    if place[s]!=place[l] { continue; }
    let tag=lane[s].hash[k]&65535u;
    let t=lane[s].token;
    let first=grams[at];
    var n=0u;
    if (first&65535u)==tag { n=first>>16u; }
    var victim=0u;
    var least=0xffffffffu;
    var i=0u;
    for(;i<n;i++) {
      let entry=grams[at+1u+i];
      if (entry&65535u)==t { break; }
      if (entry>>16u)<least { least=entry>>16u; victim=i; }
    }
    if i<n {
      if (grams[at+1u+i]>>16u)==65535u {
        for(var j=0u;j<n;j++) {
          let entry=grams[at+1u+j];
          grams[at+1u+j]=(entry&65535u)|((((entry>>16u)+1u)/2u)<<16u);
        }
      }
      grams[at+1u+i]+=65536u;
    } else {
      if n<WAYS { victim=n; n++; }
      grams[at+1u+victim]=t|65536u;
    }
    grams[at]=tag|(n<<16u);
  }
}

@compute @workgroup_size(64)
fn adapt(@builtin(global_invocation_id) id:vec3u) {
  let i=id.x;
  if i>=VOCAB { return; }
  var b=bias[i];
  for(var s=0u;s<job.lanes;s++) {
    let z=u32(lane[s].high)-u32(logits[s*VOCAB+i]);
    if i==lane[s].token { b+=8192i; }
    if z<655360u {
      let sum=lane[s].sum;
      let n=(decay(z)>>6u)*8192u+sum/2u;
      if n>=sum { b-=i32(n/sum); }
    }
    b=clamp(b,-131072i,131072i);
  }
  bias[i]=b;
}

@compute @workgroup_size(64)
fn finish(@builtin(local_invocation_index) l:u32) {
  if l<job.lanes {
    let t=lane[l].token;
    atomicAdd(&tallies[t],1u);
    let n=lane[l].size;
    if n==ORDERS { for(var i=1u;i<ORDERS;i++) { lane[l].history[i-1u]=lane[l].history[i]; } }
    lane[l].history[min(n,ORDERS-1u)]=t;
    lane[l].size=min(n+1u,ORDERS);
    atomicStore(&peaks[2u*l],0u);
    atomicStore(&peaks[2u*l+1u],0u);
  }
  if l<=ORDERS {
    var v=state.trust[l];
    for(var s=0u;s<job.lanes;s++) {
      let d=lane[s].gain[l];
      if d!=UNSEEN { v+=(d-v+32i)>>6u; }
    }
    state.trust[l]=v;
  }
  if l==63u {
    state.step+=1u;
    state.seen+=job.lanes;
    if job.decoding!=0u { state.pos+=1u; } else { state.t+=1u; }
  }
}

@compute @workgroup_size(1)
fn advance() { state.pos+=1u; }
