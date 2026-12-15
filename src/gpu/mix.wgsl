// V4 sparse mixer. Compile with wide.wgsl as a standalone pipeline.
// Dispatch mixPredict once per lane, then mixCommit once for the whole step.
// Bind exact lengths: lane count = inputs.length (1..64), vocab = tree.length-1.
// Initialize scores[order][bucket] = 1024 << order, total and tree = 0.
// The neural CDF is distribution.wgsl's inclusive decoder row, match off,
// including each token's floor. Remove the floor until all orders have mixed.
struct MixInput {
  mode: u32, // 0 ended, 1 encode token, 2 decode point
  value: u32,
  pairs: array<u32,80>, // orders 1..5, 16 unsorted (count << 16 | token), zero padded
}
struct MixOutput {
  token: u32,
  lo: u32,
  hi: u32,
  delta: array<i32,6>, // -4096 for absent rows
  bucket: array<u32,6>,
}
struct MixState {
  scores: array<Wide,30>,
  total: u32,
  tree: array<atomic<u32>>,
}
@group(0) @binding(0) var<storage,read> mixCDF: array<u32>;
@group(0) @binding(1) var<storage,read> mixInput: array<MixInput>;
@group(0) @binding(2) var<storage,read_write> mixOutput: array<MixOutput>;
@group(0) @binding(3) var<storage,read_write> mixState: MixState;

var<workgroup> mixRows: array<vec3u,6>; // total, bucket, weight
var<workgroup> mixFound: array<atomic<u32>,3>;

fn mixWeight(score:Wide) -> u32 {
  if score.y!=0u || score.x>=3968u*32u { return 3968u; }
  return clamp((score.x+16u)>>5u,2u,3968u);
}

fn mixUpdate(score:Wide,delta:i32) -> Wide {
  let next=plus(score,extend(delta));
  return select(next,small(0u),i32(next.y)<0i);
}

fn mixNeural(lane:u32, vocab:u32, t:u32) -> u32 {
  if t==0u { return 0u; }
  return mixCDF[lane*vocab+t-1u]-t;
}

fn mixPrefix(lane:u32, order:u32, t:u32) -> u32 {
  var sum=0u;
  if order==0u {
    for(var i=t; i!=0u; i&=i-1u) { sum+=atomicLoad(&mixState.tree[i]); }
  } else {
    for(var i=0u; i<16u; i++) {
      let pair=mixInput[lane].pairs[(order-1u)*16u+i];
      sum+=select(0u,pair>>16u,(pair&65535u)<t);
    }
  }
  return sum;
}

fn mixScale(lane:u32, order:u32, t:u32, mass:u32, total:u32) -> u32 {
  let left=mixPrefix(lane,order,t);
  if left==total { return mass; }
  return quotient(product(left,mass),small(total)).x;
}

fn mixBlend(a:u32, g:u32, w:u32) -> u32 {
  return shiftRight(plus(product(4096u-w,a),product(w,g)),12u).x;
}

@compute @workgroup_size(64)
fn mixPredict(@builtin(workgroup_id) group:vec3u, @builtin(local_invocation_index) j:u32) {
  let lane=group.x;
  let vocab=arrayLength(&mixState.tree)-1u;
  let mass=16777216u-vocab;
  if j<6u {
    var total=mixState.total;
    if j!=0u { total=mixPrefix(lane,j,vocab); }
    let bucket=min(4u,31u-countLeadingZeros(max(1u,total)));
    let score=mixState.scores[5u*j+bucket];
    mixRows[j]=vec3u(total,bucket,mixWeight(score));
  }
  workgroupBarrier();

  // Three parallel radix probes cover all u16 tokens. Each round takes
  // the largest lower edge <= point; round-specific maxima start at zero.
  let mode=mixInput[lane].mode;
  let value=mixInput[lane].value;
  var token=0u;
  var stride=1024u;
  for(var r=0u; r<3u; r++) {
    let t=token+j*stride;
    if mode==2u && (r==0u || j<32u) && t<vocab {
      var edge=mixNeural(lane,vocab,t);
      for(var k=0u; k<6u; k++) {
        let row=mixRows[k];
        if row.x!=0u { edge=mixBlend(edge,mixScale(lane,k,t,mass,row.x),row.z); }
      }
      if edge+t<=value { atomicMax(&mixFound[r],t); }
    }
    workgroupBarrier();
    token=atomicLoad(&mixFound[r]);
    stride>>=5u;
  }
  if j!=0u || mode==0u { return; }
  if mode==1u { token=value; }
  var a=mixNeural(lane,vocab,token);
  var b=mixNeural(lane,vocab,token+1u);
  for(var k=0u; k<6u; k++) {
    let row=mixRows[k];
    mixOutput[lane].bucket[k]=row.y;
    mixOutput[lane].delta[k]=-4096i;
    if row.x==0u { continue; }
    let ga=mixScale(lane,k,token,mass,row.x);
    let gb=mixScale(lane,k,token+1u,mass,row.x);
    let w=row.z;
    // model and gram need 36 bits, the posterior numerator up to 48.
    let model=product(4096u-w,b-a+1u);
    let gram=product(w,gb-ga);
    let posterior=quotient(shiftLeft(gram,12u),plus(model,gram)).x;
    mixOutput[lane].delta[k]=i32(posterior)-i32(w);
    a=mixBlend(a,ga,w);
    b=mixBlend(b,gb,w);
  }
  mixOutput[lane].token=token;
  mixOutput[lane].lo=a+token;
  mixOutput[lane].hi=b+token+1u;
}

// Separate dispatch: every prediction sees the same pre-step state.
// Fenwick increments commute. Score clamps do not: one writer per order
// applies deltas in ascending stream order, including on the uneven tail.
@compute @workgroup_size(64)
fn mixCommit(@builtin(local_invocation_index) j:u32) {
  let lanes=arrayLength(&mixInput);
  if j<lanes && mixInput[j].mode!=0u {
    for(var i=mixOutput[j].token+1u; i<arrayLength(&mixState.tree); i+=i&(~i+1u)) {
      atomicAdd(&mixState.tree[i],1u);
    }
  }
  if j<6u {
    var live=0u;
    for(var s=0u; s<lanes; s++) {
      if mixInput[s].mode==0u { continue; }
      live++;
      let delta=mixOutput[s].delta[j];
      if delta!=-4096i {
        let index=5u*j+mixOutput[s].bucket[j];
        mixState.scores[index]=mixUpdate(mixState.scores[index],delta);
      }
    }
    if j==0u { mixState.total+=live; }
  }
}
