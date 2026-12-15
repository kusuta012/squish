// Partition the vocabulary into ordered groups. Prefix totals are exact,
// including when uniform logits give a sum far above 32 bits.
const PARTS=(VOCAB+255u)/256u;
@compute @workgroup_size(64)
fn maxima(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=PARTS || !activeRow(id.y) {return;}
  var high=-2147483647i;
  for(var i=id.x*256u;i<min(VOCAB,(id.x+1u)*256u);i++){
    high=max(high,i32(distribution[id.y*VOCAB+i]));
  }
  scratch[id.y*STRIDE+AUX+id.x]=high;
}

@compute @workgroup_size(64)
fn weights(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=PARTS || !activeRow(id.y) {return;}
  let b=id.y*STRIDE+AUX;
  var high=-2147483647i;
  for(var j=0u;j<PARTS;j++){ high=max(high,scratch[b+j]); }
  var total=0u;
  for(var i=id.x*256u;i<min(VOCAB,(id.x+1u)*256u);i++){
    let index=id.y*VOCAB+i;
    let w=u32(table(EXP_LUT,u32(high)-distribution[index]));
    distribution[index]=w;
    total+=w;
  }
  scratch[b+PARTS+id.x]=i32(total);
}

@compute @workgroup_size(64)
fn prefixes(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=PARTS || !activeRow(id.y) {return;}
  let b=id.y*STRIDE+AUX;
  var total=small(0u);
  var running=small(0u);
  for(var j=0u;j<PARTS;j++){
    if j==id.x {running=total;}
    total=plus(total,small(u32(scratch[b+PARTS+j])));
  }
  let dest=b+PARTS*2u+id.x*2u;
  scratch[dest]=i32(running.x);
  scratch[dest+1u]=i32(running.y);
  if id.x==0u {
    scratch[b]=i32(total.x);
    scratch[b+1u]=i32(total.y);
  }
}

@compute @workgroup_size(64)
fn frequencies(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=PARTS || !activeRow(id.y) {return;}
  let b=id.y*STRIDE+AUX;
  let src=b+PARTS*2u+id.x*2u;
  let total=Wide(u32(scratch[b]),u32(scratch[b+1u]));
  var running=Wide(u32(scratch[src]),u32(scratch[src+1u]));
  let factor=quotient(Wide(0u,(MASS-VOCAB)<<8u),total);
  let end=(id.y+1u)*STRIDE;
  let guess=u32(scratch[end-2u]);
  let share=select(0u,u32(scratch[end-1u]),p.src!=0u);
  let keep=256u-share;
  // The free CDF mass is strictly below 2^24. Scaling even by 256
  // therefore fits exactly in u32. Give the residual to the match.
  let bonus=MASS-VOCAB-(((MASS-VOCAB)*keep)>>8u);
  var edge=(scaleEdge(running,total,factor)*keep)>>8u;
  for(var i=id.x*256u;i<min(VOCAB,(id.x+1u)*256u);i++){
    let index=id.y*VOCAB+i;
    running=plus(running,small(distribution[index]));
    let nextEdge=(scaleEdge(running,total,factor)*keep)>>8u;
    // Decoder lookup needs the inclusive cumulative count. Every token
    // owns one floor unit, and the entire match bonus starts at guess.
    if p.decoding!=0u {
      distribution[index]=i+1u+nextEdge+select(0u,bonus,i>=guess);
    } else {
      let freq=1u+nextEdge-edge+select(0u,bonus,i==guess);
      distribution[index]=freq;
      // In teacher-forced mode only the observed token's interval is
      // needed on the host. The full row remains available for inspection.
      if p.dst!=0u {
        let base=streamBase(id.y);
        let pos=position(id.y);
        if i==io[base+TOKENS+pos+1u] {
          io[base+PAYLOAD+pos]=i+edge+select(0u,bonus,i>guess);
          io[base+1056u+pos]=freq;
        }
      }
    }
    edge=nextEdge;
  }
}

// V4 lockstep. The first VOCAB words hold the shared signed bias. The
// remaining rows retain rounded costs because frequencies overwrites the
// weights and the decoded tokens are not known until after mixer search.
@group(0) @binding(8) var<storage,read_write> bias4:array<i32>;
@group(0) @binding(9) var<storage,read> candidates4:array<u32>;
@group(0) @binding(10) var<storage,read> results4:array<u32>;

@compute @workgroup_size(64)
fn applyBias4(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=VOCAB {return;}
  let i=id.y*VOCAB+id.x;
  distribution[i]=u32(clip64(plus(extend(i32(distribution[i])),extend(bias4[id.x]))));
}

// After prefixes, before frequencies. In the Python threshold shortcut
// every skipped cost rounds to zero. Compare the exact rounded numerator
// instead, including for uniform rows whose totals exceed 32 bits.
@compute @workgroup_size(64)
fn biasCosts4(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=VOCAB {return;}
  let i=id.y*VOCAB+id.x;
  let b=id.y*STRIDE+AUX;
  let total=Wide(u32(scratch[b]),u32(scratch[b+1u]));
  let numerator=plus(shiftLeft(small(distribution[i]),13u),shiftRight(total,1u));
  var cost=0i;
  if !lt64(numerator,total) {cost=i32(quotient(numerator,total).x);}
  bias4[VOCAB+i]=cost;
}

// MixInput and MixOutput strides in words (mix.wgsl). One writer per
// vocabulary item. Saturate after EACH live lane, never after their sum.
@compute @workgroup_size(64)
fn commitBias4(@builtin(global_invocation_id) id:vec3u) {
  if id.x>=VOCAB {return;}
  var value=bias4[id.x];
  for(var s=0u;s<arrayLength(&candidates4)/82u;s++){
    if candidates4[s*82u]==0u {continue;}
    let bonus=select(0i,8192i,results4[s*15u]==id.x);
    value=clamp(value+bonus-bias4[(s+1u)*VOCAB+id.x],-131072i,131072i);
  }
  bias4[id.x]=value;
}
