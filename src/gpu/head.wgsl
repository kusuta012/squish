// Each lane consumes adjoining packed int8 words. A group computes several
// vocabulary logits for up to four streams. Even padded lanes participate
// in the shuffle. WIDTH*128*128 fits i32 for every registered model.
const LANES=2u;
@compute @workgroup_size(32)
fn projectHead(@builtin(subgroup_invocation_id) lane:u32,@builtin(workgroup_id) group:vec3u){
  let col=lane%LANES;
  let token=(group.x*32u+lane)/LANES;
  let row=group.y*4u;
  let count=min(4u,arrayLength(&scratch)/STRIDE-row);
  let words=WIDTH/4u;
  let base=row*STRIDE+PACK;
  var sum=vec4i(0);
  if token<VOCAB {
    for(var j=col;j<words;j+=LANES){
      let w=wa[p.matrix+token*words+j];
      let x=base+j;
      sum+=vec4i(dot4I8Packed(w,u32(scratch[x])),
                 dot4I8Packed(w,u32(scratch[x+min(1u,count-1u)*STRIDE])),
                 dot4I8Packed(w,u32(scratch[x+min(2u,count-1u)*STRIDE])),
                 dot4I8Packed(w,u32(scratch[x+(count-1u)*STRIDE])));
    }
  }
  sum+=subgroupShuffleXor(sum,1u);
  if col==0u && token<VOCAB {
    for(var i=0u;i<count;i++){
      if activeRow(row+i){storeProjection(vec3u(token,row+i,0u),sum[i]);}
    }
  }
}
