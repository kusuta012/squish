// One invocation processes the causal prefix of a stream in order.
// Each stream has three disjoint hash chains in the tail of the trace buffer.
// Span controls only how many prefixes this invocation advances.
@compute @workgroup_size(1)
fn matchRows(@builtin(global_invocation_id) id:vec3u) {
  if id.y%p.span!=0u || !activeRow(id.y) {return;}
  let base=streamBase(id.y);
  // Chunk-relative positions: a priming prefix is invisible to the matcher.
  let skip=io[base+7u];
  let input=base+TOKENS+skip;
  let state=p.src+(id.y/p.span)*2316u;
  let start=position(id.y)-skip;
  let stop=min(position(id.y)+p.span,io[base])-skip;
  for(var t=start;t<stop;t++){
    var guess=0u;
    var weight=0u;
    for(var j=0u;j<3u;j++){
      let k=4u<<j;
      if t<k {break;}
      let slot=state+j*772u;
      let old=u32(layers[slot]);
      if old!=0u {
        layers[slot+1u]+=1;
        layers[slot+2u]+=i32(old==io[input+t]+1u);
        layers[slot]=0;
      }
      var h=2166136261u;
      for(var i=0u;i<k;i++){h=(h^io[input+t-i])*16777619u;}
      let bucket=slot+4u+((h^(h>>16u))&255u);
      let chain=slot+260u;
      var prior=u32(layers[bucket]);
      layers[chain+t]=i32(prior);
      layers[bucket]=i32(t);
      while prior!=0u {
        var n=0u;
        while n<prior && n<32u && io[input+prior-n]==io[input+t-n] {n++;}
        if n>=k {
          guess=io[input+prior+1u];
          layers[slot]=i32(guess+1u);
          weight=16u;
          if n>=32u {weight=255u;}
          else if n>=16u {weight=252u;}
          else if n>=8u {weight=236u;}
          else if n>=6u {weight=192u;}
          else if n>=5u {weight=96u;}
          let trials=layers[slot+1u];
          if trials>=2 && 4*layers[slot+2u]<3*trials {weight>>=2u;}
          break;
        }
        prior=u32(layers[chain+prior]);
      }
    }
    let end=(id.y+t-start+1u)*STRIDE;
    scratch[end-2u]=i32(guess);
    scratch[end-1u]=i32(weight);
  }
}
