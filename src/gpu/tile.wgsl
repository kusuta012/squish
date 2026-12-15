// Reuse each group of four weights across four causal rows. All products
// accumulate in the same order within each output, including a partial tile.
@compute @workgroup_size(64)
fn projectTile(@builtin(global_invocation_id) id:vec3u) {
  let row=id.y*4u;
  let rows=arrayLength(&scratch)/STRIDE;
  if id.x>=p.rows || row>=rows { return; }
  let words=p.cols/4u;
  let offset=id.x*words;
  let b=row*STRIDE+PACK;
  var acc=vec4i(0);
  for(var j=0u;j<words;j++){
    let w=word(p.matrix+offset+j);
    let x=b+j;
    acc+=vec4i(dot4I8Packed(w,u32(scratch[x])),
               dot4I8Packed(w,u32(scratch[x+min(1u,rows-row-1u)*STRIDE])),
               dot4I8Packed(w,u32(scratch[x+min(2u,rows-row-1u)*STRIDE])),
               dot4I8Packed(w,u32(scratch[x+min(3u,rows-row-1u)*STRIDE])));
  }
  for(var i=0u;i<min(4u,rows-row);i++){
    if activeRow(row+i) {storeProjection(vec3u(id.x,row+i,0u),acc[i]);}
  }
}
