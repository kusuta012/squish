// io contains one fixed-size record per independent arithmetic stream.
// The host initializes code from the first four payload bytes (MSB first).
fn nextBit(base:u32,bit:u32) -> u32 {
  if bit>=io[base+6u]*8u {return 0u;}
  let packedWord=io[base+PAYLOAD+bit/32u];
  return (packedWord>>(31u-bit%32u))&1u;
}
@compute @workgroup_size(1)
fn decodeSymbol(@builtin(global_invocation_id) id:vec3u) {
  if !activeRow(id.y) {return;}
  let base=streamBase(id.y);
  var lo=io[base+2u];
  var hi=io[base+3u];
  var code=io[base+4u];
  var bit=io[base+5u];
  let width=plus(small(hi-lo),small(1u));
  let numerator=minus(shiftLeft(plus(small(code-lo),small(1u)),24u),small(1u));
  let point=quotient(numerator,width).x;
  // First inclusive edge above point. All frequencies are positive and
  // the last edge is MASS, so this takes at most 16 probes per symbol.
  let start=id.y*VOCAB;
  var token=0u;
  var right=VOCAB-1u;
  while token<right {
    let mid=(token+right)/2u;
    if distribution[start+mid]<=point {token=mid+1u;}
    else {right=mid;}
  }
  var a=0u;
  if token!=0u {a=distribution[start+token-1u];}
  let b=distribution[start+token];
  hi=lo+shiftRight(times(width,b),24u).x-1u;
  lo+=shiftRight(times(width,a),24u).x;
  loop {
    var off=0u;
    if hi<0x80000000u {off=0u;}
    else if lo>=0x80000000u {off=0x80000000u;}
    else if lo>=0x40000000u && hi<0xc0000000u {off=0x40000000u;}
    else {break;}
    lo=(lo-off)<<1u;
    hi=((hi-off)<<1u)+1u;
    code=((code-off)<<1u)|nextBit(base,bit);
    bit++;
  }
  // Display only. This copy never feeds back into the arithmetic state.
  io[base+1056u+io[base+1u]]=b-a;
  io[base+1u]+=1u;
  io[base+TOKENS+io[base+1u]]=token;
  io[base+2u]=lo;
  io[base+3u]=hi;
  io[base+4u]=code;
  io[base+5u]=bit;
}
