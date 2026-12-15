// Little-endian two-word arithmetic. Signed functions use two's complement.
alias Wide = vec2u;
fn small(x:u32) -> Wide { return Wide(x,0u); }
fn extend(x:i32) -> Wide { return Wide(u32(x), u32(x >> 31u)); }
fn plus(a:Wide,b:Wide) -> Wide {
  let lo = a.x + b.x;
  return Wide(lo,a.y+b.y+u32(lo<a.x));
}
fn minus(a:Wide,b:Wide) -> Wide {
  return Wide(a.x-b.x,a.y-b.y-u32(a.x<b.x));
}
fn neg64(x:Wide) -> Wide { return minus(Wide(0u),x); }
fn lt64(a:Wide,b:Wide) -> bool { return a.y<b.y || (a.y==b.y && a.x<b.x); }
fn magnitude(x:Wide) -> Wide { return select(x,neg64(x),i32(x.y)<0); }
fn shiftRight(x:Wide,n:u32) -> Wide {
  if n==0u { return x; }
  if n>=32u { return small(x.y >> (n-32u)); }
  return Wide((x.x>>n)|(x.y<<(32u-n)),x.y>>n);
}
fn shiftLeft(x:Wide,n:u32) -> Wide {
  if n==0u { return x; }
  if n>=32u { return Wide(0u,x.x<<(n-32u)); }
  return Wide(x.x<<n,(x.y<<n)|(x.x>>(32u-n)));
}
fn product(a:u32,b:u32) -> Wide {
  let al = a&65535u;
  let bl = b&65535u;
  let ah = a>>16u;
  let bh = b>>16u;
  let ll = al*bl;
  let mid = ah*bl + (ll>>16u);
  let rest = (mid&65535u) + al*bh;
  return Wide((ll&65535u)|(rest<<16u), ah*bh+(mid>>16u)+(rest>>16u));
}
fn times(a:Wide,b:u32) -> Wide {
  let p = product(a.x,b);
  return Wide(p.x,p.y+a.y*b);
}
fn signedProduct(a:i32,b:i32) -> Wide {
  let p = product(u32(abs(a)),u32(abs(b)));
  return select(p,neg64(p),(a<0i)!=(b<0i));
}
fn topBit(x:Wide) -> u32 {
  if x.y!=0u { return 63u-countLeadingZeros(x.y); }
  return 31u-countLeadingZeros(x.x);
}
// Unsigned long division, aligned to the most significant set bits.
fn quotient(n:Wide,d:Wide) -> Wide {
  if lt64(n,d) { return small(0u); }
  if n.y==0u { return small(n.x/d.x); }
  var k = topBit(n)-topBit(d);
  var divisor = shiftLeft(d,k);
  var r = n;
  var q = small(0u);
  loop {
    q = shiftLeft(q,1u);
    if !lt64(r,divisor) {
      r = minus(r,divisor);
      q.x |= 1u;
    }
    if k==0u { break; }
    k -= 1u;
    divisor = shiftRight(divisor,1u);
  }
  return q;
}
fn saturate64(m:Wide,negative:bool) -> i32 {
  let a = select(min(m.x,2147483647u),2147483647u,m.y!=0u);
  return select(i32(a),-i32(a),negative);
}
fn clip64(x:Wide) -> i32 { return saturate64(magnitude(x),i32(x.y)<0); }
fn divideSigned(x:Wide,d:u32) -> i32 {
  let n = plus(magnitude(x),small(d>>1u));
  return saturate64(quotient(n,small(d)),i32(x.y)<0);
}
fn roundShift(x:Wide,n:u32) -> i32 {
  let a = plus(magnitude(x),shiftLeft(small(1u),n-1u));
  return saturate64(shiftRight(a,n),i32(x.y)<0);
}
fn fixedMul(a:i32,b:i32) -> i32 { return roundShift(signedProduct(a,b),16u); }
