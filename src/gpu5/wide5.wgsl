alias Wide=vec2u;
fn small(x:u32) -> Wide { return Wide(x,0u); }
fn plus(a:Wide,b:Wide) -> Wide {
  let lo=a.x+b.x;
  return Wide(lo,a.y+b.y+u32(lo<a.x));
}
fn minus(a:Wide,b:Wide) -> Wide { return Wide(a.x-b.x,a.y-b.y-u32(a.x<b.x)); }
fn less(a:Wide,b:Wide) -> bool { return a.y<b.y || (a.y==b.y && a.x<b.x); }
fn right(x:Wide,n:u32) -> Wide {
  if n>=32u { return small(x.y>>(n-32u)); }
  if n==0u { return x; }
  return Wide((x.x>>n)|(x.y<<(32u-n)),x.y>>n);
}
fn left(x:Wide,n:u32) -> Wide {
  if n>=32u { return Wide(0u,x.x<<(n-32u)); }
  if n==0u { return x; }
  return Wide(x.x<<n,(x.y<<n)|(x.x>>(32u-n)));
}
fn product(a:u32,b:u32) -> Wide {
  let al=a&65535u; let ah=a>>16u;
  let bl=b&65535u; let bh=b>>16u;
  let ll=al*bl;
  let mid=ah*bl+(ll>>16u);
  let rest=(mid&65535u)+al*bh;
  return Wide(a*b,ah*bh+(mid>>16u)+(rest>>16u));
}
fn bits(x:Wide) -> u32 {
  return select(32u-countLeadingZeros(x.x),64u-countLeadingZeros(x.y),x.y!=0u);
}
fn quotient(n:Wide,d:Wide) -> Wide {
  if less(n,d) { return small(0u); }
  if n.y==0u { return small(n.x/d.x); }
  var k=bits(n)-bits(d);
  var divisor=left(d,k);
  var r=n;
  var q=small(0u);
  loop {
    q=left(q,1u);
    if !less(r,divisor) {
      r=minus(r,divisor);
      q.x|=1u;
    }
    if k==0u { break; }
    k-=1u;
    divisor=right(divisor,1u);
  }
  return q;
}

const TOP=2147483647u;
fn mag(x:i32) -> u32 { return u32(abs(x)); }
fn signed(m:Wide,negative:bool) -> i32 {
  let a=i32(select(min(m.x,TOP),TOP,m.y!=0u));
  return select(a,-a,negative);
}
fn scaled(a:i32,b:i32,n:u32) -> i32 {
  let m=plus(product(mag(a),mag(b)),left(small(1u),n-1u));
  return signed(right(m,n),(a<0i)!=(b<0i));
}
fn mulQ(a:i32,b:i32) -> i32 { return scaled(a,b,16u); }
fn add(a:i32,b:i32) -> i32 {
  let s=a+b;
  let overflow=((a^s)&(b^s))<0i;
  return select(max(s,-2147483647i),select(2147483647i,-2147483647i,a<0i),overflow);
}
