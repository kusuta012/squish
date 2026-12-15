// Requires wide.wgsl. Signed two-word numerator and signed i32 divisor.
// Zero divisors are outside the KV contract and return zero defensively.
fn divideHalfEvenWide(x: Wide, d: i32) -> Wide {
  if d == 0i { return small(0u); }
  let negative = (i32(x.y) < 0i) != (d < 0i);
  let den = select(u32(d), 0u - u32(d), d < 0i);
  let n = magnitude(x);
  var q = quotient(n, small(den));

  // The remainder fits in one word, so the low-word subtraction is exact
  // modulo 2^32 even when the quotient or product spans both words.
  let r = n.x - q.x * den;
  if r > den - r || (r == den - r && (q.x & 1u) != 0u) {
    q = plus(q, small(1u));
  }
  // Two's complement, modulo 2^64 for the sole overflow (-2^63 / -1).
  return select(q, neg64(q), negative);
}

// KV quantization and reconstruction fit i32. Clamp other callers' results
// to the full signed range, including -2^31 (unlike symmetric clip64).
fn divideHalfEven(x: Wide, d: i32) -> i32 {
  let q = divideHalfEvenWide(x, d);
  let negative = (i32(x.y) < 0i) != (d < 0i);
  let m = select(q, neg64(q), negative);
  let limit = select(0x7fffffffu, 0x80000000u, negative);
  let clamped = select(min(m.x, limit), limit, m.y != 0u);
  return i32(select(clamped, 0u - clamped, negative));
}
