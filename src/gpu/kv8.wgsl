// Balanced/Max only. Requires kv:array<i32> from model.wgsl, reducePeak
// from fused.wgsl and wide.wgsl + divide.wgsl. Each unrotated K or V head
// occupies 16 words of signed bytes (low byte first), then its scale.
// All offsets are in words. Read K back before applying the rolling RoPE.
const KV8_HEAD_WORDS = 17u;
var<workgroup> kv8Bytes: array<u32,64>;

// One 64-lane workgroup per head. All lanes must call this together,
// including inactive rows, with the same base and live flag.
fn kv8WriteHead(base:u32, lane:u32, x:i32, live:bool) {
  let magnitudeX = select(u32(x), 0u-u32(x), x<0i);
  let scale = reducePeak(lane, max(1u,magnitudeX));
  // The scale is positive in the model's symmetric i32 range. If a
  // caller supplies INT_MIN, its magnitude has the sign bit set in the
  // i32 slot. Negate both operands of the division in that case.
  let factor = select(127i,-127i,i32(scale)<0i);
  let level = divideHalfEven(signedProduct(x,factor),i32(scale));
  kv8Bytes[lane] = u32(level)&255u;
  workgroupBarrier();
  if live && lane<16u {
    let i = lane*4u;
    let word4 = kv8Bytes[i] | (kv8Bytes[i+1u]<<8u)
              | (kv8Bytes[i+2u]<<16u) | (kv8Bytes[i+3u]<<24u);
    kv[base+lane] = i32(word4);
  }
  if live && lane==16u { kv[base+16u] = i32(scale); }
  workgroupBarrier();
}

// Exact round_half_even(level * scale / 127). The odd denominator makes
// ties impossible. Split scale first so even the hottest attention loop
// needs only u32 products: |level| <= 127, and the result is <= scale.
fn kv8Restore(level:i32, scale:u32) -> i32 {
  let a = u32(abs(level));
  let m = a*(scale/127u) + (a*(scale%127u)+63u)/127u;
  return i32(select(min(m,0x7fffffffu),0u-m,level<0i));
}

// d is the component within this head, 0..63. Signed extractBits
// sign-extends the byte, including negative levels in the highest byte.
fn kv8Read(base:u32, d:u32) -> i32 {
  let level = extractBits(kv[base+d/4u],(d%4u)*8u,8u);
  return kv8Restore(level,u32(kv[base+16u]));
}
