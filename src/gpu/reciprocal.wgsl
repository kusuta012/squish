// Floor((MASS-VOCAB) * 2^40 / total) is computed once per partition.
// running <= total <= VOCAB * 2^22 < 2^38. Truncating this reciprocal
// undershoots by less than 1. One exact comparison recovers the quotient.
fn scaleEdge(running:Wide,total:Wide,factor:Wide) -> u32 {
  let lo=product(running.x,factor.x);
  let edge=(lo.y+running.y*factor.x+running.x*factor.y)>>8u;
  return edge+u32(!lt64(times(running,MASS-VOCAB),times(total,edge+1u)));
}
