"""Squish integer operations. All types that could promote to float are excluded."""
import numpy as np

Q = 1 << 16
TOTAL = 1 << 24
LIMIT = (1 << 31) - 1
WEIGHT = 1 << 24


def divide(n, d):
    """Nearest integer, ties away from zero. d must be positive."""
    n = np.asarray(n, dtype=np.int64)
    d = np.asarray(d, dtype=np.int64)
    return np.sign(n) * ((np.abs(n) + d // 2) // d)


def clip(x):
    return np.clip(x, -LIMIT, LIMIT).astype(np.int32)


def linear(x, weight):
    w, scale = weight
    peak = np.maximum(1, np.abs(x).max(-1, keepdims=True)).astype(np.int64)
    a = divide(x.astype(np.int64) * 127, peak).astype(np.int8)
    acc = np.einsum('bi,oi->bo', a, w, dtype=np.int32)
    # Convert each weighted sum to Q16 before restoring the activation scale.
    unit = divide(acc.astype(np.int64)*scale, 127*(WEIGHT//Q))
    return clip(divide(unit*peak, Q))


def interpolate(lut, index, frac, step):
    a = lut[index].astype(np.int64)
    return a + divide((lut[index + 1].astype(np.int64) - a) * frac, step)


def norm(x, gain, lut):
    # mean square + epsilon, both Q32. Reduce to [1,4) by an even shift.
    shrink = np.array([1 << max(0, int(v).bit_length()-26) for v in np.abs(x).max(-1)])
    x = divide(x, shrink[:, None])
    ms = divide(np.square(x, dtype=np.int64).sum(-1), x.shape[-1]) + divide(42950, shrink**2)
    shift = np.array([(int(v).bit_length()-1) & ~1 for v in ms], dtype=np.int64)
    unit = 1 << shift
    # Using the smaller exact denominator keeps interpolation within int64.
    step = unit >> 10
    scaled = ms - unit
    inv = interpolate(lut['rsqrt'], scaled // step, scaled % step, step)
    unit_x = divide(x * inv[:, None], (1 << (14 + shift // 2))[:, None])
    return clip(divide(unit_x * gain, Q))


def exp_weights(scores, lut):
    distance = scores.max(-1, keepdims=True).astype(np.int64) - scores
    z = np.minimum(distance, 16 * Q)
    step = Q // 256
    return interpolate(lut['exp'], z // step, z % step, step)


def silu(x, lut):
    z = np.minimum(np.abs(x), 16 * Q)
    step = Q // 256
    sigmoid = interpolate(lut['sigmoid'], z // step, z % step, step)
    return clip(divide(x * np.where(x < 0, Q - sigmoid, sigmoid), Q))


def frequencies(logits, lut):
    """Apportion the non-reserved mass by differences of floored prefixes."""
    weights = exp_weights(logits, lut)
    prefix = weights.cumsum(-1, dtype=np.int64)
    edges = prefix * (TOTAL - logits.shape[-1]) // prefix[..., -1:]
    return (1 + np.diff(edges, prepend=np.int64(0), axis=-1)).astype(np.uint32)
