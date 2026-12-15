"""Inclusive 32-bit arithmetic intervals with E1/E2/E3 renormalization."""
import numpy as np
from .fixed import TOTAL

HALF = 1 << 31
QUARTER = HALF >> 1
END = 2 * HALF - 1


def _interval(lo, hi, a, b):
    width = hi - lo + 1
    return lo + width*a//TOTAL, lo + width*b//TOTAL - 1


def _offset(lo, hi):
    if hi < HALF:
        return 0
    if lo >= HALF:
        return HALF
    if lo >= QUARTER and hi < QUARTER*3:
        return QUARTER
    return None


def encode(symbols, rows):
    lo, hi, pending = 0, END, 0
    bits = bytearray()

    def emit(bit):
        nonlocal pending
        bits.append(bit)
        bits.extend([1-bit]*pending)
        pending = 0

    for token, row in zip(symbols, rows, strict=True):
        a = int(np.sum(row[:token], dtype=np.int64))
        lo, hi = _interval(lo, hi, a, a + int(row[token]))
        while (off := _offset(lo, hi)) is not None:
            if off == QUARTER:
                pending += 1
            else:
                emit(int(off == HALF))
            lo, hi = 2*(lo-off), 2*(hi-off)+1
    # lo < HALF <= hi here. Decoders zero-extend, so end on HALF: one 1 bit
    # (its pending bits are zeros). With lo == 0 and nothing pending, zero
    # already lies in the interval. Trailing zero bytes are implied, but
    # every stream keeps at least one byte.
    if lo or pending:
        bits.append(1)
    bits.extend([0]*(-len(bits)%8))
    data = bytes(
        sum(bits[i+j] << (7-j) for j in range(8)) for i in range(0,len(bits),8))
    return data.rstrip(b'\0') or b'\0'


def decode(data, rows, accept=None):
    lo, hi, value = 0, END, 0
    stream = (b >> shift & 1 for b in data for shift in range(7,-1,-1))
    for _ in range(32):
        value = value*2 + next(stream,0)
    result = []
    for row in rows:
        edges = np.cumsum(row, dtype=np.int64)
        target = ((value-lo+1)*TOTAL - 1)//(hi-lo+1)
        token = int(edges.searchsorted(target, side='right'))
        a, b = int(edges[token-1]) if token else 0, int(edges[token])
        result.append(token)
        lo, hi = _interval(lo, hi, a, b)
        while (off := _offset(lo, hi)) is not None:
            lo, hi = 2*(lo-off), 2*(hi-off)+1
            value = (value-off)*2 + next(stream,0)
        if accept is not None:
            accept(token)
    return result
