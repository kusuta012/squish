// Freestanding glue for Brotli 1.2.1 (MIT): a bump allocator reset per
// call, memory primitives and log2. Output depends only on this file and
// the pinned sources, so every host produces the same bytes.
#include <stddef.h>
#include <stdint.h>
#include <brotli/encode.h>
#include <brotli/decode.h>

#define EXPORT(name) __attribute__((export_name(name)))
extern unsigned char __heap_base;
static uintptr_t top, limit;

static int reserve(uintptr_t end) {
    while (end > limit) {
        if (__builtin_wasm_memory_grow(0, 256) == (size_t)-1) return 0;
        limit += 256u * 65536u;
    }
    return 1;
}
void *malloc(size_t n) {
    uintptr_t p = (top + 15) & ~(uintptr_t)15;
    if (n > 0x7fffffff || !reserve(p + n)) return 0;
    top = p + n;
    return (void *)p;
}
void free(void *p) { (void)p; }

void *memcpy(void *restrict d, const void *restrict s, size_t n) {
    unsigned char *a = d; const unsigned char *b = s;
    while (n--) *a++ = *b++;
    return d;
}
void *memmove(void *d, const void *s, size_t n) {
    unsigned char *a = d; const unsigned char *b = s;
    if (a < b) while (n--) *a++ = *b++;
    else { a += n; b += n; while (n--) *--a = *--b; }
    return d;
}
void *memset(void *d, int c, size_t n) {
    unsigned char *a = d;
    while (n--) *a++ = (unsigned char)c;
    return d;
}
int memcmp(const void *x, const void *y, size_t n) {
    const unsigned char *a = x, *b = y;
    for (; n; --n, ++a, ++b) if (*a != *b) return *a - *b;
    return 0;
}

// log2 for positive finite doubles: x = 2^e * m with m in [sqrt(1/2), sqrt(2)),
// log2(m) = 2/ln2 * atanh(s), s = (m-1)/(m+1), |s| < 0.1716.
double log2(double x) {
    union { double d; uint64_t u; } v = { x };
    int e = (int)((v.u >> 52) & 2047) - 1023;
    v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; ++e; }
    double s = (m - 1) / (m + 1), s2 = s * s, term = s, sum = 0;
    for (int k = 1; k < 40; k += 2) { sum += term / k; term *= s2; }
    return e + sum * 2.8853900817779268;
}

EXPORT("input") uint8_t *input(size_t n) {
    top = (uintptr_t)&__heap_base;
    if (!limit) limit = __builtin_wasm_memory_size(0) * 65536u;
    return malloc(n);
}
// Returns the encoded size or 0. The output follows the input in memory.
static uint8_t *result;
EXPORT("output") uint8_t *output(void) { return result; }
EXPORT("compress") size_t compress(const uint8_t *data, size_t n, int quality, int lgwin) {
    size_t size = BrotliEncoderMaxCompressedSize(n);
    result = malloc(size);
    if (!result || !BrotliEncoderCompress(quality, lgwin, BROTLI_MODE_GENERIC, n, data, &size, result)) return 0;
    return size;
}
// Decodes at most limit bytes. Returns the size, or -1 for corrupt input
// or output beyond the limit.
EXPORT("decompress") int decompress(const uint8_t *data, size_t n, size_t cap) {
    size_t size = cap;
    result = malloc(cap ? cap : 1);
    if (!result) return -1;
    BrotliDecoderResult r = BrotliDecoderDecompress(n, data, &size, result);
    return r == BROTLI_DECODER_RESULT_SUCCESS ? (int)size : -1;
}
_Noreturn void exit(int code) { (void)code; __builtin_trap(); }
