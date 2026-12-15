// One 512-token stream. Minimum count one leaves ample room for termination.
#define HALF 0x80000000u
#define QUARTER 0x40000000u
#ifdef SHARED
#define payload ctx->stream
#define lo ctx->low
#define hi ctx->high
#define code ctx->point
#define pending ctx->follow
#define bitpos ctx->cursor
#define length ctx->bytes
#else
static uint8_t payload[2048];
static U lo, hi, code, pending, bitpos, length;
#endif

EXPORT("buffer") uint8_t *buffer(void) { return payload; }
static U read_bit(void) {
    U i=bitpos++;
    return i/8 < length ? (payload[i/8] >> (7-i%8))&1u : 0;
}
static void write_bit(U bit) {
    U i=bitpos++;
    if (i/8 >= sizeof(payload)) __builtin_trap();
    if (i%8 == 0) payload[i/8]=0;
    payload[i/8] |= bit << (7-i%8);
}
static void emit(U bit) {
    write_bit(bit);
    while (pending) {
        write_bit(1-bit);
        --pending;
    }
}
EXPORT("begin") void begin(U bytes) {
    if (bytes > sizeof(payload)) __builtin_trap();
    lo=code=pending=bitpos=0;
    hi=UINT32_MAX;
    length=bytes;
    if (bytes) for (int i=0; i<32; ++i) code=code*2+read_bit();
}
EXPORT("symbol") int symbol(int token) {
    Wide width=(Wide)hi-lo+1;
    U left=0;
    if (length) {
        U target=((((Wide)code-lo+1)<<24)-1)/width;
        token=0;
        while (left+freq[token] <= target) left+=freq[token++];
    } else {
        if ((U)token>=VOCAB) __builtin_trap();
        for (int i=0; i<token; ++i) left+=freq[i];
    }
    hi=lo+((width*(left+freq[token]))>>24)-1;
    lo+=(width*left)>>24;
    for (;;) {
        U offset;
        if (hi<HALF) offset=0;
        else if (lo>=HALF) offset=HALF;
        else if (lo>=QUARTER && hi<3*QUARTER) offset=QUARTER;
        else break;
        if (length) code=(code-offset)*2+read_bit();
        else if (offset==QUARTER) ++pending;
        else emit(offset==HALF);
        lo=(lo-offset)*2;
        hi=(hi-offset)*2+1;
    }
    return token;
}
// lo < HALF <= hi. Decoders zero-extend, so end on HALF: a single 1 bit
// whose pending bits are zeros, or nothing when zero is already inside.
// Trailing zero bytes are implied; a stream keeps at least one byte.
// Only bytes through the last emitted one bit are irrevocable. A future
// finish can trim zero bytes but can never clear a bit already written.
EXPORT("committed") U committed(void) {
    U n=(bitpos+7)/8;
    while (n && !payload[n-1]) --n;
    return n;
}
EXPORT("finish") U finish(void) {
    if (lo || pending) write_bit(1);
    U n=(bitpos+7)/8;
    while (n>1 && !payload[n-1]) --n;
    if (!n) payload[n++]=0;
    return n;
}
