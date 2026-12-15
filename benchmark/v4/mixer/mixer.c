// V4 adaptation microbenchmark: the CPU half of a decoder step, in lockstep.
// Freestanding WASM SIMD, no libc. Nothing here is a file format; it times
// the work a WASM port would do per token.
//
// Per step every live stream predicts from the state as it stood at the end
// of the previous step: n-gram rows (order 0 exact, orders 1-5 in bounded
// hashed slots, see shared.BoundedTables), the integer mixer, an optional
// cross-stream match model (one more mixer row), and a binary search of the mixed CDF for the
// symbol. Then every stream updates the shared state in order 0..S-1.
// The neural CDF comes from the host (in a port, the GPU's distribution with
// the adaptive bias already applied). bias_step() times the bias pass on the
// CPU for comparison.
#include <stdint.h>
#include <wasm_simd128.h>
#include "ngram.h"
#include "score.h"

#define TOTAL (1u << 24)
#define BITS NGRAM_SLOT_BITS
#define WAYS NGRAM_WAYS
#define ORDERS NGRAM_ORDERS
_Static_assert(WAYS == 16 && NGRAM_TAG_BITS == 16, "SIMD slots require 16 ways and u16 tags");
#define MAXV 65536
#define MAXTOK (1 << 21)
#define MAXS 64
#define MATCHBITS 20
#define MINMATCH 8
#define GROUPS 64  // distinct CDFs, about 12 MB at Max's vocabulary: not cache-resident

typedef struct { uint16_t tag, n; uint16_t tok[WAYS]; uint16_t cnt[WAYS]; } Slot;

static Slot slots[ORDERS-1][1 << BITS];
static uint32_t zero_count[MAXV], zero_tree[MAXV+1], zero_total;
static int64_t state[ORDERS+1][5];  // row ORDERS is the match model
static uint32_t matches[1 << MATCHBITS];
static uint16_t tokens[MAXTOK];
static uint8_t stream_of[MAXTOK];
static uint32_t starts[MAXS+1];
// Capacity covers all u16 token IDs. Only vocab+1 words per CDF are live.
static uint32_t cdf[GROUPS*(MAXV+1)];
static int32_t logits[MAXV], bias[MAXV], lut[4097], weights[MAXV];
static uint32_t vocab, mass, nstreams, done[MAXS], match_ptr[MAXS], match_len[MAXS];
static int use_match, use_obs;
static uint32_t obs[MAXTOK][3], trace_lo[MAXTOK], trace_hi[MAXTOK];
static uint32_t guesses, hits;
static uint64_t checksum, errors;

uint16_t *tokens_ptr(void) { return tokens; }
uint32_t *starts_ptr(void) { return starts; }
uint32_t *cdf_ptr(void) { return cdf; }
int32_t *logits_ptr(void) { return logits; }
int32_t *lut_ptr(void) { return lut; }
uint32_t *obs_ptr(void) { return &obs[0][0]; }
uint32_t *trace_lo_ptr(void) { return trace_lo; }
uint32_t *trace_hi_ptr(void) { return trace_hi; }
// Use the neural interval of the true symbol from obs (prefix, width,
// total per symbol) instead of a CDF, and record each mixed interval.
// There is no full CDF, so no search: this checks against Python.
void use_trace(int on) { use_obs = on; }
uint32_t guess_count(void) { return guesses; }
uint32_t hit_count(void) { return hits; }

static uint32_t hash_context(const uint16_t *end, int order) {
    uint32_t h = (uint32_t)order*NGRAM_SEED;
    for (int i = order; i > 0; i--) h = (h ^ end[-i])*NGRAM_FNV;
    h ^= h >> 15; h *= NGRAM_MIX1; h ^= h >> 12; h *= NGRAM_MIX2;
    return h ^ (h >> 15);
}

static void clear(void *p, uint32_t bytes) {
    v128_t z = wasm_i32x4_splat(0);
    uint8_t *b = p;
    for (uint32_t i = 0; i+16 <= bytes; i += 16) wasm_v128_store(b+i, z);
    for (uint32_t i = bytes & ~15u; i < bytes; i++) b[i] = 0;
}

void reset(uint32_t streams, uint32_t v, int match) {
    // Keep the exact per-model vocabulary for the search, Fenwick tree and
    // one-count floor. The bias pass consumes four logits per SIMD load.
    if (!v || v > MAXV || v % 4 || !streams || streams > MAXS || starts[streams] > MAXTOK)
        __builtin_trap();
    clear(slots, sizeof slots);
    clear(zero_count, sizeof zero_count);
    clear(zero_tree, sizeof zero_tree);
    clear(matches, sizeof matches);
    clear(bias, sizeof bias);
    zero_total = 0;
    for (int i = 0; i < ORDERS; i++) for (int j = 0; j < 5; j++) state[i][j] = 32*(32 << i);
    for (int j = 0; j < 5; j++) state[ORDERS][j] = 32*1024;
    nstreams = streams; vocab = v; mass = TOTAL-vocab; use_match = match;
    for (uint32_t s = 0; s < streams; s++) {
        done[s] = match_ptr[s] = match_len[s] = 0;
        for (uint32_t i = starts[s]; i < starts[s+1]; i++) stream_of[i] = (uint8_t)s;
    }
    checksum = errors = 0;
    guesses = hits = 0;
}

typedef struct { const Slot *slot; uint32_t total; int32_t weight; int order, bucket; } Row;
typedef struct { Row rows[ORDERS+1]; int nrows; uint32_t guess; int has_guess; const uint32_t *cdf; } Lane;

static uint32_t bit_length(uint32_t x) { return 32-__builtin_clz(x); }

// Sum of counts below t and the count of t, over one slot's 16 ways.
static inline void slot_counts(const Slot *s, uint32_t t, uint32_t *left, uint32_t *count) {
    v128_t key = wasm_i16x8_splat((int16_t)t);
    v128_t t0 = wasm_v128_load(s->tok), t1 = wasm_v128_load(s->tok+8);
    v128_t c0 = wasm_v128_load(s->cnt), c1 = wasm_v128_load(s->cnt+8);
    // Unused ways have count 0, so their token value does not matter.
    v128_t lt = wasm_i32x4_add(
        wasm_u32x4_extadd_pairwise_u16x8(wasm_v128_and(wasm_u16x8_lt(t0, key), c0)),
        wasm_u32x4_extadd_pairwise_u16x8(wasm_v128_and(wasm_u16x8_lt(t1, key), c1)));
    v128_t eq = wasm_i32x4_add(
        wasm_u32x4_extadd_pairwise_u16x8(wasm_v128_and(wasm_i16x8_eq(t0, key), c0)),
        wasm_u32x4_extadd_pairwise_u16x8(wasm_v128_and(wasm_i16x8_eq(t1, key), c1)));
    *left = wasm_i32x4_extract_lane(lt,0)+wasm_i32x4_extract_lane(lt,1)+wasm_i32x4_extract_lane(lt,2)+wasm_i32x4_extract_lane(lt,3);
    *count = wasm_i32x4_extract_lane(eq,0)+wasm_i32x4_extract_lane(eq,1)+wasm_i32x4_extract_lane(eq,2)+wasm_i32x4_extract_lane(eq,3);
}

static inline uint32_t zero_prefix(uint32_t t) {
    uint32_t s = 0;
    for (; t; t &= t-1) s += zero_tree[t];
    return s;
}

// Lower edge of symbol t in the mixed CDF, before the one-count floor.
static inline uint32_t low_edge(const Lane *L, uint32_t t) {
    const uint32_t *c = L->cdf;
    uint64_t a = (uint64_t)c[t]*mass/c[vocab];
    for (int r = 0; r < L->nrows; r++) {
        const Row *w = &L->rows[r];
        uint32_t left, count;
        if (w->order == 0) left = zero_prefix(t);
        else if (w->order == ORDERS) left = L->guess < t;
        else slot_counts(w->slot, t, &left, &count);
        uint64_t g = (uint64_t)left*mass/w->total;
        a = ((uint64_t)(4096-w->weight)*a+(uint64_t)w->weight*g) >> 12;
    }
    return (uint32_t)a+t;
}

static int matched(uint32_t p) {
    return p < starts[nstreams] && p-starts[stream_of[p]] < done[stream_of[p]];
}

static void predict(Lane *L, uint32_t s, uint32_t step) {
    const uint16_t *end = tokens+starts[s]+step;
    L->nrows = 0;
    L->cdf = cdf + ((s+step) % GROUPS)*(vocab+1);
    if (zero_total) {
        uint32_t slot = bit_length(zero_total)-1;
        L->rows[L->nrows++] = (Row){0, zero_total, 0, 0, slot > 4 ? 4 : (int)slot};
    }
    for (int i = 1; i < ORDERS && (uint32_t)i <= step; i++) {
        uint32_t h = hash_context(end, i);
        const Slot *sl = &slots[i-1][h >> (32-BITS)];
        if (!sl->n || sl->tag != (uint16_t)h) continue;
        uint32_t total = 0;
        for (int j = 0; j < sl->n; j++) total += sl->cnt[j];
        uint32_t b = bit_length(total)-1;
        L->rows[L->nrows++] = (Row){sl, total, 0, i, b > 4 ? 4 : (int)b};
    }
    L->has_guess = 0;
    if (use_match && match_len[s] && matched(match_ptr[s])) {
        // The guess is one more mixer row with all of its mass on one symbol.
        uint32_t b = (match_len[s]-MINMATCH)/4;
        L->guess = tokens[match_ptr[s]];
        L->has_guess = 1;
        L->rows[L->nrows++] = (Row){0, 1, 0, ORDERS, b > 4 ? 4 : (int)b};
    }
    for (int r = 0; r < L->nrows; r++) {
        int64_t sc = state[L->rows[r].order][L->rows[r].bucket];
        L->rows[r].weight = mixer_weight(sc);
    }
}

// Decoder search: the symbol whose interval holds point.
static uint32_t search(const Lane *L, uint32_t point) {
    uint32_t lo = 0, hi = vocab;
    while (hi-lo > 1) {
        uint32_t mid = (lo+hi) >> 1;
        if (low_edge(L, mid) <= point) lo = mid; else hi = mid;
    }
    return lo;
}

static void tree_add(uint32_t t) {
    for (uint32_t i = t+1; i <= vocab; i += i & -i) zero_tree[i]++;
}

static void update_slot(Slot *sl, uint16_t tag, uint16_t t) {
    if (!sl->n || sl->tag != tag) {
        clear(sl, sizeof *sl);
        sl->tag = tag; sl->n = 1; sl->tok[0] = t; sl->cnt[0] = 1;
        return;
    }
    v128_t key = wasm_i16x8_splat((int16_t)t);
    uint32_t m = wasm_i16x8_bitmask(wasm_v128_and(wasm_i16x8_eq(wasm_v128_load(sl->tok), key), wasm_i16x8_ne(wasm_v128_load(sl->cnt), wasm_i16x8_splat(0))))
               | wasm_i16x8_bitmask(wasm_v128_and(wasm_i16x8_eq(wasm_v128_load(sl->tok+8), key), wasm_i16x8_ne(wasm_v128_load(sl->cnt+8), wasm_i16x8_splat(0)))) << 8;
    if (m) {
        int j = __builtin_ctz(m);
        if (sl->cnt[j] == NGRAM_COUNT_LIMIT) for (int k = 0; k < sl->n; k++) sl->cnt[k] = (uint16_t)((sl->cnt[k]+1u) >> 1);
        sl->cnt[j]++;
    } else if (sl->n < WAYS) {
        sl->tok[sl->n] = t; sl->cnt[sl->n++] = 1;
    } else {
        int j = 0;
        for (int k = 1; k < WAYS; k++) if (sl->cnt[k] < sl->cnt[j]) j = k;
        sl->tok[j] = t; sl->cnt[j] = 1;
    }
}

static uint32_t hash8(const uint16_t *end) {
    uint32_t h = 0x811C9DC5u;
    for (int i = MINMATCH; i > 0; i--) h = (h ^ end[-i])*NGRAM_FNV;
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15;
    return h >> (32-MATCHBITS);
}

static void update(Lane *L, uint32_t s, uint32_t step, const int32_t deltas[ORDERS+1], uint32_t t) {
    for (int r = 0; r < L->nrows; r++) {
        int64_t *sc = &state[L->rows[r].order][L->rows[r].bucket];
        *sc = mixer_update(*sc, deltas[r]);
    }
    const uint16_t *end = tokens+starts[s]+step;
    zero_total++; zero_count[t]++; tree_add(t);
    for (int i = 1; i < ORDERS && (uint32_t)i <= step; i++) {
        uint32_t h = hash_context(end, i);
        update_slot(&slots[i-1][h >> (32-BITS)], (uint16_t)h, (uint16_t)t);
    }
    done[s] = step+1;
    if (!use_match) return;
    if (match_len[s] && matched(match_ptr[s]) && tokens[match_ptr[s]] == t) {
        match_ptr[s]++; match_len[s]++;
    } else {
        match_len[s] = 0;
    }
    uint32_t here = starts[s]+step+1;  // the next symbol of stream s
    if (step+1 < MINMATCH) return;
    uint32_t key = hash8(tokens+here);
    uint32_t c = matches[key];
    matches[key] = here+1;
    if (match_len[s] || !c--) return;
    // c is the symbol after an earlier context; verify it backwards.
    uint32_t a = c, b = here, n = 0, sa = starts[stream_of[c-1]], sb = starts[s];
    while (n < 32 && a > sa && b > sb && tokens[a-1] == tokens[b-1]) { a--; b--; n++; }
    if (n >= MINMATCH) { match_ptr[s] = c; match_len[s] = n; }
}

// Interval of the true symbol with the mixer's posterior deltas, as the
// encoder computes it; the decoder gets the same values from its search.
static void interval(const Lane *L, uint32_t g, uint32_t t, uint32_t *lo, uint32_t *hi, int32_t deltas[ORDERS+1]) {
    const uint32_t *c = L->cdf;
    uint64_t a, b;
    if (use_obs) {
        a = (uint64_t)obs[g][0]*mass/obs[g][2];
        b = (uint64_t)(obs[g][0]+obs[g][1])*mass/obs[g][2];
    } else {
        a = (uint64_t)c[t]*mass/c[vocab];
        b = (uint64_t)c[t+1]*mass/c[vocab];
    }
    for (int r = 0; r < L->nrows; r++) {
        const Row *w = &L->rows[r];
        uint32_t left, count;
        if (w->order == 0) { left = zero_prefix(t); count = zero_count[t]; }
        else if (w->order == ORDERS) { left = L->guess < t; count = L->guess == t; }
        else slot_counts(w->slot, t, &left, &count);
        uint64_t ga = (uint64_t)left*mass/w->total, gb = (uint64_t)(left+count)*mass/w->total;
        uint64_t model = (uint64_t)(4096-w->weight)*(b-a+1), gram = (uint64_t)w->weight*(gb-ga);
        deltas[r] = (int32_t)((gram*4096)/(model+gram))-w->weight;
        a = ((uint64_t)(4096-w->weight)*a+(uint64_t)w->weight*ga) >> 12;
        b = ((uint64_t)(4096-w->weight)*b+(uint64_t)w->weight*gb) >> 12;
    }
    *lo = (uint32_t)a+t; *hi = (uint32_t)b+t+1;
}

static Lane lanes[MAXS];
static int32_t lane_deltas[MAXS][ORDERS+1];

// After run(1), inspect a live lane's last prediction. An inactive order
// returns -4096, strictly below the smallest possible posterior delta.
int32_t trace_delta(uint32_t lane, int order) {
    const Lane *L = &lanes[lane];
    for (int r = 0; r < L->nrows; r++)
        if (L->rows[r].order == order) return lane_deltas[lane][r];
    return -4096;
}

// Run `steps` lockstep steps from the current position; returns symbols decoded.
uint32_t run(uint32_t steps) {
    uint32_t decoded = 0;
    for (uint32_t k = 0; k < steps; k++) {
        uint32_t live = 0;
        uint32_t step = 0;
        for (uint32_t s = 0; s < nstreams; s++) {
            step = done[s];
            if (starts[s]+step >= starts[s+1]) continue;
            live++;
            Lane *L = &lanes[s];
            predict(L, s, step);
            uint32_t t = tokens[starts[s]+step], lo, hi;
            uint32_t g = starts[s]+step;
            interval(L, g, t, &lo, &hi, lane_deltas[s]);
            if (use_obs) { trace_lo[g] = lo; trace_hi[g] = hi; }
            else errors += search(L, lo+((hi-lo) >> 1)) != t;
            guesses += L->has_guess; hits += L->has_guess && L->guess == t;
            checksum += lo;
        }
        if (!live) break;
        for (uint32_t s = 0; s < nstreams; s++) {
            step = done[s];
            if (starts[s]+step >= starts[s+1]) continue;
            update(&lanes[s], s, step, lane_deltas[s], tokens[starts[s]+step]);
            decoded++;
        }
    }
    return decoded;
}

uint32_t error_count(void) { return (uint32_t)errors; }
uint32_t check(void) { return (uint32_t)(checksum ^ (checksum >> 32)); }

static inline uint32_t ex(int32_t z) {
    if (z >= 1048576) return (uint32_t)lut[4096];
    int i = z >> 8;
    return (uint32_t)(lut[i]+(((lut[i+1]-lut[i])*(z & 255)+128) >> 8));
}

// The adaptive bias on the CPU: add, maximum, exp lookup, total and the
// thresholded update over the whole vocabulary, once per symbol.
uint32_t bias_step(uint32_t symbols, uint32_t rate) {
    uint64_t sum = 0;
    for (uint32_t k = 0; k < symbols; k++) {
        uint32_t target = tokens[k % starts[nstreams]];
        v128_t high = wasm_i32x4_splat(INT32_MIN+1);
        for (uint32_t j = 0; j < vocab; j += 4) {
            v128_t v = wasm_i32x4_add(wasm_v128_load(logits+j), wasm_v128_load(bias+j));
            wasm_v128_store(weights+j, v);
            high = wasm_i32x4_max(high, v);
        }
        high = wasm_i32x4_max(high, wasm_i32x4_shuffle(high, high, 2, 3, 0, 1));
        high = wasm_i32x4_max(high, wasm_i32x4_shuffle(high, high, 1, 0, 3, 2));
        int32_t h = wasm_i32x4_extract_lane(high, 0);
        uint64_t total = 0;
        for (uint32_t j = 0; j < vocab; j++) { uint32_t e = ex(h-weights[j]); weights[j] = (int32_t)e; total += e; }
        uint64_t threshold = (total/2+rate-1)/rate;
        for (uint32_t j = 0; j < vocab; j++) {
            if ((uint64_t)weights[j] >= threshold || j == target) {
                int64_t b = bias[j]+(j == target ? (int32_t)rate : 0)-(int64_t)(((uint64_t)weights[j]*rate+total/2)/total);
                bias[j] = b > 131072 ? 131072 : b < -131072 ? -131072 : (int32_t)b;
            }
        }
        sum += total;
    }
    return (uint32_t)sum;
}
