// Signed Q16.16 activations. See reference/README.md for the integer contract.
#include <stdint.h>
#include "model.h"
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif

#define EXPORT(name) __attribute__((export_name(name)))
#define Q 65536
#define TOTAL 16777216u
#define MAX_POS 512
#ifndef BALANCED
#define BALANCED 0
#endif
#ifndef V4
#define V4 0
#endif
// V4: a 1,024-position window with 4 pinned sinks.
// K and V are cached unrotated (Balanced and Max as int8 readback) in a ring
// of 1,020 slots after the sinks. Queries and keys rotate relative to a base
// that advances 1,024 positions at a time, so ROPE holds 2,048 rows. The
// golden traces in tests/reference/golden/v4 are the contract.
#if V4
#define CACHE 1024
#define PINS 4
#define RING (CACHE-PINS)
#define KV8 (!FAST)
#else
#define CACHE MAX_POS
#endif
// Balanced (Ettin-32M): 6 heads of 64 without grouped K/V, a GeGLU MLP of
// 576 (one 1,152-row projection) and 64-position windows on two of every
// three layers.
#define HEAD (FAST ? 32 : 64)
#define KV (FAST ? 128 : BALANCED ? WIDTH : 192)
#define MID (FAST ? 512 : BALANCED ? 1152 : 1536)
#define INNER (BALANCED ? 576 : MID)
#define ROT (FAST ? 4 : 32)
#define WINDOW 64
typedef int32_t I;
typedef int64_t L;
typedef uint32_t U;
typedef uint64_t Wide;

typedef struct {
    U tokens[MAX_POS], head[3][256], prev[3][MAX_POS];
    U guesses[3], hits[3], tries[3];
} MatchState;

extern unsigned char __heap_base;
#ifdef SHARED
// Address space 1 is a WASM global. Each instance has a separate pointer
// into shared linear memory. Read-only weights start at __heap_base.
typedef struct {
    I k[LAYERS][CACHE][KV], v[LAYERS][CACHE][KV];
    I traces[LAYERS][WIDTH], scores[VOCAB];
    U distribution[VOCAB];
    MatchState match;
    uint8_t stream[2048];
    U low, high, point, follow, cursor, bytes;
} Context;
static Context * __attribute__((address_space(1))) ctx;
EXPORT("contextSize") U context_size(void) { return sizeof(Context); }
EXPORT("attach") void attach(Context *p) { ctx = p; }
#define keys ctx->k
#define values ctx->v
#define states ctx->traces
#define logits ctx->scores
#define freq ctx->distribution
#define match_state ctx->match
#else
#if V4
#if KV8
typedef struct { int8_t levels[KV]; I scale[KV/HEAD]; } CacheRow;
#else
typedef struct { I data[KV]; } CacheRow;
#endif
typedef struct { CacheRow k[LAYERS][CACHE], v[LAYERS][CACHE]; } Cache4;
static Cache4 first_cache, *active_cache=&first_cache;
EXPORT("v4CacheSize") U cache_size4(void) { return sizeof(Cache4); }
EXPORT("v4Select") void select_cache4(U offset) {
    active_cache=offset ? (Cache4 *)(uintptr_t)offset : &first_cache;
}
#else
static I keys[LAYERS][CACHE][KV], values[LAYERS][CACHE][KV];
#endif
static I states[LAYERS][WIDTH], logits[VOCAB];
static U freq[VOCAB];
static MatchState match_state;
#endif
static I *at(U offset) { return (I *)((uintptr_t)&__heap_base + offset); }
static I mag(I x) { return x < 0 ? -x : x; }
static I clip(L x) { return x > INT32_MAX ? INT32_MAX : x < -INT32_MAX ? -INT32_MAX : (I)x; }
static L rounded(L x, L d) { return x < 0 ? -((-x+d/2)/d) : (x+d/2)/d; }

static I peak(const I *x, int n) {
    I p = 1;
    for (int i=0; i<n; ++i) if (mag(x[i]) > p) p = mag(x[i]);
    return p;
}

static void linear(I *out, const I *x, int n, int rows, U offset, U bias) {
    const int8_t *w = (const int8_t *)at(offset);
    const I *scale = (const I *)(w + n*rows);
    I p = peak(x,n);
    int8_t a[MID];
    for (int i=0; i<n; ++i) a[i] = (int8_t)rounded((L)x[i]*127,p);
    for (int r=0; r<rows; ++r) {
#ifdef __wasm_simd128__
        // All projection widths are multiples of 16. Two products sum to at
        // most 32258, within int16 even before pairwise widening.
        v128_t acc = wasm_i32x4_splat(0);
        for (int i=0; i<n; i+=16) {
            v128_t left = wasm_v128_load(w+i), right = wasm_v128_load(a+i);
            v128_t pair = wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(left,right),
                                         wasm_i16x8_extmul_high_i8x16(left,right));
            acc = wasm_i32x4_add(acc,wasm_i32x4_extadd_pairwise_i16x8(pair));
        }
        I dot = wasm_i32x4_extract_lane(acc,0) + wasm_i32x4_extract_lane(acc,1)
              + wasm_i32x4_extract_lane(acc,2) + wasm_i32x4_extract_lane(acc,3);
#else
        I dot = 0;
        for (int i=0; i<n; ++i) dot += w[i]*a[i];
#endif
        L unit = rounded((L)dot*scale[r],127*256);
        I value = clip(rounded(unit*p,Q));
        out[r] = bias ? clip((L)value+at(bias)[r]) : value;
        w += n;
    }
}

static I interp(const I *table, L x, L step) {
    I index = x/step;
    I left = table[index];
    return left + rounded((L)(table[index+1]-left)*(x%step),step);
}

static void norm(I *out, const I *x, U gain, U bias) {
    I temp[WIDTH];
    L mean = 0;
    if (FAST || BALANCED) {
        for (int i=0; i<WIDTH; ++i) mean += x[i];
        mean = rounded(mean,WIDTH);
    }
    for (int i=0; i<WIDTH; ++i) temp[i] = clip(x[i]-mean);
    I shift = 32 - __builtin_clz((U)peak(temp,WIDTH)) - 26;
    I d = shift > 0 ? (1 << shift) : 1;
    L sum = 0;
    for (int i=0; i<WIDTH; ++i) {
        temp[i] = rounded(temp[i],d);
        sum += (L)temp[i]*temp[i];
    }
    L ms = rounded(sum,WIDTH) + rounded(42950,d*d);
    int e = (63-__builtin_clzll((Wide)ms)) & ~1;
    L base = (L)1 << e;
    I inverse = interp(at(common[0]),ms-base,base>>10);
    for (int i=0; i<WIDTH; ++i) {
        L v = rounded((L)temp[i]*inverse,(L)1 << (14+e/2));
        I normalized = clip(rounded(v*at(gain)[i],Q));
        out[i] = bias ? clip((L)normalized+at(bias)[i]) : normalized;
    }
}

static void rotate(I *x, int channels, int pos) {
#if V4
    const I *c = at(ROPE)+pos*ROT, *s = at(ROPE)+(2*CACHE+pos)*ROT;
#else
    const I *c = at(common[3])+pos*ROT, *s = at(common[4])+pos*ROT;
#endif
    for (int j=0; j<channels; j+=HEAD) {
        for (int i=0; i<ROT; ++i) {
            L a=x[j+i], b=x[j+i+ROT];
            x[j+i] = clip(rounded(a*c[i]-b*s[i],Q));
            x[j+i+ROT] = clip(rounded(a*s[i]+b*c[i],Q));
        }
        for (int i=j; i<j+HEAD; ++i)
            if (mag(x[i]) > 128*Q) x[i] = x[i]<0 ? -128*Q : 128*Q;
    }
}

static I exp_weight(L z) { return interp(at(common[1]),z>16*Q ? 16*Q:z,256); }
static I activation(I x) {
    I a = mag(x);
    I f = interp(at(common[2]),a>16*Q ? 16*Q:a,256);
    return clip(rounded((L)x*(x<0 ? Q-f:f),Q));
}

#if V4
static int slot(int pos) { return pos < PINS ? pos : PINS+(pos-PINS)%RING; }

#if KV8
// Integer division rounding half to even; den > 0.
static L half_even(L num, L den) {
    L q = num/den, r = num-q*den;
    if (r < 0) { q -= 1; r += den; }
    return q + (2*r > den || (2*r == den && (q & 1)));
}

// Keep separate signed levels and scales for each unrotated K/V head.
static void store_row(CacheRow *row,const I *x) {
    for (int h=0; h<KV; h+=HEAD) {
        I scale=peak(x+h,HEAD);
        row->scale[h/HEAD]=scale;
        for (int i=h; i<h+HEAD; ++i)
            row->levels[i]=(int8_t)half_even((L)x[i]*127,scale);
    }
}
static void load_row(I *x,const CacheRow *row) {
    for (int h=0; h<KV; h+=HEAD) {
        // Split the scale to avoid a 64-bit division per component.
        // n=abs(level)*rem+63 <= 16065. For n=127q+r, 0<=r<127,
        // n>>7 is q or q-1 (when r<q), so (n+1+(n>>7))>>7 is q.
        I whole=row->scale[h/HEAD]/127, rem=row->scale[h/HEAD]%127;
#ifdef __wasm_simd128__
        v128_t factor=wasm_i32x4_splat(whole), tail=wasm_i16x8_splat(rem);
        for (int i=h; i<h+HEAD; i+=8) {
            v128_t v=wasm_i16x8_load8x8(row->levels+i);
            v128_t n=wasm_i16x8_add(wasm_i16x8_mul(wasm_i16x8_abs(v),tail),wasm_i16x8_splat(63));
            v128_t q=wasm_i16x8_shr(wasm_i16x8_add(wasm_i16x8_add(n,wasm_i16x8_splat(1)),wasm_i16x8_shr(n,7)),7);
            q=wasm_v128_bitselect(wasm_i16x8_neg(q),q,wasm_i16x8_shr(v,15));
            wasm_v128_store(x+i,wasm_i32x4_add(wasm_i32x4_mul(wasm_i32x4_extend_low_i16x8(v),factor),
                                              wasm_i32x4_extend_low_i16x8(q)));
            wasm_v128_store(x+i+4,wasm_i32x4_add(wasm_i32x4_mul(wasm_i32x4_extend_high_i16x8(v),factor),
                                                wasm_i32x4_extend_high_i16x8(q)));
        }
#else
        for (int i=h; i<h+HEAD; ++i) {
            I v=row->levels[i], n=mag(v)*rem+63;
            I q=(n+1+(n>>7))>>7;
            x[i]=v*whole+(v<0?-q:q);
        }
#endif
    }
}
#else
static void store_row(CacheRow *row,const I *x) {
    for (int i=0; i<KV; ++i) row->data[i]=x[i];
}
static void load_row(I *x,const CacheRow *row) {
    for (int i=0; i<KV; ++i) x[i]=row->data[i];
}
#endif

static void attention(I *out, I *q, int layer, int pos) {
    int base = CACHE*(pos/CACHE > 0 ? pos/CACHE-1 : 0);
    // Balanced layers 1, 2, 4, 5, ... see the last WINDOW positions and no sinks.
    int local = BALANCED && layer%3;
    int span = local ? WINDOW : CACHE, pins = local ? 0 : PINS;
    int first = pos+1-span+pins;
    if (first < pins) first = pins;
    // Sinks sit directly before the oldest window row.
    int virtual = pos-base-(span-1) > 0 ? pos-base-(span-1) : 0;
    int n = 0;
    static I rotated[CACHE][KV];
    static I rows[CACHE][KV];
    for (int t=0; t<pins && t<=pos; ++t, ++n) {
        load_row(rotated[n],&active_cache->k[layer][t]);
        rotate(rotated[n],KV,virtual+t);
        load_row(rows[n],&active_cache->v[layer][t]);
    }
    for (int t=first; t<=pos; ++t, ++n) {
        load_row(rotated[n],&active_cache->k[layer][slot(t)]);
        rotate(rotated[n],KV,t-base);
        load_row(rows[n],&active_cache->v[layer][slot(t)]);
    }
    rotate(q,WIDTH,pos-base);
    for (int h=0; h<WIDTH/HEAD; ++h) {
        int k = (FAST || BALANCED ? h : h/3)*HEAD;
        I weights[CACHE], high = -INT32_MAX;
        for (int j=0; j<n; ++j) {
            L dot = 0;
            for (int i=0; i<HEAD; ++i)
                dot += (L)q[h*HEAD+i]*rotated[j][k+i];
            weights[j] = clip(rounded(dot,FAST ? 370728 : 8*Q));
            if (weights[j] > high) high=weights[j];
        }
        L sum = 0;
        for (int j=0; j<n; ++j) {
            weights[j] = exp_weight((L)high-weights[j]);
            sum += weights[j];
        }
        for (int i=0; i<HEAD; ++i) {
            L mix = 0;
            for (int j=0; j<n; ++j)
                mix += (L)weights[j]*rows[j][k+i];
            out[h*HEAD+i] = clip(rounded(mix,sum));
        }
    }
}
#else
static void attention(I *out, I *q, int layer, int pos) {
    rotate(q,WIDTH,pos);
    rotate(keys[layer][pos],KV,pos);
    for (int h=0; h<WIDTH/HEAD; ++h) {
        int k = (FAST || BALANCED ? h : h/3)*HEAD;
        // Balanced layers 1, 2, 4, 5, ... see the last WINDOW positions.
        int first = BALANCED && layer%3 && pos >= WINDOW ? pos-WINDOW+1 : 0;
        I weights[MAX_POS], high = -INT32_MAX;
        for (int t=first; t<=pos; ++t) {
            L dot = 0;
            for (int i=0; i<HEAD; ++i)
                dot += (L)q[h*HEAD+i]*keys[layer][t][k+i];
            weights[t] = clip(rounded(dot,FAST ? 370728 : 8*Q));
            if (weights[t] > high) high=weights[t];
        }
        L sum = 0;
        for (int t=first; t<=pos; ++t) {
            weights[t] = exp_weight((L)high-weights[t]);
            sum += weights[t];
        }
        for (int i=0; i<HEAD; ++i) {
            L mix = 0;
            for (int t=first; t<=pos; ++t)
                mix += (L)weights[t]*values[layer][t][k+i];
            out[h*HEAD+i] = clip(rounded(mix,sum));
        }
    }
}
#endif

EXPORT("trace") I *trace(int layer) { return states[layer]; }

#if V4
EXPORT("scores") I *scores(void) { return logits; }
#define LAST_POS (1 << 30)
#else
#define LAST_POS MAX_POS
#endif

EXPORT("step") U *step(int token, int pos) {
    if ((U)token >= VOCAB || (U)pos >= LAST_POS) __builtin_trap();
    I x[WIDTH], h[WIDTH], q[WIDTH], mix[WIDTH], a[WIDTH], mid[MID];
    const int8_t *embed = (const int8_t *)at(common[5]);
    I scale = ((const I *)(embed+WIDTH*VOCAB))[token];
    for (int i=0; i<WIDTH; ++i)
        x[i] = clip(rounded((L)embed[token*WIDTH+i]*scale,256));
#if BALANCED
    norm(x,x,common[8],0);
#endif
    for (int l=0; l<LAYERS; ++l) {
        const U *p = blocks[l];
#if V4
        I k[KV], v[KV];
#else
        I *k=keys[l][pos], *v=values[l][pos];
#endif
#if FAST
        I packed[3*WIDTH];
        norm(h,x,p[0],p[1]);
        linear(packed,h,WIDTH,3*WIDTH,p[2],p[3]);
        for (int i=0; i<WIDTH; ++i) {
            int offset = (i/HEAD)*3*HEAD + i%HEAD;
            q[i]=packed[offset];
            k[i]=packed[offset+HEAD];
            v[i]=packed[offset+2*HEAD];
        }
#if V4
        store_row(&active_cache->k[l][slot(pos)],k);
        store_row(&active_cache->v[l][slot(pos)],v);
#endif
        attention(mix,q,l,pos);
        linear(a,mix,WIDTH,WIDTH,p[4],p[5]);
        norm(h,x,p[6],p[7]);
        linear(mid,h,WIDTH,MID,p[8],p[9]);
        for (int i=0; i<MID; ++i) mid[i]=activation(mid[i]);
        linear(h,mid,MID,WIDTH,p[10],p[11]);
        for (int i=0; i<WIDTH; ++i) x[i]=clip((L)x[i]+a[i]+h[i]);
#elif BALANCED
        if (l) norm(h,x,p[0],0);
        else for (int i=0; i<WIDTH; ++i) h[i]=x[i];
        linear(q,h,WIDTH,WIDTH,p[1],0);
        linear(k,h,WIDTH,KV,p[2],0);
        linear(v,h,WIDTH,KV,p[3],0);
#if V4
        store_row(&active_cache->k[l][slot(pos)],k);
        store_row(&active_cache->v[l][slot(pos)],v);
#endif
        attention(mix,q,l,pos);
        linear(a,mix,WIDTH,WIDTH,p[4],0);
        for (int i=0; i<WIDTH; ++i) x[i]=clip((L)x[i]+a[i]);
        norm(h,x,p[5],0);
        linear(mid,h,WIDTH,MID,p[6],0);
        for (int i=0; i<INNER; ++i) mid[i]=clip(rounded((L)activation(mid[i])*mid[INNER+i],Q));
        linear(h,mid,INNER,WIDTH,p[7],0);
        for (int i=0; i<WIDTH; ++i) x[i]=clip((L)x[i]+h[i]);
#else
        I up[MID];
        norm(h,x,p[0],0);
        linear(q,h,WIDTH,WIDTH,p[1],0);
        linear(k,h,WIDTH,KV,p[2],0);
        linear(v,h,WIDTH,KV,p[3],0);
#if V4
        store_row(&active_cache->k[l][slot(pos)],k);
        store_row(&active_cache->v[l][slot(pos)],v);
#endif
        attention(mix,q,l,pos);
        linear(a,mix,WIDTH,WIDTH,p[4],0);
        for (int i=0; i<WIDTH; ++i) x[i]=clip((L)x[i]+a[i]);
        norm(h,x,p[5],0);
        linear(mid,h,WIDTH,MID,p[6],0);
        linear(up,h,WIDTH,MID,p[7],0);
        for (int i=0; i<MID; ++i) mid[i]=clip(rounded((L)activation(mid[i])*up[i],Q));
        linear(h,mid,MID,WIDTH,p[8],0);
        for (int i=0; i<WIDTH; ++i) x[i]=clip((L)x[i]+h[i]);
#endif
        for (int i=0; i<WIDTH; ++i) states[l][i]=x[i];
    }
#if BALANCED
    // Final norm, then the prediction head: dense, GELU, norm, tied output
    // with a bias.
    norm(h,x,common[7],0);
    linear(x,h,WIDTH,WIDTH,common[9],0);
    for (int i=0; i<WIDTH; ++i) x[i]=activation(x[i]);
    norm(h,x,common[10],0);
    linear(logits,h,WIDTH,VOCAB,common[6],common[11]);
#else
    norm(h,x,common[7],FAST ? common[8] : 0);
    linear(logits,h,WIDTH,VOCAB,common[6],0);
#endif
    I high = -INT32_MAX;
    for (int i=0; i<VOCAB; ++i) if (logits[i]>high) high=logits[i];
    Wide total=0, prefix=0;
    for (int i=0; i<VOCAB; ++i) {
        freq[i]=exp_weight((L)high-logits[i]);
        total+=freq[i];
    }
    U previous=0;
    for (int i=0; i<VOCAB; ++i) {
        prefix+=freq[i];
        U edge=prefix*(TOTAL-VOCAB)/total;
        freq[i]=1+edge-previous;
        previous=edge;
    }
    return freq;
}

#include "match.h"
#include "coder.h"

#if V4
#include "lockstep.h"
#include "codec4.h"
#endif
