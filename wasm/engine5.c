#include <stddef.h>
#include <stdint.h>
#include "model.h"
#ifdef __wasm_simd128__
#include <wasm_simd128.h>
#endif
#define EXPORT(name) __attribute__((export_name(name)))
#define Q 65536
#define TOTAL 16777216u
typedef int32_t I;
typedef int64_t L;
typedef uint32_t U;
typedef uint64_t Wide;

#define TABLE_COS 0
#define TABLE_SIN (SPAN*ROT)
#define TABLE_LN (2*SPAN*ROT)
#define TABLE_NET (TABLE_LN+257)
#define HIDDEN 32
#define CONTEXT_IN 19
#define CAND_IN 10
#define NET_CONTEXT 0
#define NET_CAND (HIDDEN*CONTEXT_IN)
#define NET_BIAS1 (NET_CAND+HIDDEN*CAND_IN)
#define NET_MID (NET_BIAS1+HIDDEN)
#define NET_BIAS2 (NET_MID+HIDDEN*HIDDEN)
#define NET_OUT (NET_BIAS2+HIDDEN)
#define NET_BIAS3 (NET_OUT+HIDDEN)
#include "body5.h"
#include "predictor5.h"

static uint8_t *payload5;
static U low5, high_5, code5, length5;
static Wide bit5, follow5;
static U read5(void) {
    Wide i=bit5++;
    return i/8<length5 ? (payload5[i/8]>>(7-i%8))&1u : 0;
}
static void write5(U bit) {
    Wide i=bit5++;
    if (i%8==0) payload5[i/8]=0;
    payload5[i/8]|=(uint8_t)(bit<<(7-i%8));
}
static void emit5(U bit) {
    for (write5(bit); follow5; --follow5) write5(1-bit);
}
static U point5(void) {
    Wide width=(Wide)high_5-low5+1;
    return (U)(((((Wide)code5-low5+1)<<24)-1)/width);
}
static void narrow5(U a, U b, int decoding) {
    Wide width=(Wide)high_5-low5+1;
    high_5=low5+(U)((width*b)>>24)-1;
    low5+=(U)((width*a)>>24);
    for (;;) {
        U offset;
        if (high_5<0x80000000u) offset=0;
        else if (low5>=0x80000000u) offset=0x80000000u;
        else if (low5>=0x40000000u && high_5<0xC0000000u) offset=0x40000000u;
        else break;
        if (decoding) code5=(code5-offset)*2+read5();
        else if (offset==0x40000000u) ++follow5;
        else emit5(offset!=0);
        low5=(low5-offset)*2;
        high_5=(high_5-offset)*2+1;
    }
}

#ifdef SHARED
typedef struct { Lane5 cache; Pred5 pred; } Slot5;
#define PRED(s) (&lanes5[s].pred)
#else
typedef struct { Lane5 cache; } Slot5;
static Pred5 pred5;
#define PRED(s) (&pred5)
#endif
static Slot5 *lanes5;
static U live5, counts5[LANES], tokens5[LANES], edges5[2];

EXPORT("v5LaneSize") U lane_size5(void) { return sizeof(Slot5); }
EXPORT("v5Counts") U *counts_5(void) { return counts5; }
EXPORT("v5Tokens") U *tokens_5(void) { return tokens5; }
EXPORT("v5Edges") U *edges_5(void) { return edges5; }

EXPORT("v5Open") void open5(U lanes, const uint8_t *weights, const I *tables, void *memory,
                            uint8_t *payload, U length) {
    if (!lanes || lanes>LANES) __builtin_trap();
    weights5=weights;
    tables5=tables;
    lanes5=memory;
    payload5=payload;
    length5=length;
    live5=lanes;
    low5=code5=0;
    high_5=UINT32_MAX;
    bit5=follow5=0;
    if (length) for (int i=0; i<32; ++i) code5=code5*2+read5();
    for (U k=0; k<ORDERS; ++k)
        for (U i=0; i<1u<<SLOT_BITS; ++i) grams5[k][i].used=0;
    for (U i=0; i<VOCAB; ++i) { count5[i]=0; bias5[i]=0; }
    for (U s=0; s<lanes; ++s) for (U i=0; i<VOCAB; ++i) PRED(s)->place[i]=0;
    for (U k=0; k<=ORDERS; ++k) trust5[k]=0;
    for (U s=0; s<lanes; ++s) history5[s].size=0;
    seen5=0;
}

EXPORT("v5Feed") void feed5(U s, U token, int pos) { body5(&lanes5[s].cache,token,pos,PRED(s)->row); }

static void guess5(U s) {
    SCRATCH Levels5 row;
    Pred5 *p=PRED(s);
    quantize5(&row,p->row,WIDTH);
    project5(p->logits,&row,WIDTH,VOCAB,common[6],BALANCED ? common[11] : 0);
    predict5(s,&row,p);
}

EXPORT("v5Code") void code_5(U s) {
#ifndef SHARED
    guess5(s);
#endif
    const Pred5 *p=PRED(s);
    const U *cdf5=p->cdf;
    U t=tokens5[s];
    if (length5) {
        U point=point5(), a=0, b=VOCAB-1;
        while (a<b) {
            U mid=(a+b)/2;
            if (cdf5[mid]>point) b=mid;
            else a=mid+1;
        }
        tokens5[s]=t=a;
    } else if (t>=VOCAB) __builtin_trap();
    edges5[0]=t ? cdf5[t-1] : 0;
    edges5[1]=cdf5[t];
    narrow5(edges5[0],edges5[1],length5!=0);
    observe5(s,t,p);
}

EXPORT("v5Learn") void learn_5(void) {
    for (U s=0; s<live5; ++s) if (counts5[s]) {
        learn5(s);
        --counts5[s];
    }
}

#ifdef SHARED
#include "threads5.h"
#endif

EXPORT("v5Finish") U finish5(void) {
    if (low5 || follow5) write5(1);
    Wide n=(bit5+7)/8;
    while (n>1 && !payload5[n-1]) --n;
    if (!n) payload5[n++]=0;
    return (U)n;
}
