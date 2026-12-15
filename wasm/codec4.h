// Scalar/SIMD V4 fallback. Model contexts are independent. All lanes see
// the same bias, Fenwick counts and mixer scores until v4FinishStep.
#include "../benchmark/v4/mixer/score.h"

static U tree4[VOCAB+1], seen4, result4[V4_LANES][3];
static I bias4[VOCAB];
static L scores4[NGRAM_ORDERS][5];
static uint16_t costs4[V4_LANES][VOCAB];
typedef struct { U order, weight, total, bucket; I delta; } Row4;
static Row4 rows4[V4_LANES][NGRAM_ORDERS];
static U row_count4[V4_LANES];

EXPORT("v4Start") void start4(U lanes) {
    v4_reset(lanes);
    seen4=0;
    for (U i=0; i<VOCAB; i++) tree4[i+1]=bias4[i]=0;
    for (U k=0; k<NGRAM_ORDERS; ++k)
        for (U b=0; b<5; ++b) scores4[k][b]=1024<<k;
}

// Reuse the current lane's logits and frequency storage. Reserve the
// one-count floor only after all orders have been blended.
static void distribution4(U s) {
    I high=-INT32_MAX;
    for (U i=0; i<VOCAB; ++i) {
        logits[i]=clip((L)logits[i]+bias4[i]);
        if (logits[i]>high) high=logits[i];
    }
    Wide sum=0, prefix4=0;
    for (U i=0; i<VOCAB; ++i) {
        freq[i]=exp_weight((L)high-logits[i]);
        sum+=freq[i];
    }
    for (U i=0; i<VOCAB; ++i) {
        Wide numerator=(Wide)freq[i]*8192+sum/2;
        costs4[s][i]=numerator<sum ? 0 : (uint16_t)(numerator/sum);
        prefix4+=freq[i];
        freq[i]=(U)(prefix4*(TOTAL-VOCAB)/sum);
    }
}

static U gram_edge4(U s, const Row4 *r, U t) {
    U below=0;
    if (!r->order) {
        for (U i=t; i; i&=i-1) below+=tree4[i];
    } else {
        const U *pairs=uploads4[s].pairs[r->order-1];
        for (U i=0; i<NGRAM_WAYS; ++i)
            if ((uint16_t)pairs[i]<t) below+=pairs[i]>>16;
    }
    return (U)((Wide)below*(TOTAL-VOCAB)/r->total);
}

static U blend4(U s, U t) {
    Wide edge=t ? freq[t-1] : 0;
    for (U i=0; i<row_count4[s]; ++i) {
        const Row4 *r=&rows4[s][i];
        U w=r->weight;
        edge=((4096-w)*edge+(Wide)w*gram_edge4(s,r,t))>>12;
    }
    return (U)edge+t;
}

// Called after step() has produced the last prefix or previous-token row.
EXPORT("v4Interval") void interval4(U s) {
    if (!pending4 || s>=lanes4 || !streams4[s].remaining) __builtin_trap();
    distribution4(s);
    const GramUpload *in=&uploads4[s];
    row_count4[s]=0;
    for (U k=0; k<NGRAM_ORDERS; ++k) {
        U total=k ? 0 : seen4;
        if (k) for (U j=0; j<NGRAM_WAYS; ++j) total+=in->pairs[k-1][j]>>16;
        if (!total) continue;
        U b=31-__builtin_clz(total);
        if (b>4) b=4;
        U w=mixer_weight(scores4[k][b]);
        rows4[s][row_count4[s]++]=(Row4){k,w,total,b,0};
    }
    U t=in->value;
    if (pending4==2) {
        U end=VOCAB;
        t=0;
        while (end-t>1) {
            U mid=(t+end)/2;
            if (blend4(s,mid)<=in->value) t=mid;
            else end=mid;
        }
    }
    Wide a=t?freq[t-1]:0, b=freq[t];
    for (U i=0; i<row_count4[s]; ++i) {
        Row4 *r=&rows4[s][i];
        U w=r->weight;
        Wide ga=gram_edge4(s,r,t), gb=gram_edge4(s,r,t+1);
        Wide model=(4096-w)*(b-a+1), gram=w*(gb-ga);
        r->delta=(I)((gram<<12)/(model+gram))-(I)w;
        a=((4096-w)*a+w*ga)>>12;
        b=((4096-w)*b+w*gb)>>12;
    }
    control4[s]=result4[s][0]=t;
    result4[s][1]=(U)a+t;
    result4[s][2]=(U)b+t+1;
}

EXPORT("v4FinishStep") U *finish_step4(void) {
    if (!pending4) __builtin_trap();
    for (U s=0; s<lanes4; ++s) {
        if (!streams4[s].remaining) continue;
        U t=result4[s][0];
        for (U j=0; j<row_count4[s]; ++j) {
            const Row4 *r=&rows4[s][j];
            L *v=&scores4[r->order][r->bucket];
            *v=mixer_update(*v,r->delta);
        }
        ++seen4;
        for (U i=t+1; i<=VOCAB; i+=i&-i) ++tree4[i];
        for (U i=0; i<VOCAB; ++i) {
            I b=bias4[i]+(i==t?8192:0)-costs4[s][i];
            bias4[i]=b>131072 ? 131072 : b< -131072 ? -131072 : b;
        }
    }
    v4_commit();
    return &result4[0][0];
}
