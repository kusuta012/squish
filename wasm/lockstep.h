// V4 host half of mix.wgsl. The GPU owns order zero, the mixer scores and
// the per-token bias. One WASM instance handles one file, including all
// streams and Fast restarts. No table or history reset at a model restart.
#include "../benchmark/v4/mixer/ngram.h"
#define V4_LANES 64
_Static_assert(NGRAM_MAX_ORDER==5 && NGRAM_WAYS==16 && NGRAM_TAG_BITS==16,
               "V4 sparse upload layout changed");

typedef struct {
    uint16_t tag, used;
    uint16_t token[NGRAM_WAYS], count[NGRAM_WAYS];
} GramSlot;

typedef struct {
    U remaining, size;
    uint16_t history[NGRAM_MAX_ORDER];
} GramLane;

typedef struct {
    U mode, value;
    U pairs[NGRAM_MAX_ORDER][NGRAM_WAYS];
} GramUpload;
_Static_assert(sizeof(GramUpload)==82*sizeof(U), "mix.wgsl MixInput stride");

static GramSlot grams[NGRAM_MAX_ORDER][1u<<NGRAM_SLOT_BITS];
static GramLane streams4[V4_LANES];
static GramUpload uploads4[V4_LANES];
static U control4[V4_LANES], lanes4, pending4;

static U gram_hash(const uint16_t *end, U order) {
    U h=order*NGRAM_SEED;
    for (U i=order; i; --i) h=(h ^ end[-(int)i])*NGRAM_FNV;
    h^=h>>15; h*=NGRAM_MIX1;
    h^=h>>12; h*=NGRAM_MIX2;
    return h ^ (h>>15);
}

static GramSlot *gram_slot(U order, U hash) {
    return &grams[order-1][hash>>(32-NGRAM_SLOT_BITS)];
}

static void gram_add(GramSlot *slot, uint16_t tag, uint16_t token) {
    if (slot->tag!=tag) {
        slot->tag=tag;
        slot->used=0;
    }
    U victim=0;
    for (U i=0; i<slot->used; ++i) {
        if (slot->token[i]==token) {
            if (slot->count[i]==NGRAM_COUNT_LIMIT)
                for (U k=0; k<slot->used; ++k) slot->count[k]=(slot->count[k]+1u)/2;
            ++slot->count[i];
            return;
        }
        // Strict comparison preserves the first minimum on eviction ties.
        if (slot->count[i]<slot->count[victim]) victim=i;
    }
    U at=slot->used<NGRAM_WAYS ? slot->used++ : victim;
    slot->token[at]=token;
    slot->count[at]=1;
}

// control4 contains, in lane order: counts before reset, tokens (encode)
// or arithmetic points (decode) before predict, observed tokens before commit.
EXPORT("v4Control") U *v4_control(void) { return control4; }

EXPORT("v4Reset") void v4_reset(U lanes) {
    if (!lanes || lanes>V4_LANES) __builtin_trap();
    if (lanes4) {
        for (U k=0; k<NGRAM_MAX_ORDER; ++k)
            for (U i=0; i<(1u<<NGRAM_SLOT_BITS); ++i) grams[k][i].used=0;
    }
    lanes4=lanes;
    pending4=0;
    for (U s=0; s<lanes; ++s) {
        streams4[s].remaining=control4[s];
        streams4[s].size=0;
    }
}

// Return exactly lanes*82 words. A miss or a retired lane must never
// reuse a candidate from an earlier step, even after tag replacement.
EXPORT("v4Predict") GramUpload *v4_predict(U mode) {
    if (!lanes4 || pending4 || (mode!=1 && mode!=2)) __builtin_trap();
    for (U s=0; s<lanes4; ++s) {
        const GramLane *lane=&streams4[s];
        GramUpload *out=&uploads4[s];
        if (lane->remaining && control4[s]>=(mode==1 ? VOCAB : TOTAL)) __builtin_trap();
        out->mode=lane->remaining ? mode : 0;
        out->value=out->mode ? control4[s] : 0;
        for (U k=1; k<=NGRAM_MAX_ORDER; ++k) {
            U *row=out->pairs[k-1], n=0;
            if (out->mode && k<=lane->size) {
                U h=gram_hash(lane->history+lane->size,k);
                const GramSlot *slot=gram_slot(k,h);
                if (slot->tag==(uint16_t)h)
                    for (; n<slot->used; ++n)
                        row[n]=slot->token[n] | ((U)slot->count[n]<<16);
            }
            for (; n<NGRAM_WAYS; ++n) row[n]=0;
        }
    }
    pending4=mode;
    return uploads4;
}

// Barrier: all predictions refer to the same snapshot. Validate the entire
// step before updating shared slots in ascending lane order.
EXPORT("v4Commit") U v4_commit(void) {
    if (!pending4) __builtin_trap();
    for (U s=0; s<lanes4; ++s) {
        if (!streams4[s].remaining) continue;
        if (control4[s]>=VOCAB || (pending4==1 && control4[s]!=uploads4[s].value))
            __builtin_trap();
    }
    U live=0;
    for (U s=0; s<lanes4; ++s) {
        GramLane *lane=&streams4[s];
        if (!lane->remaining) continue;
        for (U k=1; k<=lane->size; ++k) {
            U h=gram_hash(lane->history+lane->size,k);
            gram_add(gram_slot(k,h),(uint16_t)h,(uint16_t)control4[s]);
        }
        if (lane->size==NGRAM_MAX_ORDER) {
            for (U i=1; i<NGRAM_MAX_ORDER; ++i) lane->history[i-1]=lane->history[i];
            --lane->size;
        }
        lane->history[lane->size++]=(uint16_t)control4[s];
        live+=--lane->remaining!=0;
    }
    pending4=0;
    return live;
}
