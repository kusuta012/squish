#include <stdio.h>
#include <math.h>
#undef EXPORT
static FILE *trace_file;
static short trace_context[64], trace_cand[256][16];
static int trace_n;
static double trace_sharp;
#define TRACE5(s,f,high,sum) do { for (int i_=0;i_<CONTEXT_IN;++i_) trace_context[i_]=(short)f[i_]; trace_n=0; trace_sharp=sharp/65536.; } while(0)
#define TRACE_CAND5(t,c,g) do { for (int i_=0;i_<CAND_IN;++i_) trace_cand[trace_n][i_]=(short)c[i_]; ++trace_n; } while(0)
#include "../../wasm/engine5.c"

U levels_size(void) { return sizeof(Levels5); }
void lane_rows(const uint8_t *w, const I *t, Lane5 *lane, const U *ids, int n, const U *prefix, int skip,
               Levels5 *out) {
    weights5=w; tables5=t;
    for (int i=0; i<n; ++i) {
        if (!i) for (int j=0; j<skip; ++j) body5(lane,j ? prefix[j-1] : 0,j,pred5.row);
        body5(lane,i ? ids[i-1] : skip ? prefix[skip-1] : 0,i+skip,pred5.row);
        quantize5(&out[i],pred5.row,WIDTH);
    }
}
U code_rows(const uint8_t *w, const I *t, const U *ids, const U *counts, U lanes, const Levels5 *rows,
            uint8_t *payload, float *bits, const char *features) {
    U start[LANES], steps=0;
    for (U s=0, at=0; s<lanes; at+=counts[s++]) { start[s]=at; if (counts[s]>steps) steps=counts[s]; }
    open5(lanes,w,t,0,payload,0);
    for (U s=0; s<lanes; ++s) counts5[s]=counts[s];
    trace_file=features ? fopen(features,"wb") : 0;
    for (U i=0; i<steps; ++i) {
        for (U s=0; s<lanes; ++s) if (i<counts[s]) {
            U at=start[s]+i, x=ids[at];
            tokens5[s]=x;
            project5(pred5.logits,&rows[at],WIDTH,VOCAB,common[6],BALANCED ? common[11] : 0);
            predict5(s,&rows[at],&pred5);
            U left=x ? pred5.cdf[x-1] : 0;
            int c=find5(&pred5.cand,x);
            L below=(L)pred5.high-(c<0 ? pred5.logits[x] : pred5.cand.logit[c]);
            float cost[2]={(float)(-(pred5.sharp-(double)below)/65536/log(2)),(float)(24-log2(pred5.cdf[x]-left))};
            if (bits) { bits[2*at]=cost[0]; bits[2*at+1]=cost[1]; }
            if (trace_file) {
                I head[4]={trace_n,c,(I)x,(I)s};
                float sharp=(float)trace_sharp;
                fwrite(head,4,4,trace_file); fwrite(cost,4,2,trace_file); fwrite(&sharp,4,1,trace_file);
                fwrite(trace_context,2,CONTEXT_IN,trace_file);
                for (int k=0; k<trace_n; ++k) fwrite(trace_cand[k],2,CAND_IN,trace_file);
            }
            narrow5(left,pred5.cdf[x],0);
            observe5(s,x,&pred5);
        }
        learn_5();
    }
    if (trace_file) fclose(trace_file);
    return finish5();
}
U decode_file(const uint8_t *w, const I *t, const U *ids, const U *counts, U lanes, Lane5 *memory,
              const U *prefix, int skip, const uint8_t *payload, U length) {
    U start[LANES], steps=0, bad=0;
    for (U s=0, at=0; s<lanes; at+=counts[s++]) { start[s]=at; if (counts[s]>steps) steps=counts[s]; }
    open5(lanes,w,t,memory,(uint8_t *)payload,length);
    for (U s=0; s<lanes; ++s) counts5[s]=counts[s];
    for (U i=0; i<steps; ++i) {
        for (U s=0; s<lanes; ++s) if (i<counts[s]) {
            if (!i) for (int j=0; j<skip; ++j) feed5(s,j ? prefix[j-1] : 0,j);
            feed5(s,i ? tokens5[s] : skip ? prefix[skip-1] : 0,(int)i+skip);
            code_5(s);
            bad+=tokens5[s]!=ids[start[s]+i];
        }
        learn_5();
    }
    return bad;
}
