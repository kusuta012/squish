#define LANES 64
#define ORDERS 5
#define WAYS 16
#define SLOT_BITS 17
#define ROWS 8192
#define CHUNK 128
#define CHUNKS (ROWS/CHUNK)
#define CLASSES 64
#define NEAR (4*Q)
#define THETA 20
#define MAXCAND (ORDERS*WAYS+CHUNKS+CLASSES)

typedef struct {
    uint16_t tag, used;
    uint16_t token[WAYS], count[WAYS];
} Gram5;

typedef struct {
    U live, size;
    uint16_t history[ORDERS];
} History5;

typedef struct {
    int8_t row[WIDTH];
    U token, total[ORDERS], cached;
    I model, order[ORDERS], cache;
} Outcome5;

static Gram5 grams5[ORDERS][1u<<SLOT_BITS];
static History5 history5[LANES];
static Outcome5 outcome5[LANES];
static int8_t rows5[ROWS][WIDTH];
static uint16_t next5[ROWS];
static U seen5, count5[VOCAB];
static I bias5[VOCAB], trust5[ORDERS+1];
static uint16_t cost5[LANES][VOCAB];
typedef struct {
    int n;
    U token[MAXCAND], votes[MAXCAND];
    I best[MAXCAND], logit[MAXCAND];
    U count[MAXCAND][ORDERS];
} Candidates5;

typedef struct {
    I row[WIDTH], logits[VOCAB], high, sharp;
    int16_t place[VOCAB];
    U cdf[VOCAB];
    Candidates5 cand;
} Pred5;

static I ln5(U x) {
    int k=31-__builtin_clz(x);
    U m=x<<(31-k)<<1;
    const I *t=tables5+TABLE_LN;
    U i=m>>24, f=(m>>8)&65535;
    return k*45426+t[i]+(I)(((U)(t[i+1]-t[i])*f+32768)>>16);
}

static U root5(U x) {
    U r=0;
    for (U b=1u<<15; b; b>>=1) if ((r+b)*(r+b)<=x) r+=b;
    return r;
}

static U hash5(const uint16_t *end, U order) {
    U h=order*0x9E3779B1u;
    for (U i=order; i; --i) h=(h^end[-(int)i])*0x01000193u;
    h^=h>>15; h*=0x2C1B3C6Du;
    h^=h>>12; h*=0x297A2D39u;
    return h^(h>>15);
}

static void unit5(int8_t *out, const Levels5 *x) {
    I a[WIDTH];
    U sum=0;
    for (int i=0; i<WIDTH; ++i) {
        U m=mag5(x->level[i])*x->mult[i/BLOCK];
        a[i]=(I)((m+2)>>2);
        sum+=(U)(a[i]*a[i]);
    }
    U length=root5(sum);
    if (!length) length=1;
    for (int i=0; i<WIDTH; ++i) {
        U v=((U)a[i]*256+length/2)/length;
        if (v>127) v=127;
        out[i]=(int8_t)(x->level[i]<0 ? -(I)v : (I)v);
    }
}

static I net5(const I *context, const I *x) {
    const I *w=tables5+TABLE_NET;
    I h[HIDDEN], g[HIDDEN], sum;
    for (int r=0; r<HIDDEN; ++r) {
        sum=context[r];
        for (int i=0; i<CAND_IN; ++i) sum+=w[NET_CAND+r*CAND_IN+i]*x[i];
        h[r]=sum<0 ? 0 : sum>>12;
    }
    for (int r=0; r<HIDDEN; ++r) {
        sum=w[NET_BIAS2+r];
        for (int i=0; i<HIDDEN; ++i) sum+=w[NET_MID+r*HIDDEN+i]*h[i];
        g[r]=sum<0 ? 0 : sum>>12;
    }
    sum=w[NET_BIAS3];
    for (int i=0; i<HIDDEN; ++i) sum+=w[NET_OUT+i]*g[i];
    sum>>=12;
    return (sum>12*1024 ? 12*1024 : sum<-12*1024 ? -12*1024 : sum)*64;
}

static Wide softmax5(U *weight, const I *y, I *high) {
    I top=-INT32_MAX;
    for (int i=0; i<VOCAB; ++i) if (y[i]>top) top=y[i];
    Wide sum=0;
    for (int i=0; i<VOCAB; ++i) sum+=weight[i]=decay5((U)top-(U)y[i]);
    *high=top;
    return sum;
}

static I vote5(U part, U whole) {
    return (ln5(part*512+(whole>>1)+1)-ln5((whole<<9)+1))>>6;
}

static int candidate5(Pred5 *p, U token) {
    Candidates5 *cand=&p->cand;
    if (!p->place[token]) {
        int i=cand->n++;
        p->place[token]=(int16_t)cand->n;
        cand->token[i]=token;
        cand->votes[i]=0;
        cand->best[i]=INT32_MIN;
        for (int k=0; k<ORDERS; ++k) cand->count[i][k]=0;
    }
    return p->place[token]-1;
}

static void predict5(U s, const Levels5 *x, Pred5 *p) {
    SCRATCH U weight[VOCAB];
    SCRATCH I score[MAXCAND];
    I *logits5=p->logits;
    U *cdf5=p->cdf;
    Candidates5 *cand=&p->cand;
    Outcome5 *o=&outcome5[s];
    I high;
    unit5(o->row,x);
    for (int i=0; i<VOCAB; ++i) logits5[i]=clip5((L)logits5[i]+bias5[i]);
    Wide total=softmax5(weight,logits5,&high);
    U sum=(U)(total>>6);
    I sharp=ln5(65536)-ln5(sum);
    for (int i=0; i<VOCAB; ++i) {
        U n=(weight[i]>>6)*8192u+sum/2;
        cost5[s][i]=n<sum ? 0 : (uint16_t)(n/sum);
    }

    cand->n=0;
    const History5 *lane=&history5[s];
    U used[ORDERS];
    for (U k=0; k<ORDERS; ++k) {
        o->total[k]=used[k]=0;
        if (k>=lane->size) continue;
        U h=hash5(lane->history+lane->size,k+1);
        const Gram5 *slot=&grams5[k][h>>(32-SLOT_BITS)];
        if (slot->tag!=(uint16_t)h) continue;
        used[k]=slot->used;
        for (U i=0; i<slot->used; ++i) {
            cand->count[candidate5(p,slot->token[i])][k]=slot->count[i];
            o->total[k]+=slot->count[i];
        }
    }
    U filled=seen5<ROWS ? seen5 : ROWS, votes=0;
    I near=0, similar[CHUNKS];
    U winner[CHUNKS];
    for (U c=0; c<CHUNKS; ++c) {
        similar[c]=0;
        for (U j=c*CHUNK; j<(c+1)*CHUNK && j<filled; ++j) {
            I d=dot5(o->row,rows5[j],WIDTH);
            if (d>similar[c]) { similar[c]=d; winner[c]=j; }
        }
        if (similar[c]>near) near=similar[c];
    }
    for (U c=0; c<CHUNKS; ++c) if (similar[c]) {
        int i=candidate5(p,next5[winner[c]]);
        U w=decay5((U)(near-similar[c])*THETA)>>6;
        votes+=w;
        cand->votes[i]+=w;
        if (similar[c]>cand->best[i]) cand->best[i]=similar[c];
    }
    o->cached=votes;
    I top[CLASSES];
    U best[CLASSES];
    for (U c=0; c<CLASSES; ++c) { top[c]=logits5[c]; best[c]=c; }
    for (U i=CLASSES; i<VOCAB; i+=CLASSES)
        for (U c=0; c<CLASSES; ++c) {
            I y=logits5[i+c];
            best[c]=y>top[c] ? i+c : best[c];
            top[c]=y>top[c] ? y : top[c];
        }
    for (U c=0; c<CLASSES; ++c) if ((L)high-top[c]<=NEAR) candidate5(p,best[c]);

    I f[CONTEXT_IN], context[HIDDEN];
    int n=0;
    f[n++]=sharp>>6;
    f[n++]=ln5(seen5+1)>>6;
    for (int k=0; k<ORDERS; ++k) f[n++]=ln5(o->total[k]+1)>>6;
    for (int k=0; k<ORDERS; ++k) f[n++]=(I)used[k]*64;
    f[n++]=near>>6;
    for (int k=0; k<=ORDERS; ++k) f[n++]=trust5[k]>>6;
    const I *w=tables5+TABLE_NET;
    for (int r=0; r<HIDDEN; ++r) {
        context[r]=w[NET_BIAS1+r];
        for (int i=0; i<CONTEXT_IN; ++i) context[r]+=w[NET_CONTEXT+r*CONTEXT_IN+i]*f[i];
    }
#ifdef TRACE5
    TRACE5(s,f,high,sum);
#endif
    for (int i=0; i<cand->n; ++i) {
        U t=cand->token[i];
        I c[CAND_IN];
        L below=(L)high-logits5[t];
        n=0;
        c[n++]=-(I)((below>16*Q ? 16*Q : below)>>6);
        c[n++]=ln5(count5[t]+1)>>6;
        for (int k=0; k<ORDERS; ++k) c[n++]=ln5(cand->count[i][k]+1)>>6;
        c[n++]=votes ? (I)((cand->votes[i]*512+(votes>>1))/votes)*2 : 0;
        c[n++]=votes ? vote5(cand->votes[i],votes) : -6388;
        c[n++]=cand->votes[i] ? (cand->best[i]-near)>>4 : -2048;
        score[i]=net5(context,c);
#ifdef TRACE_CAND5
        TRACE_CAND5(t,c,score[i]);
#endif
    }
    p->high=high;
    p->sharp=sharp;
    for (int i=0; i<cand->n; ++i) {
        I *y=&logits5[cand->token[i]];
        cand->logit[i]=*y;
        *y=clip5((L)*y+score[i]);
        p->place[cand->token[i]]=0;
    }
    total=softmax5(weight,logits5,&high);
    int drop=bits5(total)-32;
    if (drop<0) drop=0;
    total>>=drop;
    int k=7+bits5(total);
    Wide scale=((Wide)(TOTAL-VOCAB)<<k)/total, running=0;
    for (int i=0; i<VOCAB; ++i) {
        running+=weight[i];
        cdf5[i]=(U)i+1+(U)(((running>>drop)*scale)>>k);
    }
    cdf5[VOCAB-1]=TOTAL;
}

static int find5(const Candidates5 *cand, U token) {
    for (int i=0; i<cand->n; ++i) if (cand->token[i]==token) return i;
    return -1;
}

static void observe5(U s, U token, const Pred5 *pred) {
    Outcome5 *o=&outcome5[s];
    const Candidates5 *cand=&pred->cand;
    int i=find5(cand,token);
    o->token=token;
    L below=(L)pred->high-(i<0 ? pred->logits[token] : cand->logit[i]);
    I p=pred->sharp-(I)(below>16*Q ? 16*Q : below);
    o->model=p<-10*Q ? -10*Q : p;
    for (int k=0; k<ORDERS; ++k) {
        I l=ln5((i<0 ? 0 : cand->count[i][k])*1024+1)-ln5(o->total[k]*1024+1024);
        o->order[k]=l<-6*Q ? -6*Q : l;
    }
    I l=o->cached ? vote5(i<0 ? 0 : cand->votes[i],o->cached)*64 : 0;
    o->cache=l<-6*Q ? -6*Q : l;
}

static void trusted5(I *t, I d) { *t+=(d-*t+32)>>6; }

static void learn5(U s) {
    const Outcome5 *o=&outcome5[s];
    History5 *lane=&history5[s];
    uint16_t token=(uint16_t)o->token;
    for (int k=0; k<ORDERS; ++k) if (o->total[k]) trusted5(&trust5[k],o->order[k]-o->model);
    if (o->cached) trusted5(&trust5[ORDERS],o->cache-o->model);
    for (U k=0; k<lane->size; ++k) {
        U h=hash5(lane->history+lane->size,k+1);
        Gram5 *slot=&grams5[k][h>>(32-SLOT_BITS)];
        if (slot->tag!=(uint16_t)h) { slot->tag=(uint16_t)h; slot->used=0; }
        U i=0, victim=0;
        for (; i<slot->used && slot->token[i]!=token; ++i)
            if (slot->count[i]<slot->count[victim]) victim=i;
        if (i<slot->used) {
            if (slot->count[i]==65535)
                for (U j=0; j<slot->used; ++j) slot->count[j]=(uint16_t)((slot->count[j]+1u)/2);
            ++slot->count[i];
        } else {
            if (slot->used<WAYS) victim=slot->used++;
            slot->token[victim]=token;
            slot->count[victim]=1;
        }
    }
    if (lane->size==ORDERS) {
        for (int i=1; i<ORDERS; ++i) lane->history[i-1]=lane->history[i];
        --lane->size;
    }
    lane->history[lane->size++]=token;
    ++count5[token];
    for (U i=0; i<VOCAB; ++i) {
        I b=bias5[i]+(i==token ? 8192 : 0)-cost5[s][i];
        bias5[i]=b>2*Q ? 2*Q : b<-2*Q ? -2*Q : b;
    }
    U at=seen5++%ROWS;
    for (int i=0; i<WIDTH; ++i) rows5[at][i]=o->row[i];
    next5[at]=token;
}
