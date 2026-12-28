#define SPAN 1024
#define PINS (FAST ? 24 : 4)
#define HEAD (FAST ? 32 : 64)
#define KV (FAST ? 128 : BALANCED ? WIDTH : 192)
#define KVHEADS (KV/HEAD)
#define HEADS (WIDTH/HEAD)
#define MID (FAST ? 512 : BALANCED ? 1152 : 1536)
#define INNER (BALANCED ? 576 : MID)
#define ROT (FAST ? 4 : 32)
#define LOCAL 64
#define BLOCK 64
#define MAXBLOCKS (1536/BLOCK)

#if FAST
typedef int16_t Cached5;
#define FINE 4
#else
typedef int8_t Cached5;
#define FINE 0
#endif
#define LEVELS (127<<FINE)
#ifdef SHARED
#define SCRATCH
#else
#define SCRATCH static
#endif
typedef struct { Cached5 level[SPAN][KV]; U scale[SPAN][KVHEADS]; } Ring5;
typedef struct { Ring5 k[LAYERS], v[LAYERS]; } Lane5;

typedef struct {
    int8_t level[1536];
    U mult[MAXBLOCKS], top, shift;
} Levels5;

static const uint8_t *weights5;
static const I *tables5;
static const I *at5(U offset) { return (const I *)(weights5+offset); }
static U mag5(I x) { return x<0 ? 0u-(U)x : (U)x; }
static I clip5(L x) { return x>INT32_MAX ? INT32_MAX : x<-INT32_MAX ? -INT32_MAX : (I)x; }
static L rounded5(L x, L d) { return x<0 ? -((-x+d/2)/d) : (x+d/2)/d; }
static L shifted5(L x, int n) {
    L half=n ? (L)1<<(n-1) : 0;
    return x<0 ? -((-x+half)>>n) : (x+half)>>n;
}
static int bits5(Wide x) { return x ? 64-__builtin_clzll(x) : 0; }

static I interp5(const I *table, L x, L step) {
    L i=x/step;
    I left=table[i];
    return left+(I)rounded5((L)(table[i+1]-left)*(x%step),step);
}
static U decay5(U z) {
    const I *t=at5(common[1]);
    if (z>=16*Q) return (U)t[4096];
    U i=z>>8, f=z&255;
    return (U)t[i]-(((U)(t[i]-t[i+1])*f+128)>>8);
}
static I activation5(I x) {
    U a=mag5(x);
    I f=interp5(at5(common[2]),a>16*Q ? 16*Q : a,256);
    return clip5(rounded5((L)x*(x<0 ? Q-f : f),Q));
}

static void quantize5(Levels5 *out, const I *x, int n) {
    U top=1;
    for (int i=0; i<n; ++i) if (mag5(x[i])>top) top=mag5(x[i]);
    int shift=bits5(top)-18;
    if (shift<0) shift=0;
    U half=shift ? 1u<<(shift-1) : 0;
    top=(top+half)>>shift;
    out->top=top;
    out->shift=shift;
    for (int b=0; b<n; b+=BLOCK) {
        U a[BLOCK], peak=0;
        for (int i=0; i<BLOCK; ++i) {
            a[i]=(mag5(x[b+i])+half)>>shift;
            if (a[i]>peak) peak=a[i];
        }
        U m=(64*peak+top-1)/top;
        if (!m) m=1;
        out->mult[b/BLOCK]=m;
        U d=m*top;
        for (int i=0; i<BLOCK; ++i) {
            I level=(I)((a[i]*8128u+d/2)/d);
            out->level[b+i]=(int8_t)(x[b+i]<0 ? -level : level);
        }
    }
}

static I dot5(const int8_t *a, const int8_t *b, int n) {
#ifdef __wasm_simd128__
    v128_t acc=wasm_i32x4_splat(0);
    for (int i=0; i<n; i+=16) {
        v128_t x=wasm_v128_load(a+i), y=wasm_v128_load(b+i);
        v128_t pair=wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(x,y),wasm_i16x8_extmul_high_i8x16(x,y));
        acc=wasm_i32x4_add(acc,wasm_i32x4_extadd_pairwise_i16x8(pair));
    }
    return wasm_i32x4_extract_lane(acc,0)+wasm_i32x4_extract_lane(acc,1)
         + wasm_i32x4_extract_lane(acc,2)+wasm_i32x4_extract_lane(acc,3);
#else
    I sum=0;
    for (int i=0; i<n; ++i) sum+=a[i]*b[i];
    return sum;
#endif
}

static void dots5(I *out, const Levels5 *x, const int8_t *w, int n) {
#ifdef __wasm_simd128__
    v128_t acc[4]={{0}};
    for (int b=0; b<n; b+=BLOCK) {
        v128_t part[4]={{0}}, mult=wasm_i32x4_splat((I)x->mult[b/BLOCK]);
        for (int i=b; i<b+BLOCK; i+=16) {
            v128_t a=wasm_v128_load(x->level+i);
            for (int r=0; r<4; ++r) {
                v128_t v=wasm_v128_load(w+r*n+i);
                v128_t pair=wasm_i16x8_add(wasm_i16x8_extmul_low_i8x16(a,v),wasm_i16x8_extmul_high_i8x16(a,v));
                part[r]=wasm_i32x4_add(part[r],wasm_i32x4_extadd_pairwise_i16x8(pair));
            }
        }
        for (int r=0; r<4; ++r) acc[r]=wasm_i32x4_add(acc[r],wasm_i32x4_mul(part[r],mult));
    }
    v128_t p=wasm_i32x4_add(wasm_i32x4_shuffle(acc[0],acc[1],0,4,1,5),wasm_i32x4_shuffle(acc[0],acc[1],2,6,3,7));
    v128_t q=wasm_i32x4_add(wasm_i32x4_shuffle(acc[2],acc[3],0,4,1,5),wasm_i32x4_shuffle(acc[2],acc[3],2,6,3,7));
    wasm_v128_store(out,wasm_i32x4_add(wasm_i32x4_shuffle(p,q,0,1,4,5),wasm_i32x4_shuffle(p,q,2,3,6,7)));
#else
    for (int r=0; r<4; ++r, w+=n) {
        out[r]=0;
        for (int b=0; b<n; b+=BLOCK) out[r]+=(I)x->mult[b/BLOCK]*dot5(x->level+b,w+b,BLOCK);
    }
#endif
}

static void project5(I *out, const Levels5 *x, int n, int rows, U offset, U bias) {
    const int8_t *w=(const int8_t *)at5(offset);
    const I *scale=(const I *)(w+(size_t)n*rows);
    Wide peak=(Wide)x->top<<x->shift;
    I acc[4];
    for (int r=0; r<rows; ++r) {
        if (r%4==0) dots5(acc,x,w+(size_t)r*n,n);
        L unit=rounded5((L)acc[r%4]*scale[r],127<<14);
        I value=clip5(rounded5(unit*(L)peak,Q));
        out[r]=bias ? clip5((L)value+at5(bias)[r]) : value;
    }
}
static void linear5(I *out, const I *x, int n, int rows, U offset, U bias) {
    Levels5 a;
    quantize5(&a,x,n);
    project5(out,&a,n,rows,offset,bias);
}

static void norm5(I *out, const I *x, U gain, U bias) {
    I t[WIDTH];
    L mean=0;
    if (FAST || BALANCED) {
        for (int i=0; i<WIDTH; ++i) mean+=x[i];
        mean=rounded5(mean,WIDTH);
    }
    U top=1;
    for (int i=0; i<WIDTH; ++i) {
        t[i]=clip5(x[i]-mean);
        if (mag5(t[i])>top) top=mag5(t[i]);
    }
    int shift=bits5(top)-26;
    I d=shift>0 ? 1<<shift : 1;
    L sum=0;
    for (int i=0; i<WIDTH; ++i) {
        t[i]=(I)rounded5(t[i],d);
        sum+=(L)t[i]*t[i];
    }
    L ms=rounded5(sum,WIDTH)+rounded5(42950,(L)d*d);
    int e=(bits5(ms)-1)&~1;
    L unit=(L)1<<e;
    I inverse=interp5(at5(common[0]),ms-unit,unit>>10);
    for (int i=0; i<WIDTH; ++i) {
        L v=shifted5((L)t[i]*inverse,14+e/2);
        I h=clip5(rounded5(v*at5(gain)[i],Q));
        out[i]=bias ? clip5((L)h+at5(bias)[i]) : h;
    }
}

static int slot5(int pos) { return pos<PINS ? pos : PINS+(pos-PINS)%(SPAN-PINS); }

static void store5(Ring5 *ring, int slot, const I *x, U limit) {
    for (int h=0; h<KVHEADS; ++h, x+=HEAD) {
        U top=1;
        for (int i=0; i<HEAD; ++i) if (mag5(x[i])>top) top=mag5(x[i]);
        if (top>limit) top=limit;
        int shift=bits5(top)-18;
        if (shift<0) shift=0;
        U half=shift ? 1u<<(shift-1) : 0, small=(top+half)>>shift;
        ring->scale[slot][h]=small<<shift;
        for (int i=0; i<HEAD; ++i) {
            U a=mag5(x[i]);
            a=((a>top ? top : a)+half)>>shift;
            I level=(I)((a*LEVELS+small/2)/small);
            ring->level[slot][h*HEAD+i]=(Cached5)(x[i]<0 ? -level : level);
        }
    }
}

static void attention5(I *out, const I *q, Lane5 *lane, int layer, int pos) {
    int local=BALANCED && layer%3;
    int span=local ? LOCAL : SPAN, pins=local ? 0 : PINS;
    int first=pos+1-span+pins;
    if (first<pins) first=pins;
    int far=pos<span ? pos : span-1, n=0;
    SCRATCH int slots[SPAN], distance[SPAN];
    for (int t=0; t<pins && t<=pos; ++t, ++n) { slots[n]=t; distance[n]=far-t; }
    for (int t=first; t<=pos; ++t, ++n) { slots[n]=slot5(t); distance[n]=pos-t; }
    const Ring5 *k=&lane->k[layer], *v=&lane->v[layer];
    const I *cosine=tables5+TABLE_COS, *sine=tables5+TABLE_SIN;

    SCRATCH int16_t keys[SPAN][KV];
    for (int j=0; j<n; ++j) {
        const I *c=cosine+distance[j]*ROT, *s=sine+distance[j]*ROT;
        const Cached5 *a=k->level[slots[j]];
        for (int h=0; h<KV; h+=HEAD) {
            for (int i=0; i<ROT; ++i) {
                I x=a[h+i], y=a[h+i+ROT];
                keys[j][h+i]=(int16_t)((x*c[i]+y*s[i]+(512<<FINE))>>(10+FINE));
                keys[j][h+i+ROT]=(int16_t)((y*c[i]-x*s[i]+(512<<FINE))>>(10+FINE));
            }
            for (int i=2*ROT; i<HEAD; ++i) keys[j][h+i]=(int16_t)(a[h+i]*(16>>FINE));
        }
    }
    for (int h=0; h<HEADS; ++h) {
        int g=h/(HEADS/KVHEADS);
        const I *x=q+h*HEAD;
        U top=1;
        for (int i=0; i<HEAD; ++i) if (mag5(x[i])>top) top=mag5(x[i]);
        if (top>1u<<23) top=1u<<23;
        int shift=bits5(top)-18;
        if (shift<0) shift=0;
        U half=shift ? 1u<<(shift-1) : 0, small=(top+half)>>shift;
        int16_t level[HEAD];
        for (int i=0; i<HEAD; ++i) {
            U a=mag5(x[i]);
            a=((a>top ? top : a)+half)>>shift;
            I l=(I)((a*8128u+small/2)/small);
            level[i]=(int16_t)(x[i]<0 ? -l : l);
        }
        L gain=shifted5(((L)small<<shift)*(FAST ? 94147 : 66572),16);
        SCRATCH I score[SPAN];
        SCRATCH U weight[SPAN];
        I high=-INT32_MAX;
        for (int j=0; j<n; ++j) {
            I dot=0;
            for (int i=0; i<HEAD; ++i) dot+=(I)level[i]*keys[j][g*HEAD+i];
            L u=shifted5((L)dot*k->scale[slots[j]][g],23);
            score[j]=clip5(shifted5(u*gain,20));
            if (score[j]>high) high=score[j];
        }
        Wide sum=0, total=0;
        for (int j=0; j<n; ++j) {
            weight[j]=decay5((U)high-(U)score[j]);
            sum+=weight[j];
            total+=(Wide)weight[j]*v->scale[slots[j]][g];
        }
        int e=bits5(total)-(24-FINE);
        if (e<0) e=0;
        Wide round=e ? (Wide)1<<(e-1) : 0, inverse=((Wide)1<<60)/(127*sum);
        I mix[HEAD]={0};
        for (int j=0; j<n; ++j) {
            I share=(I)(((Wide)weight[j]*v->scale[slots[j]][g]+round)>>e);
            if (!share) continue;
            const Cached5 *a=v->level[slots[j]]+g*HEAD;
            for (int i=0; i<HEAD; ++i) mix[i]+=share*a[i];
        }
        for (int i=0; i<HEAD; ++i) out[h*HEAD+i]=clip5(shifted5((L)mix[i]*(L)inverse,60+FINE-e));
    }
}

static void body5(Lane5 *lane, U token, int pos, I *h) {
    I x[WIDTH], q[WIDTH], k[KV], v[KV], mix[WIDTH], a[WIDTH];
    SCRATCH I mid[MID];
#if !FAST
    SCRATCH Levels5 row;
#endif
    if (token>=VOCAB || pos<0 || pos>=1<<30) __builtin_trap();
    const int8_t *embed=(const int8_t *)at5(common[5]);
    I scale=((const I *)(embed+(size_t)WIDTH*VOCAB))[token];
    for (int i=0; i<WIDTH; ++i) x[i]=clip5(rounded5((L)embed[(size_t)token*WIDTH+i]*scale,256));
    if (BALANCED) norm5(x,x,common[8],0);
    for (int l=0; l<LAYERS; ++l) {
        const U *p=blocks[l];
        int slot=slot5(pos);
#if FAST
        I packed[3*WIDTH];
        norm5(h,x,p[0],p[1]);
        linear5(packed,h,WIDTH,3*WIDTH,p[2],p[3]);
        for (int i=0; i<WIDTH; ++i) {
            int offset=(i/HEAD)*3*HEAD+i%HEAD;
            q[i]=packed[offset];
            k[i]=packed[offset+HEAD];
            v[i]=packed[offset+2*HEAD];
        }
        store5(&lane->k[l],slot,k,1u<<23);
        store5(&lane->v[l],slot,v,1u<<31);
        attention5(mix,q,lane,l,pos);
        linear5(a,mix,WIDTH,WIDTH,p[4],p[5]);
        norm5(h,x,p[6],p[7]);
        linear5(mid,h,WIDTH,MID,p[8],p[9]);
        for (int i=0; i<MID; ++i) mid[i]=activation5(mid[i]);
        linear5(h,mid,MID,WIDTH,p[10],p[11]);
        for (int i=0; i<WIDTH; ++i) x[i]=clip5((L)x[i]+a[i]+h[i]);
#else
        if (BALANCED && !l) for (int i=0; i<WIDTH; ++i) h[i]=x[i];
        else norm5(h,x,p[0],0);
        quantize5(&row,h,WIDTH);
        project5(q,&row,WIDTH,WIDTH,p[1],0);
        project5(k,&row,WIDTH,KV,p[2],0);
        project5(v,&row,WIDTH,KV,p[3],0);
        store5(&lane->k[l],slot,k,1u<<23);
        store5(&lane->v[l],slot,v,1u<<31);
        attention5(mix,q,lane,l,pos);
        linear5(a,mix,WIDTH,WIDTH,p[4],0);
        for (int i=0; i<WIDTH; ++i) x[i]=clip5((L)x[i]+a[i]);
        norm5(h,x,p[5],0);
        quantize5(&row,h,WIDTH);
        project5(mid,&row,WIDTH,MID,p[6],0);
#if BALANCED
        for (int i=0; i<INNER; ++i) mid[i]=clip5(rounded5((L)activation5(mid[i])*mid[INNER+i],Q));
        linear5(h,mid,INNER,WIDTH,p[7],0);
#else
        SCRATCH I up[MID];
        project5(up,&row,WIDTH,MID,p[7],0);
        for (int i=0; i<MID; ++i) mid[i]=clip5(rounded5((L)activation5(mid[i])*up[i],Q));
        linear5(h,mid,MID,WIDTH,p[8],0);
#endif
        for (int i=0; i<WIDTH; ++i) x[i]=clip5((L)x[i]+h[i]);
#endif
    }
#if BALANCED
    norm5(h,x,common[7],0);
    linear5(x,h,WIDTH,WIDTH,common[9],0);
    for (int i=0; i<WIDTH; ++i) x[i]=activation5(x[i]);
    norm5(h,x,common[10],0);
#else
    norm5(h,x,common[7],FAST ? common[8] : 0);
#endif
}
