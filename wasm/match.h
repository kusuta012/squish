// One state per context, including in shared-memory workers. Hash collisions
// are chained newest first. Always compare the actual k-token key.
EXPORT("mix") void mix_row(U token, U pos) {
    MatchState *m = &match_state;
    if (pos >= MAX_POS || token >= VOCAB) __builtin_trap();
    m->tokens[pos] = token;
    if (!pos) {
        for (U j=0; j<3; ++j) {
            m->guesses[j]=m->hits[j]=m->tries[j]=0;
            for (U i=0; i<256; ++i) m->head[j][i]=0;
        }
        return;
    }
    U guess=0, weight=0;
    for (U j=0; j<3; ++j) {
        U k=4u<<j;
        if (pos < k) break;
        if (m->guesses[j]) {
            ++m->tries[j];
            m->hits[j] += m->guesses[j]==token+1;
            m->guesses[j]=0;
        }
        U h=2166136261u;
        for (U i=0; i<k; ++i) h=(h^m->tokens[pos-i])*16777619u;
        U bucket=(h^(h>>16))&255;
        U end=m->prev[j][pos]=m->head[j][bucket];
        m->head[j][bucket]=pos;
        for (;end;end=m->prev[j][end]) {
            U n=0;
            while (n<end && n<32 && m->tokens[end-n]==m->tokens[pos-n]) ++n;
            if (n<k) continue;
            guess=m->tokens[end+1];
            m->guesses[j]=guess+1;
            weight=n>=32?255:n>=16?252:n>=8?236:n>=6?192:n>=5?96:16;
            if (m->tries[j]>=2 && 4*m->hits[j]<3*m->tries[j]) weight>>=2;
            break;
        }
    }
    if (!weight) return;
    U running=0, previous=0;
    for (U i=0;i<VOCAB;++i) {
        running+=freq[i]-1;
        U edge=(running*(256-weight))>>8;
        freq[i]=1+edge-previous;
        previous=edge;
    }
    freq[guess]+=TOTAL-VOCAB-previous;
}
