static U ticket5, done5, step5, skip5, live_lanes5[LANES], inputs5[33];

EXPORT("v5Inputs") U *inputs_5(void) { return inputs5; }

static void lane5(U s) {
    if (step5) feed5(s,tokens5[s],(int)(step5+skip5));
    else for (U j=0; j<=skip5; ++j) feed5(s,inputs5[j],(int)j);
    guess5(s);
}

static U work5(U me) {
    for (;;) {
        U t=__atomic_load_n(&ticket5,__ATOMIC_SEQ_CST), i=t&127, n=t>>7&127;
        if (i>=n || me>=n) return t;
        if (!__atomic_compare_exchange_n(&ticket5,&t,t+1,0,__ATOMIC_SEQ_CST,__ATOMIC_SEQ_CST)) continue;
        lane5(live_lanes5[i]);
        if (__atomic_add_fetch(&done5,1,__ATOMIC_SEQ_CST)==n) __builtin_wasm_memory_atomic_notify((I *)&done5,1);
    }
}

static void await5(U *word, U seen) { __builtin_wasm_memory_atomic_wait32((I *)word,(I)seen,-1); }

EXPORT("v5Serve") void serve5(U me) { for (;;) await5(&ticket5,work5(me)); }

EXPORT("v5Step") void step_5(U step, U skip) {
    U n=0;
    for (U s=0; s<live5; ++s) if (counts5[s]) live_lanes5[n++]=s;
    step5=step;
    skip5=skip;
    __atomic_store_n(&done5,0,__ATOMIC_SEQ_CST);
    U next=(__atomic_load_n(&ticket5,__ATOMIC_SEQ_CST)>>14)+1;
    __atomic_store_n(&ticket5,next<<14|n<<7,__ATOMIC_SEQ_CST);
    if (n>1) __builtin_wasm_memory_atomic_notify((I *)&ticket5,LANES);
    work5(0);
    for (U d; (d=__atomic_load_n(&done5,__ATOMIC_SEQ_CST))<n;) await5(&done5,d);
}
