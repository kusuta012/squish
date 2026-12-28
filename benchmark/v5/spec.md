# V5 engine

V5 is the model configuration of version 6 files. This page is the contract: a decoder has to compute the same
integers as the encoder, so every operation below is exact. Three implementations agree on it:

- [`reference/v5.py`](../../reference/v5.py), written from this page without any of the engines' shortcuts;
- [`wasm/engine5.c`](../../wasm/engine5.c), which also builds as a native library for measurements;
- [`src/gpu5`](../../src/gpu5), the WebGPU engine.

The pins in [`golden/v5.json`](../../golden/v5.json) and the payloads in
[`tests/reference/golden/v5`](../../tests/reference/golden/v5) hold them together. Changing anything here needs a new
file version. Measurements are in [results.md](results.md).

## What changed since V4

| | V4 (version 5 files) | V5 (version 6 files) |
| --- | --- | --- |
| Activations | int8, one scale per row | int8 levels with a multiplier per block of 64 |
| Keys | rotated by position when they are stored | stored as they are, rotated by their distance to the query |
| Window | 1,024 positions, restarts in Fast | 1,024 positions that slide in every mode, no restarts |
| Balanced | full window in every layer | layers not divisible by 3 see 64 positions |
| Prediction | hand-made sparse mixer | a small trained network that scores candidate tokens |
| Shared state | n-grams, bias | n-grams, bias and a cache of 8,192 earlier model rows |
| Streams | one per lane, each with a size and an end | one for all lanes |
| Lanes | from 128 (Fast) or 1,024 (Balanced) tokens each | one for a short text, more with the square root of its length |
| Devices | WebGPU only | WebGPU, or the CPU (2.5 to 4.4 times slower at 10 KB, 7 to 8 times at 150 KB) |

The weights are the files Squish already ships. V5 adds `v5.bin` (rotations, a logarithm table and the network; 41 KB
for Fast, 265 KB for Balanced and Max) and `v5.wasm`.

## Conventions

Integers are two's complement, 64 bits wide unless noted. Q*n* means *n* fraction bits; `Q` is 65,536. `rdiv(a,b)`
divides and rounds to nearest, halves away from zero. `rshift(a,n)` is `rdiv(a,2^n)`. `>>` floors. `clip32` limits to
±(2^31−1). `bits(x)` is the bit length, 0 for 0. `rsqrt`, `exp` and `sigmoid` are the tables of `model.bin` with the
interpolation of the older engines (`reference/fixed.py`).

`weight(z)` for z ≥ 0 in Q16 is e^−z in Q22: the interpolated `exp` table, constant from 16·Q on.

## Lanes and steps

The text is tokenized as a whole. Its T tokens are cut into S = clamp(⌊(√T − 16)/d⌋, 1, cap) lanes:

| | Fast | Balanced | Max |
| --- | ---: | ---: | ---: |
| d | 5 | 8 | 10 |
| cap | 32 | 16 | 16 |

Lane s holds tokens ⌊sT/S⌋ to ⌊(s+1)T/S⌋ − 1. It is fed `[0, ...prefix]` of its registry entry, then its own tokens;
the row of the last prefix token predicts its first token. Step t predicts and codes token t of every lane that has
one, in lane order. All lanes of a step read the same shared state. After the step their tokens update it, again in
lane order.

More lanes make fewer steps, and steps are what decoding time depends on. But a lane starts without context, which
costs bytes: on texts from 12 novels about 6 per extra lane in Fast, 11 in Balanced and 14 in Max, and two to three
times that on Wikipedia, source code and French. A step with S lanes takes a + b·S, so T tokens take about
T·(a/S + b), and each further lane saves less: from S to S + 1 it is T·a/(S·(S + 1)). The rule follows the lane
counts that minimize log(opening time) + 10·log(size) on an M5, so that 1% of size is worth 10% of time. The opening
time includes what does not depend on lanes, 0.15 s in Fast to 0.28 s in Max, so short texts stay in one lane.

## Model body

Rows are Q16 `int32`. Embedding, norms, activation functions, residual sums and the layer structure are those of the
V4 body. Three operations differ.

**Matrix products.** An input row x of n components (a multiple of 64) becomes levels:

    top = max(1, max |x|),  shift = max(0, bits(top) − 18)
    a[i] = (|x[i]| + half) >> shift,  top = (top + half) >> shift        half = 2^shift >> 1
    mult[b] = max(1, ceil(64 · max(a in block b) / top))                 blocks of 64
    level[i] = sign(x[i]) · ⌊(8128·a[i] + ⌊mult·top/2⌋) / (mult·top)⌋    at most 127

One output is `acc = Σ_b mult[b] · Σ_i level[i]·w[i]`, below 2^31, then
`clip32(rdiv(rdiv(acc·scale, 127·2^14) · (top << shift), Q))`, plus the bias in Fast. A few large components no longer
take the precision of all others: a block without them has a finer step.

**Cached keys and values.** Each head's row is stored as signed levels of ±127 (Balanced, Max) or ±2,032 (Fast, whose
heads are 32 wide) with `top` as its scale. `top` is limited to 2^23 for keys and queries, reduced to 18 bits as above,
and `level = ⌊(a·steps + ⌊small/2⌋)/small⌋`. Queries have 8,128 levels.

**Attention.** Position p sees the first P rows of the lane and the most recent ones, 1,024 in total. P is 24 in Fast
(its prefix) and 4 otherwise. In Balanced, layers whose index is not a multiple of 3 see the last 64 positions and no
pinned rows. A row's distance is p minus its position; pinned rows count as the ones right before the oldest window
row, so distances stay below 1,024. The key's first 2R components (R = 4 in Fast, else 32) are rotated by the
*distance*, with Q14 cosines c and sines s:

    x' = (x·c + y·s + half) >> n,   y' = (y·c − x·s + half) >> n          n = 10, Fast 14

which leaves sixteenths of a level (Fast: levels); the other components are scaled to match. Then, per head,

    dot = Σ level_q · key',  gain = rshift(top_q · 66572, 16)              Fast 94147 for √2
    score = clip32(rshift(rshift(dot · top_k, 23) · gain, 20))
    w = weight(max score − score)
    e = max(0, bits(Σ w·top_v) − 24)                                       Fast − 20
    share = (w·top_v + half) >> e
    out = clip32(rshift((Σ share · level_v) · ⌊2^60 / (127·Σ w)⌋, 60 − e)) Fast 64 − e

Every sum of products fits 32 bits, which is what makes this fast in WGSL. Rotating by the distance lets the window
slide forever without recomputing anything.

The final row, as levels, gives the logits (with the output bias in Balanced) and the row for the shared cache.

## Prediction

Shared state: a bias per token (Q16), a count per token, n-gram tables for orders 1–5, the cache, six trust values and
the number of tokens learned. Everything starts at zero.

1. **Logits.** y = clip32(logit + bias). `high` is the maximum, w = weight(high − y), W = Σw >> 6 and
   `sharp = ln 65536 − ln W`, the logarithm of the largest probability. `cost[i] = ⌊((w[i] >> 6)·8192 + ⌊W/2⌋) / W⌋` is
   kept for the bias update.
2. **Candidates**, in this order, each token once:
   - the followers of the last 1 to 5 tokens in the n-gram tables. The table of order k has 2^17 slots of 16 tokens
     with 16-bit counts. A slot is chosen by the top bits of an FNV-style hash and checked with its low 16 bits;
   - in the cache, rows are cut into 64 chunks of 128. The most similar row of each chunk (the first on ties) with a
     positive similarity nominates the token that followed it. The similarity d is the dot product of unit rows, a
     cosine in Q16. The nominee gets `weight(20·(near − d)) >> 6` votes, where `near` is the largest similarity;
   - the likeliest token of each class (id modulo 64), if its logit is within 4.0 of the highest.
3. **Features** in Q10. Of the step (19): `sharp`; ln(tokens learned + 1); for each order ln(total count + 1) and used
   places/16; `near`; the six trust values. Of a candidate (10): its logit below the highest (at most 16); ln(count
   + 1) of the token; for each order ln(count + 1); its share of the votes twice, linear and as a logarithm; and its
   best similarity below `near`.
4. **Score.** Two hidden layers of 32 with ReLU, weights in Q12:
   `score = 64 · clamp(Σ >> 12, ±12·1024)`. It is added to the candidate's logit. All other tokens keep theirs.
5. **Distribution.** w = weight(high − y) again, with 24-bit totals: every token keeps at least 1 of 2^24, and the rest
   is shared by the running sums, `cdf[i] = i + 1 + (((Σ_{j≤i} w) >> drop) · scale >> k)`, with the last entry set to
   2^24.
6. **Coding.** One carry-free arithmetic coder takes the intervals of all lanes in turn, with the interval arithmetic
   and termination of version 3.

After a step, for every coded token in lane order:

- trust[source] moves by 1/64 towards ln p(source) − ln p(model) for each source that had anything to say;
- the token enters the slots of its contexts. A full slot gives up the first of its rarest tokens. When a count would
  pass 65,535, all counts of the slot are halved, rounding up;
- the token's count grows by one;
- bias[i] += (8,192 if i is the token) − cost[i], limited to ±2.0. This is a step of 1/8 along the gradient;
- the unit row and the token enter the cache, which keeps the last 8,192.

## Payload

The file holds one payload and no sizes; the number of tokens gives the lanes. Decoders re-encode what they decode and
reject a payload that is not reproduced exactly, so a text has one valid file per mode. The checksum then covers the
text itself. [FORMAT.md](../../FORMAT.md) has the bytes around it.

## The network

[`train.py`](train.py) fits the network to features that [`native.py`](native.py) writes. The loss is the exact cost of
the final distribution, so training and coding optimize the same number. Training texts are public-domain books,
encyclopedia pages, documentation, source code and structured data, as whole files and as cuts of 400 to 20,000 bytes,
148 in all and about 550,000 tokens. None of the texts in results.md was trained on. A net that also held out eight
other files and eight short texts scored the benchmark within 0.1% of the final one.

    python -m benchmark.v5.native MODE FILES... --features DIR
    python -m benchmark.v5.train MODE DIR --final --epochs 8 --rate 8e-3 --out reference/nets5/MODE.json
    python scripts/build-wasm.py --v5
    node scripts/v5-pins.mjs --update
    python -m benchmark.v5.golden --update

## Checks

| Command | What it compares |
| --- | --- |
| `python -m unittest tests.reference.test_v5` | reference with the pins, and with the native engine when tables overflow |
| `python -m benchmark.v5.golden` | native engine with the golden payloads (`--update`: with the reference first) |
| `node scripts/v5-pins.mjs` | WASM engine with the pins (`--update` rewrites them) |
| `node --test tests/version6.test.mjs` | WASM engine with the pins; files, links, damage and fallbacks |
| `node --test tests/v5-threads.test.mjs` | WASM engine on several threads with a single one |
| `node scripts/v5-gpu.mjs --long` | WebGPU with WASM and the golden payloads, both ways |
| `node scripts/v5-gpu.mjs --long --deno` | the same through wgpu and naga, the WebGPU of Firefox |
