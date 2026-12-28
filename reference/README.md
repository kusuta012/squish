# Squish integer reference v1

Use Python 3.13 with NumPy, Node 24 and the repository root as the working
directory. Install with `python -m pip install -r requirements.txt`. Activate
the environment before running `npm run ci`. This includes the following checks.

- `python -m reference.prepare` caches both pinned checkpoints under
  `.models/` and checks all six SHA-256 digests. The first run needs network
  access or an existing download cache.
- `python -m unittest discover -s tests/reference` checks arithmetic and inference.
- `python -m reference.golden` verifies every layer, table, frequency, fingerprint
  and payload. Use `--output .models/packed` to write the versioned models.
  Use `--update` only for a deliberate reference change and inspect the diff.
- `python -m reference.benchmark` fails if the coded Max payload (including
  termination and padding) costs over 110% of the unquantized model's
  cross entropy. Both start at BOS 0 every 256 tokens. The independent float32
  baseline uses the original bfloat16 weights. There is no container in M1.
- `python -m reference.candidates` compares Fast precision and reports the
  median of three sequential 32-token decode runs per configuration.

The fixed 3,000-byte ASCII page in [island.txt](../benchmark/island.txt)
was written for Squish and is dedicated to the public domain under
[CC0](https://creativecommons.org/publicdomain/zero/1.0/). Preserve the final LF.
The test prompts are original. The recurrent experiment uses its own original training story outside the website.

## Model selection

Max uses [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
with 30 Llama blocks, grouped query attention, RMSNorm, SiLU and tied
embeddings. Fast uses [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac)
with six parallel residual GPT-NeoX blocks, LayerNorm, GELU and independent
embeddings. Both upstream projects identify their weights as Apache-2.0.
Redistributed model bundles need their respective credits and licence.

Pythia fits at 14,067,712 parameters and has a byte alphabet. Disable its NFC
preprocessing so decomposed text round-trips exactly. Preserve added whitespace
tokens and literal special tokens. Fast and Max have different token IDs, so
any speculative Fast draft must pass through bytes before Max can score it.
[Stories15M](https://huggingface.co/sdobson/tinystories-llama-15m)
also fits the parameter budget, but its story-only training and different
SentencePiece preprocessing make it a weaker fit for arbitrary text. This is
a design screen only. The Pythia measurements are in PROGRESS.md. See the [D7 recurrent and int4 trials](../benchmark/speed.md).

Balanced uses [Ettin-decoder-32M](https://huggingface.co/jhu-clsp/ettin-decoder-32m/tree/a6ba5b89e2d8a5b71c819ac6c47ba81423019d3e)
(MIT): ten ModernBERT decoder blocks of width 384 with six heads of 64,
LayerNorm without bias, GeGLU (inner 576), RoPE base 160,000 and tied
embeddings with an output bias. Layers 0, 3, 6 and 9 attend to every
position. The others attend to the last 64 positions, the query included.
The embeddings are normalized, layer 0 has no attention norm, and a
prediction head (dense, GELU, norm) precedes the output. The GELU uses the
same `x·table(x)` path as SiLU, with the normal CDF in place of the
sigmoid. LayerNorm subtracts the rounded mean, as Fast does, then follows
the shared RMS path without a bias. `prepare.py` reads the PyTorch zip with
[a restricted unpickler](torchzip.py). It swaps IDs 0 and 50281 (`[CLS]`)
in the embedding, output bias and derived tokenizer so that BOS stays 0,
and renames the bias to `output.bias`, which sorts last in the packed model
(offset 0 means no bias).

## Integer contract

All numbers below are integers during inference. Division rounds to nearest,
ties away from zero, except for the specified floors. Use signed 64-bit
intermediates and saturate stored Q16.16 activations to ±2,147,483,647.
The extra negative int32 value is reserved for the attention mask. Use
little-endian row-major storage.

1. Offline, each matrix row gets a positive Q24 scale equal to its absolute
   peak divided by 127, rounded with a minimum of one stored unit. Quantize
   each weight by the stored scale and clamp to ±127. Gains and biases are
   Q16.16. Embedding lookup multiplies the int8 row by its Q24 scale and
   divides by 256. Each projection input row has its own peak P in Q16.16
   (minimum one). Round 127x/P for int8 input and accumulate signed int8 dot
   products in int32. At the largest width 1,536, the bound is 24,774,144.
   Divide dot × row scale by 127 × 256, round, then multiply by P and divide
   by 65,536. The converter checks the intermediate bound for every tensor.
2. For LayerNorm subtract the rounded row mean first. For either norm,
   reduce the peak to 26 significant bits with a power-of-two divisor D
   per row. Use rounded mean square of the reduced values plus
   round(42950/D²). For even e giving mantissa in [1,4), interpolate the
   Q30 reciprocal square root at spacing 1/1024. Multiply by the reduced
   activation, divide by 2^(14 + e/2), apply Q16 gain and optional bias.
3. RoPE uses precomputed Q16 sin/cos rows at integer positions. Pair first and
   second halves of 64 channels (Max) or the first eight channels (Fast).
   Clamp rotated query and key values to ±128 real units before dot products.
   Divide by 524288 (Max) or 370728 (Fast). Mask future positions completely.
   Multiply values by Q22 exp weights and divide by their sum. Cache K and V
   at each layer. The 512-position limit is checked before processing.
4. Evaluate exp of negative distance from the row maximum, sigmoid (Max) or
   normal CDF (Fast) by linear interpolation on [0,16] at spacing 1/256.
   Clamp distances at 16. Interpolate as left plus rounded difference times
   fractional offset. The Q16 sigmoid/CDF uses symmetry on negative inputs.
   Multiply by the original input to obtain SiLU/GELU.
5. Frequencies reserve one count for each vocabulary entry. For cumulative
   exp weight C, sum S and vocabulary size V, compute floor(C × (2^24 − V)/S).
   Adjacent differences plus one sum to exactly 2^24. The largest possible
   numerator is below 2^62. The coder uses inclusive 32-bit intervals, floors
   interval endpoints, emits high bits first and zero-pads the final byte.

Golden layer files decompress to [layers, positions, hidden] signed int32,
frequencies to [positions, vocabulary] uint32. SHA-256 of the latter is the
self-test fingerprint. The 8-byte model ID is the first eight bytes of
SHA-256 over sorted weights (scale follows each matrix), the frozen LUT bytes,
then unmodified tokenizer JSON. Packed offsets are in the generated manifest.

## Byte fallback and arithmetic interoperability

SmolLM2 lacks single-byte entries for 04, 06, 13, 14, 16, 1D, F1 and F2
(hexadecimal) among the bytes used by valid UTF-8. Reserve token 16
(`<empty_output>`) as an escape. A missing byte becomes ID 16 followed
by the unsigned byte as a token ID. The literal special token becomes
16 followed by 16. Concatenate token streams before interpreting escapes,
then decode the joined bytes as strict UTF-8 with BOM preservation. Pythia
has a full byte alphabet and needs no such escape.

With the Python environment active and the model cache populated,
`npm run build && npm test` compares token IDs with the Python oracle, checks
the frozen model payloads, and fuzzes the integer range coder against
independent reference bitstreams. The corpus includes short public-domain
book excerpts credited in `tests/corpus.mjs` and original/generated text.

## R1 match and mixer

Each arithmetic stream starts with empty state. BOS is excluded from
the dictionary. At the next position, score the previous guesses against
the newly known token, then look up the suffixes of lengths 4, 8 and 16.
The Python dictionary uses tuple keys. C and WGSL index a 256-bucket
hash table per order and check keys along a newest-first collision chain.
The longest available order wins. Its most recent occurrence predicts
the following symbol. Extend the matched suffix up to 32 tokens.

At lengths 4, 5, 6, 8, 16 and 32 the corresponding Q8 match weights
are 16, 96, 192, 236, 252 and 255. With at least two scored guesses
and a hit rate below 75% for this order, divide the weight by four,
rounding down. An absent match has weight zero.

Reserve one count per token. For each cumulative sum C of remaining
counts, use floor(C × (256 − weight) / 256). Give all the remaining
mass to the predicted symbol. C is below 2²⁴, so each product fits in
an unsigned 32-bit word. The result again totals 2²⁴. The original
v1 and v2 paths disable mixing.

Generate [the R1 vectors](../golden/match.json) with
`python -m reference.match`. They include hit counts, predictions,
match lengths, weights, the SHA-256 of all frequency rows and the
complete arithmetic payload.

## V3-2 warm starts, chunking and termination

`python -m reference.resets` measures the cost of chunk resets and of
probability rounding: payload bits under the integer frequencies
compared with an exact float softmax of the same integer logits.
`--v3` repeats it with fixed-length chunks after the newest registry
prefix. `python -m reference.prime` searches priming prefixes on the
held-out text in `benchmark/v3/heldout` and `experiments/training.txt`.
Benchmark inputs never enter the search.

A primed chunk is scored after `[0, ...prefix]` with the prefix at
positions 1..P. Decoders compute the prefix KV rows once and reuse them
for every chunk. The match model keeps chunk-relative positions, so it
is fed `[0, ...chunk]` exactly as in R1. `python -m reference.warm`
writes [the vectors](../golden/warm.json) for each primed registry entry.

## R7 long-range layer

`python -m reference.longrange` parses a sample with long repeats into
matches and literal runs. It codes the literal tokens with each primed
registry entry and writes [the vectors](../golden/longrange.json): the
parse, the literal token IDs and the complete version 4 file. The parse
uses integer FNV-1a hashing and byte comparison only. JavaScript must
produce the same matches on every input; `tests/longrange.test.mjs`
checks this against the reference on the benchmark, corpus and folder
archive. The WASM test and the WebGPU check both write and read the
golden files.

## V5

[v5.py](v5.py) computes version 6 payloads from
[the specification](../benchmark/v5/spec.md) without any of the engines'
shortcuts. [header5.py](header5.py) writes the tables and the C header of the
V5 engine, and [nets5](nets5) holds the trained network of each mode.
`python -m unittest tests.reference.test_v5` checks the reference against the
pinned self-tests and the native engine.
