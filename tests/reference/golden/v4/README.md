# V4 golden traces

These fixtures are the contract between the Python reference and the V4 port: the WGSL kernels (T7, T8), the engine
(T9), the WASM n-gram tables, uploads and bias pass (T10), and their integration (T11). A port is correct when it
reproduces every value here exactly. `benchmark/v4/golden.py` generates them.

    python -m benchmark.v4.golden                 # check everything (the model part needs .models and the inputs)
    python -m benchmark.v4.golden --skip-model    # only the parts that need no weights
    python -m benchmark.v4.golden --dump DIR      # also save the full arrays behind each model digest
    python -m benchmark.v4.golden --update        # only for a deliberate reference change; review the diff

`tests/reference/test_v4_golden.py` checks the weight-free parts on every run. Set `SQUISH_V4_GOLDEN_MODELS=1`
to include the model traces. `.gz` files are compared after decompression.

**Digests.** A digest is the first 16 hex digits of SHA-256 over the little-endian, C-order bytes of the named
arrays, concatenated in order. Activations, logits, KV rows, bias and RoPE tables are hashed as int32 (`<i4`), and
positions, observations, intervals and mixer deltas as int64 (`<i8`).

## Frozen configuration

| | Fast | Balanced | Max |
|---|---|---|---|
| Window W | 1,024 | 1,024 | 1,024 |
| Positions | rolling RoPE, 4 sinks, full restart every 1,020 tokens | rolling RoPE, 4 sinks | rolling RoPE, 4 sinks |
| KV | i32 | int8 | int8 |
| Streams | clamp(⌊T/128⌋, 1, 32) | clamp(⌊T/1024⌋, 1, 48) | clamp(⌊T/4096⌋, 1, 32) |
| N-gram tables | order 0 exact; orders 1–5 bounded, 2^17 slots × 16 ways | same | same |
| Bias rate | 8,192 | 8,192 | 8,192 |

## contract.json (no weights needed)

- **`rule`**: S for given token counts per mode. `split` gives stream lengths for (T, S); stream i covers tokens
  ⌊iT/S⌋ to ⌊(i+1)T/S⌋, so the last streams are the longer ones.
- **`int8`**: the KV quantizer on rows `x[row][head][64]`. For each head, scale = max(1, max |x|),
  level = round_half_even(127x / scale) and readback = round_half_even(level × scale / 127). Attention reads the
  readback. Row 1 has scale 254, so every odd value is an exact tie, and row 2 holds the int32 extremes.
  The cache stores the int8 of the **unrotated** K row; rotation is applied after the readback.
  Rotating first gives different values.
- **`tables`**: BoundedTables at the shipped layout (`benchmark/v4/ngram.py`, `mixer/ngram.h`).
  - `context_hash` lists `[context, hash, slot index, tag]`. The index is the top 17 bits and the tag the low 16.
  - `script` lists updates `[history, token, repeat]` in order on one shared table set. After each group it gives
    the predicted rows `[order, left, count, total]` for some probes, and the raw slots.
  - The four groups are:
    - **tag replacement**: contexts `collision[0]` and `collision[1]` share a slot but not a tag. The newer one
      replaces the slot.
    - **way eviction**: a new token in a full slot replaces the first entry with the smallest count.
    - **halving**: before a count would reach 65,536, every count in the slot is halved, rounding up.
      `before_last` shows the slot just before that step.
    - **all orders**: one update reaches orders 1 to 5.
  - Order 0 is exact and always present once any token has been seen.

## fast.json, balanced.json, max.json

The source is the first 6,601 tokens of `alice29.txt` (from its first 32,768 bytes), split into three lockstep
streams of 2,200, 2,200 and 2,201 tokens. The last step therefore has one live stream. Each stream feeds
`[0, *prefix, *tokens[:-1]]` in blocks of 256 positions, where the prefix is the registry entry's. Fast restarts
every 1,020 tokens and refeeds `[0, *prefix]`. Balanced and Max pass position 2,048, where the rotation base moves
from 0 to 1,024.

### `model` (needs weights)

- **`ids`**: digest of the token IDs.
- **`rope`**: digests of the cos and sin tables (2W rows, Q16) for positions relative to the base.
- **`layers[s][l]`**: digest of layer l's output rows over every position stream s feeds, in feed order.
- **`logits[s]`**: the same for the unbiased logits.
- **`kv_rebase`**: stream 0's cache right after the block at position 2,048, the first block on the new base.
  `layers` holds one digest per layer over (K, V, positions). `positions` is the row count (W − 1: the 4 sinks plus
  the newest 1,019 rows), and `first`/`last` are the positions held. Rows are stored as read back, unrotated.
- **`kv_end`**: each stream's cache after its last token.
- **`bias`**: the lockstep adaptive bias.
  - `chain`: digest over the bias vector after every lockstep call.
  - `final`: digest of the final vector.
  - All streams share one bias. At each step every live stream predicts from the bias as it stood after the
    previous step. Updates then apply in stream order 0..S−1.
- **`obs[s]`**: digest of the observation rows `[token, x, y, z, p, q, r]`, where `[x, x+y)` of total z is the
  unbiased interval and `[p, p+q)` of total r the biased one. `<mode>.obs.gz` stores these rows as `<i8`, so the
  mixer can be checked without weights.

### `mixer` (from `<mode>.obs.gz`, no weights)

This replays the combined path: the biased interval scaled to mass = 2^24 − vocab, mixed with the n-gram rows by
the shared mixer.
- **Lockstep order.** Tables, order 0 and mixer state are shared. Every live stream predicts from the state after
  the previous step. Then, in stream order, each stream applies its mixer deltas, updates the tables, and appends its
  token to its own 5-token history.
- **`intervals[s]`**: digest of the coded intervals `[a + token, b + token + 1)` on 2^24.
- **`deltas`**: digest of every mixer delta `[row, slot, delta]` in application order.
- **`state`**: the final 6 × 5 mixer scores.
- **`upload`**: the CPU sends, per lane per step, the hit slots of orders 1–5 for the lane's contexts.
  - `digest` covers that content in stream order, serialized as u16: the number of orders, then per order the
    order, n, and n × (token, count).
  - The GPU layout may differ; the content may not.
  - `widest_step_bytes` is the largest step under that serialization.
- **`payloads[s]`**: each stream coded with the reference arithmetic coder (`reference/coder.py`): length, digest
  and the first 16 bytes.
- **`explicit`**: the first 8 steps in full, for every stream. Each lists the token, the biased interval on mass,
  the upload, the rows, the deltas and the coded interval.
