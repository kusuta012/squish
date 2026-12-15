# WebGPU verification

After `npm run models`, run `npm run bench:gpu` and open
`.models/gpu/index.html` in Chrome for Testing. It runs both modes and
downloads a JSON report, including errors. Use `SQUISH_BROWSER_REPORTS`
to select the download directory when running `npm run ci:gpu`. The
verification step rebuilds the fixture from source. Its ID covers the
JavaScript including WGSL, the C binaries, manifests, checkpoint data,
tokenizer files and decompressed Python tensors. A byte change invalidates
the report, even a change in the compiler's WASM output. The M4 report
uses Clang/LLD 22.1.8 on macOS. The local pre-receive gate checks both
`npm run ci` and `npm run ci:gpu`. Hosted CPU runners can build the fixture
but need a matching hardware run to attest WebGPU timings.

The fixture compares 1,210 wide-integer cases against BigInt, all saved
residual tensors and the SHA-256 of all seven rows against Python, then
decodes GPU-generated arithmetic data with WASM and vice versa. Two seeded
random prompts per model are compared with sequential WASM rows at every
position, in speculative widths 2 through 16 and a full pass, and among
1, 8, and 32 other streams. A failure stops the benchmark.

D1 varies stream count at identical chunk boundaries. D2 keeps the code
register, bit position, interval endpoints, decoded IDs and KV cache on
the device across steps. Compare two and sixteen steps per submission
at fixed four-stream batching. The smallest group uses two to avoid a
per-token map. The test records one warm-model page for each schedule,
so small differences should be treated as noise. The reported time starts
after tokenization and chunking and includes readback, arithmetic coding
and allocation. Measure an uninterrupted context via
`python -m reference.unchunked` to compute chunking loss. Use 128 as the
initial chunk limit for both modes based on the fastest measured page.
There is no speculative draft in M4, hence null acceptance.

For the extended WASM corpus run `npm run test:corpus`. Pass
`-- --resume` to reuse completed cases for the same source and model hash.

## Speed trials

The M4.5 comparisons are preserved in Git to keep rejected kernels out of
the site. At commit 8ea6df8 run `npm run models`, then `npm run bench:speed`
for the draft, escape, fusion, packed dot, window, int4 and early readback
trials. Commit 36aa6b5 uses the same command for the four-row projection
experiment. For the separate recurrent screen run
`python -m reference.recurrent && node experiments/recurrent.mjs`. The
training story is original. The small readout and limited training data
make this a screening result for this model only.

On the current tree run `npm run bench:gpu && node scripts/chrome.mjs gpu`
for a fresh hardware report. Set SQUISH_CHROME to the Chrome for Testing
executable if it is outside Playwright's cache. Run `npm run bench:threads`
to compare scalar, SIMD and six workers on the full page in an isolated
browser. The shared module uses a single immutable copy of the weights.
Each worker checks its own fingerprint before processing independent chunks.
The private stack grows down from its context base. KV, activations and
coder state occupy the space above that base. When SharedArrayBuffer or
cross-origin isolation is unavailable the independent SIMD module works
without threads. A scalar module is retained for devices without SIMD.

The release kernels reuse four weights across four rows, accumulate each
attention score separately and parallelize integer maxima and sums. For
frequency scaling, Q40 division truncation can lose less than one count.
An exact two-word comparison restores that count before forming differences.
Each stream resets at most every 512 positions. The default limit is 128.
The first visible stream gets a separate two-step submission, followed
by all streams together. The 128-token schedules in the release report
include this latency and its extra submission.

For a GPU comparison across the entire corpus, run `npm run test:corpus`,
then pass the two printed JSON paths (Fast first) to
`node scripts/gpu-corpus.mjs`. The browser compares every compressed byte
with WASM before decoding the scalar streams in batches of up to 2,048
padded positions. The digest covers texts and reference streams in order.

Measure the warm page through the production UI with
`npm run build && node scripts/page-timing.mjs`. Three runs per mode time
the Squish click through the completed visualization and replay through
the CRC badge. Reduced motion skips the extra typing delay. Output is
written to `.models/timing.json`. Headless hardware and interactive tests
can vary with GPU contention, power mode and background load.
