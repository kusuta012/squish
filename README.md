# Squish

Squish compresses text with small language models that run in the browser.
A model predicts each next token, and a range coder spends bits only on what
the model did not expect. This repository holds the engine and the `.sq` file
format; the website's interface is not included.

- Live demo: https://squish.h4wk0.net
- [How it works](https://squish.h4wk0.net/how-it-works/)
- [File format](FORMAT.md)

![File size of wiki-2026.txt: original 123,625 bytes, Brotli-11 31,959 bytes, Squish Max V4 12,383 bytes](docs/og.png)

## Results

Compressed size in bytes; smaller is better. Squish columns are V4 files
written by the WebGPU engine and restored exactly. The ts_zip and Nacrith
columns are published results, not run by us; a dash means no published
figure.

| File | Original | gzip -9 | Brotli-11 | ts_zip (reported) | Nacrith (reported) | Squish Fast | Squish Balanced | Squish Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| wiki-2026.txt | 123,625 | 39,150 | 31,959 | — | — | 18,745 | 15,518 | 12,383 |
| fr-2026.txt | 144,530 | 43,065 | 34,236 | — | — | 21,293 | 18,053 | 14,421 |
| py315.rst | 115,049 | 37,220 | 30,955 | — | — | 19,617 | 15,688 | 12,521 |
| uk-gov-2025.txt | 333,794 | 91,543 | 68,681 | 40,237 | 30,171 | 42,075 | 35,233 | 28,735 |
| alice29.txt | 152,089 | 54,194 | 46,487 | 21,713 | 17,458 | 28,064 | 22,284 | 18,015 |
| book1 | 768,771 | 312,504 | 256,323 | 137,477 | — | 165,317 | 140,910 | 124,794 |

wiki-2026.txt is Wikipedia text from 2026, fr-2026.txt a Federal Register
document, py315.rst the CPython "What's New in Python 3.15" page and
uk-gov-2025.txt the English Indices of Deprivation 2025 technical report.
alice29.txt and book1 are from the Canterbury and Calgary corpora.

## How it works

```
text -> tokenizer -> model -> integer mixer -> range coder -> bits
```

The tokenizer splits the text into tokens. For each token the model gives a
probability for every possible next token, and the mixer combines those with
n-gram statistics into one integer distribution. The range coder writes the
actual token using that distribution, so likely tokens cost a fraction of a
bit. Decompression runs the same steps and must rebuild exactly the same
distributions, so every step uses integer arithmetic: floating point can
round differently on different hardware, and one differing probability would
corrupt the rest of the file. WebGPU, WASM and the Python reference produce
identical files. Tests on an Apple M5 (Chrome and Safari), an NVIDIA T4 and
a Samsung Galaxy A35 (Exynos 1380) produced bit-identical compressed files.

## Quick start

```sh
npm ci
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
npm run models
npm run example
```

`npm run models` needs Python, Clang and LLD; see Requirements.

## Requirements

- Node 24 or later
- Python 3.13 with NumPy (`requirements.txt`)
- Clang with the wasm32 target, and LLD. Set `WASM_CC` if your `clang` is not
  the one to use. The published engines were built with LLVM 22; other
  versions produce working but not byte-identical WASM.
- Chrome or Chromium for the WebGPU checks (found through `playwright-core`,
  or set `SQUISH_CHROME` to the executable)

## Build

```sh
npm ci
python -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
npm run models
```

`npm run models` downloads the three checkpoints from Hugging Face at pinned
revisions, checks their SHA-256 digests, converts them to the integer
format, verifies every golden and builds the WASM engines and `brotli.wasm`.
The results go to `.models/` and `public/models/`, which are not committed.

## Tests

```sh
npm test                                     # Node tests (WASM backend)
python -m unittest discover -s tests/reference   # Python reference tests
npm run typecheck
```

`npm run test:reference` runs the full reference suite: it rebuilds the
models, runs the Python tests and the reference benchmarks.

The V4 golden traces take a few more steps:

```sh
npm run models:v4
mkdir -p .models/v4/input && cp benchmark/samples/alice29.txt .models/v4/input/
SQUISH_V4_GOLDEN=1 npm test                  # V4 goldens on the WASM engine (minutes)
npm run test:gpu                             # V4 goldens on WebGPU in Chrome
python -m benchmark.v4.golden                # check the V4 fixtures in Python
```

`tests/reference/test_v4_shared.py` also compares against native kernels when
they exist:
`clang -O3 -shared -fPIC benchmark/v4/kernels.c -o .models/v4/kernels.so`
(`-dynamiclib` and `kernels.dylib` on macOS).

## Example

After `npm run models`:

```sh
npm run example                              # Node, WASM: compress, restore and compare
node example/roundtrip.mjs max path/to/file.txt
npm run example:web                          # http://localhost:5173/
```

The web page uses WebGPU when the browser has it and passes the self-test,
and WASM otherwise. Add `?backend=wasm` to force WASM.

## Limitations

- Each mode downloads its model the first time: Fast 16.8 MB, Balanced
  34.2 MB, Max 137.8 MB.
- Decompression is far slower than gzip or Brotli. On the Apple M5, the V4
  file of wiki-2026.txt decodes in 3.3 s with Fast, 10.7 s with Balanced and
  74.9 s with Max.
- V4 files (format version 5) need WebGPU. V3 files also decode on WASM.
- Phones are slower. On a Galaxy A35, opening a 3,000-byte story compressed
  with Balanced V4 took 23–26 s.

## Models

The weights are not in this repository. `npm run models` fetches them from
Hugging Face:

| Mode | Model | Licence |
| --- | --- | --- |
| Fast | [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) by EleutherAI | Apache-2.0 |
| Balanced | [Ettin-decoder-32M](https://huggingface.co/jhu-clsp/ettin-decoder-32m) by Johns Hopkins University CLSP | MIT |
| Max | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) by Hugging Face | Apache-2.0 |

`MODELS.txt` lists the pinned revisions, the changes Squish makes to each
model and the MIT licence text for Ettin. Anyone who redistributes the
converted models must keep those credits and licences.

## Licence

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

One sample file, `benchmark/samples/wiki-2026.txt`, is Wikipedia text under
CC BY-SA 4.0; see [benchmark/samples/README.txt](benchmark/samples/README.txt).

## Repository layout

| Path | What it is |
| --- | --- |
| `FORMAT.md` | The `.sq` file format and text links |
| `src/container.ts`, `src/codec.ts`, `src/codec4.ts`, `src/selector.ts`, `src/longrange.ts`, `src/links.ts` | File format, V3 and V5 layouts, candidate selection, long-range matches, link encoding |
| `src/coder.ts`, `wasm/coder.h` | Range coder |
| `src/bpe.ts` | Tokenizer |
| `src/gpu/` | WGSL shaders and the TypeScript that drives WebGPU |
| `wasm/`, `benchmark/v4/mixer/` | C engine compiled to freestanding WASM: model, n-gram tables and integer mixer |
| `src/wasm.ts`, `src/local.ts`, `src/pool.ts`, `src/stream.worker.ts` | WASM backend, including worker threads |
| `src/runtime.ts`, `src/cache.ts`, `src/v4.ts`, `src/registry.ts` | Model loading, backend selection and self-tests |
| `reference/`, `benchmark/v4/*.py` | Python integer reference (V3 and V4) |
| `golden/`, `tests/reference/golden/` | Frozen fingerprints, tables and traces that every backend must match |
| `tests/` | Node tests and Python reference tests |
| `example/` | A minimal Node script and web page |
