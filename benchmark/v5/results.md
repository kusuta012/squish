# V5 results

The configuration is the one in [spec.md](spec.md). V4 is the engine of version 5 files.

- **Sizes are complete files**, header included, written by the WebGPU engine and read back
  (`node scripts/v5-files.mjs`). Every file restored its text. [files.json](files.json) has the SHA-256 of each.
- **Times are the engine's**, on an Apple M5, in headless Chrome 161.0.8219.4 on Metal. They include shader
  setup and leave out the tokenizer, the page and loading the model. The machine was in use, so most files ran two or
  three times and the tables keep the fastest run. Short texts were decoded three times per run, and the median counts.
- **V4 times** are the faster of a run in the same session and an [earlier one](../v4/files.json) in Chrome 156. The two
  are within 14% of each other, and most within 6%.
- iod2025.txt is the file called uk-gov-2025.txt in the [README](../../README.md).
- None of these texts was used to train the network.

`python -m benchmark.v5.report` prints the tables.

## Whole files

Bytes:

| File | Input | V4 Fast | V5 Fast | V4 Balanced | V5 Balanced | V4 Max | V5 Max | Fast change | Balanced change | Max change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alice29.txt | 152,089 | 28,064 | 27,081 | 22,284 | 21,278 | 18,015 | 17,872 | -3.5% | -4.5% | -0.8% |
| book1 | 768,771 | 165,317 | 162,614 | 140,910 | 139,015 | 124,794 | 123,449 | -1.6% | -1.3% | -1.1% |
| wiki-2026.txt | 123,625 | 18,745 | 17,956 | 15,518 | 14,613 | 12,383 | 12,194 | -4.2% | -5.8% | -1.5% |
| fr-2026.txt | 144,530 | 21,293 | 20,336 | 18,053 | 16,824 | 14,421 | 14,172 | -4.5% | -6.8% | -1.7% |
| py315.rst | 115,049 | 19,617 | 18,544 | 15,688 | 14,597 | 12,521 | 12,324 | -5.5% | -7.0% | -1.6% |
| iod2025.txt | 333,794 | 42,075 | 39,810 | 35,233 | 33,038 | 28,735 | 27,563 | -5.4% | -6.2% | -4.1% |

Seconds, and V5 decoding time against V4:

| File | Fast V5 encode | Fast V4 decode | Fast V5 decode (lanes) | Fast change | Balanced V5 encode | Balanced V4 decode | Balanced V5 decode (lanes) | Balanced change | Max V5 encode | Max V4 decode | Max V5 decode (lanes) | Max change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alice29.txt | 1.40 | 4.82 | 2.36 (32) | 0.49× | 4.14 | 12.8 | 6.03 (16) | 0.47× | 25.9 | 86.0 | 31.4 (16) | 0.36× |
| book1 | 9.95 | 24.6 | 16.4 (32) | 0.67× | 26.0 | 89.8 | 37.9 (16) | 0.42× | 135.3 | 344.7 | 160.3 (16) | 0.47× |
| wiki-2026.txt | 1.26 | 3.33 | 1.84 (30) | 0.55× | 4.34 | 10.7 | 5.38 (16) | 0.50× | 18.8 | 74.9 | 23.7 (15) | 0.32× |
| fr-2026.txt | 1.48 | 4.11 | 2.00 (32) | 0.49× | 4.88 | 12.8 | 6.07 (16) | 0.47× | 22.2 | 80.7 | 27.9 (16) | 0.35× |
| py315.rst | 1.57 | 4.17 | 2.13 (32) | 0.51× | 4.75 | 13.0 | 6.29 (16) | 0.48× | 24.1 | 69.9 | 29.5 (16) | 0.42× |
| iod2025.txt | 3.44 | 11.7 | 5.32 (32) | 0.45× | 11.0 | 33.3 | 14.2 (16) | 0.43× | 49.9 | 149.9 | 59.2 (16) | 0.39× |

Every file is smaller in every mode, by 0.8% to 7.0%, and decodes in 0.32 to 0.67 of the time. The size gain is
smallest on book1 and in Max.

## Short texts

story is [The Island](../island.txt), wiki-10k the first 10,240 bytes of wiki-2026.txt, and so on. Bytes:

| File | Input | V4 Fast | V5 Fast | V4 Balanced | V5 Balanced | V4 Max | V5 Max | Fast change | Balanced change | Max change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| story-500.txt | 500 | 87 | 86 | 78 | 76 | 69 | 67 | -1.1% | -2.6% | -2.9% |
| story.txt | 3,000 | 470 | 452 | 372 | 367 | 309 | 305 | -3.8% | -1.3% | -1.3% |
| wiki-10k.txt | 10,240 | 1,639 | 1,513 | 1,194 | 1,190 | 914 | 957 | -7.7% | -0.3% | +4.7% |
| py-10k.txt | 10,240 | 2,061 | 1,867 | 1,407 | 1,425 | 1,131 | 1,157 | -9.4% | +1.3% | +2.3% |
| wiki-30k.txt | 30,720 | 4,987 | 4,635 | 3,779 | 3,723 | 2,930 | 2,989 | -7.1% | -1.5% | +2.0% |
| py-30k.txt | 30,720 | 5,874 | 5,432 | 4,277 | 4,165 | 3,352 | 3,414 | -7.5% | -2.6% | +1.8% |

Seconds:

| File | Fast V5 encode | Fast V4 decode | Fast V5 decode (lanes) | Fast change | Balanced V5 encode | Balanced V4 decode | Balanced V5 decode (lanes) | Balanced change | Max V5 encode | Max V4 decode | Max V5 decode (lanes) | Max change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| story-500.txt | 0.03 | 0.13 | 0.05 (1) | 0.37× | 0.04 | 0.26 | 0.09 (1) | 0.36× | 0.08 | 0.89 | 0.31 (1) | 0.35× |
| story.txt | 0.06 | 0.21 | 0.15 (2) | 0.72× | 0.22 | 1.95 | 0.58 (1) | 0.30× | 0.50 | 6.05 | 2.09 (1) | 0.34× |
| wiki-10k.txt | 0.09 | 0.27 | 0.22 (6) | 0.83× | 0.40 | 3.52 | 0.87 (3) | 0.25× | 1.38 | 22.3 | 3.37 (3) | 0.15× |
| py-10k.txt | 0.11 | 0.31 | 0.25 (7) | 0.81× | 0.47 | 4.67 | 0.91 (4) | 0.19× | 1.86 | 27.2 | 4.04 (3) | 0.15× |
| wiki-30k.txt | 0.24 | 0.61 | 0.46 (13) | 0.75× | 1.00 | 4.66 | 1.33 (8) | 0.29× | 4.12 | 75.1 | 6.86 (6) | 0.09× |
| py-30k.txt | 0.30 | 0.76 | 0.60 (14) | 0.79× | 1.41 | 4.34 | 2.05 (9) | 0.47× | 4.54 | 52.8 | 7.03 (7) | 0.13× |

Every text decodes faster than in V4: in 0.37 to 0.83 of the time in Fast, 0.19 to 0.47 in Balanced and 0.09 to 0.35 in
Max. Fast files are 1.1% to 9.4% smaller. Balanced and Max files of 10 to 30 KB are between 2.6% smaller and 4.7% larger,
which is what their lanes cost. In a single lane wiki-10k.txt would take 1,140 bytes in Balanced and 902 in Max, but also
1.92 and 7.49 s to decode.

Links of the 3,000-byte story, in characters from the `#` on:

| | V4 | V5 |
|---|---:|---:|
| Fast | 625 | 601 |
| Balanced | 494 | 488 |
| Max | 410 | 405 |

## Against version 3 on WebGPU

V5 size and decoding time relative to version 3, measured earlier in Chrome 156:

| File | Fast size | Fast decode | Balanced size | Balanced decode | Max size | Max decode |
|---|---:|---:|---:|---:|---:|---:|
| alice29.txt | -22.9% | 1.03× | -24.7% | 0.94× | -28.3% | 1.34× |
| book1 | -13.2% | 0.92× | -15.4% | 0.74× | -17.6% | 0.86× |
| wiki-2026.txt | -26.9% | 0.92× | -28.9% | 0.73× | -31.0% | 0.88× |
| fr-2026.txt | -30.7% | 0.87× | -34.5% | 0.79× | -38.5% | 0.89× |
| py315.rst | -32.0% | 1.07× | -37.1% | 1.10× | -41.9% | 1.07× |

On WebGPU a long V5 text decodes about as fast as a version 3 one. A short one takes longer in Balanced and Max: version 3
decodes 128-token chunks in parallel, so the story takes 0.14, 0.35 and 1.35 s in Fast, Balanced and Max, against 0.15,
0.58 and 2.09 s in V5.

## Opening a link

Seconds from following a link to the verified text, in the website with the model cached. The texts are excerpts of
Evelyn Waugh's *Vile Bodies* (Project Gutenberg 77900). Each number is the fastest of at least three visits. The
largest one was timed only as a V5 link on WebGPU.

| Mode | Bytes | V5 | Version 3 | V5, no WebGPU | Version 3, no WebGPU |
|---|---:|---:|---:|---:|---:|
| fast | 3,080 | 0.32 | 0.30 | 0.49 | 0.31 |
| fast | 10,024 | 0.39 | 0.32 | 0.72 | 0.66 |
| fast | 30,820 | 0.65 | — | — | — |
| balanced | 3,080 | 0.83 | 0.52 | 1.49 | 0.56 |
| balanced | 10,024 | 0.91 | 0.65 | 1.68 | 1.57 |
| balanced | 30,820 | 1.49 | — | — | — |
| max | 3,080 | 2.50 | 1.62 | 4.40 | 2.62 |
| max | 10,024 | 3.30 | 2.43 | 7.03 | 7.46 |
| max | 30,820 | 5.32 | — | — | — |

## On the CPU

Without WebGPU the WASM engine runs on up to six threads, which share the lanes of a step. A file with one lane uses one
of them. Seconds, on the M5 with six:

| Mode | File | Tokens | Lanes | CPU encode | CPU decode | ms per token | against WebGPU |
|---|---:|---:|---:|---:|---:|---:|---:|
| fast | story-500.txt | 113 | 1 | 0.09 | 0.08 | 0.74 | 1.8× |
| fast | story.txt | 702 | 2 | 0.34 | 0.44 | 0.63 | 2.9× |
| fast | wiki-10k.txt | 2,187 | 6 | 0.86 | 0.98 | 0.45 | 4.4× |
| fast | wiki-30k.txt | 6,722 | 13 | 2.49 | 2.48 | 0.37 | 5.4× |
| fast | alice29.txt | 42,173 | 32 | 17.2 | 17.1 | 0.41 | 7.2× |
| balanced | story-500.txt | 113 | 1 | 0.16 | 0.15 | 1.36 | 1.7× |
| balanced | story.txt | 702 | 1 | 1.09 | 1.09 | 1.55 | 1.9× |
| balanced | wiki-10k.txt | 2,187 | 3 | 2.41 | 2.38 | 1.09 | 2.7× |
| balanced | wiki-30k.txt | 6,722 | 8 | 6.42 | 6.43 | 0.96 | 4.8× |
| balanced | alice29.txt | 42,173 | 16 | 47.3 | 48.2 | 1.14 | 8.0× |
| max | story-500.txt | 113 | 1 | 0.52 | 0.51 | 4.48 | 1.6× |
| max | story.txt | 701 | 1 | 4.09 | 4.04 | 5.76 | 1.9× |
| max | wiki-10k.txt | 2,288 | 3 | 8.28 | 8.40 | 3.67 | 2.5× |

Files are identical to those of the GPU. Max files over 10 KB were not timed; at 3.7 ms per token, alice29.txt would take
about two and a half minutes.
