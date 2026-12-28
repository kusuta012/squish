# Squish file format

## Text links

The fragment starts with # and a one-character tag, then the remaining
file bytes as unpadded URL-safe Base64. Restore the bytes below before
parsing the .sq file. Checksums and all variable fields stay intact.

| Tag | Implied bytes in hex |
| --- | --- |
| s | 53 51 02 00 |
| d | 53 51 02 01 |
| b | 53 51 02 04 |
| 3 | 53 51 03 |
| 4 | 53 51 04 |
| 5 | 53 51 05 |
| f | 53 51 62 |
| n | 53 51 64 |
| m | 53 51 63 |

Older links start with #U and encode the entire .sq file in Base64url.
QR codes encode the ASCII URL as a Byte segment at error correction level
M. Version 40 holds up to 2,331 URL bytes, including the site and tag.

## Benchmark links

On /benchmark/, #k. precedes a random 96-bit ID (16 Base64url characters).
The Pages Function accepts a JSON report via POST /api/benchmarks and
serves the validated fields via GET /api/benchmarks/<id>.

Self-contained links use #r2. followed by a Base64url payload, a dot and
eight lowercase hexadecimal CRC32 digits. Integers use unsigned LEB128.
Four length-prefixed UTF-8 strings hold build, browser, device and UTC day.
Next come the run count and each run's flags and setup time. Bits 0–1
encode Fast, Balanced or Max (0–2), bits 2–3 encode WebGPU, WASM or WASM
workers (0–2), and bit 4 records a cache hit. For each of the three fixed
inputs in order, store file, gzip and Brotli sizes followed by three encode
and three decode times. All times use hundredths of a millisecond. Legacy
#r1. payloads contain JSON. The CRC detects damage, with no authentication.

## Version 3 model files

Model output now uses version 3. Stored and DEFLATE files keep the
version 2 layout below, which is already minimal. A v3 file has these fields.

| Field | Encoding |
| --- | --- |
| Magic and version | `53 51 03` |
| Flags | One byte. Bits 0–2 registry index (7 means 7 plus a varint that follows). Bit 3 cut chunks. Bit 4 R1 match mixer. Bits 5–6 chunk length L of 128, 192, 256 or 384 tokens. Bit 7 receiver profile: 0 `share` (phones possible), 1 `desktop`. |
| Checksum | IEEE CRC-32 of the original UTF-8, little-endian |
| Tokens | Unsigned varint total, at least 1 |
| Chunk table | For each chunk except the last: with cut chunks a varint shortfall L − count, then a varint byte length (1–2048) |
| Streams | All chunks in order. The last one runs to the end of the file (1–2048 bytes). |

Without cut chunks every chunk except the last has exactly L tokens.
The decoder reads table entries while more than L tokens remain. The
last chunk takes the remainder, between 1 and L. The encoder cuts a
chunk short only while more than L tokens remain after it. Fast and
Balanced use full chunks. Max cuts at paragraph or sentence ends, as v2 did, unless
the text contains a 32-token repeat. Full chunks keep repeats in one
context. Both choices were measured on the V3 benchmark.
The [registry](golden/registry.json) is frozen and append-only. An entry
pins the model ID, full model and tokenizer SHA-256 and the priming
prefix. Each chunk is coded after `[0, ...prefix]` (R2). The match model
still starts empty at chunk position zero and never sees the prefix.
Entries 0 and 1 are Fast and Max without a prefix. Entries 2 and 3 add
the R2 prefixes. Entry 4 is Balanced (Ettin-32M) after `"\n"`, and
Balanced exists only in version 3 and 4 files. An unknown index
fails with a request to update Squish. There is no original length
field. The CRC verifies the result, and every chunk has at least one byte,
so a file of n bytes can declare at most n chunks.

The encoder ends every arithmetic stream on the midpoint of its final
interval. It writes one 1 bit, or none when zero lies inside the
interval, and then drops trailing zero bytes while keeping at least one
byte. Decoders already extend streams with zeros, so v1 and v2 decoders
also read these shorter streams.

## Version 4 long-range files

Version 4 (R7) is version 3 with a match table after the checksum. The
encoder writes it only when the input has long repeats and the file is
smaller than the version 3 file of the same text.

| Field | Encoding |
| --- | --- |
| Magic and version | `53 51 04` |
| Flags, registry | As in version 3 |
| Checksum | IEEE CRC-32 of the original UTF-8, little-endian |
| Matches | Varint count M ≥ 1, then per match three varints: literal bytes before it (gap), length − 24, distance − 1 |
| Tokens, chunk table, streams | As in version 3, for the literal bytes only |

The output is rebuilt in order. Copy `gap` literal bytes, then copy
`length` bytes starting `distance` bytes back. The source may overlap
the copy, so a distance of 1 repeats one byte. After the last match the
remaining literal bytes follow. Every distance must reach only bytes
already written, and the positions implied by the table may not pass
2^27 bytes. Decoders check both before decoding any tokens.

The literal bytes are the input with every match removed. The encoder
tokenizes each literal run on its own, so a token never crosses a match.
Decoders reject a token that ends past a match position. Literal tokens
are chunked, primed and coded exactly as in version 3. Chunks still
decode in parallel, and matches are applied as their literal bytes
arrive.

The parse is greedy. It hashes the next 24 bytes with FNV-1a into 2^16
chains, tries the 64 most recent positions in that chain, and takes the
longest match, preferring the nearest source on ties. A match starts and
ends on UTF-8 character boundaries. Only the decoder rules above are
normative. [reference/longrange.py](reference/longrange.py) and
[golden/longrange.json](golden/longrange.json) pin the encoder's output.

## Version 5 V4 files

Version 5 files use the frozen V4 model configuration: a 1,024-position window with rolling
RoPE and four sinks, int8 KV on Balanced and Max, bounded order 1–5
n-gram tables, a sparse mixer and an adaptive bias, all shared in lockstep
across the streams of one file. The configuration is implied by the
version and the model. Any change to it needs a new version.

| Field | Encoding |
| --- | --- |
| Magic and version | `53 51 05` |
| Flags | One byte. Bits 0–2 registry index (7 means 7 plus a varint that follows). Bits 3–7 are reserved and must be zero. |
| Checksum | IEEE CRC-32 of the original UTF-8, little-endian |
| Tokens | Unsigned varint total T, 1 to 2^28 |
| Stream sizes | For each stream except the last, a varint byte length of at least 1 |
| Streams | All streams in order. The last one runs to the end of the file (at least 1 byte). |

The token sequence is the tokenization of the whole text, split into
S = clamp(⌊T/m⌋, 1, cap) contiguous streams, with m = 128, 1,024 and
4,096 and cap = 32, 48 and 32 for Fast, Balanced and Max. Stream s
holds tokens ⌊sT/S⌋ to ⌊(s+1)T/S⌋ − 1. Each stream starts after
`[0, ...prefix]` from its registry entry. Fast restarts the neural
context every 1,020 tokens. Streams are coded one token per step in
lockstep, and all streams update the shared tables after every step,
so streams decode together, not independently. Arithmetic coding and
stream termination are as in version 3. A stream with no remaining tokens at a
step is skipped. Matches (version 4) are not available in version 5.
[tests/reference/golden/v4](tests/reference/golden/v4/README.md) pins
the model traces and the payloads.

Version 5 opens only on WebGPU, after a V4 self-test pinned in
[golden/v4.json](golden/v4.json). A receiver without V4 is told whether
WebGPU is missing or failed the self-test. Squish no longer writes
version 5. Version 6 replaced it.

## Version 6 V5 files

Version 6 files use the V5 model configuration defined in
[benchmark/v5/spec.md](benchmark/v5/spec.md). The version and the model
imply it, and any change to it needs a new version.

| Field | Encoding |
| --- | --- |
| Magic | `53 51` |
| Version and model | One byte, `0x60` plus the registry index. `0x67` means index 7 plus a varint that follows. `0x68` to `0x6f` are reserved. |
| Checksum | IEEE CRC-32 of the original UTF-8, little-endian |
| Tokens | Unsigned varint total T, 1 to 2^28 |
| Payload | One arithmetic stream to the end of the file, at least 1 byte |

The token sequence is the tokenization of the whole text, split into
S = clamp(⌊(√T − 16)/d⌋, 1, cap) contiguous lanes, with d = 5, 8 and 10
and cap = 32, 16 and 16 for Fast, Balanced and Max. Lane s holds
tokens ⌊sT/S⌋ to ⌊(s+1)T/S⌋ − 1 and starts after `[0, ...prefix]` from
its registry entry. In every step each lane with tokens left codes one,
in lane order, all into the same stream. The stream ends as in version 3.
Decoders encode the tokens again and reject a file whose payload differs,
so each text has exactly one valid file per model. A file with more than
2,048 · (payload bytes + 64) tokens is invalid too: no token costs less
than 1/1,900 byte, and a small file must not claim hours of decoding.

Fast, Balanced and Max links use the tags f, n and m, which drop the
three leading bytes. A short text therefore spends five bytes on its
header.

Version 6 opens on WebGPU, or on the CPU where WebGPU is missing or fails
the self-test pinned in [golden/v5.json](golden/v5.json). The encoder writes it only
when it is strictly smaller than the version 3 or 4 file and the plain
methods below. Ties keep the older version, which more receivers can open.

## Version 2

New files start with the bytes `53 51 02` followed by one method byte.
All CRCs cover the **original UTF-8 bytes** and use IEEE CRC-32 in
little-endian order. All counts and lengths use minimal unsigned LEB128
with a maximum of 32 bits.

| Method byte | Method | Remaining fields in order |
| --- | --- | --- |
| 00 | Stored | CRC, original bytes to EOF |
| 01 | Raw DEFLATE | Original byte length, CRC, one raw DEFLATE stream to EOF |
| 02 | Fast | 8-byte model ID, original byte length, CRC, chunks to EOF |
| 03 | Max | Same fields as Fast with the Max model ID |
| 04 | Brotli (R8) | Original byte length (1 to 2^27), CRC, one Brotli stream to EOF |

Each model chunk contains a token count, byte length and exactly that
many arithmetic-coded bytes. The token count is 1–512 and the encoded
length is 1–2048. Chunk boundaries, model IDs, probabilities and
arithmetic coding are unchanged. Reject unknown methods, mismatched
model IDs, malformed lengths, invalid UTF-8 and checksum failures.

The encoder compares **total file sizes**. A tie favors stored text,
then DEFLATE, then the model. Stored needs only eight header bytes
because its payload length follows from the file size. DEFLATE needs
9–13 header bytes. The encoder tries CompressionStream with deflate-raw
and also extracts the raw stream from the browser's gzip result. It
can use the latter even if the browser lacks raw stream support.
The gzip wrapper occupies at least 18 bytes, so this candidate alone
is at least five bytes smaller than that gzip file. Choosing the minimum
also caps growth at eight bytes above the input. The bounds apply to
new binary files before Base64 or QR encoding.

Brotli files come from Brotli 1.2.1 at quality 11 with a 22-bit window,
compiled to WebAssembly from pinned source. The output is byte-identical
to native Brotli-11. A file is never larger than Brotli-11 plus its
header of 9–12 bytes. Brotli replaces DEFLATE only when it is strictly
smaller, because older versions of Squish cannot open method 04. The
decoder allocates the declared length and fails on any longer output.

For DEFLATE, the decoder reconstructs the gzip wrapper using the
declared length and CRC and streams through DecompressionStream.
Output beyond the declared size stops the reader. Both non-model
methods verify bytes without loading model files.

## Version 1 compatibility

Existing v1 links and files use the following layout. Opening and
re-sharing one preserves its bytes. Editing and compressing creates v2.

| Field | Encoding |
| --- | --- |
| Magic | 53 51 hex |
| Version | 01 hex |
| Model | First 8 SHA-256 digest bytes of model.bin (including tables) followed in the hash input by tokenizer.json |
| Flags | 00 Fast or 01 Max. Other bits are reserved and rejected. |
| Original length | Unsigned varint, UTF-8 bytes |
| Chunk count | Unsigned varint |
| Token counts | One unsigned varint per chunk, in order, from 1 to 512 |
| Checksum | IEEE CRC-32 of original UTF-8, little-endian |
| Streams | In chunk order, each unsigned varint byte length immediately followed by that many coded bytes |

Varints are minimal unsigned LEB128 up to 32 bits. The empty string has no
chunks and a zero CRC. Extra bytes after the last stream are invalid. Version
and model mismatches fail before any inference. The CRC detects accidental
changes to recovered bytes. It does not authenticate a message or protect
its contents. A change to unused arithmetic termination bits need not alter
the message or checksum.

At each chunk, reset the KV cache and start prediction with ID zero at
position zero. The current encoder targets 128 tokens, preferring paragraph
then sentence boundaries near the end. The decoder follows the stored counts
without re-tokenizing. Probability mass totals 16,777,216, in token ID
order. Arithmetic intervals include both endpoints. Stream bits are
most significant first with zero extension. See [the exact coder](src/coder.ts)
and [the integer model](reference/README.md).

Join token IDs across chunk boundaries before final UTF-8 validation.
SmolLM2 may use a two-token escape for an otherwise unavailable raw byte.
Preserve BOM, combining characters and line endings. Verification requires
all chunks, a successful UTF-8 decode, the expected byte length and the
expected CRC.

[Layout tests](tests/share.test.mjs) pin byte order and varints.
[Hybrid tests](tests/hybrid.test.mjs) decode links captured from the
previous build, check both size ceilings and exercise malformed inputs. Run `node scripts/sharing.mjs` after a production build
to scan both downloaded QR images, open the URLs in fresh browser profiles,
check file import and reject bad checksums and model IDs.
