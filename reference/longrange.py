"""R7 long-range layer: long byte matches before the neural coder.

The parse is greedy over a hash chain. A match is at least MIN bytes, may
come from any earlier position (including an overlapping source) and starts
and ends on UTF-8 character boundaries. Each literal run is tokenized on its
own, so no token crosses a run boundary; the runs' tokens form one stream that
is chunked and coded exactly like a version 3 file.

Version 4 file: 53 51 04 | v3 flags | [registry varint] | CRC32 LE |
match count | per match: gap, length - MIN, distance - 1 | v3 token total,
chunk table and payloads.
"""
import hashlib
import json
import zlib

MIN = 24
BUCKETS = 1 << 16
DEPTH = 64
LIMIT = 1 << 27


def bucket(data, i):
    h = 2166136261
    for b in data[i:i + MIN]:
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & (BUCKETS - 1)


def boundary(data, i):
    return i == len(data) or data[i] & 0xC0 != 0x80


def parse(data, minimum=MIN):
    """Return [(gap, length, distance)] and the literal runs."""
    assert minimum >= MIN
    n = len(data)
    head = [-1] * BUCKETS
    prev = [-1] * n

    def insert(i):
        if i + MIN <= n:
            b = bucket(data, i)
            prev[i] = head[b]
            head[b] = i

    matches, runs = [], []
    start = i = 0
    while i + minimum <= n:
        best = distance = 0
        if boundary(data, i):
            j, depth = head[bucket(data, i)], 0
            while j >= 0 and depth < DEPTH:
                depth += 1
                length = 0
                while i + length < n and data[j + length] == data[i + length]:
                    length += 1
                while length and not boundary(data, i + length):
                    length -= 1
                if length > best:
                    best, distance = length, i - j
                j = prev[j]
        if best >= minimum:
            runs.append(data[start:i])
            matches.append((i - start, best, distance))
            for k in range(i, i + best):
                insert(k)
            i = start = i + best
        else:
            insert(i)
            i += 1
    runs.append(data[start:])
    return matches, runs


def apply(literal, matches):
    """Rebuild the input from the joined literal bytes and the matches."""
    out = bytearray()
    at = 0
    for gap, length, distance in matches:
        out += literal[at:at + gap]
        at += gap
        assert 1 <= distance <= len(out) and length >= MIN
        for _ in range(length):
            out.append(out[-distance])
    return bytes(out + literal[at:])


def varint(out, n):
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)


def pack(data, matches, registry, payloads, counts, chunk=128, mixed=False):
    """Version 4 file for a share-profile packet without cut chunks."""
    assert registry < 7 and all(n == chunk for n in counts[:-1])
    out = bytearray([83, 81, 4, registry | (16 if mixed else 0) | ([128, 192, 256, 384].index(chunk) << 5)])
    out += zlib.crc32(data).to_bytes(4, 'little')
    varint(out, len(matches))
    for gap, length, distance in matches:
        varint(out, gap)
        varint(out, length - MIN)
        varint(out, distance - 1)
    varint(out, sum(counts))
    for payload in payloads[:-1]:
        varint(out, len(payload))
    for payload in payloads:
        out += payload
    return bytes(out)


TEXT = ('Harbour log, day 1. The ferry left at seven and the gulls followed it out past the breakwater.\n'
        'Weather: 🌧 rain, wind from the west.\n'
        'Harbour log, day 2. The ferry left at seven and the gulls followed it out past the lighthouse.\n'
        'Weather: 🌧 rain, wind from the west.\n' + '-' * 40 + '\nEnd of log. Ünïcödé ok.\n')


def golden():
    from .prepare import shipped
    from .coder import encode, decode
    from .warm import registry, rows
    from pathlib import Path
    data = TEXT.encode()
    matches, runs = parse(data)
    assert apply(b''.join(runs), matches) == data
    result = dict(text=TEXT, matches=[list(m) for m in matches], runs=[r.hex() for r in runs])
    for entry in registry():
        if not entry['prefix']:
            continue
        mode = entry['mode']
        model, bpe = shipped(mode)
        ids = [t for run in runs for t in bpe.encode(run.decode())]
        assert len(ids) <= 128
        freq = rows(model, entry['prefix'], ids)
        payload = encode(ids, freq)
        assert decode(payload, freq) == ids
        file = pack(data, matches, entry['index'], [payload], [len(ids)])
        result[mode] = dict(registry=entry['index'], ids=ids, file=file.hex(),
                            sha256=hashlib.sha256(file).hexdigest())
    return result


if __name__ == '__main__':
    print(json.dumps(golden(), separators=(',', ':'), ensure_ascii=False))
