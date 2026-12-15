"""Render results.md: full-file V4 runs of the frozen configuration against shipped V3 and other compressors.

usage: python -m benchmark.v4.results [--files DIR] RESULT_DIR [RESULT_DIR ...]

RESULT_DIR holds positions.py JSONs from `--streams 0 --tables bounded --limit 0` runs (the CDF estimates).
--files DIR copies the measured V4 files from `node scripts/v4-files.mjs` (.models/v4/files) into files.json;
V4 sizes and times then come from files.json, and the estimates stay in the Runs table for comparison.
"""
import json
import sys
from pathlib import Path
from .report import estimate
from .positions import LAYOUT
from .sweep import DIGESTS, RATE

HERE = Path(__file__).parent
MODES = ('fast', 'balanced', 'max')
MINIMUM = {'fast': 128, 'balanced': 1024, 'max': 4096}  # tokens per stream
INPUTS = ('alice29.txt', 'book1', 'wiki-2026.txt', 'fr-2026.txt', 'py315.rst')
SIZES = {'alice29.txt': 152089, 'book1': 768771, 'wiki-2026.txt': 123625, 'fr-2026.txt': 144530, 'py315.rst': 115049}
DOWNLOAD = {'fast': 16766868, 'balanced': 34198720, 'max': 137827576}  # shipped model folders, bytes

# Brotli-11: brotli -q 11 (the same sizes as the shipped page's brotli.wasm on the four files it ran).
BROTLI = {'alice29.txt': 46487, 'book1': 256323, 'wiki-2026.txt': 31959, 'fr-2026.txt': 34236, 'py315.rst': 30955}

# Shipped V3 files: (bytes, decode seconds).
V3 = {
    'alice29.txt': {'fast': (35135, 2.30), 'balanced': (28248, 6.43), 'max': (24933, 23.38)},
    # Fast and Balanced book1 decode from the page's rounded 43 and 15 KB/s.
    'book1': {'fast': (187365, 17.9), 'balanced': (164308, 51.3), 'max': (149907, 187.0)},
}
V3_PAGE = HERE/'v3-page.json'

# Published results on the same files.
OTHERS = {'ts_zip': {'alice29.txt': 21713, 'book1': 137477}, 'Nacrith': {'alice29.txt': 0.918}}

# CPU mixer path: a step reads the neural CDF back (0.3 ms at 8 lanes, 0.6 ms at 32; linear between)
# and runs the WASM mixer and search (about 0.36 microseconds per symbol).
def mixer_ms(lanes):
    return 0.2 + 0.0125*lanes + 0.00036*lanes


def load(sources):
    runs = {}
    for source in sources:
        for f in sorted(Path(source).glob('*.json')):
            r = json.loads(f.read_text())
            if (r.get('limit') != 0 or r.get('tables') != 'bounded' or not r.get('auto') or r['input'] not in SIZES
                    or (r.get('per_stream') or 4096) != MINIMUM[r['mode']]):
                continue
            assert r['sha256'] == DIGESTS[r['input']] and r['rate'] == RATE, f
            assert r.get('ngram') == LAYOUT, f'{f}: measured with another n-gram layout; run benchmark.v4.rescore'
            key = (r['mode'], r['input'])
            if key in runs:
                assert runs[key]['bpb'] == r['bpb'], f'{f} differs from {runs[key]["source"]}'
                continue
            r['source'] = str(f)
            runs[key] = r
    cal = json.loads((HERE/'calibration.json').read_text())
    for r in runs.values():
        t, n = r['tokens'], r['streams']
        counts = [(i+1)*t//n-i*t//n for i in range(n)]
        r['gpu_s'] = estimate(cal, r['mode'], r['window'], n, counts, kv8=r.get('kv8', False), restart=r['restart'])
        r['cpu_s'] = max(counts)*mixer_ms(n)/1000
        r['size'] = r['bytes_cdf']['combined']
    return runs


FILES = HERE/'files.json'
MINIMUM_RUNS = HERE/'minimum.json'


# Real version 5 files: WebGPU encode and decode, each restored exactly.
def measured(source, runs):
    if source:
        rows = [json.loads(f.read_text()) for f in sorted(Path(source).glob('*.json'))]
        rows = [{k: r[k] for k in ('mode', 'file', 'bytes', 'tokens', 'streams', 'fileBytes', 'payloadBytes', 'sha256',
                                   'encodeMs', 'decodeMs', 'restored', 'chrome')} for r in rows if r['file'] in SIZES and 'minimum' not in r]
        FILES.write_text(json.dumps(sorted(rows, key=lambda r: (r['mode'], r['file'])), indent=1)+'\n')
    files = {}
    for r in json.loads(FILES.read_text()) if FILES.exists() else []:
        assert r['restored'] and r['bytes'] == SIZES[r['file']], r
        est = runs.get((r['mode'], r['file']))
        if est:
            # The browser tokenizer and the Python reference must cut the same streams.
            assert (est['tokens'], est['streams']) == (r['tokens'], r['streams']), (r, est['tokens'], est['streams'])
        files[r['mode'], r['file']] = r
    for r in json.loads(MINIMUM_RUNS.read_text()):
        f = files.get(('max', r['file']))
        if r['minimum'] == 4096 and f:
            assert (r['fileBytes'], r['payloadBytes'], r['streams']) == (f['fileBytes'], f['payloadBytes'], f['streams']), r
            f.update(encode25=f['encodeMs'], decode25=f['decodeMs'], encodeMs=r['encodeMs'], decodeMs=r['decodeMs'])
    return files


def v3(name, mode):
    if name in V3:
        return V3[name][mode]
    page = json.loads(V3_PAGE.read_text())
    row = next(r for r in page['results'] if r['key'] == name and r['profile'] == mode)
    assert row['restored']
    return row['compressed'], sorted(row['decodeMs'])[len(row['decodeMs'])//2]/1000


def fmt(n):
    return f'{n:,.0f}'


def secs(s):
    return '—' if s is None else f'{s:,.1f}'


def render(runs, files):
    out = ['# V4 full-file results', '',
           'V4 rows use the frozen configuration in [proposal.md](proposal.md).', '',
           '- **V4 sizes are real version 5 files** written by the V4 WebGPU engine in Chrome '
           f"{next(iter(files.values()))['chrome'] if files else ''} on the M5 (`node scripts/v4-files.mjs`), "
           'header included. Every file decoded back to the same tokens and restored the original bytes '
           '(length and CRC); [files.json](files.json) has their SHA-256.',
           '- **V4 times are measured** on the same runs: the engine\'s encode and decode of the whole file '
           '(`run4`; shader setup included, model download and load excluded). Fast and Balanced are the #25 runs '
           '(one run each). Max uses the #30 attention kernels: its times are the m = 4,096 runs in '
           '[minimum.md](minimum.md) (one decode each), with file and payload lengths matching files.json.',
           '- **Estimates** from the integer CDF (`python -m benchmark.v4.positions --streams 0 --tables bounded '
           '--limit 0`) and the lane calibration are kept in the Runs table beside the measurements.',
           '- **Baselines are measured files:** shipped V3 (128-token chunks, Chrome 156 WebGPU on the M5), '
           '`brotli -q 11`, and the published ts_zip and Nacrith results.', '']
    rows = []
    for name in INPUTS:
        if not all((m, name) in files for m in MODES):
            continue
        rows.append(name)
    out += ['## Size', '',
            '| File | Input | Brotli-11 | V3 Fast | V3 Balanced | V3 Max | ts_zip | V4 Fast | V4 Balanced | V4 Max |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in rows:
        cells = [fmt(SIZES[name]), fmt(BROTLI[name])] + [fmt(v3(name, m)[0]) for m in MODES]
        cells.append(fmt(OTHERS['ts_zip'][name]) if name in OTHERS['ts_zip'] else '—')
        cells += [fmt(files[m, name]['fileBytes']) for m in MODES]
        out.append(f'| {name} | '+' | '.join(cells)+' |')
    ts = [(n, files['balanced', n]['fileBytes']/b-1, files['max', n]['fileBytes']/b-1)
          for n, b in OTHERS['ts_zip'].items() if n in rows]
    if ts:
        out += ['', 'Against ts_zip\'s published sizes, Balanced V4 is within 3% of ts_zip ('
                + ', '.join(f'{100*bal:+.1f}% on {n}' for n, bal, _ in ts)+'), and Max V4 is smaller ('
                + ', '.join(f'{100*mx:+.1f}% on {n}' for n, _, mx in ts)+').']
    out += ['', '## Bits per byte', '',
            '| File | Brotli-11 | V3 Fast | V3 Balanced | V3 Max | ts_zip | Nacrith | V4 Fast | V4 Balanced | V4 Max |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in rows:
        bpb = lambda b: f'{8*b/SIZES[name]:.3f}'
        cells = [bpb(BROTLI[name])] + [bpb(v3(name, m)[0]) for m in MODES]
        cells.append(bpb(OTHERS['ts_zip'][name]) if name in OTHERS['ts_zip'] else '—')
        cells.append(f"{OTHERS['Nacrith'][name]:.3f}" if name in OTHERS['Nacrith'] else '—')
        cells += [bpb(files[m, name]['fileBytes']) for m in MODES]
        out.append(f'| {name} | '+' | '.join(cells)+' |')
    out += ['', '## Decode on the M5 (seconds)', '',
            'Both are measured. S is the V4 stream count from the rule.', '',
            '| File | V3 Fast | V3 Balanced | V3 Max | V4 Fast (S) | V4 Balanced (S) | V4 Max (S) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name in rows:
        cells = [secs(v3(name, m)[1]) for m in MODES]
        for m in MODES:
            f = files[m, name]
            cells.append(f"{f['decodeMs']/1000:,.1f} ({f['streams']})")
        out.append(f'| {name} | '+' | '.join(cells)+' |')
    slow = [files['max', n]['decodeMs']/1000/(runs['max', n]['gpu_s']+runs['max', n]['cpu_s'])
            for n in rows if ('max', n) in runs]
    slow25 = [files['max', n]['decode25']/1000/(runs['max', n]['gpu_s']+runs['max', n]['cpu_s'])
              for n in rows if ('max', n) in runs]
    if slow:
        before = [files['max', n]['decode25']/files['max', n]['decodeMs'] for n in rows]
        out += ['', f'Max decode with the #30 kernels is {min(before):.2f}–{max(before):.2f}× faster than at #25 ('
                + ', '.join(f"{n} {files['max', n]['decode25']/1000:,.1f} → {files['max', n]['decodeMs']/1000:,.1f} s" for n in rows)
                + '), with the same file and payload bytes (#30 also matched the alice29 and book1 files to #25 by '
                'SHA-256). #30 shares each key rotation and int8 KV read across the three query heads of a group. '
                'Max still attends the full 1,024-key window in every layer (Balanced uses a 64-key window in two of '
                'every three layers). '
                + (f'At #25 Max decoded {min(slow25):.1f}–{max(slow25):.1f}× slower than its pre-port estimate, which '
                   f'timed int8 KV as i32; it now takes {min(slow):.2f}–{max(slow):.2f}× the estimate'
                   + (' (faster on every file)' if max(slow) < 1 else '')
                   + '. Fast and Balanced match or beat their estimates (Runs table). ')
                + 
                'Decode is also slower than encode in every mode: a decoder must read back each step\'s symbols before '
                'it can feed them in, while the encoder already knows the block.']
    out += ['', '## Change against shipped V3, same mode', '',
            'Size is the V4 change; decode is V4 time ÷ V3 time (above 1× is slower).', '',
            '| File | Fast size | Balanced size | Max size | Fast decode V4/V3 | Balanced decode V4/V3 | Max decode V4/V3 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name in rows:
        cells = []
        for m in MODES:
            cells.append(f"{100*(files[m, name]['fileBytes']/v3(name, m)[0]-1):+.1f}%")
        for m in MODES:
            t = v3(name, m)[1]
            cells.append(f"{files[m, name]['decodeMs']/1000/t:.2f}×" if t else '—')
        out.append(f'| {name} | '+' | '.join(cells)+' |')
    out += ['', '## Balanced V4 against shipped Max', '',
            f"Balanced downloads {DOWNLOAD['balanced']/1e6:.1f} MB of model against Max's {DOWNLOAD['max']/1e6:.1f} MB "
            f"({DOWNLOAD['max']/DOWNLOAD['balanced']:.1f}× less).", '',
            'Balanced V4 files are smaller than shipped Max files on every input and decode faster on every input: '
            + ', '.join(f"{n} {files['balanced', n]['decodeMs']/1000/v3(n, 'max')[1]:.2f}×" for n in rows)
            + ' of Max\'s decode time.', '',
            '| File | V3 Max bytes | V4 Balanced bytes | Size change | V3 Max decode s | V4 Balanced decode s | Decode V4/V3 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for name in rows:
        b, t = v3(name, 'max')
        f = files['balanced', name]
        d = f['decodeMs']/1000
        out.append(f"| {name} | {fmt(b)} | {fmt(f['fileBytes'])} | {100*(f['fileBytes']/b-1):+.1f}% | {secs(t)} | {d:,.1f} | "
                   + (f'{d/t:.2f}×' if t else '—')+' |')
    out += ['', '## Runs', '',
            'CDF bytes and estimated decode are the pre-port estimates; file bytes, encode and decode are measured.', '',
            '| Mode | File | Tokens | S | Tokens/stream | CDF bytes | File bytes | File − CDF | Est. decode s | Encode s | Decode s | Source |',
            '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name in rows:
        for m in MODES:
            r, f = runs.get((m, name)), files[m, name]
            est = (f"{fmt(r['size'])} | {fmt(f['fileBytes'])} | {f['fileBytes']-r['size']:+,.0f} | {r['gpu_s']+r['cpu_s']:,.1f}"
                   if r else f"— | {fmt(f['fileBytes'])} | — | —")
            src = f"`{Path(r['source']).parent.name}/{Path(r['source']).name}`" if r else '—'
            out.append(f"| {m} | {name} | {fmt(f['tokens'])} | {f['streams']} | {fmt(f['tokens']/f['streams'])} | {est} | "
                       f"{f['encodeMs']/1000:,.1f} | {f['decodeMs']/1000:,.1f} | {src} |")
    return '\n'.join(out)+'\n'


def main():
    args = sys.argv[1:]
    source = None
    if '--files' in args:
        i = args.index('--files')
        source = args[i+1]
        del args[i:i+2]
    runs = load(args)
    files = measured(source, runs)
    (HERE/'results.md').write_text(render(runs, files))
    print(f'{len(runs)} runs -> {HERE/"results.md"}')


if __name__ == '__main__':
    main()
