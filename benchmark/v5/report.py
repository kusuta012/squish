import json
from pathlib import Path

RUNS, OUT = Path('.models/v5/files'), Path('benchmark/v5/files.json')
MODES = ['fast', 'balanced', 'max']
LONG = ['alice29.txt', 'book1', 'wiki-2026.txt', 'fr-2026.txt', 'py315.rst', 'iod2025.txt']
SHORT = ['story-500.txt', 'story.txt', 'wiki-10k.txt', 'py-10k.txt', 'wiki-30k.txt', 'py-30k.txt']
V4_MAX = {'alice29.txt': 86.0, 'book1': 344.7, 'wiki-2026.txt': 74.9, 'fr-2026.txt': 80.7, 'py315.rst': 69.9}
V3 = {'alice29.txt': ((35135, 2.3), (28248, 6.4), (24933, 23.4)), 'book1': ((187365, 17.9), (164308, 51.3), (149907, 187.0)),
      'wiki-2026.txt': ((24572, 2.0), (20542, 7.4), (17679, 26.8)), 'fr-2026.txt': ((29364, 2.3), (25702, 7.7), (23050, 31.2)),
      'py315.rst': ((27281, 2.0), (23212, 5.7), (21211, 27.6))}


def table(head, rows):
    print('| '+' | '.join(head)+' |\n|---|'+'---:|'*(len(head)-1))
    for row in rows:
        print('| '+' | '.join(row)+' |')
    print()


def main():
    runs = [json.loads(p.read_text()) for p in sorted(RUNS.glob('*.json'))]
    if runs:
        for r in runs:
            r['encodeMs'], r['decodeMs'] = round(r['encodeMs'], 1), round(r['decodeMs'], 1)
        OUT.write_text('[\n'+',\n'.join(json.dumps(r) for r in runs)+'\n]\n')
    rows = {(r['engine'], r['mode'], r['file']): r for r in json.loads(OUT.read_text())}
    old = {(r['mode'], r['file']): r for name in ('files', 'short-files')
           for r in json.loads(Path(f'benchmark/v4/{name}.json').read_text())}

    def v4(mode, file, key):
        runs = [r for r in (rows.get(('V4', mode, file)), old.get((mode, file))) if r]
        if key == 'fileBytes':
            return runs[0][key]
        times = [r[key] for r in runs if mode != 'max' or r is rows.get(('V4', mode, file))]
        return min(times+([1000*V4_MAX[file]] if mode == 'max' and file in V4_MAX else []), default=None)
    seconds = lambda ms: '—' if ms is None else f'{ms/1000:.1f}' if ms >= 1e4 else f'{ms/1000:.2f}'
    v5 = lambda mode, file: rows['V5', mode, file]
    for files in (LONG, SHORT):
        table(['File', 'Input']+[f'{v} {m.capitalize()}' for m in MODES for v in ('V4', 'V5')]+[f'{m.capitalize()} change' for m in MODES],
              [[f, f"{v5('fast', f)['bytes']:,}"]+[f'{n:,}' for m in MODES for n in (v4(m, f, 'fileBytes'), v5(m, f)['fileBytes'])]
               + [f"{100*(v5(m, f)['fileBytes']/v4(m, f, 'fileBytes')-1):+.1f}%" for m in MODES] for f in files])
        table(['File']+[f'{m.capitalize()} {t}' for m in MODES for t in ('V5 encode', 'V4 decode', 'V5 decode (lanes)', 'change')],
              [[f]+[c for m in MODES for a, b in [(v4(m, f, 'decodeMs'), v5(m, f))]
                    for c in (seconds(b['encodeMs']), seconds(a), f"{seconds(b['decodeMs'])} ({b['lanes']})", '—' if a is None else f"{b['decodeMs']/a:.2f}×")] for f in files])
    table(['File']+[f'{m.capitalize()} {t}' for m in MODES for t in ('size', 'decode')],
          [[f]+[c for m, (size, s) in zip(MODES, V3[f]) for c in (f"{100*(v5(m, f)['fileBytes']/size-1):+.1f}%", f"{v5(m, f)['decodeMs']/1000/s:.2f}×")] for f in V3])
    table(['Mode', 'File', 'Tokens', 'Lanes', 'CPU encode', 'CPU decode', 'ms per token', 'against WebGPU'],
          [[m, f, f"{r['tokens']:,}", str(r['lanes']), seconds(r['encodeMs']), seconds(r['decodeMs']), f"{r['decodeMs']/r['tokens']:.2f}", f"{r['decodeMs']/v5(m, f)['decodeMs']:.1f}×"]
           for m in MODES for f in SHORT+LONG if (r := rows.get(('CPU', m, f)))])


if __name__ == '__main__':
    main()
