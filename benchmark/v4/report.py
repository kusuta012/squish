"""Generate ablation.md and measurements.json only from completed observations."""
import argparse
from pathlib import Path
from statistics import median
import hashlib
import json
import numpy as np
from .sweep import ROOT, DIGESTS, INPUTS, RATE
from .mix import measure

HERE=Path(__file__).parent
MODES=('fast','balanced','max')
FILES=('alice29.txt','book1','wiki-2026.txt','fr-2026.txt','py315.rst')
GRID=[(128,1)]+[(window,streams) for window in (512,1024,2048) for streams in (1,8)]
BUDGET=384*(1<<20)

def lane_times(cal,mode):
    """Median decode milliseconds by (lanes, positions). Lane counts the
    shipped budget cannot hold come from the raised-budget pass, scaled to
    the shipped eight-lane medians because that pass ran on a warmer,
    fanless chip. Timing does not depend on the budget itself."""
    ms={(r['streams'],r['n']):median(r['ms']) for r in cal['modes'][mode]}
    key='lanes' if mode=='max' else 'lanes_'+mode
    if key in cal:
        raised={(r['streams'],r['n']):median(r['ms']) for r in cal[key]['raised']['rows'] if 'ms' in r}
        for (lanes,n),v in raised.items():
            if (lanes,n) not in ms:
                ms[lanes,n]=v*ms[8,n]/raised[8,n]
    return ms

def kv_bytes(mode,kv8=False):
    """KV bytes per position: i32 K and V, or int8 plus an i32 scale per head."""
    layers,width,dim={'fast':(6,128,32),'balanced':(10,384,64),'max':(30,192,64)}[mode]
    return layers*width*2+layers*(width//dim)*2*4 if kv8 else layers*width*8

def estimate(cal,mode,window,streams,counts,budget=BUDGET,kv8=False,restart=0):
    ms=lane_times(cal,mode)
    if window==128:
        # Sort and batch the same way as the shipped browser scheduler.
        lens=sorted(counts,reverse=True)
        return sum(ms[64,128]*n/128 for n in lens[::64])/1000
    kv=kv_bytes(mode,kv8)*window
    # The planner fits floor(budget/kv) streams of KV in one binding, at most 64.
    lanes=max(1,min(streams,64,budget//kv))
    measured=sorted(n for n,m in ms if m==480 and (n,128) in ms)
    # Uncalibrated lane counts cost as the next measured batch size up.
    key=min((n for n in measured if n>=lanes),default=None)
    if key is None:
        lanes=key=measured[-1]
    short=ms[key,128]/128
    slope=max(0,(ms[key,480]/480-short)/176)
    def piece(n):
        w=min(window,n)
        keys=(w*(w+1)/2+(n-w)*w)/n
        return n*(short+slope*(keys-64.5))
    def cost(n):
        # A restart empties the KV cache, so attention restarts from one key.
        if not restart:
            return piece(n)
        k,m=divmod(n,restart)
        return k*piece(restart)+(piece(m) if m else 0)
    return sum(cost(max(counts[j:j+lanes])) for j in range(0,len(counts),lanes))/1000

def result(f,cal,mode,name,window,streams):
    cache=ROOT/'metrics'
    cache.mkdir(exist_ok=True)
    version=hashlib.sha256(f.read_bytes()+(HERE/'mix.py').read_bytes()).hexdigest()
    cached=cache/(version+'.json')
    with np.load(f) as data:
        assert str(data['sha'])==DIGESTS[name] and int(data['rate'])==RATE
        counts=data['counts'].tolist()
        assert len(counts)==streams or window==128
        if cached.exists():
            values=json.loads(cached.read_text())
        else:
            values=measure(data)
            cached.write_text(json.dumps(values))
        return dict(mode=mode,file=name,window=window,streams=len(counts),tokens=sum(counts),
                    size=int(data['size']),mixed=bool(data['mixed']),bits=values,
                    estimatedSeconds=round(estimate(cal,mode,window,streams,counts),2))

def bounded_comparison(pinned):
    """Pair each adaptive predictor with exactly the same Max range boundaries."""
    rows=[r for r in pinned if r['mode']=='max' and r['window']==1024 and
          r['streams']==(32 if r['file']=='book1' else 8)]
    if sorted(r['file'] for r in rows)!=sorted(FILES):
        return []
    out=['## Effect of adaptation with bounded Max streams','',
         'All five inputs use a 1,024-position window with four retained positions. '
         'Alice and the fresh texts use eight contiguous ranges each. '
         'Book1 uses 32 ranges so no range exceeds 8,192 positions. '
         'The first column of numbers is the base CDF cost in bits per byte. '
         'The remaining columns show how many bytes each predictor saves versus that base, '
         'calculated from CDF bit totals before termination and framing. Negative values mean an increase.',
         '', '| Input | Base bpb | N-grams (B) | Bias (B) | Both (B) |',
         '|---|---:|---:|---:|---:|']
    totals=[0.,0.,0.]
    for row in rows:
        bits=row['bits']
        base=bits['base']['cdf']
        savings=[(base-bits[key]['cdf'])/8 for key in ('ngram','bias','combined')]
        totals=[a+b for a,b in zip(totals,savings)]
        out.append(f"| {row['file']} | {base/row['size']:.6f} | "
                   +' | '.join(f'{x:+.1f}' for x in savings)+' |')
    out.extend(['| Total | | '+' | '.join(f'{x:+.1f}' for x in totals)+' |',''])
    return out

def payload_comparison(pinned):
    path=HERE/'payloads.json'
    if not path.exists():
        return []
    table=json.loads(path.read_text())
    rows={r['file']:r for r in pinned if r['mode']=='max' and r['window']==1024 and
          r['streams']==(32 if r['file']=='book1' else 8)}
    if set(rows)!=set(FILES):
        return []
    methods=('base','ngram','bias','combined')
    lines=['## Arithmetic payloads for the same bounded runs','',
           'The existing JavaScript coder encoded the saved target intervals and checked each one on replay. '
           'Byte counts include stream termination and padding. They exclude all framing, including the lengths '
           'needed to locate each stream. A receiver still needs to regenerate the probabilities independently. '
           'The [payload diagnostics](payloads.json) give per-stream lengths and the SHA-256 of each concatenation.',
           '', '| Input | Base (B) | N-grams (B) | Bias (B) | Both (B) | Both minus CDF estimate (B) |',
           '|---|---:|---:|---:|---:|---:|']
    for name in FILES:
        row=rows[name]
        results=table[name]
        for key in methods:
            replay=results[key]
            if (abs(replay['cdf']-row['bits'][key]['cdf'])>1e-5 or
                len(replay['lengths'])!=row['streams'] or sum(replay['lengths'])!=replay['bytes']):
                raise ValueError(f'Stale payload data for {name} {key}. Rerun benchmark.v4.replay.')
        sizes=' | '.join(f"{results[k]['bytes']:,}" for k in methods)
        gap=results['combined']['bytes']-row['bits']['combined']['cdf']/8
        lines.append(f'| {name} | {sizes} | {gap:+.1f} |')
    return lines+['']

def render(require_complete=False):
    cal=json.loads((HERE/'calibration.json').read_text())
    records=[]
    pinned=[]
    for name in FILES:
        for mode in MODES:
            for w,s in GRID:
                f=ROOT/'scores'/f'{mode}-{name}-{w}-{s}.npz'
                if f.exists():
                    records.append(result(f,cal,mode,name,w,s))
                pin=ROOT/'pin4'/f'{mode}-{name}-{w}-{s}.npz'
                if pin.exists():
                    pinned.append(result(pin,cal,mode,name,w,s))
            # Additional bounded streams on long inputs (book1 has 205456 Max
            # tokens, which would exceed the 8192 trained positions in eight ranges).
            for w in (512,1024,2048):
                pin=ROOT/'pin4'/f'{mode}-{name}-{w}-32.npz'
                if pin.exists():
                    pinned.append(result(pin,cal,mode,name,w,32))
    complete=sum('combined' in r['bits'] for r in records)
    finished=len(records)==105 and complete==45
    if require_complete and not finished:
        raise RuntimeError(f'Incomplete sweep ({len(records)}/105, {complete}/45)')
    out=['# V4 ratio ablation','',
         f'**{"Complete" if finished else "In progress"}** · {len(records)}/105 context runs and {complete}/45 adaptive runs. Only finished measurements appear below.',
         '', 'These are teacher-forced costs over original UTF-8 bytes. No new file version is used. '
         'The [measurements](measurements.json) retain ideal, CDF and arithmetic bit totals before rounding for each predictor, including the extra runs. '
         'The bit estimates exclude headers, padding, match-table preprocessing and selection among alternative containers. The separate payload replay includes padding.',
         '', '## Reference points','',
         'Published complete-file results set the thresholds. [ts_zip](https://bellard.org/ts_zip/) '
         'reports 21,713 bytes on Alice and 137,477 on book1. '
         '[Nacrith](https://arxiv.org/abs/2602.19626) reports 0.918 bpb on Alice. '
         'A final comparison requires complete, verified Squish files.',
         '', '## Measurement method','',
         '- The baseline uses the current prefix, 128-token chunks, Max cut rules and existing R1 gate. '
         'For each larger context, split the token sequence into one or eight contiguous ranges. '
         'Each range starts with BOS and the registry prefix. KV persists between 256-position batches. '
         'Positions advance within each range. Every global layer uses the most recent W positions including the current one. The longer runs extrapolate rotary positions beyond the shipped 512-row table and may exceed the training context. '
         'Local Ettin layers retain their 64-position limit.',
         '- Ideal bpb comes from log-sum-exp over integer logits, computed offline. '
         'The CDF column includes the shipped lookup table, the one-count floor and integer prefix apportionment. '
         'The signed delta can be negative on a particular text. Arithmetic loss uses the inclusive 32-bit interval width after renormalization, before terminating the stream.',
         '- For each single stream, the six token models use empirical continuation counts given zero to five preceding tokens. '
         'The online mixer updates Q12 interpolation weights using observed posterior responsibility with a 1/32 step, separately by order and support bucket. '
         'The bias adds a clamped Q16 correction to each logit, updated after observing the target with a 1/8 gradient step. '
         'Only diagnostics use real-valued probabilities.',
         '- Estimated decode seconds use [Apple M5 WebGPU calibration](calibration.json) with Chrome '+cal['chrome']+' and the existing decoder. '
         'Medians of three verified runs at 128 and 480 positions determine per-step cost versus mean attended positions, extrapolated linearly beyond 480. '
         'The baseline uses sorted batches of 64. Longer windows run as many streams at once as fit the 384 MiB budget (at most 64), in waves beyond that, timed from the lane count measured at or above it. '
         'Estimates for adaptation are lower bounds using the same schedule, excluding unimplemented update overhead. No model load time is included.',
         '', *bounded_comparison(pinned), *payload_comparison(pinned), '## Results','',
         'All costs except the last two columns are bits per input byte. ΔCDF is CDF minus ideal. ΔAC is arithmetic loss in **bits per file**. Time is estimated seconds.',
         '']
    for name in FILES:
        subset=[r for r in records if r['file']==name]
        if not subset:
            continue
        out.extend(['### '+name+' · '+format(subset[0]['size'],',')+' bytes','',
            '| Model | Window | Streams | Predictor | Ideal | CDF | ΔCDF | ΔAC (bits) | Time (s) |',
            '|---|---:|---:|---|---:|---:|---:|---:|---:|'])
        for r in subset:
            size=r['size']
            for method,v in r['bits'].items():
                ideal,cdf,coded=v['ideal'],v['cdf'],v['coded']
                out.append('| {mode} | {window} | {streams} | '.format(**r)+
                    f"{method} | {ideal/size:.6f} | {cdf/size:.6f} | {(cdf-ideal)/size:+.6f} | {coded-cdf:+.4f} | {r['estimatedSeconds']:.1f} |")
        out.append('')
    probes=[json.loads(f.read_text()) for f in sorted(ROOT.glob('eviction-*.json'))]
    if pinned:
        out.extend(['## Full files with four initial positions retained','',
               'Extra runs that keep the first four positions within the window. Each stream learns independently. '
               'Times use the same calibration as the sliding-window runs. When a file needs more ranges to keep positions bounded, they run in waves of at most eight.',
               '', '| File | Mode | Window | Streams | Base | N-gram | Bias | Combined | Combined CDF | Time (s) |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in pinned:
            v=r['bits']
            size=r['size']
            values=' | '.join(f"{v[k]['ideal']/size:.6f}" for k in ('base','ngram','bias','combined'))
            out.append('| {file} | {mode} | {window} | {streams} | '.format(**r)
                       +values+f" | {v['combined']['cdf']/size:.6f} | {r['estimatedSeconds']:.1f} |")
        out.append('')
    if probes:
        out.extend(['## Opening-token diagnostic','',
            'First 4,096 Alice tokens per tokenizer. Pinning keeps the first four KV entries within a fixed 512-position budget. '
            'Restarts reset only the model every 508 text tokens. This small diagnostic is separate from the full-file sweep.',
            '', '| Model | Policy | Base ideal bpb | With both adaptations |',
            '|---|---|---:|---:|'])
        for e in probes:
            policy='Restart' if e['reset'] else 'Pin four' if e['pins'] else 'Slide'
            out.append(f"| {e['mode']} | {policy} | {e['rows']['base']['ideal']/e['size']:.5f} | {e['rows']['combined']['ideal']/e['size']:.5f} |")
        out.append('')
    out.extend(['## Reproduce','',
        'From the repo root, prepare the shipped models, then place the five unchanged inputs in '
        '`.models/v4/input/`. The [digests](SHA256SUMS) fix the exact revisions. '
        'The three fresh texts are described in [PROGRESS.md](../../PROGRESS.md#v1-rc--portable-benchmark-and-fresh-text-results).',
        '', '```sh','python -m benchmark.v4.probe','node benchmark/v4/calibrate.mjs',
        'python -m benchmark.v4.sweep','python -m benchmark.v4.eviction',
        'python -m benchmark.v4.sweep --pins 4 --inputs alice29.txt --modes max --windows 512',
        'python -m benchmark.v4.sweep --pins 4 --inputs alice29.txt --modes max --windows 1024 2048 --streams 8',
        *[f"python -m benchmark.v4.sweep --pins 4 --inputs {r['file']} --modes {r['mode']} --windows {r['window']} --streams {r['streams']}"
          for r in pinned if r['file']!='alice29.txt' or r['mode']!='max'],
        'python -m benchmark.v4.baseline',
        *(['python -m benchmark.v4.replay'] if (HERE/'payloads.json').exists() else []),
        'python -m benchmark.v4.report --complete','```','',
        'On the M5, compile the optional integer kernels before the probe with '
        '`clang -O3 -mcpu=native -dynamiclib benchmark/v4/kernels.c -o .models/v4/kernels.dylib`. '
        'Otherwise the reference uses NumPy directly. Remove any stale score cache before changing algorithms.', ''])
    for name,content in [('measurements.json',json.dumps(dict(runs=records,pinned=pinned,diagnostics=probes),indent=2)+'\n'),
                         ('ablation.md','\n'.join(out))]:
        tmp=HERE/(name+'.tmp')
        tmp.write_text(content)
        tmp.replace(HERE/name)
    print(out[2])

def positions(sources, dest):
    """Merge positions.py results, for example downloaded workflow artifacts."""
    runs,duplicates,mismatches={},[],[]
    for source in sources:
        for f in sorted(Path(source).rglob('*.json')):
            r=json.loads(f.read_text())
            if 'bpb' not in r:
                continue
            assert r['sha256']==INPUTS[r['input']] and r['rate']==RATE, f
            r['source']=str(f)
            key=(r['mode'],r['input'],r['limit'],r['window'],r['streams'],r['pins'],r['rolling'],r['restart'],r.get('shared',False),r.get('kv8',False),r.get('tables','exact'),r.get('per_stream'))
            if key in runs:
                (mismatches if differs(runs[key],r) else duplicates).append((runs[key]['source'],r['source']))
                continue
            runs[key]=r
    cal=json.loads((HERE/'calibration.json').read_text())
    for r in runs.values():
        t,n=r['tokens'],r['streams']
        counts=[(i+1)*t//n-i*t//n for i in range(n)]
        kv8=r.get('kv8',False)
        r['m5_seconds']=round(estimate(cal,r['mode'],r['window'],n,counts,kv8=kv8,restart=r['restart']),1)
        r['m5_raised']=round(estimate(cal,r['mode'],r['window'],n,counts,2*1024**3,kv8=kv8,restart=r['restart']),1)
    rows=sorted(runs.values(),key=lambda r:(r['input'],MODES.index(r['mode']),r['window'],r['restart'],not r['rolling'],r['streams'],r.get('shared',False),r.get('kv8',False)))
    out=['# V4 bounded positions','',
         'Each row is one configuration from `python -m benchmark.v4.positions`. Columns give CDF cost in bits per '
         'byte before termination and framing; Bytes is the combined CDF total divided by eight. M5 s is the estimated '
         'decode from measured lane timings in [calibration](calibration.json), with the shipped 384 MiB working-set budget '
         'and with it raised to 2 GiB, excluding adaptation overhead and model load. Roll uses rotary '
         'positions relative to the window with pinned rows placed just before it; Abs uses absolute positions.','']
    for name in sorted({r['input'] for r in rows}):
        subset=[r for r in rows if r['input']==name]
        limits=sorted({r['limit'] for r in subset})
        out.extend([f"## {name} · first {', '.join(format(n,',') if n else 'all' for n in limits)} bytes",'',
                    '| Mode | Window | Streams | Tokens/stream | Adaptation | KV | Pins | Positions | Restart | Base | N-gram | Bias | Combined | Bytes | M5 s (384 MiB) | M5 s (2 GiB) |',
                    '|---|---:|---:|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for r in subset:
            b=r['bpb']
            out.append(f"| {r['mode']} | {r['window']} | {r['streams']} | {r['tokens']/r['streams']:,.0f} | "
                       f"{('shared' if r.get('shared') else 'per stream')+(', bounded' if r.get('tables')=='bounded' else '')} | {'int8' if r.get('kv8') else 'i32'} | {r['pins']} | {'roll' if r['rolling'] else 'abs'} | "
                       f"{r['restart'] or ''} | "+' | '.join(f"{b[k]['cdf']:.6f}" for k in ('base','ngram','bias','combined'))+
                       f" | {r['bytes_cdf']['combined']:,.0f} | {r['m5_seconds']:.1f} | {r['m5_raised']:.1f} |")
        out.append('')
    for title,pairs in (('Duplicate runs (equal results, first kept)',duplicates),('Mismatched runs',mismatches)):
        if pairs:
            out.extend(['## '+title,'']+[f'- `{a}` and `{b}`' for a,b in pairs]+[''])
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'positions.json').write_text(json.dumps(rows,indent=1)+'\n')
    (dest/'positions.md').write_text('\n'.join(out))
    print(len(rows),'runs,',len(duplicates),'duplicates,',len(mismatches),'mismatches ->',dest/'positions.md')
    if mismatches:
        raise SystemExit('mismatched runs: '+'; '.join(f'{a} vs {b}' for a,b in mismatches))

def differs(a,b):
    """Integer CDF and coded totals must agree exactly. The float ideal loss
    may differ in the last bits between libm builds."""
    for name,v in a['bpb'].items():
        w=b['bpb'][name]
        if v['cdf']!=w['cdf'] or v['coded']!=w['coded'] or abs(v['ideal']-w['ideal'])>1e-12*abs(v['ideal']):
            return True
    return a['tokens']!=b['tokens'] or a['bytes']!=b['bytes']

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--complete',action='store_true')
    p.add_argument('--positions',nargs='+',metavar='DIR',help='merge positions.py results instead')
    p.add_argument('--out',default=str(HERE))
    a=p.parse_args()
    if a.positions:
        positions(a.positions,a.out)
    else:
        render(a.complete)
