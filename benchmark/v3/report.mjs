const sum=(rows,get)=>rows.reduce((n,r)=>n+get(r),0)
const median=ms=>ms.toSorted((a,b)=>a-b)[ms.length>>1]

export function render(report){
  const {rows,host,versions,extra=[]}=report
  const cases=[...new Set(rows.map(r=>r.case))]
  const frozen=rows.filter(r=>!extra.includes(r.case))
  const name=String(report.trial).replace('.','')
  const codecs=[...new Set(rows.map(r=>r.codec))]
  const out=[report.trial?'# V3-'+report.trial+' comparison with v2':'# Squish v2 baseline for V3-0','',
    report.trial?'[Trial measurements](r'+name+'.json) and [baseline](baseline.json) on the [fixed corpus](manifest.json).':
    'Generated from [raw samples](baseline.json) and the [fixed corpus](manifest.json).',
    'See [methodology](README.md) for the folder representation, units and timing boundaries.','',
    host.join(' · ')+' · '+Object.entries(versions).map(([k,v])=>k+' '+v).join(' · '),'']
  function table(title,groups){
    out.push('## '+title,'',
      '| Codec | Input B | Output B | Ratio | Bits/byte | Encode KB/s | Decode KB/s | Selected method |',
      '| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |')
    for(const group of groups.filter(g=>g.length)){
      const size=sum(group,r=>r.size),bytes=sum(group,r=>r.bytes)
      const rate=key=>(size/sum(group,r=>median(r[key]))).toFixed(2)
      const method=group.length===1?group[0].method:undefined
      out.push('| '+[group[0].codec,size,bytes,(size/bytes).toFixed(3)+'×',(bytes*8/size).toFixed(3),
        rate('encodeMs'),rate('decodeMs'),method??'—'].join(' | ')+' |')
    }
    out.push('')
  }
  table('All inputs',codecs.map(codec=>frozen.filter(r=>r.codec===codec)))
  table('Prose set',codecs.map(codec=>frozen.filter(r=>r.codec===codec&&['prose','night-train','tide-pool'].includes(r.case))))
  if(extra.length){
    // Supplementary inputs; only codecs measured on all of them.
    const set=[...extra,'folder']
    table('Long-range acceptance set ('+set.join(', ')+')',codecs.map(codec=>rows.filter(r=>r.codec===codec&&set.includes(r.case)))
      .filter(group=>group.length===set.length))
  }
  for(const name of cases)table(name,codecs.map(codec=>rows.filter(r=>r.case===name&&r.codec===codec)))
  return out.join('\n')
}
