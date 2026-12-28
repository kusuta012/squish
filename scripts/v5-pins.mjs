import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {openWasm5} from '../src/wasm5.ts'
import {runner5} from '../src/streams5.ts'
import {check5,samples} from '../src/v5.ts'

const pins={}
for(const mode of ['fast','balanced','max']){
  const meta=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8')), dir=`public/models/${meta.modelId}/`
  const tables=readFileSync(dir+'v5.bin'), run=openWasm5(new WebAssembly.Module(readFileSync(dir+'v5.wasm')),readFileSync(dir+'model.bin'),tables)
  const [short,long]=await Promise.all(samples(meta.ids).map(async tokens=>(await check5(mode,tokens,runner5(meta.vocab,async job=>run(job)))).check))
  pins[mode]={tables:createHash('sha256').update(tables).digest('hex'),short,long}
  console.log(mode,pins[mode])
}
if(process.argv.includes('--update'))writeFileSync('golden/v5.json',JSON.stringify(pins,null,2)+'\n')
else if(JSON.stringify(JSON.parse(readFileSync('golden/v5.json','utf8')))!==JSON.stringify(pins)){console.error('golden/v5.json differs');process.exit(1)}
else console.log('golden/v5.json matches')
