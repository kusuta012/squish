// Pins the V4 self-test: rope.bin SHA-256 and the check4 digest from
// the WASM V4 engine, which matches the Python goldens bit for bit.
// usage: node scripts/v4-pins.mjs [--update]   (needs .models/v4/wasm)
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {openWasm4} from '../src/gpu/streams4.ts'
import {check4} from '../src/v4.ts'

const pins={}
for(const mode of ['fast','balanced','max']){
  const meta=JSON.parse(readFileSync(`golden/${mode}.json`,'utf8'))
  const dir=`public/models/${meta.modelId}/`, wasm=`.models/v4/wasm/${mode}/`
  const rope=readFileSync(wasm+'rope.bin')
  const run=await openWasm4(JSON.parse(readFileSync(dir+'manifest.json','utf8')),readFileSync(wasm+'simd.wasm'),readFileSync(dir+'model.bin'),rope)
  pins[mode]={rope:createHash('sha256').update(rope).digest('hex'),check:await check4(mode,meta.ids,async r=>run(r))}
  console.log(mode,pins[mode])
}
const current=JSON.parse(readFileSync('golden/v4.json','utf8'))
if(process.argv.includes('--update'))writeFileSync('golden/v4.json',JSON.stringify(pins,null,2)+'\n')
else if(JSON.stringify(current)!==JSON.stringify(pins)){console.error('golden/v4.json differs');process.exit(1)}
else console.log('golden/v4.json matches')
