// Inclusive 32-bit arithmetic intervals. Products can exceed 2^53, so all
// interval endpoints, thresholds and scaled products use integer BigInt.
export const TOTAL = 1 << 24
const half = 1n << 31n
const quarter = half >> 1n
const end = 2n * half - 1n

function cdf(row: Uint32Array): Uint32Array {
  const edges = new Uint32Array(row.length + 1)
  let sum = 0
  for (let i = 0; i < row.length; i++) {
    const f = row[i]!
    if (!f || (sum += f) > TOTAL) throw new RangeError('Invalid frequency')
    edges[i+1] = sum
  }
  if (sum !== TOTAL) throw new RangeError('Wrong frequency total')
  return edges
}

class Interval {
  lo = 0n
  hi = end

  advance(left: number, right: number, shift: (offset: bigint) => void) {
    const width = this.hi - this.lo + 1n
    this.hi = this.lo + (width * BigInt(right) >> 24n) - 1n
    this.lo += width * BigInt(left) >> 24n
    while (true) {
      let offset: bigint
      if (this.hi < half) offset = 0n
      else if (this.lo >= half) offset = half
      else if (this.lo >= quarter && this.hi < 3n * quarter) offset = quarter
      else return
      shift(offset)
      this.lo = (this.lo - offset) << 1n
      this.hi = ((this.hi - offset) << 1n) + 1n
    }
  }
}

export class Encoder {
  private range = new Interval()
  private pending = 0
  private bytes: number[] = []
  private bits = 0
  private byte = 0

  private write(bit: number) {
    this.byte = (this.byte << 1) | bit
    if (++this.bits === 8) {
      this.bytes.push(this.byte)
      this.bits = this.byte = 0
    }
  }

  private emit(bit: number) {
    this.write(bit)
    while (this.pending > 0) {
      this.write(bit ^ 1)
      this.pending--
    }
  }

  put(symbol: number, row: Uint32Array) {
    if (!Number.isInteger(symbol) || symbol < 0 || symbol >= row.length)
      throw new RangeError('Invalid symbol')
    const edges=cdf(row)
    this.putInterval(edges[symbol]!,edges[symbol+1]!)
  }

  putInterval(left:number,right:number){
    if(!Number.isInteger(left)||!Number.isInteger(right)||left<0||right>TOTAL||left>=right)
      throw RangeError('Invalid arithmetic interval')
    this.range.advance(left, right, offset => {
      if (offset === quarter) this.pending++
      else this.emit(Number(offset === half))
    })
  }

  // lo < half <= hi. Decoders zero-extend, so end on half: a single 1 bit
  // whose pending bits are zeros, or nothing when zero is already inside.
  // Trailing zero bytes are implied; a stream keeps at least one byte.
  finish(): Uint8Array {
    if (this.range.lo || this.pending) this.write(1)
    while (this.bits) this.write(0)
    let n = this.bytes.length
    while (n > 1 && !this.bytes[n-1]) n--
    return Uint8Array.from(this.bytes.length ? this.bytes.slice(0,n) : [0])
  }
}

export class Decoder {
  private range = new Interval()
  private code = 0n
  private data: Uint8Array
  private pos = 0

  constructor(data: Uint8Array) {
    this.data = data
    for (let i = 0; i < 32; i++) this.code = (this.code << 1n) | this.read()
  }

  private read(): bigint {
    const i = this.pos++
    return BigInt(((this.data[i >>> 3] ?? 0) >>> (7 - (i & 7))) & 1)
  }

  point(): number {
    const { lo, hi } = this.range
    return Number((((this.code - lo + 1n) << 24n) - 1n) / (hi - lo + 1n))
  }

  takeInterval(left:number, right:number) {
    const point=this.point()
    if (!Number.isInteger(left) || !Number.isInteger(right) ||
        left<0 || left>point || right<=point || right>TOTAL)
      throw RangeError('Invalid decoded interval')
    this.range.advance(left,right,offset=>{
      this.code=((this.code-offset)<<1n)|this.read()
    })
  }

  take(row: Uint32Array): number {
    const edges = cdf(row)
    const target = this.point()
    let left = 0, right = row.length
    while (left + 1 < right) {
      const mid = (left + right) >>> 1
      if (edges[mid]! <= target) left = mid
      else right = mid
    }
    this.takeInterval(edges[left]!, edges[left+1]!)
    return left
  }
}

export function encode(ids: readonly number[], rows: readonly Uint32Array[]): Uint8Array {
  if (ids.length !== rows.length) throw new RangeError('Missing frequency rows')
  const encoder = new Encoder()
  rows.forEach((row,i) => encoder.put(ids[i]!,row))
  return encoder.finish()
}

export function decode(data: Uint8Array, rows: readonly Uint32Array[]): number[] {
  const decoder = new Decoder(data)
  return rows.map(row => decoder.take(row))
}
