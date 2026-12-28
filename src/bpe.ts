interface TokenizerFile {
  model: { vocab: Record<string, number>, merges: string[] }
  pre_tokenizer: { type: 'Sequence' | 'ByteLevel' }
  added_tokens: { id: number, content: string }[]
}

const utf8 = new TextEncoder()
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
const alphabet: string[] = []
let extra = 256
for (let i = 0; i < 256; i++) {
  const visible = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174
  alphabet.push(String.fromCodePoint(visible ? i : extra++))
}
const byte = new Map(alphabet.map((c,i) => [c,i]))

// The two pinned ByteLevel tokenizers differ in their Digits pre-tokenizer.
// Preserve whitespace, including leading BOMs, without NFC normalization.
const pieces = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu

export class BPE {
  private vocab: Record<string, number> | undefined
  private ranks = new Map<string, number>()
  private added = new Map<string, number>()
  private raw: Uint8Array[] = []
  private keys: string[] = []
  private data: TokenizerFile['model']
  private split: RegExp
  private digits: boolean
  private escape: number | undefined

  constructor(data: TokenizerFile) {
    this.digits = data.pre_tokenizer.type === 'Sequence'
    this.data = data.model
    for (const key in data.model.vocab) this.keys[data.model.vocab[key]!] = key
    for (const {id,content} of data.added_tokens) {
      this.raw[id] = utf8.encode(content)
      this.added.set(content,id)
    }
    this.escape = this.added.get('<empty_output>')
    const alternatives = [...this.added.keys()].map(s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'))
    this.split = new RegExp('(' + alternatives.join('|') + ')', 'u')
  }

  private bytesOf(id: number) {
    const key = this.keys[id]
    return this.raw[id] ?? (key === undefined ? undefined : this.raw[id] = Uint8Array.from([...key], c => byte.get(c)!))
  }

  private tables() {
    if (this.vocab) return this.vocab
    this.data.merges.forEach((pair,i) => this.ranks.set(pair,i))
    return this.vocab = Object.assign(Object.create(null),this.data.vocab) as Record<string, number>
  }

  private merge(piece: string, out: number[]) {
    const vocab = this.tables()
    let tokens = Array.from(utf8.encode(piece), b => alphabet[b]!)
    while (tokens.length > 1) {
      let best = Infinity
      let first = '', second = ''
      for (let i = 1; i < tokens.length; i++) {
        const rank = this.ranks.get(tokens[i-1] + ' ' + tokens[i])
        if (rank !== undefined && rank < best) {
          best = rank
          first = tokens[i-1]!
          second = tokens[i]!
        }
      }
      if (best === Infinity) break
      // A merged symbol is introduced before any rules that consume it.
      // Apply all non-overlapping occurrences of the best pair left to right.
      const next: string[] = []
      for (let i = 0; i < tokens.length; i++) {
        if (tokens[i] === first && tokens[i+1] === second) {
          next.push(first + second)
          i++
        } else next.push(tokens[i]!)
      }
      tokens = next
    }
    for (const key of tokens) {
      const id = vocab[key]
      if (id !== undefined) out.push(id)
      else if (this.escape !== undefined && byte.has(key)) out.push(this.escape,byte.get(key)!)
      else throw new Error('Unknown BPE symbol')
    }
  }

  encode(text: string): number[] {
    if (/[\uD800-\uDFFF]/u.test(text)) throw new TypeError('Unpaired UTF-16 surrogate')
    const result: number[] = []
    for (const segment of text.split(this.split)) {
      const id = this.added.get(segment)
      if (id !== undefined) {
        result.push(id)
        if (id === this.escape) result.push(id)
        continue
      }
      const parts = this.digits ? segment.split(/(\p{N})/u) : [segment]
      for (const part of parts)
        for (const match of part.matchAll(pieces)) this.merge(match[0], result)
    }
    return result
  }

  // A single stream can cross chunk boundaries or split a UTF-8 code point.
  // Attribute an escaped byte to the second token of the pair.
  tokenLabel(id:number) {
    const bytes=this.bytesOf(id)
    if(!bytes)return 'ID '+id
    try { return decoder.decode(bytes) }
    catch {return Array.from(bytes,b=>'\\x'+b.toString(16).padStart(2,'0')).join('')}
  }

  *tokenBytes(ids: readonly number[],partial=false): Generator<Uint8Array> {
    let escaping = false
    for (const id of ids) {
      if (escaping) {
        escaping = false
        if (id !== this.escape) {
          if (!alphabet[id] || Object.hasOwn(this.data.vocab,alphabet[id]!))
            throw new RangeError('Invalid byte escape')
          yield Uint8Array.of(id)
          continue
        }
      } else if (id === this.escape) {
        escaping = true
        yield new Uint8Array()
        continue
      }
      const data = this.bytesOf(id)
      if (!data) throw new RangeError('Unknown token ID')
      yield data
    }
    if (escaping&&!partial) throw new RangeError('Incomplete byte escape')
  }

  decode(ids: readonly number[]): string {
    const parts = Array.from(this.tokenBytes(ids))
    const result = new Uint8Array(parts.reduce((size,part) => size + part.length, 0))
    let start = 0
    for (const chunk of parts) {
      result.set(chunk,start)
      start += chunk.length
    }
    return decoder.decode(result)
  }
}
