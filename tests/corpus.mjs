import { readFileSync } from 'node:fs'

// Opening sentences from public-domain originals, followed by original samples.
const books = [
  'It was the best of times, it was the worst of times,', // Dickens, A Tale of Two Cities
  'Call me Ishmael.', // Melville, Moby-Dick
  'Alice was beginning to get very tired of sitting by her sister on the bank,', // Carroll
  'It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.', // Austen
]

export function random(seed) {
  return n => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed % n
  }
}

export function corpus() {
  const items = [
    ...books, '', 'a', '\0', '\ufeff', '\ufeff\ufeffa\r\n', '🌊', '👩🏽‍🚀',
    '🏳️‍🌈🇮🇳', 'e\u0301 é', 'अक्षर और शब्द', 'مرحبا\u200f', '繁體字 かな',
    '하늘이 맑다', '1²⅓𝟝 42', 'a\u00a0b\u2029c', '𝟘𐐀', '   \t   \r\n',
    '\u001c\u001f\x85', "we're I'LL she'll you've can't", '  #!\n\n\t',
    '<|endoftext|>\0<|padding|><empty_output>', ' <|im_start|>   ',
    '\x04\x06\x13\x14\x16\x1d\u{40000}\u{80000}', '<empty_output>\x04<empty_output>',
    ' '.repeat(80), 'word'.repeat(2000), '\ufffd\uffff\u200d\u202e',
    'export const sum = (a, b) => a + b\n', 'if (x < 0) return -x\n',
    'The upper basin drains into a shallow lake at the eastern edge of the plateau.',
    readFileSync('benchmark/island.txt', 'utf8'),
  ]
  const next = random(913)
  const fragments = ['42', 'Ω', '🫧', ' ', '     ', '\t', '\n', '\r', '\r\n',
    '東京', 'আজ', 'द्वार', 'naïve', 'ș', ' !?', '\u0301', '🍂', '₿', '<|im_end|>',
    'green', 'blue', '   3', '∑', 'א', '🌫️', 'त', '\x00', '\ufeff']
  const decoder = new TextDecoder('utf-8', {ignoreBOM:true, fatal:true})
  for (let i = 0; i < 256; i++) {
    items.push(Array.from({length: 3+next(24)}, () => fragments[next(fragments.length)]).join(''))
    const bytes = []
    while (bytes.length < 32) {
      const n = next(0x110000)
      if (n < 0xd800 || n > 0xdfff) bytes.push(...new TextEncoder().encode(String.fromCodePoint(n)))
    }
    items.push(decoder.decode(Uint8Array.from(bytes)))
  }
  return [...new Set(items)]
}
