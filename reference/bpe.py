"""ByteLevel BPE with individual numbers and no Unicode normalization."""
import json
import re
from unicodedata import category

# ByteLevel maps each byte to a distinct printable symbol before BPE.
VISIBLE = set(range(33,127)) | set(range(161,173)) | set(range(174,256))
HIDDEN = sorted(set(range(256)) - VISIBLE)
ALPHABET = [chr(i if i in VISIBLE else 256 + HIDDEN.index(i)) for i in range(256)]
BYTE = {ch: i for i, ch in enumerate(ALPHABET)}
CONTRACTION = re.compile("'(?:s|t|re|ve|m|ll|d)")


def kind(ch):
    c = category(ch)[0]
    if c in 'LN':
        return c
    return 'W' if ch.isspace() and ch not in '\x1c\x1d\x1e\x1f' else 'P'


def pieces(text, individual_digits):
    i = 0
    while i < len(text):
        match = CONTRACTION.match(text, i)
        if match:
            yield match.group()
            i = match.end()
            continue
        start = i
        if text[i] == ' ' and i+1 < len(text) and kind(text[i+1]) in (('L','P') if individual_digits else ('L','P','N')):
            i += 1
        group = kind(text[i])
        i += 1
        if group != 'N' or not individual_digits:
            while i < len(text) and kind(text[i]) == group:
                i += 1
        # The last whitespace may attach to the next token. A number starts
        # a new Digits segment, so preceding whitespace ends the previous one.
        if group == 'W' and i-start > 1 and i < len(text) and (not individual_digits or kind(text[i]) != 'N'):
            i -= 1
        yield text[start:i]


class BPE:
    def __init__(self, path):
        data = json.loads(path.read_bytes())
        self.individual_digits = data['pre_tokenizer']['type'] == 'Sequence'
        model = data['model']
        self.vocab = model['vocab']
        self.ranks = {tuple(pair.split(' ')): i for i,pair in enumerate(model['merges'])}
        self.raw = {i: bytes(BYTE[ch] for ch in key) for key,i in self.vocab.items()}
        self.special = {a['content']: a['id'] for a in data['added_tokens']}
        self.escape = self.special.get('<empty_output>')
        self.raw.update({i: s.encode() for s,i in self.special.items()})
        self.split = re.compile('(' + '|'.join(map(re.escape,self.special)) + ')')

    def encode(self, text):
        ids = []
        for segment in self.split.split(text):
            if segment in self.special:
                special = self.special[segment]
                ids.append(special)
                if special == self.escape:
                    ids.append(special)
                continue
            for part in pieces(segment, self.individual_digits):
                tokens = [ALPHABET[b] for b in part.encode()]
                while len(tokens) > 1:
                    best = min(((self.ranks[pair], i)
                                for i, pair in enumerate(zip(tokens, tokens[1:]))
                                if pair in self.ranks), default=None)
                    if best is None:
                        break
                    _, pos = best
                    tokens[pos:pos+2] = [tokens[pos]+tokens[pos+1]]
                for token in tokens:
                    if token in self.vocab:
                        ids.append(self.vocab[token])
                    elif self.escape is not None:
                        ids.extend((self.escape, BYTE[token]))
                    else:
                        raise ValueError('Missing byte')
        return ids

    def decode(self, ids):
        buf = bytearray()
        tokens = iter(ids)
        for i in tokens:
            if i == self.escape:
                value = next(tokens, None)
                if value == self.escape:
                    buf.extend(self.raw[i])
                elif value is not None and 0 <= value < 256 and ALPHABET[value] not in self.vocab:
                    buf.append(value)
                else:
                    raise ValueError('Invalid byte escape')
            else:
                buf.extend(self.raw[i])
        return buf.decode()
