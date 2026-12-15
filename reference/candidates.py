"""Compare Fast candidates on the same original page and a sequential prefix."""
from pathlib import Path
import statistics
import time
from .bpe import BPE
from .coder import encode
from .model import Model
from .prepare import source, quantize, tables, HASHES, FAST_HASHES


def evaluate(mode, bits):
    root = Path('.models') / mode
    fast = mode == 'fast'
    w = source(root, FAST_HASHES if fast else HASHES)
    print(mode, bits, sum(t.size for t in w.values()), 'parameters')
    model = Model({k: quantize(t, bits) for k,t in w.items()}, tables(fast))
    text = Path('benchmark/island.txt').read_bytes()
    bpe = BPE(root/'tokenizer.json')
    ids = bpe.encode(text.decode())
    assert bpe.decode(ids).encode() == text
    if fast:
        total = 0
        for i in range(0,len(ids),256):
            part = ids[i:i+256]
            total += len(encode(part,model.forward([0]+part[:-1])))
        print(f'{len(ids)} tokens, {total} bytes, {8*total/len(text):.6f} bpb')

    prefix = ids[:32]
    payload = encode(prefix, model.forward([0]+prefix[:-1]))
    times = []
    for _ in range(3):
        start = time.perf_counter()
        result = model.decode(payload,len(prefix))
        times.append(time.perf_counter()-start)
        assert result == prefix
    rate = len(prefix)/statistics.median(times)
    print(f'{rate:.2f} tokens/s sequential NumPy decode')
    return rate


if __name__ == '__main__':
    max_rate = evaluate('max', 8)
    fast_rate = evaluate('fast', 8)
    print(f'Fast int8 / Max int8 {fast_rate/max_rate:.2f}x')
    evaluate('fast', 4)
