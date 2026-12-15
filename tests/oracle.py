"""Read test input on stdin and compute independent expected bytes/ids."""
import json
from pathlib import Path
import sys
from reference.bpe import BPE
from reference.coder import encode

request = json.load(sys.stdin)
if 'mode' in request:
    tok = BPE(Path('.models') / request['mode'] / 'tokenizer.json')
    result = [tok.encode(t) for t in request['texts']]
else:
    result = [encode(*case).hex() for case in request['cases']]
json.dump(result,sys.stdout)
