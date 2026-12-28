import json
from pathlib import Path
import numpy as np
from .fixed import divide
from .resets import rope

SPAN, HIDDEN, CONTEXT_IN, CAND_IN = 1024, 32, 19, 10
NET = [('context', (HIDDEN, CONTEXT_IN)), ('cand', (HIDDEN, CAND_IN)), ('bias1', (HIDDEN,)),
       ('mid', (HIDDEN, HIDDEN)), ('bias2', (HIDDEN,)), ('out', (HIDDEN,)), ('bias3', (1,))]
NETS = Path('reference/nets5')


def manifest(mode):
    model = json.loads(Path(f'golden/{mode}.json').read_text())['modelId']
    root = Path('public/models')/model
    return root, json.loads((root/'manifest.json').read_text())


def header(mode, meta):
    tensors, fast, balanced = meta['tensors'], mode == 'fast', mode == 'balanced'
    common = ['rsqrt', 'exp', 'sigmoid', 'cos', 'sin']
    if balanced:
        embed = 'model.embeddings.tok_embeddings.weight'
        common += [embed, embed, 'model.final_norm.weight', 'model.embeddings.norm.weight',
                   'lm_head.dense.weight', 'lm_head.norm.weight', 'output.bias']
        block = ['attn_norm.weight', 'attn.q_proj.weight', 'attn.k_proj.weight', 'attn.v_proj.weight',
                 'attn.Wo.weight', 'mlp_norm.weight', 'mlp.Wi.weight', 'mlp.Wo.weight']
        prefix = 'model'
    elif fast:
        common += ['gpt_neox.embed_in.weight', 'embed_out.weight', 'gpt_neox.final_layer_norm.weight',
                   'gpt_neox.final_layer_norm.bias']
        block = ['input_layernorm.weight', 'input_layernorm.bias', 'attention.query_key_value.weight',
                 'attention.query_key_value.bias', 'attention.dense.weight', 'attention.dense.bias',
                 'post_attention_layernorm.weight', 'post_attention_layernorm.bias', 'mlp.dense_h_to_4h.weight',
                 'mlp.dense_h_to_4h.bias', 'mlp.dense_4h_to_h.weight', 'mlp.dense_4h_to_h.bias']
        prefix = 'gpt_neox'
    else:
        common += ['model.embed_tokens.weight', 'model.embed_tokens.weight', 'model.norm.weight']
        block = ['input_layernorm.weight', 'self_attn.q_proj.weight', 'self_attn.k_proj.weight',
                 'self_attn.v_proj.weight', 'self_attn.o_proj.weight', 'post_attention_layernorm.weight',
                 'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight']
        prefix = 'model'

    def offsets(keys):
        return '{'+','.join(str(tensors[key]['offset'] if key in tensors else 0) for key in keys)+'}'
    blocks = [offsets([f'{prefix}.layers.{i}.{name}' for name in block]) for i in range(meta['layers'])]
    return f"""#define FAST {int(fast)}
#define BALANCED {int(balanced)}
#define WIDTH {meta['width']}
#define VOCAB {meta['vocab']}
#define LAYERS {meta['layers']}
static const unsigned common[12] = {offsets(common)};
static const unsigned blocks[LAYERS][{len(block)}] = {{{','.join(blocks)}}};
"""


def tables(mode, net=None):
    from decimal import Decimal, ROUND_HALF_EVEN, localcontext
    cos, sin = [divide(t[:SPAN], 4) for t in rope(mode, 2*SPAN)]
    with localcontext() as ctx:
        ctx.prec = 40
        ln = [int(((1+Decimal(i)/256).ln()*65536).quantize(Decimal(1), ROUND_HALF_EVEN)) for i in range(257)]
    if net is None:
        net = json.loads((NETS/f'{mode}.json').read_text())
    words = [np.asarray(net[name], np.int64).reshape(shape).ravel() for name, shape in NET]
    return np.concatenate([cos.ravel(), sin.ravel(), ln, *words]).astype('<i4')
