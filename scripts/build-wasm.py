"""Compile freestanding WASM for each verified model. No runtime libc."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

llvm = Path('/opt/homebrew/opt/llvm@22/bin')
lld = Path('/opt/homebrew/opt/lld@22/bin')
cc = os.environ.get('WASM_CC', str(llvm/'clang') if llvm.exists() else 'clang')
if lld.exists():
    os.environ['PATH'] = f"{lld}:{os.environ['PATH']}"

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reference import header5
common_flags = ['--target=wasm32','-O3','-std=c11','-ffreestanding','-fno-builtin','-nostdlib','-Wall','-Wextra','-Werror',
                '-Wl,--no-entry','-Wl,--export-memory','-Wl,--export=__heap_base','-Wl,-z,stack-size=262144']
shared_flags = ['-DSHARED','-matomics','-mbulk-memory','-Wl,--shared-memory','-Wl,--import-memory',
                '-Wl,--export=__stack_pointer']

def build5(mode):
    dest, meta = header5.manifest(mode)
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp,'model.h').write_text(header5.header(mode,meta))
        args = [cc,*common_flags,'-msimd128','-I',tmp,'wasm/engine5.c']
        subprocess.run([*args,'-o',str(dest/'v5.wasm')],check=True)
        subprocess.run([*args,*shared_flags,'-Wl,--initial-memory=67108864','-Wl,--max-memory=1073741824',
                        '-Wl,-z,stack-size=1572864','-Wl,--stack-first',
                        '-o',str(dest/'v5-workers.wasm')],check=True)
    header5.tables(mode).tofile(dest/'v5.bin')

if '--v5' in sys.argv:
    for mode in ('max','fast','balanced'):
        build5(mode)
    sys.exit()
# --v4 OUT builds only the V4 engines (scalar and SIMD) and their 2,048-row RoPE
# tables into OUT/<mode>/, reading the packed models already in public/models.
v4 = Path(sys.argv[sys.argv.index('--v4')+1]) if '--v4' in sys.argv else None
for mode in ('max','fast','balanced'):
    meta = json.loads(Path(f'golden/{mode}.json').read_text())
    root = Path('.models/packed')/meta['modelId']
    dest = Path('public/models')/meta['modelId']
    if v4:
        import numpy as np
        from reference.resets import rope
        root, dest = dest, v4/mode
        dest.mkdir(exist_ok=True,parents=True)
        # The engine finds the tables right after the weights.
        rope_offset = (root/'model.bin').stat().st_size
        assert rope_offset % 4 == 0
        (dest/'rope.bin').write_bytes(np.concatenate(rope(mode, 2048)).astype('<i4').tobytes())
    else:
        dest.mkdir(exist_ok=True,parents=True)
        for name in ['manifest.json','model.bin','tokenizer.json']:
            shutil.copyfile(root/name,dest/name)
    tensors = json.loads((root/'manifest.json').read_text())['tensors']
    fast, balanced = mode == 'fast', mode == 'balanced'
    common = ['rsqrt','exp','sigmoid','cos','sin']
    if balanced:
        embed = 'model.embeddings.tok_embeddings.weight'
        common += [embed, embed, 'model.final_norm.weight', 'model.embeddings.norm.weight',
                   'lm_head.dense.weight', 'lm_head.norm.weight', 'output.bias']
        block = ['attn_norm.weight','attn.q_proj.weight','attn.k_proj.weight','attn.v_proj.weight',
                 'attn.Wo.weight','mlp_norm.weight','mlp.Wi.weight','mlp.Wo.weight']
        prefix = 'model'
    elif fast:
        common += ['gpt_neox.embed_in.weight','embed_out.weight','gpt_neox.final_layer_norm.weight',
                   'gpt_neox.final_layer_norm.bias']
        block = ['input_layernorm.weight','input_layernorm.bias','attention.query_key_value.weight',
                 'attention.query_key_value.bias','attention.dense.weight','attention.dense.bias',
                 'post_attention_layernorm.weight','post_attention_layernorm.bias','mlp.dense_h_to_4h.weight',
                 'mlp.dense_h_to_4h.bias','mlp.dense_4h_to_h.weight','mlp.dense_4h_to_h.bias']
        prefix = 'gpt_neox'
    else:
        common += ['model.embed_tokens.weight','model.embed_tokens.weight','model.norm.weight']
        block = ['input_layernorm.weight','self_attn.q_proj.weight','self_attn.k_proj.weight',
                 'self_attn.v_proj.weight','self_attn.o_proj.weight','post_attention_layernorm.weight',
                 'mlp.gate_proj.weight','mlp.up_proj.weight','mlp.down_proj.weight']
        prefix = 'model'

    # Balanced layer 0 has no attention norm; its slot is unused.
    def offsets(keys):
        return '{'+','.join(str(tensors[key]['offset'] if key in tensors else 0) for key in keys)+'}'

    blocks = [offsets([f'{prefix}.layers.{i}.{name}' for name in block])
              for i in range(meta['layers'])]
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp,'model.h').write_text(f"""
#define FAST {int(fast)}
#define BALANCED {int(balanced)}
#define WIDTH {meta['width']}
#define VOCAB {meta['vocab']}
#define LAYERS {meta['layers']}
{f"#define V4 1{chr(10)}#define ROPE {rope_offset}" if v4 else ""}
static const unsigned common[] = {offsets(common)};
static const unsigned blocks[LAYERS][{len(block)}] = {{{','.join(blocks)}}};
""")
        args = [cc,*common_flags,'-I',tmp,'wasm/engine.c']
        shared = [*shared_flags,'-Wl,--max-memory=536870912']
        variants = [('engine',[]),('simd',['-msimd128'])]+([] if v4 else [('workers',['-msimd128',*shared])])
        for name,flags in variants:
            subprocess.run([*args,*flags,'-o',str(dest/(name+'.wasm'))],check=True)
        if not v4:
            # V4 (version 5 files, WebGPU only): the host engine for the
            # n-gram tables and coder, and the RoPE table placed after the weights.
            import numpy as np
            from reference.resets import rope
            (dest/'rope.bin').write_bytes(np.concatenate(rope(mode, 2048)).astype('<i4').tobytes())
            offset = (dest/'model.bin').stat().st_size
            # Same header as --v4 builds: the V4 lines replace the empty line after LAYERS.
            header = Path(tmp,'model.h').read_text().replace(f"#define LAYERS {meta['layers']}\n\n",
                f"#define LAYERS {meta['layers']}\n#define V4 1\n#define ROPE {offset}\n",1)
            assert '#define V4 1' in header
            with tempfile.TemporaryDirectory() as tmp4:
                Path(tmp4,'model.h').write_text(header)
                subprocess.run([*(tmp4 if a==tmp else a for a in args),'-msimd128','-o',str(dest/'v4.wasm')],check=True)
            build5(mode)
if v4:
    sys.exit()

# Brotli 1.2.1 (MIT), pinned by digest. Squish offers it as a hybrid
# candidate because browsers expose no Brotli streams. Its output must
# match native Brotli byte for byte; tests/brotli.test.mjs checks this.
import hashlib
import tarfile
import urllib.request
url = 'https://github.com/google/brotli/archive/refs/tags/v1.2.1.tar.gz'
digest = '98d35d11a78dc453aebb7d10c3748f3f73ff78c8267c0dc697b8631f67bf7e8f'
archive = Path('.models/brotli-1.2.1.tar.gz')
if not archive.exists():
    archive.parent.mkdir(exist_ok=True, parents=True)
    with urllib.request.urlopen(url) as response:
        archive.write_bytes(response.read())
if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
    archive.unlink()
    raise SystemExit('Brotli source digest mismatch')
source = Path('.models/brotli-1.2.1/c')
if not source.exists():
    with tarfile.open(archive) as tar:
        tar.extractall('.models', filter='data')
c_files = sorted(str(p) for part in ('common', 'enc', 'dec') for p in (source/part).glob('*.c'))
subprocess.run([cc, '--target=wasm32', '-Os', '-std=c11', '-ffreestanding', '-fno-builtin', '-nostdlib',
                '-isystem', 'wasm/brotli/include', '-I', str(source/'include'), '-DBROTLI_HAVE_LOG2=1',
                '-Wl,--no-entry', '-Wl,--export-memory', '-Wl,--export=__heap_base',
                '-Wl,-z,stack-size=1048576', '-Wl,--strip-all', 'wasm/brotli/brotli.c', *c_files,
                '-o', 'public/brotli.wasm'], check=True)
