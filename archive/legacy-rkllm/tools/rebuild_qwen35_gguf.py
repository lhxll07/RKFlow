"""Rebuild an EXACT validated GGUF from existing Qwen3.5 source weights on a board.
This is a transfer aid for one reference file, not a general GGUF converter.
pack needs pinned llama.cpp's gguf-py; rebuild only Python + NumPy + Weights.
Small SSM exponent payloads are included to preserve Torch's precise rounding.
All tensor byte hashes and the complete output SHA256 must match the reference.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from native_converter.weights import Weights
from native_converter.qwen35 import source_name


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while b:=f.read(1024*1024):h.update(b)
    return h.hexdigest()


def payload(weights,spec):
    data=weights.get(spec['source'])
    if spec['operation']=='norm_plus_one':data=data.astype('<f4')+np.float32(1)
    elif spec['operation']=='ssm_exp_reference':
        if spec['n_bytes']>1024 or not spec['name'].endswith('ssm_a'):raise ValueError('Invalid inline payload')
        if hashlib.sha256(data.tobytes()).hexdigest()!=spec['source_sha256']:raise ValueError('SSM source changed')
        return bytes.fromhex(spec['inline_hex'])
    elif spec['operation']!='cast':raise ValueError('Unsupported operation')
    return np.ascontiguousarray(data,dtype=spec['dtype']).tobytes()


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    pack=sub.add_parser('pack');pack.add_argument('--source',type=Path,required=True);pack.add_argument('--gguf',type=Path,required=True)
    pack.add_argument('--gguf-py',type=Path,required=True);pack.add_argument('--recipe',type=Path,required=True)
    build=sub.add_parser('rebuild');build.add_argument('--source',type=Path,required=True);build.add_argument('--recipe',type=Path,required=True)
    build.add_argument('--output',type=Path,required=True)
    a=p.parse_args();weights=Weights(a.source)
    try:
        if a.action=='pack':
            if a.recipe.exists() or a.recipe.with_suffix('.header.gz').exists():raise FileExistsError(a.recipe)
            sys.path.insert(0,str(a.gguf_py.resolve()));from gguf import GGUFReader
            r=GGUFReader(a.gguf)
            recipe={'format':'validated-qwen35-gguf-rebuild-v1','gguf_sha256':digest(a.gguf),'size':a.gguf.stat().st_size,'tensors':[]}
            with a.gguf.open('rb') as f:header=f.read(r.data_offset)
            recipe['header_sha256']=hashlib.sha256(header).hexdigest()
            with gzip.open(a.recipe.with_suffix('.header.gz'),'xb') as f:f.write(header)
            for t in r.tensors:
                target=t.name.replace('post_attention_norm.weight','ffn_norm.weight')
                name=source_name(target)
                dtype={0:'<f4',1:'<f2'}[int(t.tensor_type)]
                operation='cast'
                if t.name.endswith(('attn_norm.weight','post_attention_norm.weight','attn_q_norm.weight','attn_k_norm.weight')) or t.name=='output_norm.weight':operation='norm_plus_one'
                spec={'name':t.name,'source':name,'operation':operation,'dtype':dtype,'offset':t.data_offset,'n_bytes':t.n_bytes}
                expected=t.data.tobytes()
                if t.name.endswith('ssm_a'):
                    spec.update(operation='ssm_exp_reference',inline_hex=expected.hex(),source_sha256=hashlib.sha256(weights.get(name).tobytes()).hexdigest())
                generated=payload(weights,spec)
                if generated!=expected:raise ValueError(f'Byte mismatch: {t.name}')
                spec['sha256']=hashlib.sha256(expected).hexdigest();recipe['tensors'].append(spec)
            a.recipe.write_text(json.dumps(recipe,indent=2)+'\n')
            print(json.dumps({'tensor_count':len(recipe['tensors']),'all_tensor_bytes_equal':True,'gguf_sha256':recipe['gguf_sha256']}))
        else:
            if a.output.exists():raise FileExistsError(a.output)
            recipe=json.loads(a.recipe.read_text())
            if recipe['format']!='validated-qwen35-gguf-rebuild-v1':raise ValueError('Recipe format')
            with gzip.open(a.recipe.with_suffix('.header.gz'),'rb') as f:header=f.read()
            if hashlib.sha256(header).hexdigest()!=recipe['header_sha256']:raise ValueError('Header mismatch')
            with a.output.open('xb') as f:
                f.write(header);f.truncate(recipe['size'])
                last=len(header)
                for spec in recipe['tensors']:
                    if spec['offset']<last or spec['offset']+spec['n_bytes']>recipe['size']:raise ValueError('Invalid tensor range')
                    b=payload(weights,spec)
                    if len(b)!=spec['n_bytes'] or hashlib.sha256(b).hexdigest()!=spec['sha256']:raise ValueError(f"Tensor mismatch: {spec['name']}")
                    f.seek(spec['offset']);f.write(b);last=spec['offset']+len(b)
            actual=digest(a.output)
            if actual!=recipe['gguf_sha256']:raise ValueError('Complete output SHA256 mismatch')
            print(json.dumps({'complete':True,'sha256':actual,'bytes':recipe['size'],'tensors':len(recipe['tensors'])}))
    finally:weights.close()

if __name__=='__main__':main()
