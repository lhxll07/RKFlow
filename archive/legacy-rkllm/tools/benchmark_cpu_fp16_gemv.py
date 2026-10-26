"""Strengthen M=1 CPU comparison using actual FP16 storage and NEON dot products."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from native_converter.weights import Weights
from native_converter.qwen35 import transform
from benchmark_open_npu import BLASThreads,summarize,sensors,pin_threads

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    if args.report.exists():raise FileExistsError(args.report)
    thread_affinity=pin_threads()
    lib=c.CDLL(str(args.library.resolve()))
    lib.probe_cpu_fp16_gemv.argtypes=[c.c_void_p,c.c_void_p,c.c_void_p,c.c_int,c.c_int,c.c_int]
    lib.probe_cpu_fp16_gemv.restype=c.c_int
    blas=BLASThreads();weights=Weights(args.model);results=[]
    rng=np.random.default_rng(20261011)
    specs=[('blk.0.attn_qkv.weight','model.language_model.layers.0.linear_attn.in_proj_qkv.weight'),
           ('blk.0.ffn_gate.weight','model.language_model.layers.0.mlp.gate_proj.weight'),
           ('blk.0.ffn_down.weight','model.language_model.layers.0.mlp.down_proj.weight'),
           ('blk.3.attn_q.weight','model.language_model.layers.3.self_attn.q_proj.weight')]
    try:
        for name,source in specs:
            w=np.ascontiguousarray(transform(weights.get(source),name),dtype='<f2');n,k=w.shape
            inputs=[rng.uniform(-.25,.25,(1,k)).astype('<f2') for _ in range(4)]
            w32=w.astype('<f4');a32=[a.astype('<f4') for a in inputs]
            blas.threads(4);refs=[a@w32.T for a in a32]
            out=np.empty((1,n),dtype='<f4')
            row={'name':name,'M':1,'K':k,'N':n,'methods':{},'temperature_before':sensors()}
            for threads in [1,4]:
                blas.threads(threads)
                for method in ['neon_fp16','openblas_fp32']:
                    def fn(index):
                        if method=='neon_fp16':
                            rc=lib.probe_cpu_fp16_gemv(inputs[index].ctypes.data,w.ctypes.data,
                                                      out.ctypes.data,k,n,threads)
                            if rc:raise RuntimeError(f'CPU probe failed: {rc}')
                            return out
                        return a32[index]@w32.T
                    for i in range(4):fn(i)
                    samples=[]
                    for i in range(100):
                        start=time.perf_counter_ns();got=fn(i%4)
                        samples.append((time.perf_counter_ns()-start)/1e6)
                    max_error=0
                    for i in range(4):
                        got=fn(i);error=np.abs(got-refs[i]);max_error=max(max_error,float(error.max()))
                        if not(np.isfinite(got).all() and np.all(error<=5e-4+2e-3*np.abs(refs[i]))):
                            raise RuntimeError(f'CPU numeric mismatch: {name}/{threads}/{method}')
                    row['methods'][f'{method}_{threads}thread']={'wall_ms':summarize(samples),
                                                             'valid':True,'max_abs_error':max_error}
            row['temperature_after']=sensors();results.append(row)
            print(json.dumps({'name':name,'median_ms':{k:v['wall_ms']['median'] for k,v in row['methods'].items()}}),flush=True)
        args.report.write_text(json.dumps({'date':'2026-10-11','scope':'M=1 GEMV only; real weights, synthetic inputs',
            'cpu_affinity':sorted(os.sched_getaffinity(0)),'all_thread_affinity':thread_affinity,'all_thread_affinity_after':pin_threads(),'neon_dtype':'FP16 storage; FP32 accumulation',
            'openblas_dtype':'FP16-rounded operands stored as FP32; FP32 accumulation',
            'complete':True,'results':results},ensure_ascii=False,indent=2)+'\n')
    finally:weights.close();blas.threads(blas.original)

if __name__=='__main__':main()
