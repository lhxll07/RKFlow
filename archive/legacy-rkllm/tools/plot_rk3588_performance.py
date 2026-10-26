"""Plot measured RK3588 projection timings; all input data is saved JSON."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrix',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prefill',type=Path)
    args=parser.parse_args()
    data=json.loads(args.matrix.read_text())
    names=['blk.0.attn_qkv.weight','blk.0.ffn_gate.weight','blk.0.ffn_down.weight','blk.3.attn_q.weight']
    titles=['Linear-attention QKV','FFN gate','FFN down','Full-attention Q']
    fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    for ax,name,title in zip(axes.flat,names,titles):
        rows=[r for r in data['results'] if r['name']==name]
        xs=[r['M'] for r in rows]
        for key,label,color in [('cpu_fp32_1thread','CPU FP32, 1 thread','#4c78a8'),
                                ('cpu_fp32_4threads','CPU FP32, 4 threads','#72b7b2'),
                                ('npu_transient_wrapper','NPU, pack/upload each call','#e45756'),
                                ('npu_resident_probe','NPU, resident weights/buffers','#f2a541')]:
            med=[r['methods'][key]['wall_ms']['median'] for r in rows]
            lo=[r['methods'][key]['wall_ms']['p10'] for r in rows]
            hi=[r['methods'][key]['wall_ms']['p90'] for r in rows]
            ax.plot(xs,med,marker='o',markersize=4,label=label,color=color)
            ax.fill_between(xs,lo,hi,alpha=.12,color=color)
        ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_xticks(xs,labels=xs)
        ax.set_title(title);ax.set_xlabel('M (activation rows)');ax.set_ylabel('Wall time (ms)')
        ax.grid(True,which='both',alpha=.2)
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False)
    fig.suptitle('RK3588 single-core FP16 NPU projections vs FP32 OpenBLAS\nReal Qwen3.5-0.8B weights; identical FP16-rounded operands; median and P10–P90')
    fig.savefig(args.output,dpi=160)
    fig.savefig(args.output.with_suffix('.svg'))
    print(args.output)
    if args.prefill:
        sweep=json.loads(args.prefill.read_text())
        runs=[r for r in sweep['runs'] if not r['warmup']]
        lengths=sorted({r['input_tokens'] for r in runs})
        values=[[r['ttft_ms'] for r in runs if r['input_tokens']==n] for n in lengths]
        med=np.array([np.median(v) for v in values])
        low=np.array([min(v) for v in values]);high=np.array([max(v) for v in values])
        fig2,ax=plt.subplots(figsize=(8.5,4.5),layout='constrained')
        ax.errorbar(lengths,med,yerr=np.stack([med-low,high-med]),marker='o',capsize=4,color='#4c78a8')
        ax.axvspan(64,72,color='#e45756',alpha=.12)
        ax.set_xlabel('Input tokens');ax.set_ylabel('Time to first token (ms)')
        ax.set_xticks(lengths);ax.grid(alpha=.2)
        ax.set_title('Qwen3.5-0.8B: native RKLLM, single NPU core, FP16\n3 measured runs per length; median and min–max; 8 output tokens')
        name=args.output.stem.replace('projection-performance','prefill-sweep')
        target=args.output.with_name(name+args.output.suffix)
        fig2.savefig(target,dpi=160);fig2.savefig(target.with_suffix('.svg'))
        print(target)

if __name__=='__main__':main()
