"""Render standalone PNG/SVG figures from the audited optimization summary."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    r = json.loads(a.input.read_text())
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    a.output_dir.mkdir(exist_ok=True)

    def save(fig, stem):
        for ext in ['png', 'svg']:
            fig.savefig(a.output_dir/(stem+'-20261011.'+ext), dpi=180, bbox_inches='tight')
        plt.close(fig)

    def find(exp, name, length):
        for row in r['experiments'][exp]['summary']:
            if row.get('name', 'native_rkllm') == name and row['input_tokens'] == length:
                return row
        raise KeyError((exp, name, length))

    paths = [('native-fresh-baseline', 'native_rkllm', 'RKLLM FP16'),
             ('cpu-gguf-performance', 'cpu_f16_t4_u128', 'CPU F16'),
             ('cpu-gguf-performance', 'cpu_q8_t4_u128', 'CPU Q8'),
             ('cpu-kai-performance', 'cpu_kai_q8', 'CPU Q8 + KAI'),
             ('cpu-gguf-performance', 'cpu_q4km_t4_u128', 'CPU Q4_K_M'),
             ('cpu-kai-performance', 'cpu_q4_0_baseline', 'CPU Q4_0'),
             ('startup-performance', 'chain_pruned_full', 'NPU W8A8 chain')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, metric, title in [(axes[0], 'ttft_ms', 'Time to first token (lower is better)'),
                              (axes[1], 'decode_events_tps', 'Decode throughput (higher is better)')]:
        values = [find(e, n, 96)[metric] for e, n, _ in paths]
        med = [v['median'] for v in values]
        error = [[v['median']-v['min'] for v in values], [v['max']-v['median'] for v in values]]
        bars = ax.barh(np.arange(len(paths)), med, xerr=error, capsize=3,
                       color=['#68737d', '#8999ad', '#5383b1', '#32658a', '#70a691', '#338467', '#d18541'])
        ax.set_yticks(np.arange(len(paths)), [x[2] for x in paths]); ax.invert_yaxis()
        ax.set_title(title); ax.set_xlabel('ms' if metric == 'ttft_ms' else 'token/s')
        ax.bar_label(bars, fmt='%.1f', padding=5); ax.set_xlim(0, max(v['max'] for v in values)*1.20)
    fig.suptitle('Qwen3.5-0.8B text: 96 input / 16 output tokens, 4 A76 cores\nMedians and min-max of 3 measured runs; different precision paths can change answers', fontsize=12)
    fig.tight_layout(); save(fig, 'rk3588-optimization-model')

    batches = r['experiments']['startup-performance']['batches']
    labels = ['Original slim', 'Pruned slim', 'Pruned packed']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for ax, values, title, unit in [
        (axes[0], [b['load_ms']/1000 for b in batches], 'Model + context initialization', 'seconds'),
        (axes[1], [b['sampled_peak_MiB']/1024 for b in batches], 'Sampled process memory peak', 'GiB')]:
        bars = ax.bar(labels, values, color=['#68737d', '#5383b1', '#338467'])
        ax.bar_label(bars, fmt='%.2f', padding=4); ax.set_ylabel(unit); ax.set_title(title)
        ax.set_ylim(0, max(values)*1.18)
    fig.suptitle('Startup optimization: same measured output token IDs\nFile cache was not dropped; slim regeneration and first-request caches are separate', fontsize=12)
    fig.tight_layout(); save(fig, 'rk3588-optimization-startup')

    rows = r['experiments']['long-performance']['summary']
    names = list(dict.fromkeys(row['name'] for row in rows))
    lengths = sorted({row['input_tokens'] for row in rows})
    alias = {'long_cpu_q8':'CPU Q8', 'long_cpu_kai_q8':'CPU Q8 + KAI',
             'long_cpu_kai_q8_fa':'CPU Q8 + KAI + FA', 'long_cpu_q4_0':'CPU Q4_0',
             'long_npu_chain_single':'NPU chain single / ub128',
             'long_npu_chain_three':'NPU chain three / ub128',
             'long_npu_chain_three_u512':'NPU chain three / ub512',
             'long_npu_three_u512_fa':'NPU chain three / ub512 + FA'}
    data = np.array([[length*1000/find('long-performance', n, length)['ttft_ms']['median']
                      for length in lengths] for n in names])
    fig, ax = plt.subplots(figsize=(9.6, 6))
    image = ax.imshow(data, cmap='YlGnBu', aspect='auto')
    ax.set_yticks(np.arange(len(names)), [alias[n] for n in names]); ax.set_xticks(np.arange(len(lengths)), lengths)
    for i in range(len(names)):
        for j in range(len(lengths)):
            ax.text(j, i, f'{data[i,j]:.0f}', ha='center', va='center',
                    color='white' if data[i,j]>data.max()*.7 else 'black')
    ax.set_xlabel('Input tokens'); ax.set_title('Effective prompt throughput = input tokens / TTFT\nContext 1152, 8 fixed output tokens, 3 measured runs')
    fig.colorbar(image, ax=ax, label='input token/s (includes first-token work)')
    fig.tight_layout(); save(fig, 'rk3588-optimization-long')


if __name__ == '__main__':
    main()
