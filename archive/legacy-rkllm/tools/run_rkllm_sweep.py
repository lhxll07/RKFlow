"""Sequential fixed-token RKLLM CPU/config sweep with samples and sensor logs.
Run with saved frequency governors; restore them separately after experiments.
All models must use the same tokenizer vocabulary as the prepared token cases.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
from run_rkllm_performance import monitor, temperature, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--library-dir', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--cases', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cpu-configs', default='4:0xf0')
    p.add_argument('--context', type=int, default=128)
    p.add_argument('--new-tokens', type=int, default=8)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--warmups', type=int, default=1)
    a = p.parse_args()
    configs = []
    for item in a.cpu_configs.split(','):
        n, mask = item.split(':'); n = int(n); mask = int(mask, 0)
        cpus = [i for i in range(8) if mask & (1 << i)]
        if not 1 <= n <= len(cpus) or mask > 255: raise ValueError(item)
        configs.append((n, mask, cpus))
    a.output.mkdir(exist_ok=False)
    report = {'model': str(a.model.resolve()), 'model_sha256': digest(a.model),
              'input_sha256': digest(a.cases), 'context': a.context, 'new_tokens': a.new_tokens,
              'rounds': a.rounds, 'warmups': a.warmups, 'history': False, 'ignore_eos': True,
              'trace_enabled': False, 'prefix_chunk': int(os.environ.get('RKPERF_PREFILL_CHUNK',0)),
              'clear_each_run': bool(os.environ.get('RKPERF_CLEAR_EACH_RUN')), 'batches': [], 'runs': []}
    expected = {}
    for batch, (n, mask, cpus) in enumerate(configs):
        env = dict(os.environ, LD_LIBRARY_PATH=str(a.library_dir.resolve()),
                   RKPERF_CPU_THREADS=str(n), RKPERF_CPU_MASK=str(mask))
        if env.get('LD_PRELOAD') or env.get('RKPERF_TRACE'): raise RuntimeError('Refuse instrumented timing')
        cmd = ['taskset', '-c', ','.join(map(str, cpus)), str(a.binary.resolve()), str(a.model.resolve()),
               str(a.context), str(a.new_tokens), str(a.rounds), str(a.warmups), str(a.cases.resolve())]
        info = {'batch': batch, 'threads': n, 'mask': mask, 'cpus': cpus, 'temperature_before': temperature()}
        samples = []; stop = threading.Event()
        child = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        thread = threading.Thread(target=monitor, args=(child.pid, stop, samples), daemon=True); thread.start()
        try:
            with (a.output/f'{batch}-cpu{n}-{mask:x}.log').open('w') as log:
                for line in child.stdout:
                    log.write(line); log.flush()
                    if line.startswith('BENCH_INIT='): info.update(json.loads(line.split('=', 1)[1]))
                    if line.startswith('BENCH_RUN='):
                        row = json.loads(line.split('=', 1)[1]); row.update(batch=batch, threads=n, mask=mask)
                        report['runs'].append(row)
                        print(json.dumps({k:row[k] for k in ('batch', 'case', 'warmup', 'valid', 'ttft_ms', 'decode_events_tps')}), flush=True)
                        if not row['valid'] or row.get('total_prefill_tokens',row['prefill_tokens']) != row['input_tokens']:
                            raise RuntimeError('Invalid output/prefill count')
                        if row['tokens'] != expected.setdefault(row['case'], row['tokens']):
                            raise RuntimeError('Output changed across CPU configurations/rounds')
        except BaseException:
            child.terminate(); raise
        finally:
            info['returncode'] = child.wait(); stop.set(); thread.join(timeout=2)
            info['temperature_after'] = temperature(); info['sensor_samples'] = samples
            report['batches'].append(info)
            (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        if info['returncode']: raise RuntimeError('Runtime process failed')
    report['summary'] = []
    for batch in range(len(configs)):
        measured = [r for r in report['runs'] if r['batch'] == batch and not r['warmup']]
        for length in sorted({r['input_tokens'] for r in measured}):
            rows = [r for r in measured if r['input_tokens'] == length]
            summary = {'batch': batch, 'threads': configs[batch][0], 'mask': configs[batch][1],
                       'input_tokens': length, 'count': len(rows)}
            for key in ['ttft_ms', 'decode_events_tps', 'prefill_ms', 'generate_ms', 'wall_ms']:
                v = [r[key] for r in rows]
                summary[key] = {'median': statistics.median(v), 'min': min(v), 'max': max(v)}
            report['summary'].append(summary)
    report['complete'] = True; report['all_output_tokens_equal'] = True
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({'complete': True, 'summary': report['summary']}), flush=True)

if __name__ == '__main__': main()
