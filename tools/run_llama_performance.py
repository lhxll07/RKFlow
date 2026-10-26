"""Run pinned llama.cpp CPU configurations sequentially on identical token IDs.
Configuration JSON: list of {name,model,threads,ubatch,gpu_layers,env?}.
Trace runs must be separate. Preserves full output tokens, logs and sensors.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading

if __package__:
    from .board_metrics import monitor, temperature, digest
else:
    from board_metrics import monitor, temperature, digest


def validate_cpu_config(config):
    if config.get('gpu_layers', 0) != 0 or config.get('require_npu_submits'):
        raise ValueError('Only CPU configurations are supported; no NPU backend is implemented')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary',type=Path,required=True)
    p.add_argument('--library-dir',type=Path,required=True)
    p.add_argument('--configs',type=Path,required=True)
    p.add_argument('--cases',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--context',type=int,default=128)
    p.add_argument('--new-tokens',type=int,default=16)
    p.add_argument('--rounds',type=int,default=3)
    p.add_argument('--warmups',type=int,default=1)
    a=p.parse_args();configs=json.loads(a.configs.read_text())
    for config in configs:
        validate_cpu_config(config)
    a.output.mkdir(exist_ok=False)
    hashes={str(Path(v['model']).resolve()):digest(Path(v['model'])) for v in configs}
    report={'context':a.context,'new_tokens':a.new_tokens,'rounds':a.rounds,'warmups':a.warmups,
            'case_sha256':digest(a.cases),'model_sha256':hashes,'trace_enabled':False,
            'cpu_affinity':[4,5,6,7],'batches':[],'runs':[]}
    expected={}
    for batch,cfg in enumerate(configs):
        env=dict(os.environ,LD_LIBRARY_PATH=str(a.library_dir.resolve()),
                 LLAMA_BENCH_BACKEND_DIR=str(a.library_dir.resolve()),OMP_NUM_THREADS=str(cfg['threads']))
        env.update(cfg.get('env',{}))
        if env.get('LD_PRELOAD') or env.get('RKPERF_TRACE'):
            raise RuntimeError('Instrumented timing refused')
        cmd=['taskset','-c','4-7',str(a.binary.resolve()),str(Path(cfg['model']).resolve()),
             str(a.context),str(a.new_tokens),str(a.rounds),str(a.warmups),str(a.cases.resolve()),
             str(cfg['threads']),str(cfg['ubatch']),'0']
        info={'batch':batch,'config':cfg,'temperature_before':temperature()}
        child=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        samples=[];stop=threading.Event()
        thread=threading.Thread(target=monitor,args=(child.pid,stop,samples),daemon=True);thread.start()
        try:
            with (a.output/f'{batch}.log').open('w') as log:
                for line in child.stdout:
                    log.write(line);log.flush()
                    if line.startswith('LLAMA_BENCH_DIAGNOSTIC='):
                        raise RuntimeError('Diagnostic profiling cannot be used for performance timing')
                    if line.startswith('LLAMA_BENCH_INIT='):info.update(json.loads(line.split('=',1)[1]))
                    elif line.startswith('LLAMA_BENCH_BACKEND='):info.update(json.loads(line.split('=',1)[1]))
                    elif line.startswith('LLAMA_BENCH_RUN='):
                        row=json.loads(line.split('=',1)[1]);row.update(batch=batch,name=cfg['name'])
                        if not row['valid']:raise RuntimeError('Invalid model output')
                        key=(cfg.get('equality_group',cfg['name']),row['case'])
                        row['tokens_equal_previous']=row['tokens']==expected.setdefault(key,row['tokens'])
                        report['runs'].append(row)
                        if cfg.get('equality_group') and not row['tokens_equal_previous']:
                            raise RuntimeError('Output changed within requested equality group')
                        print(json.dumps({k:row[k] for k in ['name','case','warmup','valid','ttft_ms','decode_events_tps','tokens_equal_previous']}),flush=True)
        except BaseException:
            child.terminate();raise
        finally:
            info['returncode']=child.wait();stop.set();thread.join(timeout=2)
            info.update(sensor_samples=samples,temperature_after=temperature());report['batches'].append(info)
            (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        if info['returncode']:raise RuntimeError(f"Config failed: {cfg['name']}")
    report['summary']=[]
    for batch,cfg in enumerate(configs):
        measured=[r for r in report['runs'] if r['batch']==batch and not r['warmup']]
        for length in sorted({r['input_tokens'] for r in measured}):
            rows=[r for r in measured if r['input_tokens']==length]
            summary={'batch':batch,'name':cfg['name'],'input_tokens':length,'count':len(rows),
                     'tokens_stable':all(r['tokens_equal_previous'] for r in rows)}
            for key in ['ttft_ms','decode_events_tps','prefill_ms','generate_ms','wall_ms']:
                values=[r[key] for r in rows];summary[key]={'median':statistics.median(values),'min':min(values),'max':max(values)}
            report['summary'].append(summary)
    report['all_output_tokens_equal_within_groups']=all(r['tokens_equal_previous'] for r in report['runs'])
    report['complete']=True
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'complete':True,'summary':report['summary']}),flush=True)

if __name__=='__main__':main()
