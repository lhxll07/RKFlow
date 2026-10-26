"""Run an ABBA comparison of native and reference RKLLM files on one RK3588.
All cases use identical external token IDs, fixed output length, history off,
and a common official Runtime. Timing runs are not traced.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import threading
import time

def temperature():
    result={}
    for p in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:result[(p/'type').read_text().strip()]=int((p/'temp').read_text())/1000
        except OSError:pass
    return result

def monitor(pid,stop,samples):
    while not stop.is_set():
        data={'monotonic':time.monotonic(),'temperature':temperature()}
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith(('VmRSS:','VmHWM:')):
                    key,value,*_=line.split();data[key.rstrip(':')]=int(value)
        except OSError:pass
        for label,p in [('npu_freq','/sys/class/devfreq/fdab0000.npu/cur_freq'),
                        ('cpu4_freq','/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq'),
                        ('cpu6_freq','/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq')]:
            try:data[label]=int(Path(p).read_text())
            except OSError:pass
        samples.append(data);stop.wait(.2)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary',type=Path,required=True)
    parser.add_argument('--library-dir',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--native',type=Path,required=True)
    parser.add_argument('--cases',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--rounds',type=int,default=2)
    parser.add_argument('--new-tokens',type=int,default=32)
    args=parser.parse_args()
    args.output.mkdir(exist_ok=False)
    env=dict(os.environ,LD_LIBRARY_PATH=str(args.library_dir.resolve()),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    report={'date':'2026-10-11','context':128,'new_tokens':args.new_tokens,'rounds_per_batch':args.rounds,
            'batch_order':['reference','native','native','reference'],'history':False,'ignore_eos':True,
            'cpu_affinity':[4,5,6,7],'token_input_sha256':digest(args.cases),
            'model_sha256':{'reference':digest(args.reference),'native':digest(args.native)},
            'batches':[],'runs':[]}
    models={'reference':args.reference,'native':args.native}
    for batch,kind in enumerate(report['batch_order']):
        command=['taskset','-c','4-7',str(args.binary.resolve()),str(models[kind].resolve()),'128',
                 str(args.new_tokens),str(args.rounds),'1',str(args.cases.resolve())]
        sensors=[];stop=threading.Event()
        process=subprocess.Popen(command,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        thread=threading.Thread(target=monitor,args=(process.pid,stop,sensors),daemon=True);thread.start()
        info={'batch':batch,'kind':kind,'temperature_before':temperature()}
        with (args.output/f'{batch}-{kind}.log').open('w') as log:
            try:
                for line in process.stdout:
                    log.write(line);log.flush()
                    if line.startswith('BENCH_INIT='):
                        info.update(json.loads(line.split('=',1)[1]))
                        print(json.dumps({'batch':batch,'kind':kind,'load_ms':info['load_ms']}),flush=True)
                    elif line.startswith('BENCH_RUN='):
                        row=json.loads(line.split('=',1)[1]);row.update({'batch':batch,'kind':kind})
                        report['runs'].append(row)
                        print(json.dumps({key:row[key] for key in ['batch','kind','case','round','warmup','valid',
                            'input_tokens','output_tokens','ttft_ms','decode_events_tps','prefill_ms','generate_ms','memory_mb']}),flush=True)
            finally:
                code=process.wait();stop.set();thread.join(timeout=1)
        info.update({'returncode':code,'temperature_after':temperature(),'sensor_samples':sensors})
        report['batches'].append(info)
        (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        if code:raise RuntimeError(f'RKLLM batch failed: {batch}/{kind}/{code}')
    measured=[r for r in report['runs'] if not r['warmup']]
    expected={}
    for r in measured:
        previous=expected.setdefault(r['case'],r['tokens'])
        if previous!=r['tokens']:raise RuntimeError(f'Output token mismatch: {r["kind"]}/{r["case"]}')
        if not r['valid']:raise RuntimeError('Invalid runtime inference')
        if r['prefill_tokens']!=r['input_tokens']:raise RuntimeError('Prefill token count changed; possible prefix reuse')
    report['all_measured_output_tokens_equal']=True
    report['complete']=True
    report['summary']=[]
    for kind in models:
        for length in [32,64,96]:
            rows=[r for r in measured if r['kind']==kind and r['input_tokens']==length]
            summary={'kind':kind,'input_tokens':length,'count':len(rows)}
            for key in ['ttft_ms','decode_events_tps','prefill_ms','generate_ms','memory_mb','wall_ms']:
                values=[r[key] for r in rows];summary[key]={'median':statistics.median(values),'min':min(values),'max':max(values)}
            report['summary'].append(summary)
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'complete':True,'all_measured_output_tokens_equal':True,'summary':report['summary']}),flush=True)

if __name__=='__main__':main()
