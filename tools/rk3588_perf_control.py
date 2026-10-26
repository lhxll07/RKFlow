"""Temporarily set RK3588 governors for benchmarks; preserve fan enablement.
Run as root with begin/restore and a JSON snapshot path. No package installation.
"""
import argparse
import json
from pathlib import Path

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['begin','restore'])
    parser.add_argument('snapshot',type=Path)
    parser.add_argument('--pin-npu',action='store_true',help='Opt in only on a BSP verified to support governor changes')
    args=parser.parse_args()
    if args.action=='begin':
        if args.snapshot.exists():raise FileExistsError(args.snapshot)
        changes={}
        for p in sorted(Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor')):
            changes[str(p)]={'before':p.read_text().strip(),'during':'performance'}
        npu=Path('/sys/class/devfreq/fdab0000.npu/governor')
        if args.pin_npu:
            if 'performance' not in (npu.parent/'available_governors').read_text().split():
                raise RuntimeError('NPU performance governor unavailable')
            changes[str(npu)]={'before':npu.read_text().strip(),'during':'performance'}
        args.snapshot.write_text(json.dumps(changes,indent=2)+'\n')
        try:
            for name,values in changes.items():
                p=Path(name);p.write_text(values['during']+'\n')
                if p.read_text().strip()!=values['during']:raise RuntimeError(f'Governor change failed: {p}')
        except BaseException:
            for name,values in changes.items():Path(name).write_text(values['before']+'\n')
            raise
        print(json.dumps(changes),flush=True)
    else:
        changes=json.loads(args.snapshot.read_text())
        for name,values in changes.items():
            p=Path(name);p.write_text(values['before']+'\n')
            if p.read_text().strip()!=values['before']:raise RuntimeError(f'Governor restore failed: {p}')
        print('Original frequency governors restored. Fan remains under kernel thermal control.')

if __name__=='__main__':main()
