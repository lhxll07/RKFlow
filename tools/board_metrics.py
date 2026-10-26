"""Shared Linux process sensors and artifact hashing for CPU benchmarks."""

import hashlib
from pathlib import Path
import time


def temperature():
    result = {}
    for zone in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            result[(zone / 'type').read_text().strip()] = int((zone / 'temp').read_text()) / 1000
        except (OSError, ValueError):
            pass
    return result


def monitor(pid, stop, samples):
    frequencies = (
        ('npu_freq', '/sys/class/devfreq/fdab0000.npu/cur_freq'),
        ('cpu4_freq', '/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq'),
        ('cpu6_freq', '/sys/devices/system/cpu/cpufreq/policy6/scaling_cur_freq'),
    )
    while not stop.is_set():
        data = {'monotonic': time.monotonic(), 'temperature': temperature()}
        try:
            for line in Path(f'/proc/{pid}/status').read_text().splitlines():
                if line.startswith(('VmRSS:', 'VmHWM:')):
                    key, value, *_ = line.split()
                    data[key.rstrip(':')] = int(value)
        except (OSError, ValueError):
            pass
        for label, filename in frequencies:
            try:
                data[label] = int(Path(filename).read_text())
            except (OSError, ValueError):
                pass
        samples.append(data)
        stop.wait(0.2)


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        while block := source.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()
