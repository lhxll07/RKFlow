"""Run an ABBA comparison of RKLLM models with different core counts.

The models must share weights, tokenizer and max_context; only the NPU program
(and rkllm.core_num) may differ.  Each invocation uses the public Runtime via
tools/benchmark_rkllm.cpp-style binaries and fixed external token IDs.

The tool verifies that every model produces the same output token sequence for
each case, then reports median TTFT and decode throughput and speedups against
the first --model entry.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys


def parse_models(values):
    models = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--model must be LABEL=PATH")
        label, path = value.split("=", 1)
        if not label or label in models:
            raise ValueError("Model labels must be unique and non-empty")
        models[label] = Path(path).expanduser()
    return models


def run_once(benchmark, library_dir, model, cases, context, new_tokens, rounds, warmups):
    environment = dict(os.environ)
    old = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = str(library_dir) + ((":" + old) if old else "")
    command = [str(benchmark), str(model), str(context), str(new_tokens),
               str(rounds), str(warmups), str(cases)]
    completed = subprocess.run(command, capture_output=True, text=True,
                               timeout=1800, env=environment)
    if completed.returncode != 0:
        raise RuntimeError(f"benchmark failed ({completed.returncode}): {' '.join(command)}")
    init = None
    rows = []
    for line in re.split(r"[\r\n]+", completed.stdout + "\n" + completed.stderr):
        line = line.strip()
        if line.startswith("BENCH_INIT="):
            init = json.loads(line.split("=", 1)[1])
        elif line.startswith("BENCH_RUN="):
            row = json.loads(line.split("=", 1)[1])
            if not row.get("warmup"):
                rows.append(row)
    return {"command": command, "load_ms": None if init is None else init.get("load_ms"),
            "runs": rows}


def summarize(rows):
    result = {}
    for case in sorted({row["case"] for row in rows}):
        selected = [row for row in rows if row["case"] == case]
        result[case] = {
            "count": len(selected),
            "valid": all(row.get("valid") for row in selected),
            "input_tokens": selected[0]["input_tokens"],
            "ttft_ms_median": statistics.median(row["ttft_ms"] for row in selected),
            "prefill_ms_median": statistics.median(row["prefill_ms"] for row in selected),
            "decode_tps_median": statistics.median(row["decode_events_tps"] for row in selected),
            "wall_ms_median": statistics.median(row["wall_ms"] for row in selected),
            "tokens": selected[0]["tokens"],
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--library-dir", type=Path, required=True)
    parser.add_argument("--model", action="append", required=True, help="LABEL=PATH")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--order", help="Comma-separated labels; default mirrors each label")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    models = {label: path.resolve() for label, path in parse_models(args.model).items()}
    benchmark = args.benchmark.expanduser().resolve()
    library_dir = args.library_dir.expanduser().resolve()
    cases = args.cases.expanduser().resolve()
    baseline = next(iter(models))
    if args.order:
        order = [item.strip() for item in args.order.split(",") if item.strip()]
    elif len(models) == 2:
        first, second = models
        order = [first, second, second, first]
    else:
        order = list(models) + list(reversed(list(models)))
    if set(order) - set(models):
        raise ValueError("Order references an unknown model label")
    raw = {label: [] for label in models}
    loads = {label: [] for label in models}
    commands = {}
    for label in order:
        run = run_once(benchmark, library_dir, models[label], cases,
                       args.context, args.new_tokens, args.rounds, args.warmups)
        commands.setdefault(label, run["command"])
        if run["load_ms"] is not None:
            loads[label].append(run["load_ms"])
        raw[label].extend(run["runs"])
    summary = {label: summarize(rows) for label, rows in raw.items()}
    cases = sorted({case for label in summary for case in summary[label]})
    tokens_equal = True
    for case in cases:
        tokens = {label: tuple(summary[label][case]["tokens"]) for label in summary}
        tokens_equal &= len(set(tokens.values())) == 1
    comparisons = {}
    for case in cases:
        base = summary[baseline][case]
        comparisons[case] = {}
        for label in summary:
            if label == baseline:
                continue
            other = summary[label][case]
            comparisons[case][label] = {
                "ttft_speedup": base["ttft_ms_median"] / other["ttft_ms_median"],
                "decode_speedup": other["decode_tps_median"] / base["decode_tps_median"],
            }
    report = {
        "date": "2026-10-18",
        "machine": platform.machine(),
        "kernel": platform.release(),
        "context": args.context,
        "new_tokens": args.new_tokens,
        "rounds": args.rounds,
        "warmups": args.warmups,
        "order": order,
        "baseline": baseline,
        "models": {label: str(path) for label, path in models.items()},
        "commands": commands,
        "load_ms": {label: loads[label] for label in loads},
        "summary": summary,
        "speedup_vs_baseline": comparisons,
        "tokens_equal": tokens_equal,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    print(json.dumps({"output": str(args.output), "tokens_equal": tokens_equal,
                      "order": order,
                      "speedup": comparisons}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
