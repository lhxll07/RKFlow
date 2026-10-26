"""Compare CPU backend variants with identical GGUF weights and ABBA order."""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess
import sys

if __package__:
    from .board_metrics import digest
    from .run_llama_performance import validate_cpu_config
else:
    from board_metrics import digest
    from run_llama_performance import validate_cpu_config


ORDER = ("baseline", "candidate", "candidate", "baseline")


def summarize(report):
    if not report.get("complete"):
        raise ValueError("Incomplete benchmark report")
    if report.get("trace_enabled") is not False or report.get("diagnostic_only", False):
        raise ValueError("Instrumented timing cannot be used for performance comparisons")
    if report.get("rounds", 0) < 1 or report.get("warmups", 0) < 1 or report.get("new_tokens", 0) < 2:
        raise ValueError("Invalid benchmark request counts")
    if [batch["config"]["name"] for batch in report["batches"]] != list(ORDER):
        raise ValueError("Expected baseline/candidate/candidate/baseline order")
    if any(batch.get("returncode") != 0 or batch.get("official_runtime_mapped") is not False
           for batch in report["batches"]):
        raise ValueError("Failed process or official runtime present/unknown")
    for batch in report["batches"]:
        validate_cpu_config(batch["config"])
    measured = [row for row in report["runs"] if not row["warmup"]]
    expected = {}
    for row in report["runs"]:
        if (not row.get("valid") or row.get("status") != 0 or
                row["output_tokens"] != report["new_tokens"] or
                len(row["tokens"]) != report["new_tokens"]):
            raise ValueError("Invalid or incomplete generation")
        if not 0 <= row["batch"] < len(ORDER) or row["name"] != ORDER[row["batch"]]:
            raise ValueError("Run label does not match its batch")
        previous = expected.setdefault(row["case"], row["tokens"])
        if row["tokens"] != previous:
            raise ValueError(f"Output token mismatch: {row['case']}")
        for metric in ("ttft_ms", "decode_events_tps", "wall_ms"):
            if not math.isfinite(row[metric]) or row[metric] <= 0:
                raise ValueError(f"Invalid timing: {metric}")
    if not measured:
        raise ValueError("No measured requests")
    result = {}
    for case in sorted(expected):
        for batch_index in range(len(ORDER)):
            for warmup, rounds in ((True, range(-report["warmups"], 0)),
                                   (False, range(report["rounds"]))):
                rows = [row for row in report["runs"] if row["case"] == case and
                        row["batch"] == batch_index and row["warmup"] == warmup]
                if sorted(row["round"] for row in rows) != list(rounds):
                    raise ValueError(f"Missing or duplicate rounds: {case}/{batch_index}")
        variants = {}
        for label in ("baseline", "candidate"):
            rows = [row for row in measured if row["case"] == case and row["name"] == label]
            batches = {row["batch"] for row in rows}
            expected_batches = {index for index, name in enumerate(ORDER) if name == label}
            if batches != expected_batches or len(rows) != 2 * report["rounds"]:
                raise ValueError(f"Missing ABBA measurements: {case}/{label}")
            if len({row["input_tokens"] for row in rows}) != 1:
                raise ValueError("Case input length changed")
            variants[label] = {"count": len(rows), "input_tokens": rows[0]["input_tokens"]}
            for metric in ("ttft_ms", "decode_events_tps", "wall_ms"):
                values = [row[metric] for row in rows]
                variants[label][metric] = {"median": statistics.median(values),
                                            "min": min(values), "max": max(values)}
        if variants["baseline"]["input_tokens"] != variants["candidate"]["input_tokens"]:
            raise ValueError("Baseline/candidate inputs differ")
        baseline, candidate = variants["baseline"], variants["candidate"]
        variants["speedup"] = {
            "ttft": baseline["ttft_ms"]["median"] / candidate["ttft_ms"]["median"],
            "decode": candidate["decode_events_tps"]["median"] / baseline["decode_events_tps"]["median"],
            "wall": baseline["wall_ms"]["median"] / candidate["wall_ms"]["median"],
        }
        result[case] = variants
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--library-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", required=True, type=Path)
    parser.add_argument("--candidate-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ubatch", type=int, default=128)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmups < 1 or args.new_tokens < 2:
        parser.error("Use positive rounds/warmups and at least two generated tokens")
    libraries = {"baseline": args.baseline_dir.resolve(strict=True),
                 "candidate": args.candidate_dir.resolve(strict=True)}
    for directory in libraries.values():
        if not (directory / "libggml-cpu.so").is_file():
            raise FileNotFoundError(directory / "libggml-cpu.so")
    configs = []
    for label in ORDER:
        environment = {"LLAMA_BENCH_BACKEND_DIR": str(libraries[label]),
                       "GGML_BACKEND_PATH": ""}
        configs.append({"name": label, "model": str(args.model.resolve(strict=True)),
                        "threads": args.threads, "ubatch": args.ubatch,
                        "gpu_layers": 0,
                        "equality_group": "unchanged_model", "env": environment})
    args.output.mkdir(parents=True, exist_ok=False)
    configs_path = args.output / "configs.json"
    configs_path.write_text(json.dumps(configs, indent=2) + "\n")
    command = [sys.executable, str(Path(__file__).with_name("run_llama_performance.py")),
               "--binary", str(args.binary.resolve(strict=True)),
               "--library-dir", str(args.library_dir.resolve(strict=True)),
               "--configs", str(configs_path.resolve()), "--cases", str(args.cases.resolve(strict=True)),
               "--output", str((args.output / "raw").resolve()),
               "--context", str(args.context), "--new-tokens", str(args.new_tokens),
               "--rounds", str(args.rounds), "--warmups", str(args.warmups)]
    subprocess.run(command, check=True)
    report = json.loads((args.output / "raw/report.json").read_text())
    result = {"date_utc": datetime.now(timezone.utc).isoformat(), "kernel": platform.release(),
              "machine": platform.machine(), "order": list(ORDER), "tokens_equal": True,
              "context": args.context, "new_tokens": args.new_tokens,
              "diagnostic_only": False, "command": command,
              "model_sha256": report["model_sha256"], "case_sha256": report["case_sha256"],
              "cpu_module_sha256": {name: digest(path / "libggml-cpu.so")
                                    for name, path in libraries.items()},
              "summary": summarize(report)}
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
