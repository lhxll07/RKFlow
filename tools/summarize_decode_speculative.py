"""Validate causal greedy generation, complete ABBA pairs, and measured acceptance."""

import argparse
import json
import math
from pathlib import Path
import statistics


def read_records(path):
    records = []
    for line in path.read_text().splitlines():
        if not line.startswith("SPECULATIVE_"):
            continue
        tag, payload = line.split("=", 1)
        records.append((tag.removeprefix("SPECULATIVE_"), json.loads(payload)))
    return records


def summarize(records):
    if not records or records[0][0] != "INIT" or records[-1] != ("DONE", {"complete": True}):
        raise ValueError("Missing initialization or successful completion")
    config = records[0][1]
    required = {"oracle": False, "greedy_only": True, "stop_at_eog": True,
                "prefill_timed": False, "draft_init_timed": True, "width": 4, "snapshots": 3}
    if any(config.get(key) != value for key, value in required.items()):
        raise ValueError("Unexpected experiment semantics")
    if config["mode"] not in ("ngram", "adaptive", "snapshot-only") or config["rounds"] < 1 or config["warmups"] < 1:
        raise ValueError("Invalid benchmark configuration")
    references = {}
    runs = []
    for tag, row in records[1:-1]:
        if tag == "REFERENCE":
            if row["case"] in references or not 1 <= len(row["tokens"]) <= config["steps"]:
                raise ValueError("Duplicate or invalid reference")
            references[row["case"]] = row["tokens"]
        elif tag == "RUN":
            if row["case"] not in references:
                raise ValueError("Run precedes its reference")
            runs.append(row)
        else:
            raise ValueError("Unknown or duplicate record")
    if len(references) != config["case_count"]:
        raise ValueError("Missing cases")
    expected = [(case, round_index, slot) for case in sorted(references)
                for round_index in range(-config["warmups"], config["rounds"]) for slot in range(4)]
    if [(row["case"], row["round"], row["slot"]) for row in runs] != expected:
        raise ValueError("Incomplete, duplicated, or unordered ABBA runs")
    for row in runs:
        mode = config["mode"] if row["slot"] in (1, 2) else "baseline"
        if row["mode"] != mode or row["warmup"] != (row["round"] < 0):
            raise ValueError("Incorrect run label")
        if (not row["equal"] or row["tokens"] != references[row["case"]] or
                row["output_tokens"] != len(row["tokens"]) or row["decode_tokens"] != len(row["tokens"]) - 1):
            raise ValueError("Generation differs from baseline")
        for key in ("total_ms", "draft_ms", "decode_ms", "select_ms", "rollback_ms"):
            if not math.isfinite(row[key]) or row[key] < 0 or (key == "total_ms" and row[key] == 0):
                raise ValueError("Invalid timing")
        if sum(row[key] for key in ("draft_ms", "decode_ms", "select_ms", "rollback_ms")) > row["total_ms"] + 0.001:
            raise ValueError("Components exceed total timing")
        for key in ("calls", "single_calls", "proposed", "accepted", "discarded_inputs", "removed_calls", "terminal_drafts"):
            if not isinstance(row[key], int) or row[key] < 0:
                raise ValueError("Invalid counter")
        histogram = row["accepted_histogram"]
        if len(histogram) != 4 or any(not isinstance(value, int) or value < 0 for value in histogram):
            raise ValueError("Invalid acceptance histogram")
        batches = sum(histogram)
        if (row["single_calls"] + batches != row["calls"] or row["proposed"] != 3 * batches or
                row["accepted"] != sum(index * value for index, value in enumerate(histogram)) or
                row["decode_tokens"] != row["calls"] + row["accepted"] - row["terminal_drafts"] or
                row["discarded_inputs"] != 3 * batches - row["accepted"] + row["terminal_drafts"] or
                row["removed_calls"] > batches or row["terminal_drafts"] > 1):
            raise ValueError("Inconsistent acceptance accounting")
        if mode in ("baseline", "snapshot-only") and (batches or row["removed_calls"]):
            raise ValueError("Non-speculative mode drafted tokens")
    results = {}
    for case in sorted(references):
        measured = [row for row in runs if row["case"] == case and not row["warmup"]]
        baseline = [row for row in measured if row["mode"] == "baseline"]
        candidate = [row for row in measured if row["mode"] != "baseline"]
        baseline_ms = statistics.median(row["total_ms"] for row in baseline)
        candidate_ms = statistics.median(row["total_ms"] for row in candidate)
        decode_tokens = len(references[case]) - 1
        proposed = sum(row["proposed"] for row in candidate)
        calls = sum(row["calls"] for row in candidate)
        batches = sum(row["calls"] - row["single_calls"] for row in candidate)
        results[case] = {
            "output_tokens": len(references[case]), "decode_tokens": decode_tokens,
            "prompt_tokens": candidate[0]["prompt_tokens"],
            "baseline_ms": baseline_ms, "candidate_ms": candidate_ms,
            "baseline_decode_tps": 1000 * decode_tokens / baseline_ms,
            "candidate_decode_tps": 1000 * decode_tokens / candidate_ms,
            "speedup": baseline_ms / candidate_ms,
            "accepted_fraction": sum(row["accepted"] for row in candidate) / proposed if proposed else None,
            "tokens_per_target_call": len(candidate) * decode_tokens / calls if calls else None,
            "speculative_calls": batches, "target_calls": calls,
            "accepted_histogram": [sum(row["accepted_histogram"][index] for row in candidate) for index in range(4)],
            "median_draft_ms": statistics.median(row["draft_ms"] for row in candidate),
            "median_decode_ms": statistics.median(row["decode_ms"] for row in candidate),
            "median_select_ms": statistics.median(row["select_ms"] for row in candidate),
            "median_rollback_ms": statistics.median(row["rollback_ms"] for row in candidate),
        }
    return {"config": config, "real_causal_generation": True, "all_greedy_tokens_equal": True,
            "random_sampling_validated": False, "representative_benchmark": False,
            "measured_requests": 4 * config["rounds"] * len(references),
            "warmup_requests": 4 * config["warmups"] * len(references), "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(read_records(args.input))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
