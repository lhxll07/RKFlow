"""Summarize full-logit decode-verification oracle checks and paired ABBA timings."""

import argparse
import json
import math
from pathlib import Path
import statistics


PREFIX = "DECODE_VERIFY_"


def read_records(path):
    records = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(PREFIX):
            kind, payload = line.split("=", 1)
            records.append((kind.removeprefix(PREFIX), json.loads(payload)))
    return records


def _select(records, kind):
    return [payload for record_kind, payload in records if record_kind == kind]


def _init(records, modes):
    initial = _select(records, "INIT")
    complete = _select(records, "COMPLETE")
    if len(initial) != 1 or len(complete) != 1 or not complete[0].get("complete"):
        raise ValueError("Missing or duplicate initialization/completion record")
    config = dict(initial[0])
    config.setdefault("min_width", 2)
    if config["mode"] not in modes or complete[0]["mode"] != config["mode"]:
        raise ValueError("Unexpected benchmark mode")
    if (config.get("oracle") is not True or config.get("real_generation_speedup") is not False
            or config.get("all_position_logits") is not True or config.get("gpu_layers") != 0):
        raise ValueError("Not a CPU full-position oracle benchmark")
    if (config["max_width"] not in (2, 4, 8) or config["min_width"] not in (2, 4, 8)
            or config["min_width"] > config["max_width"] or config["steps"] < 2 * config["max_width"]
            or config["steps"] % config["max_width"] or config["rounds"] < 1 or config["warmups"] < 0):
        raise ValueError("Invalid benchmark dimensions")
    return config


def expected_outputs(width, acceptance):
    if width < 1 or not 0 <= acceptance <= 1:
        raise ValueError("Invalid acceptance model")
    return sum(acceptance ** index for index in range(width))


def _validate_difference(difference, values):
    if (difference["values"] != values or not 0 <= difference["changed"] <= values
            or difference["bitwise_equal"] != (difference["changed"] == 0)
            or difference["greedy_mismatches"] < 0
            or any(not math.isfinite(difference[key]) or difference[key] < 0 for key in ("max_abs", "rmse"))):
        raise ValueError("Invalid logits comparison")


def summarize(check_records, timing_records):
    check_config = _init(check_records, ("check", "all"))
    config = _init(timing_records, ("time", "all"))
    for key in ("steps", "vocab", "threads", "n_ctx", "n_ubatch", "flash_attention"):
        if check_config[key] != config[key]:
            raise ValueError(f"Check/timing configuration mismatch: {key}")
    if check_config["min_width"] > config["min_width"] or check_config["max_width"] < config["max_width"]:
        raise ValueError("Timing widths were not checked")
    references = _select(check_records, "REFERENCE")
    cases = [record["case"] for record in references]
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Missing or duplicate reference cases")
    if any(record["positions"] != config["steps"] or record["vocab"] != config["vocab"]
           for record in references):
        raise ValueError("Reference dimensions differ")
    widths = [width for width in (2, 4, 8) if config["min_width"] <= width <= config["max_width"]]
    check_widths = [width for width in (2, 4, 8) if check_config["min_width"] <= width <= check_config["max_width"]]
    check_pairs = [(width, snapshots) for width in check_widths for snapshots in (0, width - 1)]
    pairs = [(width, snapshots) for width in widths for snapshots in (0, width - 1)]
    checks = _select(check_records, "CHECK")
    expected_checks = {(case, width, snapshots) for case in cases for width, snapshots in [(1, 0), *check_pairs]}
    seen_checks = set()
    for record in checks:
        key = (record["case"], record["width"], record["snapshots"])
        if key not in expected_checks or key in seen_checks or record["positions"] != config["steps"]:
            raise ValueError("Missing, duplicate or unexpected logits check")
        seen_checks.add(key)
        _validate_difference(record["difference"], config["steps"] * config["vocab"])
        if record["width"] == 1 and not record["difference"]["bitwise_equal"]:
            raise ValueError("M1 reference is not reproducible")
    if seen_checks != expected_checks:
        raise ValueError("Incomplete full-position logits checks")
    rollbacks = _select(check_records, "ROLLBACK")
    expected_rollbacks = {(case, width, keep) for case in cases for width in check_widths for keep in range(1, width)}
    seen_rollbacks = set()
    for record in rollbacks:
        key = (record["case"], record["width"], record["keep"])
        if key not in expected_rollbacks or key in seen_rollbacks or record["snapshots"] != record["width"] - 1:
            raise ValueError("Duplicate or unexpected rollback check")
        seen_rollbacks.add(key)
        for field in ("against_serial", "against_batched", "against_snapshot_replay"):
            _validate_difference(record[field], config["vocab"])
        for field in ("remove_ms", "resume_decode_ms"):
            if not math.isfinite(record[field]) or record[field] < 0:
                raise ValueError("Invalid rollback duration")
    if seen_rollbacks != expected_rollbacks:
        raise ValueError("Incomplete rollback checks")
    runs = _select(timing_records, "RUN")
    expected_runs = {(case, width, snapshots, False, round_id, order)
                     for case in cases for width, snapshots in pairs
                     for round_id in range(config["rounds"]) for order in range(4)}
    expected_runs.update((case, width, snapshots, True, warmup, role)
                         for case in cases for width, snapshots in pairs
                         for warmup in range(config["warmups"]) for role in ("baseline", "candidate"))
    seen_runs = set()
    groups = {}
    for record in runs:
        warmup = record["warmup"]
        key = (record["case"], record["pair_width"], record["pair_snapshots"], warmup,
               record["round"], record["role"] if warmup else record["order"])
        expected_role = record["role"] if warmup else ("baseline" if record["order"] in (0, 3) else "candidate")
        if (key not in expected_runs or key in seen_runs or record["role"] != expected_role
                or record["positions"] != config["steps"]
                or record["width"] != (1 if expected_role == "baseline" else record["pair_width"])
                or record["snapshots"] != (0 if expected_role == "baseline" else record["pair_snapshots"])):
            raise ValueError("Incomplete, duplicate or malformed ABBA schedule")
        seen_runs.add(key)
        for field in ("elapsed_ms", "decode_ms", "greedy_scan_ms", "oracle_tokens_per_second"):
            if not math.isfinite(record[field]) or record[field] < 0:
                raise ValueError("Invalid timing")
        if record["elapsed_ms"] <= 0 or record["greedy_mismatches"] < 0:
            raise ValueError("Invalid timing or greedy count")
        if expected_role == "baseline" and record["greedy_mismatches"]:
            raise ValueError("Timed M1 reference predictions changed")
        if not warmup:
            group = groups.setdefault((record["case"], record["pair_width"], record["pair_snapshots"]),
                                      {"baseline": [], "candidate": []})
            group[record["role"]].append(record["elapsed_ms"] / config["steps"])
    if seen_runs != expected_runs:
        raise ValueError("Incomplete ABBA schedule")
    results = []
    for (case, width, snapshots), group in sorted(groups.items()):
        single_ms = statistics.median(group["baseline"])
        candidate_ms = statistics.median(group["candidate"])
        verify_ms = candidate_ms * width
        check = next(record for record in checks
                     if (record["case"], record["width"], record["snapshots"]) == (case, width, snapshots))
        rollback_checks = [record for record in rollbacks if record["case"] == case and record["width"] == width]
        candidate_mismatches = sum(record["greedy_mismatches"] for record in runs
                                   if not record["warmup"] and record["role"] == "candidate"
                                   and (record["case"], record["pair_width"], record["pair_snapshots"]) == (case, width, snapshots))
        projections = []
        for acceptance in (0.5, 0.7, 0.8, 0.9, 0.95, 1.0):
            outputs = expected_outputs(width, acceptance)
            projections.append({"independent_acceptance_assumption": acceptance,
                                "mean_outputs": outputs,
                                "speedup_before_draft_and_rejection_costs": outputs * single_ms / verify_ms,
                                "additional_ms_budget_for_2x": outputs * single_ms / 2 - verify_ms})
        results.append({"case": case, "width": width, "snapshots": snapshots,
                        "full_logits_bitwise_equal_to_M1": check["difference"]["bitwise_equal"],
                        "full_logits_greedy_mismatches": check["difference"]["greedy_mismatches"],
                        "timed_greedy_mismatches": candidate_mismatches,
                        "rollback_replay_bitwise_equal": all(record["against_snapshot_replay"]["bitwise_equal"]
                                                              for record in rollback_checks) if snapshots else None,
                        "rollback_test_mutated_rejected_suffix": all(record.get("rejected_suffix_mutated", False)
                                                                     for record in rollback_checks) if snapshots else None,
                        "baseline_ms_per_token": single_ms, "verify_ms_per_round": verify_ms,
                        "target_only_oracle_speedup": single_ms / candidate_ms,
                        "oracle_tokens_per_second": 1000 / candidate_ms,
                        "acceptance_projections": projections})
    return {"complete": True, "oracle_only": True, "real_generation_speedup_measured": False,
            "draft_cost_included": False, "rejection_and_correction_cost_included": False,
            "snapshot_write_cost_included_when_enabled": True,
            "config": config, "cases": cases, "checks": checks, "rollbacks": rollbacks,
            "timed_requests": sum(not record["warmup"] for record in runs),
            "warmup_requests": sum(record["warmup"] for record in runs),
            "timed_greedy_mismatches": sum(record["greedy_mismatches"] for record in runs if not record["warmup"]),
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check_log", type=Path)
    parser.add_argument("timing_log", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = summarize(read_records(args.check_log), read_records(args.timing_log))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for result in report["results"]:
        print(f'{result["case"]} M={result["width"]} snapshots={result["snapshots"]}: '
              f'{result["verify_ms_per_round"]:.2f} ms/round, '
              f'{result["target_only_oracle_speedup"]:.3f}x target-only oracle')


if __name__ == "__main__":
    main()
