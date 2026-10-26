import copy
import math
from pathlib import Path
import tempfile
import unittest

from tools.summarize_decode_verify import expected_outputs, read_records, summarize


def difference(values):
    return {"values": values, "changed": 0, "bitwise_equal": True,
            "max_abs": 0.0, "rmse": 0.0, "greedy_mismatches": 0}


def records(max_width=2):
    steps = 2 * max_width
    widths = [width for width in (2, 4, 8) if width <= max_width]
    config = {"oracle": True, "real_generation_speedup": False, "all_position_logits": True,
              "gpu_layers": 0, "threads": 4, "n_ctx": 1152, "n_ubatch": 128,
              "flash_attention": False, "vocab": 3, "steps": steps, "rounds": 1,
              "warmups": 1, "max_width": max_width, "mode": "check"}
    checks = [("INIT", config), ("REFERENCE", {"case": "input64", "positions": steps, "vocab": 3})]
    pairs = [(width, snapshots) for width in widths for snapshots in (0, width - 1)]
    for width, snapshots in [(1, 0), *pairs]:
        checks.append(("CHECK", {"case": "input64", "width": width, "snapshots": snapshots,
                                 "positions": steps, "difference": difference(steps * 3)}))
    for width in widths:
        for keep in range(1, width):
            checks.append(("ROLLBACK", {"case": "input64", "width": width, "snapshots": width - 1, "keep": keep,
                                 "remove_ms": 0.01, "resume_decode_ms": 46,
                                 "against_serial": difference(3), "against_batched": difference(3),
                                         "against_snapshot_replay": difference(3)}))
    checks.append(("COMPLETE", {"complete": True, "mode": "check"}))
    timing_config = {**config, "mode": "time"}
    timings = [("INIT", timing_config)]
    for width, snapshots in pairs:
        schedule = [(True, -1, "baseline"), (True, -1, "candidate")]
        schedule.extend((False, order, "baseline" if order in (0, 3) else "candidate") for order in range(4))
        for warmup, order, role in schedule:
            elapsed_ms = steps * (46 if role == "baseline" else 30)
            timings.append(("RUN", {"case": "input64", "width": 1 if role == "baseline" else width,
                                    "snapshots": 0 if role == "baseline" else snapshots,
                                    "pair_width": width, "pair_snapshots": snapshots, "role": role,
                                    "round": 0, "order": order, "warmup": warmup, "positions": steps,
                                    "elapsed_ms": elapsed_ms, "decode_ms": elapsed_ms - 1,
                                    "greedy_scan_ms": 1, "greedy_mismatches": 0,
                                    "oracle_tokens_per_second": steps * 1000 / elapsed_ms}))
    timings.append(("COMPLETE", {"complete": True, "mode": "time"}))
    return checks, timings


class DecodeVerificationSummaryTests(unittest.TestCase):
    def setUp(self):
        self.checks, self.timings = records()

    def test_reports_oracle_not_real_generation_speed(self):
        report = summarize(self.checks, self.timings)
        self.assertTrue(report["oracle_only"])
        self.assertFalse(report["real_generation_speedup_measured"])
        self.assertFalse(report["draft_cost_included"])
        self.assertEqual(report["timed_requests"], 8)
        self.assertEqual(report["warmup_requests"], 4)
        result = report["results"][1]
        self.assertAlmostEqual(result["target_only_oracle_speedup"], 46 / 30)
        self.assertEqual(result["verify_ms_per_round"], 60)
        projection = result["acceptance_projections"][-1]
        self.assertEqual(projection["mean_outputs"], 2)
        self.assertAlmostEqual(projection["additional_ms_budget_for_2x"], -14)

    def test_acceptance_model_counts_bonus_only_once(self):
        self.assertEqual(expected_outputs(4, 1), 4)
        self.assertEqual(expected_outputs(4, 0), 1)
        self.assertAlmostEqual(expected_outputs(4, 0.9), 3.439)
        with self.assertRaises(ValueError):
            expected_outputs(4, 1.1)

    def test_rejects_truncated_check_or_timing_log(self):
        for checks, timings in ((self.checks[:-1], self.timings), (self.checks, self.timings[:-1])):
            with self.assertRaisesRegex(ValueError, "completion"):
                summarize(checks, timings)

    def test_rejects_missing_or_duplicate_abba_run(self):
        run_index = next(index for index, (kind, record) in enumerate(self.timings)
                         if kind == "RUN" and not record["warmup"])
        for timings in (self.timings[:run_index] + self.timings[run_index + 1:],
                        self.timings + [copy.deepcopy(self.timings[run_index])]):
            with self.assertRaisesRegex(ValueError, "ABBA"):
                summarize(self.checks, timings)

    def test_rejects_missing_rollback(self):
        with self.assertRaisesRegex(ValueError, "rollback"):
            summarize([record for record in self.checks if record[0] != "ROLLBACK"], self.timings)

    def test_rejects_incomplete_logits_comparison(self):
        self.checks[2][1]["difference"]["values"] -= 1
        with self.assertRaisesRegex(ValueError, "logits"):
            summarize(self.checks, self.timings)

    def test_rejects_nonreproducible_reference(self):
        self.checks[2][1]["difference"].update(changed=1, bitwise_equal=False)
        with self.assertRaisesRegex(ValueError, "reproducible"):
            summarize(self.checks, self.timings)

    def test_rejects_nonfinite_timing(self):
        self.timings[1][1]["elapsed_ms"] = math.nan
        with self.assertRaisesRegex(ValueError, "timing"):
            summarize(self.checks, self.timings)

    def test_preserves_numeric_and_greedy_failures(self):
        self.checks[3][1]["difference"].update(changed=4, bitwise_equal=False, max_abs=0.5, rmse=0.1,
                                               greedy_mismatches=1)
        self.timings[4][1]["greedy_mismatches"] = 1
        report = summarize(self.checks, self.timings)
        self.assertFalse(report["checks"][1]["difference"]["bitwise_equal"])
        self.assertEqual(report["timed_greedy_mismatches"], 1)

    def test_rejects_changed_timed_reference(self):
        self.timings[3][1]["greedy_mismatches"] = 1
        with self.assertRaisesRegex(ValueError, "M1 reference"):
            summarize(self.checks, self.timings)

    def test_rejects_mismatched_configuration(self):
        self.timings[0][1]["steps"] = 8
        with self.assertRaisesRegex(ValueError, "mismatch"):
            summarize(self.checks, self.timings)

    def test_allows_timing_subset_of_checked_widths(self):
        checks, timings = records(4)
        timings[0][1]["min_width"] = 4
        timings = [(kind, record) for kind, record in timings
                   if kind != "RUN" or record["pair_width"] == 4]
        report = summarize(checks, timings)
        self.assertEqual({record["width"] for record in report["results"]}, {4})

    def test_rejects_untested_timing_width(self):
        self.timings[0][1].update(max_width=4, steps=8)
        self.checks[0][1]["steps"] = 8
        with self.assertRaisesRegex(ValueError, "not checked"):
            summarize(self.checks, self.timings)

    def test_reads_only_benchmark_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.log"
            path.write_text('backend log\nDECODE_VERIFY_COMPLETE={"complete":true,"mode":"check"}\n')
            self.assertEqual(read_records(path), [("COMPLETE", {"complete": True, "mode": "check"})])


if __name__ == "__main__":
    unittest.main()
