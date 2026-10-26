from pathlib import Path
import tempfile
import unittest

from tools.prepare_decode_speculation_cases import prepare
from tools.summarize_decode_speculative import read_records, summarize


def records():
    config = {"oracle": False, "greedy_only": True, "stop_at_eog": True,
              "prefill_timed": False, "draft_init_timed": True, "width": 4, "snapshots": 3,
              "mode": "adaptive", "rounds": 2, "warmups": 1, "steps": 8, "case_count": 1}
    tokens = list(range(8))
    result = [("INIT", config), ("REFERENCE", {"case": "case1", "tokens": tokens})]
    for round_index in range(-1, 2):
        for slot in range(4):
            candidate = slot in (1, 2)
            result.append(("RUN", {"case": "case1", "round": round_index, "slot": slot,
                "warmup": round_index < 0, "mode": "adaptive" if candidate else "baseline",
                "equal": True, "tokens": tokens.copy(), "output_tokens": 8, "decode_tokens": 7,
                "prompt_tokens": 64, "total_ms": (10 if candidate else 20) + (100 if round_index < 0 else 0),
                "draft_ms": 1, "decode_ms": 5, "select_ms": 1, "rollback_ms": 0,
                "calls": 4 if candidate else 7, "single_calls": 3 if candidate else 7,
                "proposed": 3 if candidate else 0, "accepted": 3 if candidate else 0,
                "discarded_inputs": 0, "removed_calls": 0, "terminal_drafts": 0,
                "accepted_histogram": [0, 0, 0, 1] if candidate else [0, 0, 0, 0]}))
    return result + [("DONE", {"complete": True})]


class SpeculativeSummaryTests(unittest.TestCase):
    def test_measures_causal_speedup_and_excludes_warmups(self):
        summary = summarize(records())
        self.assertTrue(summary["real_causal_generation"])
        self.assertFalse(summary["random_sampling_validated"])
        self.assertEqual(summary["measured_requests"], 8)
        self.assertEqual(summary["warmup_requests"], 4)
        case = summary["cases"]["case1"]
        self.assertEqual(case["speedup"], 2)
        self.assertEqual(case["accepted_fraction"], 1)
        self.assertEqual(case["tokens_per_target_call"], 7 / 4)

    def test_requires_complete_ordered_abba(self):
        source = records()
        for invalid in (source[:-1], source[1:], source[:3] + source[4:],
                        source[:3] + [source[3], source[3]] + source[4:]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize(invalid)
        source[3], source[4] = source[4], source[3]
        with self.assertRaises(ValueError):
            summarize(source)

    def test_rejects_oracle_and_untimed_draft_initialization(self):
        for key, value in (("oracle", True), ("draft_init_timed", False), ("stop_at_eog", False)):
            source = records()
            source[0][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(source)

    def test_rejects_changed_tokens_even_when_equality_flag_is_true(self):
        source = records()
        source[3][1]["tokens"][2] = 999
        with self.assertRaises(ValueError):
            summarize(source)

    def test_rejects_bad_labels_and_counters(self):
        for key, value in (("warmup", False), ("mode", "baseline"), ("equal", False),
                           ("decode_tokens", 8), ("accepted", 2), ("proposed", 6),
                           ("calls", 5), ("discarded_inputs", 1), ("removed_calls", 2),
                           ("terminal_drafts", 2), ("accepted_histogram", [0, 0, -1, 2])):
            source = records()
            source[3][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(source)

    def test_rejects_invalid_timing(self):
        for value in (float("nan"), float("inf"), -1, 0, 6):
            source = records()
            source[3][1]["total_ms"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                summarize(source)

    def test_zero_coverage_remains_a_valid_measured_result(self):
        source = records()
        for tag, row in source:
            if tag == "RUN" and row["mode"] == "adaptive":
                row.update(calls=7, single_calls=7, proposed=0, accepted=0, accepted_histogram=[0, 0, 0, 0])
        case = summarize(source)["cases"]["case1"]
        self.assertIsNone(case["accepted_fraction"])
        self.assertEqual(case["tokens_per_target_call"], 1)

    def test_terminal_accepted_draft_has_no_fictitious_bonus(self):
        source = records()
        for tag, row in source:
            if tag == "RUN" and row["mode"] == "adaptive":
                row.update(calls=6, single_calls=5, accepted=2, terminal_drafts=1,
                           discarded_inputs=2, removed_calls=1, accepted_histogram=[0, 0, 1, 0])
        self.assertEqual(summarize(source)["cases"]["case1"]["accepted_fraction"], 2 / 3)

    def test_all_acceptance_depths_account_for_rejected_inputs(self):
        for accepted in range(4):
            source = records()
            for tag, row in source:
                if tag == "RUN" and row["mode"] == "adaptive":
                    histogram = [0, 0, 0, 0]
                    histogram[accepted] = 1
                    row.update(calls=7 - accepted, single_calls=6 - accepted, accepted=accepted,
                               discarded_inputs=3 - accepted, removed_calls=int(accepted < 3),
                               accepted_histogram=histogram)
            with self.subTest(accepted=accepted):
                self.assertEqual(summarize(source)["cases"]["case1"]["accepted_fraction"], accepted / 3)

    def test_snapshot_only_must_not_draft(self):
        source = records()
        source[0][1]["mode"] = "snapshot-only"
        for tag, row in source:
            if tag == "RUN" and row["mode"] == "adaptive":
                row["mode"] = "snapshot-only"
        with self.assertRaises(ValueError):
            summarize(source)

    def test_reader_ignores_backend_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.jsonl"
            path.write_text('backend log\nSPECULATIVE_DONE={"complete":true}\n')
            self.assertEqual(read_records(path), [("DONE", {"complete": True})])

    def test_preparation_marks_positive_control_and_preserves_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            existing = Path(directory) / "original.tsv"
            output = Path(directory) / "cases.tsv"
            existing.write_text("original\t1,2,3\n")
            prepare(existing, output)
            self.assertTrue(output.read_text().startswith("original\t1,2,3\n"))
            self.assertIn("copy_positive_control\ttext:", output.read_text())
            self.assertEqual(len(output.read_text().splitlines()), 5)
            with self.assertRaises(FileExistsError):
                prepare(existing, output)


if __name__ == "__main__":
    unittest.main()
