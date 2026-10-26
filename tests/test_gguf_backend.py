import copy
import functools
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.build_rk3588_backend import apply_source_patch, cpu_tuning_options, select_patches
from tools.run_gguf_abba import ORDER, summarize


class DefaultBackendPatchesTests(unittest.TestCase):
    def test_default_does_not_override_compiler_flags(self):
        self.assertEqual(cpu_tuning_options(None), [])

    def test_cpu_tuning_is_explicit(self):
        for tune in ("generic", "cortex-a76"):
            self.assertEqual(cpu_tuning_options(tune),
                             [f"-DCMAKE_C_FLAGS=-mtune={tune}", f"-DCMAKE_CXX_FLAGS=-mtune={tune}"])

    def test_kleidiai_default_preserves_q8_gguf(self):
        self.assertEqual([path.name for path in select_patches(False, None, True)],
                         ["ggml-rk3588-concat.patch", "ggml-kleidiai-preserve-gguf.patch"])

    def test_non_kleidiai_and_baseline_unchanged(self):
        self.assertEqual([path.name for path in select_patches(False, None, False)],
                         ["ggml-rk3588-concat.patch"])
        self.assertEqual(select_patches(True, None, True), [])

    def test_explicit_patches_are_not_replaced(self):
        patches = [Path("experiment.patch")]
        self.assertEqual(select_patches(False, patches, True), patches)


def benchmark_report():
    report = {"complete": True, "trace_enabled": False, "rounds": 2, "warmups": 1,
              "new_tokens": 3, "batches": [], "runs": []}
    for batch_index, label in enumerate(ORDER):
        report["batches"].append({"config": {"name": label, "gpu_layers": 0},
                                  "returncode": 0, "official_runtime_mapped": False})
        for case, input_tokens in (("short", 64), ("long", 512)):
            for round_index in (-1, 0, 1):
                report["runs"].append({
                    "batch": batch_index, "name": label, "case": case,
                    "round": round_index, "warmup": round_index < 0,
                    "valid": True, "status": 0, "input_tokens": input_tokens,
                    "output_tokens": 3, "tokens": [10, 20, 30],
                    "ttft_ms": (100 if label == "baseline" else 50) + 2 * round_index,
                    "decode_events_tps": (20 if label == "baseline" else 40) + 2 * round_index,
                    "wall_ms": (200 if label == "baseline" else 100) + 2 * round_index,
                })
    return report


class AbbaSummaryTests(unittest.TestCase):
    def setUp(self):
        self.report = benchmark_report()

    def test_medians_speedup_and_warmup_exclusion(self):
        result = summarize(self.report)
        self.assertEqual(set(result), {"short", "long"})
        self.assertEqual(result["short"]["baseline"]["count"], 4)
        self.assertEqual(result["short"]["baseline"]["ttft_ms"],
                         {"median": 101, "min": 100, "max": 102})
        self.assertEqual(result["short"]["candidate"]["ttft_ms"]["median"], 51)
        self.assertAlmostEqual(result["short"]["speedup"]["ttft"], 101 / 51)
        self.assertAlmostEqual(result["short"]["speedup"]["decode"], 41 / 21)
        self.assertAlmostEqual(result["short"]["speedup"]["wall"], 201 / 101)

    def test_rejects_incomplete_instrumented_and_failed_reports(self):
        for key, value in (("complete", False), ("trace_enabled", True),
                           ("diagnostic_only", True), ("rounds", 0), ("warmups", 0)):
            with self.subTest(key=key):
                report = copy.deepcopy(self.report)
                report[key] = value
                with self.assertRaises(ValueError):
                    summarize(report)
        for key, value in (("returncode", 1), ("official_runtime_mapped", True),
                           ("official_runtime_mapped", None)):
            with self.subTest(key=key, value=value):
                report = copy.deepcopy(self.report)
                report["batches"][1][key] = value
                with self.assertRaises(ValueError):
                    summarize(report)

    def test_rejects_wrong_order_and_run_labels(self):
        self.report["batches"][0]["config"]["name"] = "candidate"
        with self.assertRaises(ValueError):
            summarize(self.report)
        for batch_index in (-1, 1, 4):
            with self.subTest(batch=batch_index):
                report = benchmark_report()
                report["runs"][1]["batch"] = batch_index
                with self.assertRaises(ValueError):
                    summarize(report)

    def test_rejects_missing_and_unbalanced_rounds(self):
        del self.report["runs"][1]
        with self.assertRaises(ValueError):
            summarize(self.report)
        report = benchmark_report()
        report["runs"][1]["batch"] = 3
        with self.assertRaises(ValueError):
            summarize(report)
        report = benchmark_report()
        report["runs"][1]["round"] = 1
        with self.assertRaises(ValueError):
            summarize(report)

    def test_rejects_missing_warmup_and_empty_measurements(self):
        for runs in (self.report["runs"][1:], [],
                     [row for row in self.report["runs"] if row["warmup"]]):
            with self.subTest(count=len(runs)):
                report = copy.deepcopy(self.report)
                report["runs"] = runs
                with self.assertRaises(ValueError):
                    summarize(report)

    def test_rejects_changed_tokens_and_incomplete_generation(self):
        for key, value in (("tokens", [10, 20, 31]), ("tokens", [10, 20]),
                           ("output_tokens", 2), ("valid", False), ("status", 1),
                           ("input_tokens", 63)):
            with self.subTest(key=key, value=value):
                report = copy.deepcopy(self.report)
                report["runs"][1][key] = value
                with self.assertRaises(ValueError):
                    summarize(report)

    def test_rejects_invalid_timings(self):
        for metric in ("ttft_ms", "decode_events_tps", "wall_ms"):
            for value in (0, -1, float("nan"), float("inf")):
                with self.subTest(metric=metric, value=value):
                    report = copy.deepcopy(self.report)
                    report["runs"][1][metric] = value
                    with self.assertRaises(ValueError):
                        summarize(report)

    def test_rejects_non_cpu_configurations(self):
        for config in ({"gpu_layers": -1}, {"gpu_layers": 1},
                       {"require_npu_submits": True}):
            with self.subTest(config=config):
                report = copy.deepcopy(self.report)
                report["batches"][2]["config"].update(config)
                with self.assertRaisesRegex(ValueError, "Only CPU"):
                    summarize(report)

    def test_cpu_only_reports_need_no_npu_statistics(self):
        self.assertIn("short", summarize(self.report))


class BackendPatchTests(unittest.TestCase):
    def test_applies_inside_parent_repository_without_touching_parent(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            subprocess.run(["git", "init", "--quiet", str(parent)], check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            source = parent / "artifacts" / "source"
            source.mkdir(parents=True)
            (parent / "kernel.txt").write_text("original\n")
            (source / "kernel.txt").write_text("original\n")
            patch = parent / "kernel.patch"
            patch.write_text("diff --git a/kernel.txt b/kernel.txt\n"
                             "--- a/kernel.txt\n+++ b/kernel.txt\n"
                             "@@ -1 +1 @@\n-original\n+optimized\n")
            run = functools.partial(subprocess.run, check=True, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE)
            apply_source_patch(source, patch, run)
            self.assertEqual((source / "kernel.txt").read_text(), "optimized\n")
            self.assertEqual((parent / "kernel.txt").read_text(), "original\n")
            with self.assertRaises(subprocess.CalledProcessError):
                apply_source_patch(source, patch, run)


if __name__ == "__main__":
    unittest.main()
