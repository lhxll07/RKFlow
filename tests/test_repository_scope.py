"""Check split boundaries and the explicitly CPU-only benchmark contract."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.board_metrics import digest
from tools.run_llama_performance import validate_cpu_config


ROOT = Path(__file__).resolve().parents[1]


class RepositoryScopeTests(unittest.TestCase):
    def test_active_tools_have_no_removed_dependencies(self):
        for source in (ROOT / 'tools').iterdir():
            if not source.is_file():
                continue
            text = source.read_text()
            for dependency in ('iwagumi', 'run_rkllm_performance', 'native_converter',
                               'native_npu', 'archive/legacy-rkllm', 'gui/runs'):
                with self.subTest(path=source.name, dependency=dependency):
                    self.assertNotIn(dependency, source.name.lower())
                    self.assertNotIn(dependency, text.lower())

    def test_cpu_build_inputs_are_retained(self):
        for relative in ('tools/build_rk3588_backend.py', 'tools/benchmark_llama.cpp',
                         'tools/benchmark_concat.cpp', 'tools/benchmark_gdn.cpp',
                         'tools/benchmark_q8_gemv.cpp', 'tools/benchmark_decode_verify.cpp',
                         'tools/benchmark_decode_speculative.cpp', 'tools/ggml_node_profile.h',
                         'tools/aarch64_glibc_math_compat.c', 'tools/ggml-rk3588-concat.patch'):
            with self.subTest(path=relative):
                self.assertTrue((ROOT / relative).is_file())

    def test_generated_and_private_inputs_are_ignored(self):
        rules = (ROOT / '.gitignore').read_text().splitlines()
        for rule in ('artifacts/', 'build/', 'third_party/*', '*.gguf', '*.rkllm',
                     '*.rkplan', '*.soe', '*.so', '.migration-backup'):
            with self.subTest(rule=rule):
                self.assertIn(rule, rules)


class CpuOnlyConfigurationTests(unittest.TestCase):
    def test_accepts_cpu_defaults(self):
        for config in ({}, {'gpu_layers': 0}, {'require_npu_submits': False}):
            with self.subTest(config=config):
                validate_cpu_config(config)

    def test_rejects_accelerator_requests(self):
        for config in ({'gpu_layers': -1}, {'gpu_layers': 1}, {'require_npu_submits': True}):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, 'Only CPU'):
                    validate_cpu_config(config)

    def test_rejects_before_creating_outputs_or_launching_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            configs = directory / 'configs.json'
            configs.write_text(json.dumps([{'gpu_layers': -1}]))
            output = directory / 'results'
            command = [sys.executable, str(ROOT / 'tools/run_llama_performance.py'),
                       '--binary', str(directory / 'missing-binary'),
                       '--library-dir', str(directory), '--configs', str(configs),
                       '--cases', str(directory / 'missing-cases'), '--output', str(output)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('Only CPU', result.stderr)
            self.assertFalse(output.exists())


class BoardMetricsTests(unittest.TestCase):
    def test_digest_hashes_complete_binary_file(self):
        data = bytes(range(256)) * 8193
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'model.bin'
            path.write_bytes(data)
            self.assertEqual(digest(path), hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    unittest.main()
