import os
import struct
import unittest
from pathlib import Path

from native_converter import compiler
from native_converter.program import Table, inspect_program


class SplitTests(unittest.TestCase):
    def test_observed_three_core_widths(self):
        self.assertEqual(compiler.split_widths(128, 3), (48, 48, 32))
        self.assertEqual(compiler.split_widths(256, 3), (96, 80, 80))
        self.assertEqual(compiler.split_widths(64, 3), (32, 16, 16))

    def test_two_core_and_single_core_widths(self):
        self.assertEqual(compiler.split_widths(128, 2), (64, 64))
        self.assertEqual(compiler.split_widths(256, 2), (128, 128))
        self.assertEqual(compiler.split_widths(64, 1), (64,))

    def test_rejects_unaligned_or_impossible_widths(self):
        with self.assertRaises(ValueError):
            compiler.split_widths(120, 3)
        with self.assertRaises(ValueError):
            compiler.split_widths(32, 3)
        with self.assertRaises(ValueError):
            compiler.split_widths(128, 0)

    def test_weight_splits_stay_together_and_attention_splits_per_core(self):
        operators = [
            compiler.MatMulOperator("blk.0.attn_q.weight", ((2, 128, 128), (4, 128, 128))),
            compiler.MatMulOperator("blk.0.ffn_gate.weight", ((2, 128, 256),)),
            compiler.MatMulOperator("matmul_qk", ((2, 64, 32),), 0, 2, 0),
        ]
        split = compiler.split_for_cores(operators, 3)
        self.assertEqual([item.name for item in split], [
            "blk.0.attn_q.weight_rkllm_spilt_0",
            "blk.0.attn_q.weight_rkllm_spilt_1",
            "blk.0.attn_q.weight_rkllm_spilt_2",
            "blk.0.ffn_gate.weight_rkllm_spilt_0",
            "blk.0.ffn_gate.weight_rkllm_spilt_1",
            "blk.0.ffn_gate.weight_rkllm_spilt_2",
            "matmul_qk_rkllm_spilt_0",
            "matmul_qk_rkllm_spilt_1",
            "matmul_qk_rkllm_spilt_2",
        ])
        self.assertEqual(split[0].shapes, ((2, 128, 48), (4, 128, 48)))
        self.assertEqual(split[2].shapes, ((2, 128, 32), (4, 128, 32)))
        self.assertEqual(split[3].shapes, ((2, 128, 96),))
        self.assertEqual(split[7].shapes, ((2, 64, 32),))
        self.assertEqual((split[7].input_a_layout, split[7].input_b_layout,
                          split[7].output_c_layout), (0, 2, 0))

    def test_single_core_is_unchanged(self):
        operators = [compiler.MatMulOperator("blk.0.attn_q.weight", ((1, 128, 128),))]
        self.assertEqual(compiler.split_for_cores(operators, 1), operators)


@unittest.skipIf(compiler.flatbuffers is None, "flatbuffers is not installed")
class DescriptorTests(unittest.TestCase):
    def _operators(self):
        return [
            compiler.MatMulOperator("blk.0.attn_q.weight", ((2, 128, 128), (4, 128, 128))),
            compiler.MatMulOperator("matmul_qk", ((2, 64, 32),), 0, 2, 0),
        ]

    def test_descriptor_slots_match_the_recovered_schema(self):
        data = compiler.build_descriptor(self._operators(), core_mode=0)
        model = Table(data, struct.unpack_from("<I", data)[0])
        self.assertEqual(model.scalar(0, "I"), 1)
        self.assertEqual(model.string(1), "v2")
        self.assertEqual(model.scalar(2, "B"), 0)
        operators = model.children(3)
        self.assertEqual(len(operators), 2)
        first, attention = operators
        self.assertEqual(first.string(0), "MatMul")
        self.assertEqual(first.string(1), "blk.0.attn_q.weight")
        params = first.child(3)
        self.assertEqual(params.scalar(0, "b"), compiler.MATMUL_FP16_TO_FP32)
        self.assertEqual([shape.ints(0) for shape in params.children(1)],
                         [[2, 128, 128], [4, 128, 128]])
        self.assertEqual(params.child(2).scalar(0, "b"), 1)
        self.assertEqual(params.child(3).scalar(0, "b"), 1)
        self.assertEqual(params.child(4).scalar(0, "b"), 1)
        attention_params = attention.child(3)
        self.assertEqual(attention_params.child(2).scalar(0, "b"), 0)
        self.assertEqual(attention_params.child(3).scalar(0, "b"), 2)
        self.assertEqual(attention_params.child(4).scalar(0, "b"), 0)

    def test_descriptor_rejects_invalid_shapes(self):
        with self.assertRaises(ValueError):
            compiler.build_descriptor([compiler.MatMulOperator("x", ((1, 120, 128),))])
        with self.assertRaises(ValueError):
            compiler.build_descriptor([compiler.MatMulOperator("x", ((0, 128, 128),))])


@unittest.skipUnless(os.environ.get("RKLLM_COMPILER_LIB"), "RKLLM_COMPILER_LIB is not set")
@unittest.skipIf(compiler.flatbuffers is None, "flatbuffers is not installed")
class CompilerTests(unittest.TestCase):
    def test_generates_a_valid_program(self):
        operators = [compiler.MatMulOperator("blk.0.attn_q.weight", ((2, 128, 128),))]
        info = compiler.generate_program(operators, Path(os.environ["RKLLM_COMPILER_LIB"]), cores=1)
        self.assertGreater(len(info.program), 256)
        parsed = inspect_program(info.program)
        self.assertEqual(parsed["target"], "v2")
        self.assertGreater(len(parsed["tasks"]), 0)
        self.assertEqual(parsed["program_sha256"], info.sha256)


if __name__ == "__main__":
    unittest.main()
