"""Synthesize a complete FP16 RKLLM model without an official reference file.

The operator shapes come from a JSON spec (name + (M, K, N) lists).  The NPU
program is generated with the pinned 1.3.1 compiler through
``native_converter.compiler``; the outer container metadata, tokenizer
directory and tensor payloads are built from the Hugging Face model itself.

Currently implemented for ordinary Llama profiles with a ByteLevel BPE
tokenizer.  Qwen3.5 metadata is not synthesized yet.  The compiler library is
still a closed Rockchip binary; this tool removes the reference model, not the
compiler.
"""

import argparse
import base64
import hashlib
import json
import math
from pathlib import Path
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from native_converter import compiler
from native_converter.container import Entry, TensorInfo, align
from native_converter.converter import (FORMAT, convert, expected_tensors,
                                        model_profile, tokenizer_hashes)
from native_converter.weights import is_matrix


def tokenizer_entries(model: Path, profile: dict) -> list[Entry]:
    path = model / "tokenizer.json"
    if not path.is_file():
        raise ValueError("tokenizer.json is required")
    tokenizer = json.loads(path.read_text(encoding="utf-8"))
    model_data = tokenizer.get("model", {})
    if model_data.get("type") not in ("BPE", "WordLevel"):
        raise ValueError("Only BPE and WordLevel tokenizers are implemented")
    vocab = model_data.get("vocab", {})
    added = tokenizer.get("added_tokens", [])
    ids = list(vocab.values()) + [entry["id"] for entry in added]
    if not ids:
        raise ValueError("Tokenizer has no tokens")
    size = max(ids) + 1
    tokens = [b""] * size
    for token, index in vocab.items():
        tokens[index] = token.encode("utf-8")
    special = set()
    unknown = None
    for entry in added:
        index = entry["id"]
        text = entry["content"].encode("utf-8")
        tokens[index] = text
        if entry.get("special"):
            special.add(index)
        if unknown is None and entry["content"].lower() in ("<unk>", "[unk]", "unk"):
            unknown = index
    token_types = [3 if index in special else 1 for index in range(size)]
    merges = [(" ".join(pair)).encode("utf-8") for pair in model_data.get("merges", [])]
    pre = model_data.get("pre_tokenizer", {})
    pre_type = pre.get("type") if isinstance(pre, dict) else None
    if pre_type not in ("ByteLevel", "Whitespace", None):
        raise ValueError(f"Unsupported pre-tokenizer: {pre_type}")
    entries = [
        Entry("tokenizer.ggml.model", 8, b"gpt2" if model_data.get("type") == "BPE" else b"wordlevel"),
        Entry("tokenizer.ggml.pre", 8, b"default"),
        Entry("tokenizer.ggml.tokens", 9, tokens, 8),
        Entry("tokenizer.ggml.token_type", 9, token_types, 5),
    ]
    if merges:
        entries.append(Entry("tokenizer.ggml.merges", 9, merges, 8))
    entries += [
        Entry("tokenizer.ggml.bos_token_id", 4, profile["bos_token_id"]),
        Entry("tokenizer.ggml.eos_token_id", 5, profile["eos_token_id"]),
        Entry("tokenizer.ggml.unknown_token_id", 4, 3 if unknown is None else unknown),
        Entry("tokenizer.ggml.padding_token_id", 4, profile["pad_token_id"]),
    ]
    return entries


def metadata_entries(model: Path, profile: dict, max_context: int, cores: int) -> list[Entry]:
    config = json.loads((model / "config.json").read_text(encoding="utf-8"))
    model_type = config.get("model_type")
    if model_type != "llama" or config.get("architectures") != ["LlamaForCausalLM"]:
        raise ValueError("Only ordinary LlamaForCausalLM metadata is implemented")
    architecture = config["architectures"][0]
    entries = [
        Entry("general.architecture", 8, b"llama"),
        Entry("general.name", 8, b"llama"),
        Entry("llama.block_count", 4, profile["num_hidden_layers"]),
        Entry("llama.vocab_size", 4, profile["vocab_size"]),
        Entry("llama.context_length", 4, max_context),
        Entry("llama.embedding_length", 4, profile["hidden_size"]),
        Entry("llama.feed_forward_length", 4, profile["intermediate_size"]),
        Entry("llama.attention.head_count", 4, profile["num_attention_heads"]),
        Entry("llama.attention.head_count_kv", 4, profile["num_key_value_heads"]),
        Entry("llama.rope.freq_base", 6, float(profile["rope_theta"])),
        Entry("llama.attention.layer_norm_rms_epsilon", 6, float(profile["rms_norm_eps"])),
        Entry("llama.rope.dimension_count", 4, profile["head_dim"]),
        Entry("llama.attention.key_length", 4, profile["head_dim"]),
        Entry("llama.attention.value_length", 4, profile["head_dim"]),
        Entry("general.file_type", 4, 1),
        Entry("rkllm.head_kv_list", 9, [profile["num_key_value_heads"]] * profile["num_hidden_layers"], 5),
        Entry("rkllm.head_list", 9, [profile["num_attention_heads"]] * profile["num_hidden_layers"], 5),
        Entry("rkllm.platform", 5, 0),
        Entry("rkllm.core_num", 5, cores),
        Entry("rkllm.model_name", 8, architecture.encode("utf-8")),
        Entry("general.type", 8, b"model"),
        Entry("rkllm.version", 8, b"1.3.1"),
        Entry("rkllm.lora_quant", 7, False),
        Entry("rkllm.m_align", 4, 8),
        Entry("rkllm.max_context", 4, max_context),
        Entry("rkllm.has_tokenizer", 7, True),
        Entry("rkllm.has_embedding", 7, True),
    ]
    entries += tokenizer_entries(model, profile)
    entries += [
        Entry("rkllm.ffn_down", 4, profile["intermediate_size"]),
        Entry("rkllm.ffn_up", 4, profile["intermediate_size"]),
        Entry("rkllm.ffn_gate", 4, profile["intermediate_size"]),
    ]
    return entries


def tensor_directory(profile: dict) -> list[TensorInfo]:
    tensors = []
    offset = 0
    for name, shape in expected_tensors(profile).items():
        matrix = is_matrix(name, profile)
        kind = 1 if matrix or name == "token_embd.weight" else 0
        tensors.append(TensorInfo(name, tuple(shape), kind, offset))
        if not matrix:
            offset = align(offset + math.prod(shape) * (2 if kind == 1 else 4))
    return tensors


def _entry_json(entry: Entry) -> dict:
    data = {"key": entry.key, "kind": entry.kind, "value": entry.value,
            "element_kind": entry.element_kind}
    if entry.kind == 8:
        data["value"] = base64.b64encode(entry.value).decode("ascii")
    elif entry.kind == 9 and entry.element_kind == 8:
        data["value"] = [base64.b64encode(value).decode("ascii") for value in entry.value]
    return data


def write_plan(path: Path, model: Path, profile: dict, max_context: int, cores: int,
               entries: list[Entry], tensors: list[TensorInfo], program: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format": FORMAT,
        "profile": profile,
        "tokenizer_sha256": tokenizer_hashes(model, profile),
        "entries": [_entry_json(entry) for entry in entries],
        "tensors": [{"name": item.name, "shape": list(item.shape),
                     "kind": item.kind, "offset": item.offset} for item in tensors],
        "program_sha256": hashlib.sha256(program).hexdigest(),
        "compiler_origin": "Generated from a recovered descriptor with the pinned 1.3.1 compiler",
        "max_context": max_context,
        "reference_size": 0,
    }
    with path.open("xb") as file:
        with zipfile.ZipFile(file, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=True))
            archive.writestr("program.bin", program)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True,
                        help="Operator JSON: names plus (M, K, N) shape lists")
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--max-context", type=int, default=128)
    parser.add_argument("--plan", type=Path, help="Optional path for the generated .rkplan")
    parser.add_argument("--allow-unknown-compiler", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.plan and args.plan.exists():
        raise FileExistsError(args.plan)
    profile = model_profile(args.model)
    operators = compiler.load_spec(args.spec)
    program = compiler.generate_program(operators, args.library, cores=args.cores,
                                        allow_unknown_compiler=args.allow_unknown_compiler)
    entries = metadata_entries(args.model, profile, args.max_context, args.cores)
    tensors = tensor_directory(profile)
    plan = args.plan or (args.output.parent / (args.output.name + ".rkplan"))
    created_plan = not plan.exists()
    if not created_plan:
        raise FileExistsError(plan)
    try:
        write_plan(plan, args.model, profile, args.max_context, args.cores,
                   entries, tensors, program.program)
        result = convert(plan, args.model, args.output)
    except Exception:
        if created_plan:
            plan.unlink(missing_ok=True)
        raise
    result.update({
        "output": str(args.output), "plan": str(plan),
        "size": args.output.stat().st_size, "cores": args.cores,
        "program_bytes": len(program.program),
        "program_sha256": program.sha256,
        "operators_after_split": program.operators,
        "runtime_verified": False,
    })
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
