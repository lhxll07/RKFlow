"""Replace the NPU program inside an RKLLM model and set rkllm.core_num.

The outer container, metadata, tokenizer and tensor directory are preserved;
only the weight-independent program envelope is replaced.  This is how a
1-core model is turned into a 2/3-core variant for A/B measurement when the
matching weights are already available, without re-running the converter.

The new program must have been produced for the same operator names, shapes
and tokenizer/context metadata (see native_converter.compiler).
"""

import argparse
import json
import math
from pathlib import Path
import shutil
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from native_converter.container import Reader, align, mask_bytes
from native_converter.program import inspect_program



def _core_offset(buffer, limit):
    """Find the int32 value bytes of the rkllm.core_num metadata entry."""
    key = mask_bytes(b"rkllm.core_num")
    position = buffer.find(key, 0, limit)
    while position != -1:
        if position + len(key) + 8 <= limit:
            kind = struct.unpack_from("<I", buffer, position + len(key))[0]
            if kind == 5:
                return position + len(key) + 4
        position = buffer.find(key, position + 1, limit)
    return None


def program_bounds(reader):
    """Return (start, end, matrix_bytes) for the embedded RLLM program."""
    offset = 0
    matrix_bytes = 0
    for tensor in reader.tensors:
        size = math.prod(tensor.shape) * (2 if tensor.kind == 1 else 4)
        if tensor.kind == 1 and tensor.name != "token_embd.weight":
            matrix_bytes += math.prod(tensor.shape) * 2
        else:
            offset = align(offset + size)
    start = reader.data_offset + offset
    magic, version, model, tasks, commands, reserved = struct.unpack_from("<6Q", reader.buffer, start)
    if magic != 0x4D4C4C52 or version != 1:
        raise ValueError("Unsupported embedded program envelope")
    size = 256 + model + tasks + commands
    end = start + size
    if end + matrix_bytes > len(reader.buffer):
        raise ValueError("Embedded program/tensor layout is inconsistent")
    return start, end, matrix_bytes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--program", type=Path, required=True,
                        help="New RLLM program, e.g. from native_converter.compiler")
    parser.add_argument("--cores", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cores < 1:
        raise ValueError("cores must be positive")
    if args.output.exists():
        raise FileExistsError(args.output)
    program = args.program.read_bytes()
    inspected = inspect_program(program)
    with Reader(args.source) as reader:
        start, end, matrix_bytes = program_bounds(reader)
        core_offset = _core_offset(reader.buffer, start)
        if core_offset is None:
            raise ValueError("rkllm.core_num metadata entry not found")
        old = struct.unpack_from("<i", reader.buffer, core_offset)[0]
        head = bytearray(reader.buffer[:start])
        struct.pack_into("<i", head, core_offset, args.cores)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        created = False
        try:
            with args.source.open("rb") as source, args.output.open("wb") as target:
                created = True
                target.write(head)
                target.write(program)
                source.seek(end)
                shutil.copyfileobj(source, target, 16 * 1024 * 1024)
        except Exception:
            if created:
                args.output.unlink(missing_ok=True)
            raise
    with Reader(args.output) as reader:
        if reader.metadata.get("rkllm.core_num") != args.cores:
            raise RuntimeError("core_num patch did not round-trip")
    report = {"output": str(args.output), "source": str(args.source),
              "cores": args.cores, "core_num_before": old,
              "old_program_bytes": end - start, "new_program_bytes": len(program),
              "new_program_sha256": inspected["program_sha256"],
              "old_program_offset": start, "matrix_bytes": matrix_bytes,
              "output_bytes": args.output.stat().st_size}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
