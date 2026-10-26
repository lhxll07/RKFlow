"""Generate the RKLLM 1.3.1 NPU program envelope from a shape description.

This module writes the FlatBuffer build descriptor recovered from the official
Toolkit (see doc/RKLLM_PROGRAM_GENERATION_RESEARCH.md) and invokes the pinned
1.3.1 compiler library through its recovered C ABI:

    rknn_llm_build("v2", 0, descriptor_path, output_path)

The descriptor contains operator names, MatMul shapes and tensor layouts.  It
contains no weights, tokenizer or runtime state: the compiler emits a
weight-independent RLLM program.  A matching model is filled in later by
``native_converter.convert``.

The compiler library itself is still a closed Rockchip binary.  This module
only removes the Toolkit / Python / Torch dependency around it, and does not
claim that instruction generation has been reimplemented.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import ctypes
import hashlib
import json
from pathlib import Path
import tempfile

try:
    import flatbuffers
except ImportError:  # pragma: no cover - exercised only without the dependency
    flatbuffers = None


# SHA-256 of Toolkit 1.3.1 librkllmc.so (Linux x86_64).  The ABI and the
# descriptor field layout are only verified against this exact build.
COMPILER_SHA256 = "f2fec4d0d60b968a96d70265fe8dbca23c6ba2a7782cd9a6ceeb88e329d1896b"
TARGET = "v2"
# MatMulType.FLOAT16_MM_FLOAT16_TO_FLOAT32
MATMUL_FP16_TO_FP32 = 1
MAX_PROGRAM_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class MatMulOperator:
    """One MatMul entry of the compiler's build descriptor.

    ``shapes`` are ``(M, K, N)`` triples for the runtime profiles the compiler
    should emit.  ``input_a_layout`` / ``input_b_layout`` / ``output_c_layout``
    use the official MatMulLayout values: 0=NORM, 1=NATIVE, 2=TP_NORM.
    """

    name: str
    shapes: tuple[tuple[int, int, int], ...]
    input_a_layout: int = 1
    input_b_layout: int = 1
    output_c_layout: int = 1
    matmul_type: int = MATMUL_FP16_TO_FP32
    domain_id: int = 0


@dataclass(frozen=True)
class ProgramInfo:
    program: bytes
    cores: int
    operators: int
    sha256: str


def _require_flatbuffers():
    if flatbuffers is None:
        raise RuntimeError("The compiler descriptor writer requires the 'flatbuffers' package")
    return flatbuffers


def _string_field(builder, slot, value):
    offset = builder.CreateString(value)
    builder.PrependUOffsetTRelativeSlot(slot, offset, 0)


def _shape(builder, dims):
    builder.StartVector(4, len(dims), 4)
    for value in reversed(dims):
        builder.PrependInt32(value)
    vector = builder.EndVector()
    builder.StartObject(1)
    builder.PrependUOffsetTRelativeSlot(0, vector, 0)
    return builder.EndObject()


def _matmul_tensor(builder, layout, quant_type=0, group_size=0):
    builder.StartObject(4)
    builder.PrependInt8Slot(0, layout, 0)
    builder.PrependInt8Slot(1, quant_type, 0)
    builder.PrependInt32Slot(2, group_size, 0)
    return builder.EndObject()


def _matmul_params(builder, operator):
    shape_offsets = [_shape(builder, shape) for shape in operator.shapes]
    builder.StartVector(4, len(shape_offsets), 4)
    for offset in reversed(shape_offsets):
        builder.PrependUOffsetTRelative(offset)
    shapes = builder.EndVector()
    input_a = _matmul_tensor(builder, operator.input_a_layout)
    input_b = _matmul_tensor(builder, operator.input_b_layout)
    output_c = _matmul_tensor(builder, operator.output_c_layout)
    builder.StartObject(5)
    builder.PrependInt8Slot(0, operator.matmul_type, 0)
    builder.PrependUOffsetTRelativeSlot(1, shapes, 0)
    builder.PrependUOffsetTRelativeSlot(2, input_a, 0)
    builder.PrependUOffsetTRelativeSlot(3, input_b, 0)
    builder.PrependUOffsetTRelativeSlot(4, output_c, 0)
    return builder.EndObject()


def _operator(builder, operator):
    name = builder.CreateString(operator.name)
    op_type = builder.CreateString("MatMul")
    params = _matmul_params(builder, operator)
    builder.StartObject(7)
    builder.PrependUOffsetTRelativeSlot(0, op_type, 0)
    builder.PrependUOffsetTRelativeSlot(1, name, 0)
    builder.PrependInt32Slot(2, operator.domain_id, 0)
    builder.PrependUOffsetTRelativeSlot(3, params, 0)
    return builder.EndObject()


def build_descriptor(operators, *, target: str = TARGET, core_mode: int = 0) -> bytes:
    """Serialize the recovered ``llmFbs.Model`` build descriptor.

    ``core_mode`` is the descriptor's advisory field; official builds keep it
    at 0 even for 2- and 3-core models, because multi-core is expressed by
    splitting operators before compilation (see ``split_for_cores``).
    """
    _require_flatbuffers()
    operators = list(operators)
    if not operators:
        raise ValueError("At least one operator is required")
    if core_mode not in (0, 1, 2, 255):
        raise ValueError("core_mode must be 0, 1, 2 or 255")
    for operator in operators:
        if not operator.name or "\0" in operator.name:
            raise ValueError("Operator names must be non-empty and NUL-free")
        if not operator.shapes:
            raise ValueError(f"{operator.name}: at least one shape is required")
        for shape in operator.shapes:
            if len(shape) != 3 or any(type(value) is not int or value <= 0 for value in shape):
                raise ValueError(f"{operator.name}: shapes must be positive (M, K, N) triples")
            m, k, n = shape
            if k % 32 or n % 16:
                raise ValueError(f"{operator.name}: K must be a multiple of 32 and N of 16")
            if any(type(layout) is not int or layout not in (0, 1, 2)
                   for layout in (operator.input_a_layout, operator.input_b_layout,
                                  operator.output_c_layout)):
                raise ValueError(f"{operator.name}: unsupported tensor layout")
    builder = flatbuffers.Builder(1024)
    offsets = [_operator(builder, operator) for operator in operators]
    builder.StartVector(4, len(offsets), 4)
    for offset in reversed(offsets):
        builder.PrependUOffsetTRelative(offset)
    vector = builder.EndVector()
    target_offset = builder.CreateString(target)
    builder.StartObject(7)
    builder.PrependUint32Slot(0, 1, 0)              # version
    builder.PrependUOffsetTRelativeSlot(1, target_offset, 0)
    builder.PrependUint8Slot(2, core_mode, 0)
    builder.PrependUOffsetTRelativeSlot(3, vector, 0)
    root = builder.EndObject()
    builder.Finish(root)
    return bytes(builder.Output())


def split_widths(n: int, cores: int) -> tuple[int, ...]:
    """Partition N for the recovered multi-core operator split.

    The toolkit splits each weight matrix along N into ``cores`` groups of at
    least 16: the base width is ``floor(N/cores)`` rounded down to 16, and the
    remainder (a multiple of 16 in every observed case) is handed out one
    16-block at a time from the first group.  Examples from 1.3.1:
    N=128 -> 48/48/32, N=256 -> 96/80/80, N=64 -> 32/16/16 for 3 cores.
    """
    if type(n) is not int or type(cores) is not int or n <= 0 or cores <= 0:
        raise ValueError("N and cores must be positive integers")
    if n % 16:
        raise ValueError("N must be a multiple of 16")
    if n < 16 * cores:
        raise ValueError("N is too small to give every core a 16-wide group")
    base = (n // cores) & ~15
    remainder = n - base * cores
    if remainder % 16:
        raise ValueError("N cannot be split into 16-aligned groups at this core count")
    extra = remainder // 16
    return tuple(base + (16 if index < extra else 0) for index in range(cores))


def _is_attention(name: str) -> bool:
    return name.startswith("matmul_")


def split_for_cores(operators, cores: int):
    """Apply the recovered toolkit split before compilation.

    Weight operators are split along N (consecutive splits, one per core).
    Attention operators keep their shapes and are duplicated per core, which
    splits the head dimension at the runtime level.  Names receive the
    recovered ``_rkllm_spilt_<i>`` suffix (the toolkit's spelling).
    """
    operators = list(operators)
    if type(cores) is not int or cores <= 0:
        raise ValueError("cores must be a positive integer")
    if cores == 1:
        return operators
    weights = [operator for operator in operators if not _is_attention(operator.name)]
    attention = [operator for operator in operators if _is_attention(operator.name)]
    result = []
    for operator in weights:
        widths = {shape[2] for shape in operator.shapes}
        if len(widths) != 1:
            raise ValueError(f"{operator.name}: N must be identical across shapes")
        parts = split_widths(widths.pop(), cores)
        for index, width in enumerate(parts):
            shapes = tuple((m, k, width) for m, k, _ in operator.shapes)
            result.append(replace(operator, name=f"{operator.name}_rkllm_spilt_{index}",
                                  shapes=shapes))
    for index in range(cores):
        for operator in attention:
            result.append(replace(operator, name=f"{operator.name}_rkllm_spilt_{index}"))
    return result


def load_library(path: Path, *, expected_sha256: str | None = COMPILER_SHA256):
    """Load the compiler library, refusing an unrecognized build by default."""
    path = Path(path).resolve(strict=True)
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise ValueError(f"Unrecognized compiler library: {actual}")
    library = ctypes.CDLL(str(path))
    function = library.rknn_llm_build
    function.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
    function.restype = ctypes.c_int
    return function


def generate_program(operators, library: Path, *, cores: int = 1,
                     allow_unknown_compiler: bool = False) -> ProgramInfo:
    """Build a weight-independent RLLM program for the requested core count."""
    operators = split_for_cores(operators, cores)
    descriptor = build_descriptor(operators)
    function = load_library(Path(library),
                            expected_sha256=None if allow_unknown_compiler else COMPILER_SHA256)
    with tempfile.TemporaryDirectory(prefix="rkllm-compiler-") as directory:
        directory = Path(directory)
        descriptor_path = directory / "build.desc"
        program_path = directory / "program.bin"
        descriptor_path.write_bytes(descriptor)
        status = function(TARGET.encode(), 0, str(descriptor_path).encode(),
                          str(program_path).encode())
        if status != 0 or not program_path.is_file():
            raise RuntimeError(f"Compiler failed with status {status}")
        program = program_path.read_bytes()
    if not 256 < len(program) <= MAX_PROGRAM_BYTES:
        raise RuntimeError("Compiler returned an unsupported program size")
    return ProgramInfo(program=program, cores=cores, operators=len(operators),
                       sha256=hashlib.sha256(program).hexdigest())


def write_program(info: ProgramInfo, output: Path) -> dict:
    """Write a program exclusively and return a small JSON-serializable report."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with output.open("xb") as file:
            created = True
            file.write(info.program)
    except Exception:
        if created:
            output.unlink(missing_ok=True)
        raise
    return {"output": str(output), "program_bytes": len(info.program),
            "program_sha256": info.sha256, "operators": info.operators, "cores": info.cores}


def load_spec(path: Path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    raw = data.get("operators") if isinstance(data, dict) else data
    if not isinstance(raw, list) or not raw:
        raise ValueError("Spec must contain a non-empty 'operators' list")
    operators = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("Every operator must be an object")
        shapes = item.get("shapes")
        operators.append(MatMulOperator(
            name=str(item["name"]),
            shapes=tuple(tuple(int(value) for value in shape) for shape in shapes),
            input_a_layout=int(item.get("input_a_layout", 1)),
            input_b_layout=int(item.get("input_b_layout", 1)),
            output_c_layout=int(item.get("output_c_layout", 1)),
            matmul_type=int(item.get("matmul_type", MATMUL_FP16_TO_FP32)),
            domain_id=int(item.get("domain_id", 0)),
        ))
    return operators


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True,
                        help="JSON list of operators with (M, K, N) shapes")
    parser.add_argument("--library", type=Path, required=True,
                        help="Path to Toolkit 1.3.1 librkllmc.so")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--descriptor", type=Path,
                        help="Also write the build descriptor next to the program")
    parser.add_argument("--allow-unknown-compiler", action="store_true")
    args = parser.parse_args()
    operators = load_spec(args.spec)
    if args.descriptor:
        descriptor = build_descriptor(split_for_cores(operators, args.cores))
        if args.descriptor.exists():
            raise FileExistsError(args.descriptor)
        args.descriptor.parent.mkdir(parents=True, exist_ok=True)
        with args.descriptor.open("xb") as file:
            file.write(descriptor)
    info = generate_program(operators, args.library, cores=args.cores,
                            allow_unknown_compiler=args.allow_unknown_compiler)
    report = write_program(info, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
