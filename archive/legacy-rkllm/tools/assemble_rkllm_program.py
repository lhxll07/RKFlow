"""Assemble the observed RKLLM 1.3.1 program envelope from three sections.

This implements the serializer recovered at librkllmc.so ELF VA 0x10c530.
The caller must supply an encoded RKRK Model, packed tasks and register words.
It does not compile operators, synthesize register commands or execute the NPU.
"""
import argparse
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from native_converter.program import MAX_PROGRAM, TASK, inspect_program


def assemble_program(model: bytes, tasks: bytes, commands: bytes) -> bytes:
    total = 256 + len(model) + len(tasks) + len(commands)
    if total > MAX_PROGRAM:
        raise ValueError("Program exceeds the inspector's supported size limit")
    if len(model) < 8 or model[4:8] != b"RKRK":
        raise ValueError("Model must be an encoded RKRK FlatBuffer")
    if len(tasks) % TASK.size:
        raise ValueError("Tasks must contain complete 40-byte descriptors")
    if len(commands) % 8:
        raise ValueError("Commands must contain complete 64-bit register words")
    header = struct.pack("<6Q", 0x4D4C4C52, 1,
                         len(model), len(tasks), len(commands), 0)
    return header + bytes(256 - len(header)) + model + tasks + commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--commands", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.model, args.tasks, args.commands]
    if 256 + sum(path.stat().st_size for path in paths) > MAX_PROGRAM:
        raise ValueError("Program exceeds the inspector's supported size limit")
    program = assemble_program(*(path.read_bytes() for path in paths))
    result = inspect_program(program)
    with args.output.open("xb") as output:
        output.write(program)
    print(json.dumps({
        "output": str(args.output), "program_bytes": result["program_bytes"],
        "program_sha256": result["program_sha256"],
        "section_sizes": result["section_sizes"],
        "tasks": len(result["tasks"]), "register_words": result["regcmd_words"],
        "validation": "structure-only", "target_executed": False,
    }, indent=2))


if __name__ == "__main__":
    main()
