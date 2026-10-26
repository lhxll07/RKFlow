"""Compare the recovered Python K planner with one pinned official native helper.

The official library is a reference oracle for this research tool only.
No Toolkit Python module or NPU device is used. The hard-coded ELF addresses
are admitted only for the exact library SHA-256 recorded during REA analysis.
"""
import argparse
import ctypes
import hashlib
import json
import platform
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from native_npu.tiling import partition_k

LIBRARY_SHA256 = "f2fec4d0d60b968a96d70265fe8dbca23c6ba2a7782cd9a6ceeb88e329d1896b"
BUILD_ELF_VA = 0x1256E0
PARTITION_ELF_VA = 0xF74B0


class IntVector(ctypes.Structure):
    _fields_ = [(name, ctypes.c_void_p) for name in ("begin", "end", "capacity")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The pinned reference library requires Linux x86_64")
    actual = hashlib.sha256(args.library.read_bytes()).hexdigest()
    if actual != LIBRARY_SHA256:
        raise RuntimeError("Refusing native offsets for an unrecognized library")
    library = ctypes.CDLL(str(args.library.resolve()))
    build_address = ctypes.cast(library.rknn_llm_build, ctypes.c_void_p).value
    helper_address = build_address - BUILD_ELF_VA + PARTITION_ELF_VA
    helper = ctypes.CFUNCTYPE(
        ctypes.c_void_p, ctypes.POINTER(IntVector), ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_ubyte,
    )(helper_address)
    release = library._ZdlPv
    release.argtypes = [ctypes.c_void_p]
    release.restype = None
    cases = []
    for k in [32, 64, 96, 128, 256, 512, 1024, 3584, 6144, 8192, 16384]:
        for limit in [32, 63, 96, 128, 255, 384, 1000, 1536, 4096]:
            for equal in [False, True]:
                cases.append((k, limit, 32, equal))
    rng = random.Random(20261013)
    for _ in range(500):
        alignment = rng.choice([16, 32, 64])
        k = alignment * rng.randint(1, 256)
        limit = rng.randint(alignment, 4096)
        cases.append((k, limit, alignment, bool(rng.getrandbits(1))))
    records = []
    for k, limit, alignment, equal in cases:
        expected = partition_k(k, limit, alignment, equal)
        result = IntVector()
        returned = helper(ctypes.byref(result), None, k, limit, alignment, int(equal))
        try:
            if returned != ctypes.addressof(result):
                raise RuntimeError("Unexpected C++ vector return ABI")
            count = (result.end - result.begin) // ctypes.sizeof(ctypes.c_int)
            if count != len(expected):
                raise RuntimeError(f"Partition length mismatch: {(k, limit, alignment, equal)}")
            observed = list((ctypes.c_int * count).from_address(result.begin))
            if observed != expected:
                raise RuntimeError(f"Partition mismatch: {(k, limit, alignment, equal)}")
            records.append({"k": k, "limit": limit, "alignment": alignment,
                            "equal_splits": equal, "boundaries": observed,
                            "exact_match": True})
        finally:
            if result.begin:
                release(result.begin)
    report = {
        "library_sha256": actual, "reference_helper_elf_va": hex(PARTITION_ELF_VA),
        "reference_runtime_address": hex(helper_address),
        "cases": len(records), "all_exact_match": True,
        "seed": 20261013, "npu_executed": False,
        "official_toolkit_python_imported": False,
        "scope": "K boundary planning; excludes target capability extraction, register generation and hardware execution",
        "records": records,
    }
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
