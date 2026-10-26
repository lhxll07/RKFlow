"""Verify the recovered RKLLM program generator against an official model.

The spec contains operator names and (M, K, N) shapes only.  The tool rebuilds
the Toolkit 1.3.1 build descriptor, invokes the pinned compiler library and
compares the resulting RLLM program with the program embedded in an official
.rkllm or .rkplan file.

This proves interface and layout equivalence for the supplied spec.  It does
not reimplement the closed compiler.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from native_converter.compiler import generate_program, load_spec
from native_converter.program import read_program


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True,
                        help="Official .rkllm or .rkplan containing the same program")
    parser.add_argument("--cores", type=int, default=1)
    parser.add_argument("--output", type=Path,
                        help="Optional path for the generated program")
    parser.add_argument("--allow-unknown-compiler", action="store_true")
    args = parser.parse_args()
    operators = load_spec(args.spec)
    info = generate_program(operators, args.library, cores=args.cores,
                            allow_unknown_compiler=args.allow_unknown_compiler)
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as file:
            file.write(info.program)
    reference = read_program(args.reference)
    report = {
        "match": info.program == reference,
        "cores": args.cores,
        "operators_after_split": info.operators,
        "program_bytes": len(info.program),
        "reference_bytes": len(reference),
        "program_sha256": info.sha256,
        "reference_sha256": hashlib.sha256(reference).hexdigest(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
