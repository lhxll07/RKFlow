"""Build pinned llama.cpp and RK3588 CPU kernels without editing the source checkout."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


REVISION = "23b0202a189c44a54625aadcb37a946dd1d6278d"
TOOLS = Path(__file__).resolve().parent
BENCHMARKS = ("benchmark_llama", "benchmark_concat", "benchmark_gdn", "benchmark_q8_gemv",
              "benchmark_decode_verify", "benchmark_decode_speculative")
KLEIDIAI_SHA256 = "9348b969e042d8890a54b01a463dbe71f5a4c074b5329e9c26a85ef3b68aa19b"
TOOL_SOURCES = ("build_rk3588_backend.py", "benchmark_llama.cpp", "benchmark_concat.cpp",
                "benchmark_gdn.cpp", "benchmark_q8_gemv.cpp", "benchmark_decode_verify.cpp",
                "benchmark_decode_speculative.cpp", "ggml_node_profile.h",
                "aarch64_glibc_math_compat.c")


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1024 * 1024):
            result.update(block)
    return result.hexdigest()


def apply_source_patch(source, patch, run):
    command = ["env", "-u", "GIT_DIR", "-u", "GIT_WORK_TREE",
               f"GIT_CEILING_DIRECTORIES={source.resolve().parent}", "git", "apply"]
    run([*command, "--check", str(patch.resolve())], cwd=source)
    run([*command, "--verbose", str(patch.resolve())], cwd=source)


def select_patches(baseline, patches, kleidiai):
    if baseline:
        return []
    if patches is not None:
        return patches
    result = [TOOLS / "ggml-rk3588-concat.patch"]
    if kleidiai:
        result.append(TOOLS / "ggml-kleidiai-preserve-gguf.patch")
    return result


def cpu_tuning_options(tune):
    if tune is None:
        return []
    return [f"-DCMAKE_C_FLAGS=-mtune={tune}", f"-DCMAKE_CXX_FLAGS=-mtune={tune}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--compiler-prefix", default="aarch64-linux-gnu-")
    parser.add_argument("--cpu-tune", choices=("generic", "cortex-a76"),
                        help="Experimental scheduling; full-model numerical validation is required")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--patch", action="append", type=Path)
    parser.add_argument("--kleidiai-archive", type=Path,
                        help="Enable KleidiAI using the pinned v1.24.0 source archive")
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if args.jobs < 1 or (args.baseline and args.patch):
        parser.error("Use positive jobs; --baseline and --patch are mutually exclusive")
    source = args.source.resolve(strict=True)
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Expected llama.cpp {REVISION}, got {revision}")
    compiler = args.compiler_prefix + "gcc"
    cxx = args.compiler_prefix + "g++"
    machine = subprocess.check_output([compiler, "-dumpmachine"], text=True).strip()
    if "aarch64" not in machine:
        raise ValueError("An AArch64 Linux compiler is required")
    patches = select_patches(args.baseline, args.patch, bool(args.kleidiai_archive))
    patches = [path.resolve(strict=True) for path in patches]
    if args.kleidiai_archive:
        args.kleidiai_archive = args.kleidiai_archive.resolve(strict=True)
        if sha256(args.kleidiai_archive) != KLEIDIAI_SHA256:
            raise ValueError("Expected the pinned KleidiAI v1.24.0 source archive")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    tool_sources = output / "tools"
    tool_sources.mkdir()
    for name in TOOL_SOURCES:
        shutil.copy2(TOOLS / name, tool_sources / name)
    patch_directory = output / "patches"
    patch_directory.mkdir()
    patch_snapshots = []
    for index, path in enumerate(patches):
        snapshot = patch_directory / f"{index:02d}-{path.name}"
        shutil.copy2(path, snapshot)
        patch_snapshots.append(snapshot)
    extracted = output / "source"
    extracted.mkdir()
    commands = []
    with (output / "build.log").open("w") as log:
        def run(command, cwd=None):
            commands.append({"command": command, "cwd": None if cwd is None else str(cwd)})
            subprocess.run(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, check=True)

        archive = output / "source.tar"
        run(["git", "-C", str(source), "archive", "--format=tar", f"--output={archive}", REVISION])
        run(["tar", "-xf", str(archive), "-C", str(extracted)])
        for patch in patch_snapshots:
            apply_source_patch(extracted, patch, run)
        compatibility = output / "math-compat.o"
        run([compiler, "-fPIC", "-c", str(tool_sources / "aarch64_glibc_math_compat.c"),
             "-o", str(compatibility)])
        flags = f"{compatibility} -Wl,--wrap=sqrtf -lm"
        build = output / "build"
        kleidiai_options = ["-DGGML_CPU_KLEIDIAI=OFF"]
        if args.kleidiai_archive:
            run(["tar", "-xf", str(args.kleidiai_archive), "-C", str(output)])
            kleidiai_options = ["-DGGML_CPU_KLEIDIAI=ON",
                                f"-DFETCHCONTENT_SOURCE_DIR_KLEIDIAI={output / 'kleidiai-v1.24.0'}"]
        run(["cmake", "-S", str(extracted), "-B", str(build),
             "-DCMAKE_SYSTEM_NAME=Linux", "-DCMAKE_SYSTEM_PROCESSOR=aarch64",
             f"-DCMAKE_C_COMPILER={compiler}", f"-DCMAKE_CXX_COMPILER={cxx}",
             *cpu_tuning_options(args.cpu_tune),
             "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_SHARED_LINKER_FLAGS={flags}",
             f"-DCMAKE_MODULE_LINKER_FLAGS={flags}", "-DGGML_NATIVE=OFF",
             "-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16", "-DGGML_BACKEND_DL=ON",
             *kleidiai_options, "-DLLAMA_BUILD_COMMON=OFF",
             "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_TOOLS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF"])
        run(["cmake", "--build", str(build), "--target", "llama", "ggml-cpu", "-j", str(args.jobs)])
        library = output / "lib"
        library.mkdir()
        for path in sorted((build / "bin").glob("*.so*")):
            shutil.copy2(path, library / path.name, follow_symlinks=False)
        for name in BENCHMARKS:
            run([cxx, "-O3", "-std=c++17", str(tool_sources / f"{name}.cpp"),
                 *([str(extracted / "common/ngram-mod.cpp"), "-I", str(extracted / "common")]
                   if name == "benchmark_decode_speculative" else []),
                 "-I", str(extracted / "include"), "-I", str(extracted / "ggml/include"),
                 "-L", str(library), "-Wl,-rpath,$ORIGIN/lib",
                 *(["-lllama"] if name in ("benchmark_llama", "benchmark_decode_verify", "benchmark_decode_speculative")
                   else ["-lggml-cpu"]),
                 "-lggml", "-lggml-base", "-ldl", "-pthread", "-o", str(output / name)])
    shutil.copy2(extracted / "LICENSE", output / "LLAMA_LICENSE")
    if args.kleidiai_archive:
        shutil.copytree(output / "kleidiai-v1.24.0/LICENSES", output / "KLEIDIAI_LICENSES")
    manifest = {"llama_cpp_revision": revision, "source_worktree_ignored": True,
                "source_archive_sha256": sha256(archive), "compiler_target": machine,
                "cpu_tune": args.cpu_tune or "compiler-default",
                "kleidiai_archive_sha256": KLEIDIAI_SHA256 if args.kleidiai_archive else None,
                "compiler_version": subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
                "patches": [{"name": original.name, "sha256": sha256(snapshot)}
                            for original, snapshot in zip(patches, patch_snapshots)],
                "kernel_source_sha256": sha256(extracted / "ggml/src/ggml-cpu/ops.cpp"),
                "arm_repack_source_sha256": sha256(extracted / "ggml/src/ggml-cpu/arch/arm/repack.cpp"),
                "ngram_source_sha256": {name: sha256(extracted / "common" / name)
                                        for name in ("ngram-mod.cpp", "ngram-mod.h")},
                "tool_source_sha256": {name: sha256(tool_sources / name) for name in TOOL_SOURCES},
                "commands": commands,
                "cpu_module_sha256": sha256(library / "libggml-cpu.so"),
                "binary_sha256": {name: sha256(output / name) for name in BENCHMARKS}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(output), "cpu_module_sha256": manifest["cpu_module_sha256"],
                      "patches": manifest["patches"]}, indent=2))


if __name__ == "__main__":
    main()
