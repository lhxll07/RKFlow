# Project boundaries

- This repository owns the RK3588 GGUF execution research, CPU baseline tools, and independent NPU backend.
- Do not add an iwagumi dependency, adapter, source copy, build script, or binary. Tests may check for its absence.
- Reuse llama.cpp/ggml for model semantics, tokenization, sampling, CPU execution, and the backend abstraction.
- The independent backend implements resident FP16 Matmul, an opt-in ggml module, and the rk3588-run GGUF text runner. Qwen3.5-0.8B F16/Q8_0/Q4_0/Q4_K_M complete-model execution has board evidence, with NPU prefill and CPU decode. This is not arbitrary GGUF support, lossless numeric equivalence, or a speedup claim; Q4_K_M generation diverges from CPU. Do not describe CPU fallback as NPU execution.
- Keep the official conversion GUI and environment manager in the sibling rknn-llm-gui repository.
- Treat archive/ as historical evidence, not an active build dependency. Historical reports can mention removed implementations and obsolete paths.
- Keep generated binaries, models, credentials, driver libraries, and private experiment artifacts out of Git.
- Preserve upstream licenses and distinguish migrated code from independently implemented hardware support.
- Validate active tools with python3 -m unittest discover -s tests -v. Archived compiler checks have a separate invocation documented in archive/README.md.
- Do not modify board deployments, overclock, or disable thermal control. Any temporary governor changes need a new snapshot and restoration.
