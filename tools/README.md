# RKFlow 活动工具

工具按用途索引，现有文件路径保持不变。完整构建运行流程见根目录 `README.md`。

## 构建与运行

| 文件 | 用途 |
| --- | --- |
| `build_rk3588_backend.py` | 固定 llama.cpp 提交的 CPU 基线与补丁候选构建 |
| `run_gguf.cpp` | `rk3588-run` GGUF 文本入口，显式选择 CPU、NPU FP16 或 W8A8 |
| `probe_rknpu.cpp` | 独立设备信息、FP16/INT8 Matmul 检查与资源预估 |
| `probe_ggml_rknpu.cpp` | ggml 插件与 CPU 混合图数值检查 |
| `probe_llama_logits.cpp` | 模型 logits 数值探针 |

## CPU 基准

| 文件 | 用途 |
| --- | --- |
| `benchmark_llama.cpp` | 模型级 CPU 基准 |
| `benchmark_concat.cpp`、`benchmark_gdn.cpp`、`benchmark_q8_gemv.cpp` | CPU 算子微基准 |
| `benchmark_decode_verify.cpp`、`benchmark_decode_speculative.cpp` | 多 token 验证、草稿和状态处理实验 |
| `run_gguf_abba.py` | CPU 基线与候选的 ABBA 比较 |
| `run_llama_performance.py` | CPU 配置与负载扫描 |
| `prepare_decode_speculation_cases.py` | 准备草稿/验证输入 |
| `summarize_decode_verify.py`、`summarize_decode_speculative.py` | 汇总对应基准结果 |

`ggml-*.patch` 为 CPU 构建补丁；默认候选选择 CONCAT 补丁，其他方案显式指定。这里的 CPU 基准与 NPU runner 分开运行和汇总。

## 共用辅助

- `ggml_node_profile.h`：逐节点诊断计时，额外同步产生的耗时与常规吞吐分开记录。
- `board_metrics.py`：温度、频率、进程内存采样和文件哈希。
- `rk3588_perf_control.py`：板端设置快照与恢复。日常构建不修改板端设置；临时 governor 调整使用新快照并在结束后恢复。
- `aarch64_glibc_math_compat.c`：AArch64 构建兼容辅助。

一次性实验源码放在本地 `build/`，原始命令、输出和证据保存在 `artifacts/`，不混入活动工具入口。
