# RK3588 decode 微内核实验

日期：2026-10-19。目标是在不修改 GGUF、不重新量化权重的前提下，验证更底层的 CPU decode 优化。所有补丁都是显式选择的实验，尚未加入默认构建，也没有覆盖板端原部署。

## 对照与方法

- 固定 llama.cpp `23b0202a189c44a54625aadcb37a946dd1d6278d`，交叉编译 GCC 16.2，ISA 为 `armv8.2-a+dotprod+fp16`，不使用 i8mm。
- 强对照已经包含 CONCAT 优化，使用原生 CPU_REPACK，不使用会改变 Q8_0 分块 scale 的旧 KleidiAI 路径。
- 对照 CPU 模块 SHA256：`531e98ef2d637bee8f96e15572a826b6bffd49c8159be59c979e1e47c16fc04a`。
- 微基准直接调用导出的 `ggml_gemv_q8_0_4x4_q8_0`，不计模型加载、权重预打包和线程创建。工作线程常驻，固定到大核 4-7；每组先比较输出，再按 A/B/B/A 顺序计时，重复三次。
- 另测同一权重缓冲区的 NEON 只读扫描，避免仅从乘加次数判断瓶颈。`read_GBps` 是有效权重字节数除以时间，不是 PMU 测得的 DDR 总线流量。
- 计时期间使用独立 governor 快照，临时切换 CPU performance；不超频、不禁用温控，结束恢复。没有测量功耗。

## 微内核与编译实验

### Q8 整数点积拆链

`tools/ggml-rk3588-q8-gemv.patch` 将每个 K32 块内连续依赖同一累加器的八条 SDOT，改为四条独立的二级累加链，再做整数归约。

每块最坏整数点积绝对值不超过 `32 * 128 * 128 = 524288`，拆分不会产生 int32 溢出。保留所有原始 FP16 block scale，也保留逐 K32 块的 FP32 FMA 累加顺序。

板端通过 175 组标量 oracle 逐位校验，覆盖 K32/64/96/1024/3584/8192/12288、输出 4/8/12/28/128、随机及极值整数、正负零和有限 FP16 scale，并检查输出保护区及分片调用。完整 Qwen3.5-0.8B Q8_0 的纯 CPU teacher-forced logits 也通过两个 prompt、合计 32 步、每步 248320 维的逐字节比较。

但性能没有胜出：

| K, N；4 大核 | 对照中位数 us | 拆链中位数 us |
| --- | ---: | ---: |
| 1024, 1024 | 12.113 | 13.157 |
| 1024, 6144 | 197.331 | 196.645 |
| 1024, 248320 | 12666.100 | 12582.350 |

小矩阵退化；大矩阵的不到 1% 差异不足以证明收益。不启用。

### Cortex-A76 编译调度

通过显式 `--cpu-tune cortex-a76` 测试，而不是改变 ISA。Q8 微内核仍通过 175 组 oracle，但输出头没有稳定提速。

更重要的是，完整模型的 teacher-forced logits 没有保持逐位一致。CPU 和混合路径都观察到差异；混合路径的两个 prompt 最大绝对误差分别为 0.428116 和 0.399540，32 步 argmax 均相同。原对照混合路径重跑逐字节一致，排除了这次对照自身不稳定的解释。

这不是已经定位的编译器缺陷，也不能据此宣称模型质量下降；但它没有通过本轮的无数值变化门槛，因此停止该版本的整模型性能比较。不能用 token 相同代替完整 logits 校验。

构建工具未指定 `--cpu-tune` 时保持原编译参数，不覆盖原 C/C++ flags。该选项仅用于可复现的显式实验。

### 跨输出行流水

`tools/ggml-rk3588-q8-pipeline.patch` 同时处理两个四输出面板，共享 activation 加载和 scale 转换，并将整数点积分为独立累加链。尾部四输出继续使用原内核。此实验同时使用显式 A76 编译调度。

通过 175 组 oracle，但四大核结果退化：

| K, N；4 大核 | 对照中位数 us | 跨行流水中位数 us |
| --- | ---: | ---: |
| 1024, 1024 | 13.179 | 14.178 |
| 1024, 6144 | 202.460 | 226.257 |
| 1024, 248320 | 12807.500 | 14123.150 |

没有继续做该版本的完整模型正确性与性能准入，不启用。共享 activation 和增加独立累加器并不保证更快，新的加载与指令调度也有代价。

### 软件预取

`tools/ggml-rk3588-q8-prefetch.patch` 保持原 SDOT 和 FMA 顺序，在同一输出面板内提前八个 K32 块预取两处缓存行地址；只有目标块仍在当前面板内时才发出提示。最终板测构建显式使用 `--cpu-tune generic`，没有采用被完整 logits 门槛拒绝的 A76 调度。

该版本通过 175 组 oracle，以及纯 CPU、固定 NPU 侧车混合两条路径的完整 logits 对照。每条路径分别覆盖两个 prompt、合计 32 步、每步 248320 维，逐字节相同。

| K, N | 线程 | 对照中位数 us | 预取中位数 us |
| --- | ---: | ---: | ---: |
| 1024, 6144 | 1 | 385.160 | 338.952 |
| 1024, 6144 | 4 | 182.276 | 179.346 |
| 1024, 248320 | 1 | 17265.300 | 15960.200 |
| 1024, 248320 | 4 | 11931.050 | 12212.850 |

单核部分形状提升明显，但输出头的四大核版本反而更慢。这是不能把单核微基准收益直接推广到实际多核 decode 的具体例子。

首轮完整模型使用同一 Q8_0 GGUF、同一安全 NPU 模块与侧车，仅替换 CPU 模块。顺序为 A/B/B/A，两个输入长度，每个进程每用例一次 warmup、三次计时，每次生成 32 token。共 32 次请求，含 8 次 warmup 和 24 次计时；所有输出 token 一致。每个进程实际 NPU 提交 3500 次，CPU fallback 为零，未映射官方运行时，未使用节点同步或 ioctl 跟踪计时。

| 输入 token | 对照 decode t/s 中位数 | 预取 decode t/s 中位数 | 吞吐变化 |
| --- | ---: | ---: | ---: |
| 64 | 22.43260 | 21.46135 | -4.33% |
| 512 | 22.09830 | 21.21885 | -3.98% |

随后进行独立、无额外诊断工作的同参数 ABBA 复测，方向一致：

| 输入 token | 复测对照 decode t/s 中位数 | 复测预取 decode t/s 中位数 | 吞吐变化 |
| --- | ---: | ---: | ---: |
| 64 | 21.64925 | 21.21510 | -2.01% |
| 512 | 21.45040 | 20.90630 | -2.54% |

两轮合计 64 次请求，含 16 次 warmup、48 次计时，28000 次真实 NPU 提交，fallback 均为零；两轮之间输出 token 也一致。绝对速度有波动，不能将两轮基线混用，但预取在两轮中都退化。未启用此补丁，保留显式实验入口，不把单核的局部收益包装为完整模型收益。

## 大小核协作探针

对输出头使用同一原生内核，比较四大核与四大核加四小核。测试使用固定 2:1 的大核/小核工作量分配，按 4/8/8/4 顺序测试，并逐位检查不同线程数的输出。

四大核中位数为 12783.050 us，八核为 13813.150 us；对应只读扫描为 12474.750 us 和 13561.600 us。这个固定分配方案更慢，没有加入运行时。它不能证明所有异构调度方案都无效。

## 目前确定的边界

输出头权重为 `1024 * 248320` 个 Q8_0 元素，含 scale 的体积为 270172160 字节。拆链实验中，四大核原生点积用时 12.666 ms，同缓冲区只读扫描为 12.259 ms；有效读取率分别约 21.33 和 22.04 GB/s。

这说明这个形状已接近本探针测得的扫描速度，不能把削减 SDOT 依赖链当成倍率级加速路线。它不等于测出了平台的绝对 DDR 上限，也不能外推到缓存内的小矩阵。

旧节点诊断图中，每 token 的显式矩阵权重体积估算为 802033664 字节。这是图与类型推导的估算，不是当前强对照的硬件流量计数，也没有包含全部 activation、状态和缓存流量。

## 复现

```bash
SOURCE=gui/runs/native-converter-research/llama-cpp-source
python3 tools/build_rk3588_backend.py --source "$SOURCE" \
  --patch tools/ggml-rk3588-concat.patch \
  --patch tools/ggml-rk3588-q8-gemv.patch \
  --output /path/to/new-output
```

板端的正确性与微基准命令：

```bash
LD_LIBRARY_PATH=/path/to/reference/lib taskset -c 4-7 \
  ./benchmark_q8_gemv /path/to/reference/lib/libggml-cpu.so \
  /path/to/candidate/lib/libggml-cpu.so check
LD_LIBRARY_PATH=/path/to/reference/lib taskset -c 4-7 \
  ./benchmark_q8_gemv /path/to/reference/lib/libggml-cpu.so \
  /path/to/candidate/lib/libggml-cpu.so bench
```

大小核实验使用相同库作为两个参数，改为 `taskset -c 0-7` 和 `threads` 模式。必须串行测试，且频率控制需要单独快照和恢复。

原始数据位于 `gui/runs/rk3588-backend-20261019/` 下的 `decode-q8-split4`、`decode-a76`、`decode-q8-pipeline-v2`、`decode-heterogeneous`。模块、补丁、工具源代码快照及编译命令保存在各构建的 manifest 中。`decode-q8-pipeline` 为边界条件修订前版本，`decode-q8-prefetch` 是未板测的 A76 预取构建，不作为性能结果。

最终预取构建与整模型报告在 `decode-q8-prefetch-generic`；复现该构建时，显式选择 CONCAT、预取两个补丁及 `--cpu-tune generic`。完整 logits 比较的 SHA256、维度与频率恢复状态记录在 `gui/runs/rk3588-backend-20261019/decode-logits-verification.json`。本地一次大文件传输未完成的文件已标为 `.partial`，不能当成有效 logits 文件；板端比较针对的是完整文件。

整模型两轮原始报告分别位于该目录的 `abba` 和 `abba-repeat`。汇总机器可读结果为 `gui/runs/rk3588-backend-20261019/decode-summary.json`；结束时 CPU governor 均恢复为 `ondemand`，NPU 保持 `rknpu_ondemand`，没有残留 benchmark 或 logits probe 进程，见同级 `decode-final-state.txt`。

## 下一步取舍

1. 不继续仅按 SDOT 条数或依赖链长度决定优化方向；先用单核、多核、缓存内、缓存外及完整模型对照筛选。
2. 低比特查表研究必须以同一个原生 GGUF 为对照，保留该量化类型的 scale/offset 语义；不能将 Q8 改成 Q4 的差异计作无损引擎收益。
3. 单请求 decode 的更大机会是让一次权重扫描服务多个有效 token，例如正确实现草拟、验证与纠正，并处理 recurrent state 回滚；不能用多请求总吞吐代替单请求加速，也不能未经验证就将有损 NPU 侧车称为原模型的精确验证器。
4. 当前只验证了这里列出的形状和 Qwen3.5-0.8B 语言部分，不扩大到所有 GGUF 或所有异构调度方案。

本地回归共 49 项，46 项通过、3 项因环境依赖跳过；AArch64 微基准源码通过 `-Wall -Wextra -Werror` 编译检查。上述四个构建各通过 175 组内核 oracle，不等于 700 种不同形状，也不代替完整模型验证。
