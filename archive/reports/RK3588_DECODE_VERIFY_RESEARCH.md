# RK3588 单请求 decode：多位置验证上限探针

日期：2026-10-19。复用固定 llama.cpp `23b0202a189c44a54625aadcb37a946dd1d6278d`，不增加模型加载器、GGUF 格式或独立推理运行时。本实验测量投机解码的目标模型验证成本，不把已知未来 token 的回放冒充真实生成提速。

## 测量口径

- 模型为原生 Qwen3.5-0.8B Q8_0，纯 CPU，四大核 4-7，四线程，flash attention 关闭，保留 CPU_REPACK 和既有 CONCAT 优化。
- 使用既有 64/512 token 两个 prompt。先逐 token greedy 生成 32 个后续输入，再逐个记录输入处理后的完整 248320 维 logits。忽略 EOS，以固定长度比较。
- 批宽 M=1/2/4/8。每个位置都输出完整 logits，不采用只计算最后位置输出头的 prefill 测量。
- 每次请求清空状态并重新 prefill。计时只包含后续 32 个位置的 batch 填充、`llama_decode`、同步和逐位置 greedy 扫描；模型加载、prefill、文件读写、完整误差统计不在计时内。
- 每个 M>1 分别测量无 recurrent 快照，以及 `n_rs_seq=M-1` 的版本。后者计入正常验证期间的快照写入成本，但不包含草稿模型、拒绝后纠正、随机采样或下一轮状态恢复成本。
- 每个候选与独立 M=1、无快照 context 做 ABBA 对照。首轮每个角色一次 warmup，之后一轮 ABBA；共 24 个 warmup 请求、48 个计时请求，每请求 32 个位置。
- 不使用 NPU sidecar，不更换权重量化，不加载计时 tracer，不使用逐节点同步诊断 callback。临时 CPU performance governor 有独立快照，结束恢复；NPU governor 不修改，不超频、不关闭温控。

工具为 `tools/benchmark_decode_verify.cpp` 和 `tools/summarize_decode_verify.py`。构建脚本额外生成探针，但默认性能补丁列表不变。汇总器拒绝不完整的全位置比较、缺少回滚深度、缺少/重复 ABBA 请求和 M=1 参考不稳定的报告。

## 原内核的首轮理想上限

每轮成本是 32 位置总耗时除以 32，再乘批宽 M。倍率使用同一 ABBA 对照中的 M=1 耗时，不混用旧报告的速度。

| 输入长度 | M | 无快照 ms/轮 | 无快照理想倍率 | 带快照 ms/轮 | 带快照理想倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 2 | 68.33 | 1.337 | 70.92 | 1.292 |
| 512 | 2 | 69.18 | 1.330 | 73.05 | 1.299 |
| 64 | 4 | 52.63 | 3.444 | 60.61 | 2.989 |
| 512 | 4 | 53.95 | 3.423 | 62.28 | 2.953 |
| 64 | 8 | 86.73 | 4.191 | 104.21 | 3.484 |
| 512 | 8 | 88.28 | 4.166 | 106.86 | 3.445 |

这证明当前硬件执行路径存在明显的跨位置权重复用空间，并非证明真实生成已经提升三倍。M=2 仍在 GEMV 路径，上限约 1.3 倍；M=4 开始使用 GEMM，出现明显转折。无快照结果不能直接用于要求 partial rollback 的 recurrent 投机解码。

原始报告：`gui/runs/rk3588-backend-20261019/decode-verify-oracle/summary.json`，同目录保留 `check.jsonl`、`time.jsonl`、输入 SHA256 和 governor 状态。

## 数值门槛与底层修正

原内核 M=1/2 的完整 logits 逐位一致，但 M=4/8 不一致：M=4 两个 prompt 合计 64 个位置出现 3 次 greedy 不同；M=8 出现 2 次。不能把这些路径称作原 M=1 目标分布的无数值变化验证器。

反汇编发现 Q8_0 4x4 GEMM 的 `vmlaq_f32` 在本次 GCC 16.2 构建中形成独立 FMUL 和 FADD，而 GEMV 使用显式 FMLA。增加显式可选补丁 `tools/ggml-rk3588-q8-small-m-fma.patch`：仅在该内核的 M<=8 时使用与 GEMV 对齐的显式 FMA，M>8 保留原表达式。此选择基于矩阵形状，不按模型名称特判，也不改权重或 scale。

扩展 `tools/benchmark_q8_gemv.cpp` 的 `check-gemm` 模式：

- M=4/8 共 350 组与逐 K32 标量 FMA oracle 逐位一致；原 GEMM 在同一组中的 215 组不一致。
- M=16/32 共 350 组与原 GEMM 逐位一致，检查未修改大 M 的计算语义。
- 覆盖 K32/64/96/1024/3584/8192/12288、N4/8/12/28/128、随机/极值 int8、有限 FP16 scale、正负零、输出 padding/保护区和分片调用。

这 700 组是微内核测试，不代替完整模型正确性或真实投机解码验收。全局 FMA 的中间构建 `decode-verify-fma` 仅用于研究，未板测；实际候选为有小 M 保护的 `decode-verify-fma-small-m`。

## 小 M FMA 的完整模型验证与独立计时

候选 CPU 模块 SHA256 为 `8c6995cc0c7cde42e79a5693fcb5e8e046b207f9dd07a3d8960f4cdd6abc2cc0`。板端保留原固定版本的非 CPU 动态库，只替换独立候选目录内的 CPU 模块，不覆盖强对照。

- 两个 prompt 的 M=1 参考各 32 步完整 logits，与原强对照文件逐字节一致，验证本次 64/512 token prefill 未被小 M 分支改变。
- M=4 无快照和三快照两种路径，各自在两个 prompt、32 步、每步 248320 维的全部 logits 上与原 M=1 逐位一致。此次观察到的 M=4 差异得到消除，不外推为所有 GGUF 已验证。
- M=4 对 keep=1/2/3 分别故意改变被拒绝的整个后缀，然后 partial rollback、输入正确 token 恢复一步；两个 prompt 共六种情况的完整 logits 与原 M=1 及独立逐 token replay 逐位一致。这是恢复一步的 logits 验证，不等于逐字节比较了全部内部状态。
- M=8 仍有数值和 greedy 差异，不能认为这一个 FMA 修正已经解决所有批宽；其余差异原因尚未定位，不准入。

独立计时只测 M=4，两轮 ABBA、每个角色一次 warmup，共 32 个计时请求和 8 个 warmup 请求，均为 32 个位置：

| 输入长度 | M=1 ms/token | M=4 无快照 ms/轮 | 无快照理想倍率 | M=4 三快照 ms/轮 | 带快照理想倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 45.10 | 52.38 | 3.450 | 60.72 | 2.971 |
| 512 | 45.94 | 53.90 | 3.400 | 62.26 | 2.951 |

表中 M=1 列对应三快照候选的配对对照；无快照倍率使用其自己 ABBA 中的 M=1，而非混用表中该列。所有计时请求的 greedy 比较均通过。FMA 修正主要解决数值对齐，不把其相对原 M=4 的微小计时差异宣称为新增提速。

原始报告在 `gui/runs/rk3588-backend-20261019/decode-verify-fma-small-m/summary.json`。原构建 manifest 与后续诊断/计时探针的额外 manifest 分开保存，避免把不同阶段探针源码混为同一份快照。所有正式计时均无诊断 tracer，计时后恢复 governor。

## M=8 权重块复用实验

原 Q8_0 GEMM 先遍历四输入位置面板，再遍历输出面板。M=8 有两组四位置面板，会在较长距离后重新访问同一批权重。额外可选补丁 `tools/ggml-rk3588-q8-small-m-reuse.patch` 仅在 M=8 时交换面板遍历顺序，使同一输出面板的权重尽快服务两组输入；不改变一个输出内部的 K32 累加次序，也不引入更多同时存活的浮点累加器。

此处是缩短缓存复用距离，不是 PMU 证明 DDR 流量减半。未测功耗，不把该实验称为能效提升。

组合候选 CPU SHA256 为 `e04939ebbd662cf31551989b466b3acd7a6ebd0a84651e7b415bcc1c203de507`，同时包含 CONCAT、小 M FMA 和复用补丁。两个最终候选分别通过 350 组小 M GEMM oracle、350 组大 M 原内核保持测试，以及 175 组原有 GEMV oracle。相同测试在不同候选重复运行，不能相加当成更多独立形状。

只计时 M=8，两轮 ABBA，共 32 个计时请求、8 个 warmup 请求：

| 输入长度 | M=1 ms/token | M=8 无快照 ms/轮 | 无快照理想倍率 | M=8 七快照 ms/轮 | 带快照理想倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 45.44 | 73.42 | 4.950 | 90.76 | 4.005 |
| 512 | 46.02 | 75.61 | 4.865 | 92.78 | 3.968 |

M=1 列同样对应带快照候选的配对对照；无快照倍率使用其自己的 ABBA 对照。此结果是组合候选相对逐 token 执行的理想验证倍率，不是单独复用补丁相对 FMA-only 的隔离收益实验。

M=1 参考仍与原强对照逐字节一致，但 M=8 完整 logits 及回滚恢复未通过逐位门槛，两个 prompt 合计 64 个位置仍有 2 次 greedy 不同。因此四倍只作为未通过数值准入的探索上限，不能作为原 M=1 模型的精确验证性能承诺，不能启用到默认运行时。

原始报告在 `gui/runs/rk3588-backend-20261019/decode-verify-reuse/summary.json`。最终保留 M=4 为实际草稿集成的首选；M=8 留作进一步定位数值差异后的候选。

## 如何解读接受率

把 M 定义为目标模型每轮处理的输入位置数，其中一个是已确定的上一 token，至多 M-1 个是草稿。一次验证最多产出 M 个新 token，不能再额外加一个 bonus。

仅在各位置条件接受概率都近似 alpha 的简化假设下，平均有效产出为 `L=1+alpha+...+alpha^(M-1)`，实际倍率为 `L*T1/(Tverify+Tdraft+Tcorrection)`。独立接受率是假设，不是实测。

首轮带快照的结果，在假定 alpha=0.9 时，M=4 在计入草稿前约 2.54-2.57 倍，要保住真实 2 倍，每轮剩余开销预算约 16.8-17.3 ms；M=8 相应为约 2.45-2.48 倍、24.2-25.0 ms。接受率下降或草稿过重，都可能耗尽收益。

优先选择 M=4 作为后续实际草稿集成的起点，M=8 保留为高接受率场景候选，M=2 不作为两倍加速主线。先解决数值与拒绝回滚，再接入已有 speculative 框架；不直接部署 oracle 回放，也不将多请求总吞吐当成单请求生成速度。

在通过本次数值门槛的 M=4 FMA 版本上，alpha=0.9 的假设对应草稿前约 2.54-2.55 倍，保住真实两倍的剩余预算约 16.7-16.8 ms/轮。这个预算必须覆盖草稿、接受/纠正和额外状态维护，不只是草稿网络本体。接受率不是实测，也没有测出真实投机生成倍率。

## 复现工具

```bash
python3 tools/build_rk3588_backend.py \
  --source gui/runs/native-converter-research/llama-cpp-source \
  --patch tools/ggml-rk3588-concat.patch \
  --patch tools/ggml-rk3588-q8-small-m-fma.patch \
  --output /path/to/new-build
```

板端在独立 governor 快照和 EXIT 恢复保护下运行，下列 `REFERENCE_DIR` 在 check 前必须不存在。`LIB` 指向当前选择的 CPU 后端目录：

```bash
export LD_LIBRARY_PATH="$LIB"
export LLAMA_BENCH_BACKEND_DIR="$LIB"
taskset -c 4-7 ./benchmark_decode_verify "$MODEL" "$CASES" "$REFERENCE_DIR" 32 2 1 8 check > check.jsonl 2> check.log
taskset -c 4-7 ./benchmark_decode_verify "$MODEL" "$CASES" "$REFERENCE_DIR" 32 2 1 4 time 4 > time.jsonl 2> time.log
python3 tools/summarize_decode_verify.py check.jsonl time.jsonl --output summary.json
```

最后一个可选参数指定最小批宽；例如 `MAX_WIDTH=4, MIN_WIDTH=4` 只计时 M=4，仍各测无快照和三快照，并分别与 M=1 做 ABBA。汇总器允许计时只覆盖已经完整检查过的批宽子集，不允许未经检查的批宽进入报告。

## 验收状态

- 默认补丁选择未改变，没有覆盖原部署或强对照，没有把 oracle 当成可用的生成加速器；生产 M=1 decode 没有因此获得新的倍率级收益。
- 最终本地回归 63 项：60 通过，3 项因环境依赖跳过；两个 C++ 工具通过 AArch64 `-Wall -Wextra -Werror` 编译。
- 2026-10-19 20:43:40 +08:00 最终审计：CPU governor 全部恢复 `ondemand`，NPU 为 `rknpu_ondemand`，无 benchmark/probe 进程，强对照 CPU 模块 SHA256 未变。状态记录为 `gui/runs/rk3588-backend-20261019/decode-verify-final-state.txt`。
- 下一阶段决定真实生成收益的是低成本草稿、接受率和完整接受/拒绝/纠正实现。已有硬件执行余量值得继续投入，但尚未测出真实投机生成倍率。

后续已接入真实因果草稿并单独记录实际收益，见 `RK3588_DECODE_SPECULATIVE_RESEARCH.md`。本篇中的 3-4 倍仍仅是各自数值准入状态下的 oracle 验证上限。
