# 独立 RKNPU 后端

## 已实现

- `src/rknpu/`：不链接 RKNN/RKLLM 用户态库的 C++17 运行时，按 DRM 驱动名探测设备。
- 使用现有 RK3588 BSP 的 RKNPU 0.9.8 DRM ABI，不重写内核驱动。
- GEM 申请、mmap、RAII 释放、缓存同步、32 位 DMA 范围检查、阻塞提交、超时和失败上下文禁用。
- 自行编码寄存器，常驻权重、激活、部分结果、命令和任务缓冲；执行期间不重新分配。
- M/N/K 分块、尾块补零、独立输出区；一个 Matmul 的任务链用一次 SUBMIT 完成。
- FP16×FP16→FP32 和原生有符号 INT8×INT8→INT32，共用设备、权重分片和提交实现。
- 核掩码 `1/3/7`，按任务数自动缩减核数。每核独立命令链，分别结束，一次 ioctl 等待所有核。
- `src/ggml-rknpu.cpp`：可选 ggml 动态模块、host buffer、精度/形状能力判断、默认 256 MiB 且可配置的 LRU 计划缓存。

已接通完整 GGUF 文本运行、常见量化权重的 FP16 展开卸载和显式动态 W8A8 模式，见 `GGUF_RUNTIME.md`。当前使用同步提交，模型质量和同精度官方性能对照分别记录。

FP16 硬件分块为 M64/N128/K512。K 从 256 扩到 512，输入通道、DMA 步长、权重大小、数据条目数和片上数据 bank 配置同步调整；同一模型的任务和 K 部分结果数量减半。INT8 使用 M64/N128、按 K 均衡的 64 对齐分块，每块最多 2048；例如 K3584 分为两块 K1792，减少补零。IOMMU 开启时，任务描述符采用非连续物理页、可缓存的用户态/内核映射。激活、权重与命令保持 write-combine 映射；部分结果采用可缓存映射，提交前 TO_DEVICE、完成后 FROM_DEVICE，再由 CPU 合并 K 分块。

输出列上限现为 262144，支持 Qwen3.5-0.8B 的 `1024×248320` FP16 输出词表矩阵。它需要约 488.5 MiB GEM、3880 个任务，在 2048 MiB 缓存和 `--npu-decode` 下常驻 NPU；默认 256 MiB 缓存仍按预算选择 CPU。权重按完整 N tile 分成至多 16 MiB 的 GEM，输出词表使用 31 个权重缓冲；命令直接引用对应分片，不要求一次申请约 485 MiB 的连续 IOVA。开启 IOMMU 时，分配与提交统一使用地址域 2，与默认地址域的长驻映射分开；关闭 IOMMU 时仍使用域 0。

FP32→FP16 的 AArch64 转换使用 NEON，尾部和含 NaN 的四元素组仍调用 ggml；量化格式解码继续使用 ggml 的 `to_float`。本轮 1,048,579 个 FP32 位模式与固定上游转换逐位对照通过。

## 运算与资源契约

公共接口在 `include/rk3588/rknpu.hpp`：

```cpp
rk3588::npu::Device device;
rk3588::npu::Matmul plan(device, rows, columns, inner, weights_nk, 7);
plan.run(input_mk, output_mn);
```

`weights_nk` 与 `input_mk` 是行优先的 IEEE FP16 位模式，`output_mn` 是行优先 FP32。权重在构造时复制，调用方随后可以释放原权重。计划保留设备生命周期，多计划共享同一 Device 时串行执行。一次运行失败后，该 Device 上不再接受执行，也不会自动 reset 或隐式 CPU 重算。

INT8 构造重载接受 `const int8_t *` 权重，`run(const int8_t *, int32_t *)` 输出整数；逐行权重入口为 `Matmul::Int8WeightRowReader`。`Matmul::requirements(rows, columns, inner, Matmul::Type::int8)` 使用同一整数分块和资源预算。共享权重句柄保留精度，调用时的输入类型须与之匹配。

构造函数也接受 `Matmul::WeightRowReader`，按列索引 `0..columns-1` 依次读取权重矩阵的行，每次返回 `inner` 个 FP16 位模式。返回的数据有效期到下一次回调，构造完成后不再调用或保存 reader。ggml 量化路径据此逐行解码并直接打包到常驻 GEM，只保留一行 F32 和一行 FP16 转换暂存。

`plan.packed_weights()` 返回只读的常驻权重句柄。用 `Matmul(plan.packed_weights(), other_rows, 7)` 创建其他 M 的执行计划，复用同一 GEM 权重，独立申请激活、部分结果、命令和任务缓冲。句柄保留设备生命周期；原计划释放后，新计划继续使用共享权重。`Matmul::requirements` 返回的 `weight_bytes` 是 `resident_bytes` 中的权重部分。

FP16 tile 为 `M≤64, N=128, K=512`，权重布局为 `[N/16][K/32][16][32]`，CPU 按 FP32 合并 K 部分结果。INT8 权重布局为 `[N/32][K块/32][32][32]`，CPU 先合并 INT32 部分结果，再由 ggml 层应用缩放。原生整数探针以全范围有符号 INT8 操作数逐元素核对 CPU 整数结果；FP16 以相同 FP16 操作数的 CPU FP32 参考核对。

M/K 限定 `1..65536`，N 限定 `1..262144`；最多 4095 个硬件任务、每计划最多 768 MiB GEM 缓冲，超限在申请前拒绝。4095 与目标 RK3588 驱动的单核提交任务上限一致。`Matmul::requirements` 提供不访问设备的同源资源预检。这个预算不包含模型原始权重、KV、其他进程和其他独立 Device 的申请。

输入、权重和命令 GEM 使用 WRITE_COMBINE 的 normal non-cacheable 用户映射，部分结果使用 CACHEABLE 并在提交前后定向同步；有 IOMMU 时显式 NON_CONTIGUOUS。小块任务数组保留 kernel-mapped 分配。AArch64 用 `dmb osh` 处理 DMA 顺序，不对未设置 CACHEABLE 的对象调用 MEM_SYNC。映射修正的背景见 `GGUF_RUNTIME.md`。

三核 UAPI 的任务槽不是 `0/1/2`，而是 `2/3/4`；单/双核使用 `0/1`。该映射来自目标驱动，不能以通用数组索引替代。

## 构建

纯运行时不依赖 llama.cpp，见根 README。ggml 插件限定已经使用的上游提交：

```text
23b0202a189c44a54625aadcb37a946dd1d6278d
```

先使用现有 CPU 构建器产生独立的固定源码归档和匹配动态库，不读取第三方 checkout 中未提交的实验修改：

```bash
python3 tools/build_rk3588_backend.py \
  --source third_party/llama.cpp --output artifacts/cpu-baseline --baseline

cmake -S . -B build/npu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DRK3588_GGML_SOURCE="$PWD/artifacts/cpu-baseline/source" \
  -DRK3588_GGML_LIBRARY_DIR="$PWD/artifacts/cpu-baseline/lib"
cmake --build build/npu -j4
```

部署布局：

```text
payload/probe_rknpu
payload/probe_ggml_rknpu
payload/lib/libggml-rknpu.so
payload/lib/libggml-cpu.so
payload/lib/libggml-base.so*
payload/lib/libggml.so*
```

复制 CPU 构建的匹配 `libggml*.so*` 到 `payload/lib/`，不要混用其他版本。板端执行：

```bash
payload/probe_rknpu --info
payload/probe_rknpu
payload/probe_rknpu 33 129 513 3 7
payload/probe_rknpu --int8
RK3588_NPU_FP16=1 LD_LIBRARY_PATH=payload/lib \
  payload/probe_ggml_rknpu payload/lib
RK3588_NPU_W8A8=1 LD_LIBRARY_PATH=payload/lib \
  payload/probe_ggml_rknpu payload/lib q8_0
```

ggml 默认不会自动发现这个新后端名。调用方必须显式 `ggml_backend_load(".../libggml-rknpu.so")`，再使用设备/调度接口；这不修改已有 CPU 基准协议。

## ggml 精度与缓存

- `RK3588_NPU_FP16=1` 或 `RK3588_NPU_W8A8=1` 时注册设备。后者优先选择 W8A8；runner 用 `--npu-w8a8` 显式设定，未传该参数时清除外部环境对精度选择的影响。
- 支持连续二维 F16 或具有 ggml 解码函数的量化权重、F32 激活、F32 输出的 MUL_MAT，以及 view/reshape 元数据操作。FP16 模式逐行展开并打包；W8A8 模式逐行解码后重新量化，源 GGUF 保持原样。
- W8A8 使用逐输出通道的对称权重缩放、逐输入行的动态对称激活缩放，整数范围 `[-127,127]`，最近舍入且半值远离零。缩放计算用双精度，AArch64 NEON 与标量舍入一致；零行输出零，极小非零行保留最小浮点缩放，非有限操作数返回错误。
- F32 权重、批次广播、非连续矩阵和特殊 hint 不参与卸载。W8A8 仅接受默认精度 hint，显式 F16/F32 要求交给 CPU；FP16 模式继续接受允许降至 F16 的输入要求。
- 权重必须放入本模块 host buffer，并标记 `GGML_BACKEND_BUFFER_USAGE_WEIGHTS`。不接管已有 CPU buffer 的权重，不假装已经实现通用 mmap 导入。
- 用 ggml tensor set/memset/clear/reset 更新权重会递增 buffer 版本，旧计划失效；释放 buffer 后 weak lifetime 标记失效。禁止绕过这些接口直接修改已缓存权重的 `tensor->data`。计算生成的动态权重不应标记为 WEIGHTS。
- 权重缓存键包含 buffer 生命周期、版本、源地址、类型和 N/K；不同 M 共享打包权重及 W8A8 通道缩放。预算按唯一权重与缩放、各形状执行缓冲及转换暂存计费；W8A8 的 INT8 激活、INT32 输出和逐行缩放也计入。ggml 原始 host buffer 另计。LRU 淘汰某个形状保留其他形状仍在使用的权重，写入版本变化使相关形状全部失效。
- 热路径先按形状、地址、类型和版本定位，再核对命中项的生命周期；缓存未命中时统一清除失效条目。命中不再扫描并锁定所有弱引用，已失效的权重不会被命中。
- ggml 默认执行门槛为 `M≥32`，加载器的零缓冲能力查询单独处理。`RK3588_NPU_DECODE=1` 允许 M=1；2026-10-23 已取得 F16 整模型 NPU decode 提交、token 和性能证据，见 `GGUF_RUNTIME.md`。
- 不支持的算子留给 ggml CPU 调度；提交或数值前提失败则返回图执行错误，不在未知状态下静默回退。

## 缓存与耗时探针

`probe_ggml_rknpu` 交替运行 M=33/65 的六轮混合图，第 4 轮更新权重。探针核对数值、6 次提交、按 `Matmul::requirements` 计算的任务数、2 次同形状命中、4 次计划创建、2 次权重上传和 2 次跨形状权重复用，并按唯一权重验证驻留字节数。FP16/W8A8 两种模式、F16/Q8_0/Q4_0/Q4_K/Q6_K 五种来源格式共用这一流程；W8A8 参考为相同量化操作数的 CPU 整数计算加缩放。

独立加载插件时，`RK3588_NPU_CACHE_MIB` 配置缓存容量（默认 256，范围 1..16384 MiB），`RK3588_NPU_DECODE=1` 开启 M<32 的 Matmul。`rk3588-run` 分别用 `--npu-cache-mib` 和 `--npu-decode` 设置它们；单计划上限为 768 MiB / 4095 任务，实际还受总缓存预算限制。

原有 `rk3588_npu_stats` 接口保持不变；新增 `rk3588_npu_get_profile` 和 `rk3588_npu_global_profile` 返回累计次数和纳秒计时。`rk3588-run` 将它们按 warmup/prefill/decode 分段输出，字段含义见 `GGUF_RUNTIME.md`。提交等待计时包含输出缓冲的提交前同步，输出合并计时包含完成后的缓存失效。

2026-10-23 的整数验证与三轮整模型结果见 `GGUF_RUNTIME.md`。本地忽略目录中的官方 RKNN SDK 2.3.2 Matmul 仅作数值与单核计时 oracle；SDK 的整数核掩码 7 返回错误，因此同核对照统一使用掩码 1，独立三核结果另列。SDK 的 INT4 类型返回不支持，仅记录该 SDK 行为；活动后端不链接或分发该库。

同日已完成官方 RK3588 三核 W8A8 整模型成对对照，模型由相邻 GUI 的现有 worker 导出，运行端使用未经修改的 RKLLM Runtime 1.3.1。64 输入 / 64 输出的三轮中位数：本方 21.13 token/s、TTFT 288.50 ms；官方 22.54 token/s、340.55 ms。基础模型 tensor 字节已核对，输入 token 相同，两种 W8A8 量化从第 3 个输出 token 分歧。数据和 42 项设置审计由 `artifacts/current-official-w8a8.txt` 指向；独立后端不依赖官方转换器或用户态库。

后续 K4096 原型将大 K 的 M tile 缩至 32，原生矩阵与整模型 token/logits 复核通过；单次持续生成 21.51 token/s，对应 K2048 复核为 21.42 token/s。收益不足 0.5%，当前保留更简单的 K2048 实现，原型和原始报告留在忽略目录。直接使用 M64/K3584 的 bank `0x88`、`0x77` 均出现整数数值差异，未进入活动源码。

2026-10-25 的 MTP 词表精简原型在单步草稿期间，仅将 `result_output` 的 NPU Matmul 缩为 32768 个输出通道；目标验证继续使用 248320 个通道。草稿词表来自初始 prefill logits，选择耗时计入 TTFT。叠加输入复用后，三轮 64/64 中位吞吐为 25.11 token/s，官方为 22.53 token/s，所有预热/正式输出均与原生 W8A8 一致。该原型、不同草稿精度和长度的结果位于 `artifacts/current-npu-mtp.txt` 指向的忽略目录，详细测量及设置变化见 `GGUF_RUNTIME.md`；活动后端保持 M64/N128/K2048 的 INT8 实现。

## 2026-10-25：片上输入复用

活动 Matmul 的任务顺序改为 M tile → K tile → N tile。相同 NPU 核、相同 M/K 输入的连续 N tile 使用 `CBUF_CON0.DATA_REUSE`（bit 12）；每个 M/K 段和每核任务链的第一项重新加载输入。权重地址、输出部分和 CPU 的 K 归并次序保持原样，硬件 tile、精度和提交次数不变，无新增配置参数。

最终源码通过单/双/三核 INT8 整数参考、尾块与重复输入、FP16 矩阵参考，以及两种执行精度 × 五种来源格式的既有 ggml 混合图探针。F16 GGUF 的 FP16 和 W8A8 各 64 个输出均与对应旧版一致。临时开关原型的同板对照为 TTFT 293.01→259.19 ms，decode 20.87→21.04 token/s；本次改动主要缩短 prefill，最终三轮数据保存于 `artifacts/current-npu-mtp.txt` 指向的 `input-reuse-final/paired/`。

## 2026-10-25：固定权重的小批量对照

按同一 Qwen3.5-0.8B 的 9 类目标矩阵形状，使用确定性 INT8 输入和权重，M=1/2/4/8 共用同一份已打包权重。各形状的 N/K 分块、任务数和核划分保持不变；每项预热 3 次，正式重复 21 次，三轮轮换 M 的执行顺序。逐行抽样输出与 CPU INT32 参考完全一致。

按每次目标前向的 187 个矩阵、5288 个任务加权，各轮求和后取中位数，M=1/2/4/8 的硬件时间估计分别为 32.320/32.886/33.284/33.877 ms。有效乘加量增长 8 倍，时间仅增长 4.8%。这是矩阵集合的估计，不是整模型批处理吞吐；不包含 CPU 算子、采样或 MTP 接受率，也不保留模型执行顺序。

补充对照固定 N=4096、32 个任务和三核，K=256/512/1024/2048 对应 1/2/4/8 MiB 打包权重；M=1 的硬件时间为 58.334/129.210/189.295/322.880 μs。K 同时改变权重流量和算术量，不能据此单独计算 DDR 带宽。两组结果支持优先关注低 M 下的权重访问、任务/流水线固定成本与阵列利用率，不能给出 DDR 与乘加各自的时间百分比。

板端只读查询数据写入、数据读取、权重读取及总读写量，四项均成功返回但保留非零哨兵，符合当前 RK3588 驱动未接通该计数配置的实现。两组实验同一次启动、42 项设置均无变化，监测 NPU 频率均为 1 GHz；活动执行源码和部署未修改。完整原始数据、控制组和汇总由 `artifacts/current-npu-row-sweep.txt` 指向。

## 2026-10-25：多会话合批吞吐模拟

Qwen3.5-0.8B F16 GGUF，多会话分别预填充相同的 64-token 输入，独立保存 KV/循环状态，不共享前缀。每轮 decode 将各会话的一个待处理 token 合为一批，调用真实模型并分别 greedy 采样。CPU4–7/4 线程，每会话 ctx256，batch/ubatch128，NPU 缓存 2048 MiB；每项完整预热一轮，再正式测量 32 次 decode。以下是一次并发扫描的实测值，合计 TPS 包含采样、不含加载及 prefill。

| 独立会话数 | 合计 token/s | 每会话 token/s | 每批耗时 ms |
| --- | ---: | ---: | ---: |
| 1 | 21.24 | 21.24 | 47.09 |
| 2 | 32.89 | 16.44 | 60.82 |
| 4 | 46.73 | 11.68 | 85.59 |
| 8 | 60.13 | 7.52 | 133.05 |
| 16 | 70.04 | 4.38 | 228.43 |
| 32 | 76.27 | 2.38 | 419.54 |
| 64 | 79.26 | 1.24 | 807.43 |
| 128 | 80.67 | 0.63 | 1586.77 |

当前整条流水线约在 80–83 合计 token/s 附近饱和：64→128 路仅增加 1.8%。8–128 路的批耗时拟合为 `33.82 + 12.12 × 会话数` ms，外推收敛约 82.5 token/s。128 路时，每批 NPU 硬件时间 99.73 ms，其余工作 1487.04 ms；假设两者完全重叠、各自耗时不变，折算为 86.1 token/s。这是重叠时间模型，未实现异步流水线。

128 路时，NPU 硬件时间占总墙钟的 6.28%，输入转换/打包/输出归并占 11.80%，采样占 5.80%，CPU 算子、调度及其他拷贝的剩余部分占 75.32%。逐节点诊断的 CPU 大项为 `GATED_DELTA_NET`、`GET_ROWS`、`CPY`、`MUL_MAT` 和 `CONCAT`。硬件时间仍包含 NPU 内部读写及计算；这些占比没有把 DDR 与乘加拆开。

另用上述 9 类形状、187 个矩阵做固定权重的 INT8 基元扫描，每项三轮、每轮 21 次，执行前后抽样与 CPU INT32 参考完全一致：

| 批行数 M | 加权 NPU 硬件时间 ms | 矩阵段折算合计 token/s |
| --- | ---: | ---: |
| 16 | 38.088 | 420.1 |
| 32 | 42.217 | 758.0 |
| 64 | 56.981 | 1123.2 |
| 128 | 105.004 | 1219.0 |

矩阵段约 1100–1200 的吞吐量级与整模型实测约 81 分开记录；前者不含 CPU 模型算子、采样、后端边界转换/拷贝。M128 使用两个 M64 tile，任务数与名义权重读取量均翻倍，并未再获得两倍权重复用。该扫描说明合批能摊薄权重访问及提交成本，当前瓶颈已转到矩阵段以外。

多会话还暴露了 18 个 `linear_attn_out` 投影回退 CPU：权重形状 `[2048,1024,1,1]`，8 路时输出为 `[1024,1,8,1]`，不满足当前 NPU 模块的连续二维矩阵条件。每步 NPU Matmul 因而从单会话的 187 次降至 169 次。这些投影沿用来源 F16 路径；本次多会话输出在第 14 个 token 起与单会话 W8A8 参考不同，同批同输入会话之间输出一致。以上吞吐是 CPU+NPU 混合执行，不是全部算子 NPU 执行，也不计为单会话性能目标达成。

活动源码及部署保持不变，实验位于新建 `/tmp` 目录。监测 NPU 频率均为 1 GHz，最高温度 64.692°C，128 路峰值 RSS 7.325 GiB。42 项设置快照记录到 smoke/1–64 路扫描期间 `policy0/scaling_min_freq` 从 408 MHz 变为 1.8 GHz，128 路及矩阵扫描前后设置一致；实验命令未写频率、governor 或温控设置。原始命令、token、诊断、传感器记录、独立工具源码及哈希由 `artifacts/current-npu-multistream.txt` 指向。

## 2026-10-20 早期 Matmul 板端证据

RK3588 / RKNPU 0.9.8 / vendor 6.1.115，无频率或温控改动，临时目录独立部署。

- 7 组形状、每组 3 次输入变化，共 21 次真实 Matmul 提交，单/双/三核均覆盖。
- 形状覆盖 `1×1×1`、`2×3×2`、`1×128×256`、`7×137×263`、`33×129×513`、`32×256×1024`、`1×128×257`，顺序为 M/N/K。
- 上述探针相同 FP16 操作数的 CPU FP32 参考比较，最大绝对误差为 0；不是所有浮点值均逐位一致的证明。
- ggml `MUL_MAT(NPU) → ADD(CPU)` 混合图 4 轮成功，32 个硬件任务，4 次提交、2 次缓存命中、2 次创建。中途修改权重验证失效重建；参考使用相同的 FP16 化激活。
- 混合图最大绝对误差为 0；确认显式 F32 输入精度的操作被拒绝。
- 48 个原有 Python 回归通过，没有新增大型测试框架。

以上记录早期最小算子的冒烟证据，不是 TTFT/decode 性能结论。后续 WC/IOMMU 修正、量化矩阵探针和完整 GGUF 执行结果见 `GGUF_RUNTIME.md`，仍不代表任意 GGUF 兼容性。

## 参考来源与实现边界

运行时、缓冲管理、打包、分块、缓存、ggml 桥接由本仓库实现；未把外部实验实现复制进活动源码。硬件字段和 ABI 参考：

1. Rockchip 发布的 `rknpu_driver_0.9.8_20241009.tar.bz2` 内 `drivers/rknpu/include/rknpu_ioctl.h`、`rknpu_gem.c`、`rknpu_job.c`。本地 UAPI 布局用 size/offset 断言约束，没有分发该驱动源码。
2. Mesa rocket 寄存器描述，只用于核对字段和编码事实；未分发 XML 或其源码实现。
3. allbilly/rk3588 的公开 GEMM 实验，用于交叉核对命令尾、FP16 布局和硬件行为；未找到文件独立许可，因此不复制其代码。

本次参考快照（非活动依赖）：

```text
https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/gallium/drivers/rocket/registers.xml
sha256 38147bfc90a450cb6dd40f02e9a314f3ea4c8715321a86571c2bd90e61a555d8

https://raw.githubusercontent.com/allbilly/rk3588/main/examples/gemm.py
sha256 df0f4b98a1fa265b549ae0be682de1b68b9e23bb8cc8cd110a06e2f4b19e6fe6

rknpu_ioctl.h (official driver archive)
sha256 fa6455fb13141d1a3a3050b659855837237a92fa043a3091a020ca90f8f5017a
```

llama.cpp/ggml 的许可仍随其构建源码和库适用；本模块实现的是其公开/内部后端接口，不复制其模型实现。
