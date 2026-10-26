# 完整 GGUF 文本运行入口

`rk3588-run` 直接读取 GGUF，复用固定版本 llama.cpp 的模型加载、chat template、分词、状态管理、greedy 采样和 token 解码。无需先转换成 RKNN/RKLLM，也不生成侧车文件。

默认 CPU 模式；`--backend npu` 显式开启实验 FP16 混合执行。合格预填充线性层交给 NPU，默认单 token decode 保留 CPU；`--npu-decode` 进一步卸载合格的单 token Matmul。注意力、递推状态和其他未支持的算子仍由 llama.cpp/ggml CPU 后端执行。

## 2026-10-25：片上输入复用与 MTP 官方对照

使用同一 Qwen3.5-0.8B checkpoint 中现成的 MTP 层，复用固定上游的 speculative、目标验证和状态回滚。带 MTP 的 F16 GGUF 保留逐字节一致的 320 个基础 tensor，新增 15 个 MTP tensor。目标模型仍执行完整词表的 W8A8；仅草稿输出投影使用从本次初始 prefill logits 选出的 32768 个 token，随后由完整目标模型决定最终输出。词表选择时间计入 TTFT，选择过程不读取参考输出。

原始草稿输出投影占草稿节点计时的 76.1%。精简词表并关闭草稿后端采样后，单次草稿累计时间从约 528 ms 降到 160 ms。每轮最多草拟 1 个 token；32k 词表优于本轮 8k 词表，多步草稿和 FP16 草稿均未提高持续吞吐。

活动 Matmul 新增片上输入复用：任务按 M/K/N tile 排列，同核同 M/K 的连续 N tile 复用 CBUF 输入，每段和每核首项重新加载。精度、硬件 tile 和提交次数不变，无新增开关。最终源码通过两种精度、五种来源格式的既有 ggml 探针及整模型输出核对。

同板比较原生串行、MTP 原型、未经修改的官方 RKLLM Runtime 1.3.1，三轮轮换执行顺序，共 27 次正式运行。三者使用相同输入 token ID、greedy、固定输出长度、ctx128、CPU4–7 / 4 线程及 OpenMP ACTIVE。原生与 MTP 的 ubatch 均为 64，MTP batch 为 128；NPU 缓存为 2048 MiB。各进程先完整预热并清空状态，吞吐统一按首末输出事件间的 `(输出数−1)/时间` 计算。以下为中位数：

| 输入/输出 token | 原生 token/s | MTP token/s | 官方 token/s | MTP/官方 | MTP TTFT(ms) | 官方 TTFT(ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64/8 | 21.1171 | 22.7200 | 21.9590 | 1.035× | 261.854 | 338.339 |
| 72/8 | 21.2523 | 28.5647 | 22.2490 | 1.284× | 324.436 | 579.367 |
| 64/64 | 21.3856 | 25.1147 | 22.5283 | 1.115× | 263.778 | 342.936 |

持续生成比本轮原生串行提高 17.4%，比官方提高 11.5%，TTFT 比官方缩短 23.1%。短输出收益随输入变化，64/8 提高 3.5%，72/8 提高 28.4%。早期 2 倍持续吞吐目标对应本轮官方的 45.06 token/s；2026-10-26 收尾后转向异构分工与能效探索，见 `ROADMAP.md`。单独使用活动后端的新输入复用，64/64 原生 TTFT 中位数由本轮优化前的 289.37 ms 降到 256.52 ms，吞吐为 21.39 token/s；MTP 仍在测量原型中运行。

9 次 MTP 正式运行以及各自预热的输出 token 均与原生 W8A8 参考完全一致，正式计划未命中均为 0。MTP 的 64/64 正式运行接受 21/41 个草稿 token。目标和草稿的 Matmul 均使用真实 NPU，其余算子、采样和状态管理使用 CPU；与官方 W8A8 的既有量化输出分歧仍单列。

本轮峰值 RSS 为 MTP 3.39 GiB、原生串行 3.90 GiB、官方 1.01 GiB；温度峰值均为 64.69°C。同一次板端启动，设置审计记录小核 policy0 的最小频率在测量前后由 408000 变为 1800000，其余 41 项保持一致；实验没有写入 governor、频率或温控设置。所有新板端文件均位于独立 `/tmp` 目录；默认精度和 CPU/NPU 分工保持原样。

证据入口为 `artifacts/current-npu-mtp.txt`：`mtp-performance-summary.json` 保存最终汇总；`input-reuse-final/paired/summary.json` 为三轮中位数，所在目录保存命令、环境、逐次 token 一致性检查、输出事件、NPU 计数、监测和设置快照。`paired/` 保留输入复用前的三轮对照，`qualification.log`、`followup.log`、`mixed-draft/` 和 `confidence.log` 记录词表大小、草稿长度、采样路径、草稿精度和置信度阈值的选择过程；源码与实际载荷哈希单独保存。MTP GGUF SHA256 为 `bbf693d8fac2bc1dcbcf15839d1dc7875a6cf341d1bdec2871b331647a18bc3a`。

## 2026-10-23：官方 W8A8 同板对照

使用相邻 `rknn-llm-gui` 的现有 worker 和 Toolkit 1.3.0 导出 Qwen3.5-0.8B 的 RK3588 三核 W8A8 模型，官方运行端为未经修改的 RKLLM Runtime 1.3.1。源 checkpoint 固定为 `2fc06364715b967f1860aea9cf38778875588b17`，权重、配置和索引哈希与原板端 checkpoint 一致；固定上游转换得到的 320 个基础 GGUF tensor 与现有 F16 GGUF 逐 tensor 字节一致。官方产物元数据为平台 RK3588、三核、file type 102，输出词表权重也为整数格式。转换工具仍由 GUI 仓库负责。

两端使用相同输入 token ID、固定输出长度、greedy、ctx128、CPU4–7 / 4 线程、`OMP_WAIT_POLICY=ACTIVE`。本方 batch64、2048 MiB NPU 缓存，显式启用 W8A8 和 NPU decode。每次完整负载预热、清空状态后测量，三轮交替先后顺序，共 18 次正式运行；以下为中位数，加载和预热不计入 TTFT。

| 输入/输出 token | 本方 TTFT(ms) | 官方 TTFT(ms) | 本方 decode(token/s) | 官方 decode(token/s) |
| --- | ---: | ---: | ---: | ---: |
| 64/8 | 287.896 | 339.357 | 20.5700 | 22.4681 |
| 72/8 | 363.848 | 585.992 | 20.9627 | 22.3520 |
| 64/64 | 288.501 | 340.545 | 21.1335 | 22.5412 |

本方 TTFT 缩短 15.2–37.9%，生成率为官方的 91.6–93.8%；持续生成的至少 2 倍目标为 45.08 token/s，当前尚未达到。两端各自三轮输出一致，官方预热与正式输出也一致；两种 W8A8 量化的输出在 64 输入时从第 3 个 token、72 输入时从第 5 个 token 分歧。

本方 9 次正式运行的计划未命中均为 0，prefill/decode 的 Matmul 均有原生 INT8 NPU 提交，其余算子在 CPU。64/64 的 decode 中位提交等待为 2294.58 ms，其中硬件计时 2154.36 ms；输入量化 27.69 ms、打包 2.50 ms、输出合并与缩放 79.86 ms。优化重点继续是 NPU 执行与权重读取。

本轮采样峰值 RSS 为本方 3.90 GiB、官方 1.01 GiB；两端温度峰值均为 63.77°C。测量处于同一次板端启动，42 项 governor/频率/温控设置前后一致；未修改现有部署。

证据由 `artifacts/current-official-w8a8.txt` 指向：`official-w8a8-performance-summary.json` 为汇总，`paired-campaign/` 保存完整命令、逐轮报告、监测和设置审计，`same-model-verification.json` 保存基础 tensor 一致性，`official-export-metadata.json` 与 `conversion-config.json` 保存官方格式和转换参数。官方模型 SHA256 为 `9ef34bf354613b7f28917edd1a5aa25b86e7be2393b5fcba4dfe9c8583df9315`。

## 2026-10-23：原生 W8A8 整模型结果

新增 `--npu-w8a8`：权重按输出通道对称量化，激活按输入行动态对称量化，整数范围 `[-127,127]`，最近舍入、半值远离零。NPU 执行 INT8×INT8→INT32，CPU 合并 K 部分结果并应用行/通道缩放。AArch64 使用与标量舍入一致的 NEON 量化。源 GGUF 保持不变，默认 NPU 精度仍为 FP16。

同板 Qwen3.5-0.8B text F16 GGUF、相同输入 token、CPU4–7 / 4 线程、ctx128、batch64、2048 MiB 缓存、OpenMP ACTIVE；完整负载预热后清空状态，各模式三轮交替测量，共 18 次。以下是中位数，FP16 与 W8A8 是不同计算精度：

| 输入/输出 token | 本方 FP16 TTFT(ms) | decode(token/s) | 本方 W8A8 TTFT(ms) | decode(token/s) |
| --- | ---: | ---: | ---: | ---: |
| 64/8 | 343.533 | 13.9290 | 280.517 | 21.5983 |
| 72/8 | 442.429 | 13.8447 | 349.882 | 21.3838 |
| 64/64 | 343.934 | 13.8928 | 280.165 | 21.3205 |

持续输出时，W8A8 相对本方 FP16 生成率提高 53.5%，TTFT 减少 18.5%。驻留计划从 1,844,459,520 降为 1,013,290,988 字节；该负载峰值 RSS 约 4.64→3.87 GiB。准备时间单列在 `warmup_ms`，本轮中位约 6.58 s（FP16）、7.06 s（W8A8）。两种模式均是 NPU Matmul 与其余 CPU 算子的混合执行。

三轮各自的输出 token 一致；FP16 的首位置 logits 和 64 个输出 token 与上一版 FP16 完全相同。W8A8 在 64 输入负载从第 8 个输出 token、72 输入短负载从第 5 个输出 token 与 FP16 分歧。64 输入的首位置 logits 对 CPU：最大绝对差 1.31347、平均绝对差 0.197887、余弦 0.995409，argmax 均为 99203。模型质量准入继续单独推进。

同板官方 RKLLM FP16 的持续输出参考为 14.44 token/s，短输出参考约 14.75 token/s，见后续 FP16 对照。1.53 倍指本方不同精度间的提升；同精度官方 W8A8 对照已建立，结果见前一节。

64/64 的 W8A8 decode 累计提交等待中位 2289.02 ms，其中驱动硬件计时 2162.33 ms；激活量化 26.09 ms、输入打包 2.57 ms、结果合并与缩放 77.13 ms。下一步优先优化 NPU 执行与权重读取成本。整个测量前后同一 boot、42 项 governor/频率/温控设置一致。

证据由 `artifacts/current-npu-integer.txt` 指向：`w8a8-performance-summary.json` 为汇总，`w8a8-paired-campaign.json` 为完整命令，`paired-*.json` 和 `*.metrics.json` 为逐轮报告与进程监测，`w8a8-neon-validation.jsonl` 为原生整数和两种精度各五种来源格式的数值/缓存验证。官方 SDK Matmul 仅用于忽略目录中的单核算子对照，独立后端的活动构建不依赖它。

最终源码另在 `final-validation/` 留存量化边界、原生矩阵、两种精度各五种来源格式和两次整模型复核；`validation.json` 记录 20 条命令、实际库哈希和 42 项设置审计，`final-source.sha256` 绑定源码。最终 W8A8 单次复核为 21.42 token/s，FP16 与 W8A8 的各自 token 和首位置 logits 均与上述三轮结果完全一致。现有 GUI `runs/model.rkllm` 经元数据和历史转换配置核对属于 RK3576 双核 W4A16，已排除出 RK3588 W8A8 对照，记录在 `official-candidate-metadata.json`。

复现 W8A8 持续输出：

```bash
OMP_WAIT_POLICY=ACTIVE taskset -c 4-7 ./rk3588-run \
  --model model-f16.gguf --prompt-tokens input64.tokens \
  --backend npu --npu-w8a8 --npu-decode --require-npu \
  --ctx-size 128 --batch 64 --threads 4 --npu-cache-mib 2048 \
  --predict 64 --ignore-eos --warmup --report w8a8.json
```

## 构建与部署

先按 `NPU_BACKEND.md` 构建固定上游和本项目。设置 `RK3588_GGML_SOURCE`、`RK3588_GGML_LIBRARY_DIR` 后，CMake 同时生成 `rk3588-run`、插件和探针。

```bash
mkdir -p artifacts/payload/lib
cp build/npu/rk3588-run artifacts/payload/
cp build/npu/libggml-rknpu.so artifacts/payload/lib/
cp -a artifacts/cpu-baseline/lib/*.so* artifacts/payload/lib/
cp artifacts/cpu-baseline/LLAMA_LICENSE artifacts/payload/
```

把 payload 放到板端任意独立目录，匹配的 llama/ggml 库位于可执行文件旁的 `lib/`。本次验证不改动旧部署或系统频率、温控设置。

## 使用

```bash
./rk3588-run --model /path/model.gguf \
  --prompt '请简短介绍一下你自己。' --predict 64

./rk3588-run --model /path/model.gguf \
  --prompt-file prompt.txt --backend npu --require-npu \
  --ctx-size 512 --batch 64 --threads 4 --predict 64 \
  --report run.json
```

默认应用模型内置 chat template；上游不认识该模板时明确报错，可用 `--raw` 提供已经格式化的 prompt，不会偷偷套一个其他模型的模板。没有模板的模型直接使用原始文本。生成文本流式写到 stdout，诊断与 JSON 摘要写到 stderr。

- `--backend cpu`：默认；不加载 NPU 模块，不接受隐式精度变换。
- `--backend npu`：加载独立模块，显式接受量化权重展开到 FP16、F32 激活降到 FP16。
- `--require-npu`：实际预填充/生成阶段必须有成功的硬件提交，否则退出失败；只注册设备不算成功。
- `--lib-dir DIR`：覆盖默认的 `可执行文件目录/lib`，所有库必须来自同一固定上游构建。
- `--raw`：跳过 chat template，仍复用模型自己的 tokenizer。
- `--prompt-tokens FILE`：读取空白分隔的 token ID；与两种文本输入互斥，不再应用模板或分词。
- `--ignore-eos`：基准用固定输出长度，生成恰好 `--predict` 个 token。
- `--warmup`：按当前输入和 `--predict` 完整运行一次，再清空模型状态与采样器，保留 NPU 计划后测量；准备耗时另记为 `warmup_ms`。
- `--npu-cache-mib N`：配置 NPU 计划与权重缓存预算，默认 256 MiB；本轮常驻模型对照使用 2048 MiB。
- `--npu-decode`：需要 `--backend npu`；允许合格 M=1 Matmul 执行，实际提交数由 `npu_decode_submissions` 核对。
- `--npu-w8a8`：需要 `--backend npu`；选择动态 W8A8，单 token NPU Matmul 仍需同时传 `--npu-decode`。未传该参数时 runner 显式关闭 `RK3588_NPU_W8A8`，避免环境变量改变默认精度。
- `--report FILE`：保存执行模式、逐阶段 NPU 计数与分段耗时、token ID 和文本。
- `--logits-file FILE`：保存最后一个 prompt 位置的 FP32 logits，便于与相同 token 前缀的 CPU 对照。

NPU 模式默认设置进程内 `OMP_WAIT_POLICY=ACTIVE`，让 CPU 工作线程在短 NPU 提交之间保持活跃；调用者已设置的值优先，不修改系统 governor、频率或温控。报告中的 `openmp_wait_policy` 和 `openmp_spin_count` 记录实际环境值。CPU 模式保持调用者和 OpenMP 运行库的设置；同策略对照可在命令前统一加 `OMP_WAIT_POLICY=ACTIVE`。

上下文不足时拒绝请求，不静默截断 prompt 或丢弃状态。达到 EOG 或预测长度即停止；当前是单请求、greedy 生成，不是多轮服务、采样配置平台或 OpenAI API 服务。

## 后端接入的关键点

llama.cpp 加载权重时，用一个 **零字节 dummy buffer + 512 行合成算子** 查询可用存储类型。这不是实际执行。后端现在区分：

1. 放置查询：检查权重是否能构成合法计划，不把合成 512 行误当成请求形状，也不要求 dummy buffer 已标记 WEIGHTS。
2. 实际运行：要求本模块版本化 WEIGHTS buffer、连续二维张量、F32 激活和允许的精度；按真实 M/N/K 做完整资源预检。

默认不卸载 M<32 的 Matmul，`--npu-decode` 显式解除这个行数门槛；形状、类型、精度和资源检查继续生效。CPU 可以直接读取专有 host buffer 中的标准权重布局。不支持的算子仍由 CPU 执行，不计作 NPU 提交。

量化权重使用 ggml 自己的 `to_float` 解码函数逐行展开，再转换为 FP16，直接打包进常驻计划；不创建完整矩阵的 FP16 中间副本。转换只在缓存缺失时进行，源 GGUF 不修改；计划驻留上限和本次转换暂存一起纳入配置的缓存预算（默认 256 MiB）。转换暂存由 `2×N×K + 4×K` 字节降为 `6×K` 字节；例如 `N=8192、K=4096` 时，从 64 MiB + 16 KiB 降为 24 KiB。原始 host 权重、模型映射、KV/递推状态和其他进程仍在这个预算之外。

W8A8 则将每行解码为 F32 后量化为 INT8 并直接打包，转换暂存为 `5×K` 字节；逐通道缩放随权重共享，各 M 的 INT8 激活、INT32 输出和逐行缩放独立计费。原生 INT8 K 块按 64 对齐并均衡到最多 2048，完整模型的 K3584 使用两块 K1792；CPU 合并全部 INT32 部分结果后才应用缩放。

相同生命周期、写入版本、地址、类型和 N/K 的权重，在不同 M 的执行计划间共享。创建新形状时只分配该形状的执行缓冲和命令，不再解码或打包已有权重。`resident_plan_bytes` 将共享权重只计算一次；权重写入或原 buffer 释放后，相关形状不再命中，在缓存未命中时统一清理。

`npu_quantized_submissions` 只在量化来源的 Matmul 真正完成硬件提交后增长，避免将混合量化模型中少数 F16 张量的执行冒称为量化 NPU 支持。全局计数按预填充/生成分段采样，不把模型初始化或设备探测算进去。

`precision_mode` 区分 `upstream-cpu`、`explicit-fp16-offload`、`dynamic-w8a8-offload`；`npu_w8a8_enabled` 记录模式开关，`npu_int8_submissions` 记录实际整数提交。`npu_quantized_submissions` 继续仅表示 GGUF 量化来源，两种计数各自独立。

## 分段耗时

JSON 的 `npu_profile.warmup`、`npu_profile.prefill` 和 `npu_profile.decode` 分别记录预热、输入处理与生成阶段的 NPU 相关工作。`ttft_ms` 从正式 prefill 开始计至首个输出 token；`decode_events_ms` 是首尾输出 token 的时间差，`decode_tps` 用其间的 token 间隔数除以该时长，不再用总输出数除以整个生成耗时。logits 文件在计时完成后写出。

各阶段字段：

- `weight_uploads`：新建并打包常驻权重的次数。
- `weight_reuses`：创建新 M 计划时复用已有权重的次数；同形状计划命中仍由原有 `cache_hits` 统计。
- `timing_ms`：下表各项的累计毫秒数。CPU 模式对应字段为零。

| 字段 | 计时范围 |
| --- | --- |
| `plan_create` | 计划未命中后的准备总耗时，含 LRU 淘汰、暂存申请、权重准备、执行缓冲和命令创建 |
| `weight_convert` | ggml 量化解码与 F32→FP16 权重转换 |
| `weight_pack` | 将权重写成 NPU 布局，扣除 reader 内的权重转换时间 |
| `buffer_alloc` | GEM 申请、映射与初始清零 |
| `command_build` | 按当前 M 生成命令和任务链 |
| `input_convert` | F32 激活转换为 FP16 |
| `input_pack` | FP16 激活搬入 NPU 分块布局 |
| `submit_wait` | DMA 顺序屏障、阻塞 ioctl 提交及等待完成 |
| `hardware` | 驱动返回的硬件执行时间 |
| `output_merge` | 从 NPU 部分结果缓冲读取并按 FP32 合并 K 分块 |

`plan_create` 已包含其准备子项，`hardware` 是 `submit_wait` 内部的驱动计时；两者分别用于定位冷路径和提交等待，汇总时不重复相加。共享权重的新形状增加 `weight_reuses`，不增加 `weight_uploads` 和权重转换/打包计时；同形状热命中不增加准备计时。这里保留同步执行，未增加逐节点同步探针。

## RK3588 大缓冲修正

完整模型暴露了小矩阵探针未覆盖的目标 BSP 问题：连续分配失败后，驱动的隐式 non-contiguous 回退路径没有建立与分页 mmap 一致的页数，出现 ENXIO，且失败清理触发了驱动 refcount 警告。没有因此重启、reset 或修改板端内核。

现在在检测到 IOMMU 时，数据/命令缓冲从一开始请求 NON_CONTIGUOUS，避免进入该回退分支；使用 WRITE_COMBINE 的 normal non-cacheable 用户映射，而不是会让普通 memset/非对齐访存触发 SIGBUS 的 Device 映射。任务描述符保留小块 kernel-mapped 分配。仍使用 `dmb osh` 保证 DMA 顺序，没有把 WC 当作普通 cacheable 内存，也没有跳过应有的 cache 同步契约。

## 兼容性与数值边界

- 模型架构、tokenizer、GGUF 版本和 CPU 量化支持范围受固定 llama.cpp 限制；“GGUF”后缀不等于任意模型可运行。
- NPU 当前支持 F16 权重，以及具有 ggml 解码函数的常见量化二维权重；F32 权重、批次广播、非连续矩阵、特殊精度要求、超限形状等走 CPU。
- 原始 GGUF 量化存储没有变，但 NPU 数学路径变成 FP16；不承诺与 CPU 量化内核逐位相同、greedy token 一致或精度无损。
- 全模型首位置 logits 和生成文本必须分别检查；同一答案不能证明数值等价，有限 logits 也不能替代质量评估。
- `--backend npu` 在设备/ABI 不可用时明确失败。已经发生执行错误的上下文不自动重跑；算子能力不足的 CPU 路径则在调度阶段确定。
- 当前是功能闭环，不是加速产品；默认 CPU。冷权重展开、计划打包、分块和数据搬运仍可能让 NPU 路径比 CPU 慢。

## 2026-10-23 词表矩阵常驻与重启后复测

本轮把 Qwen3.5-0.8B 的 `1024×248320` 输出词表 Matmul 纳入独立 NPU 后端。输出列上限扩大到 262144，单计划最多 4095 个任务、768 MiB；词表矩阵需要 3880 个任务和 512,258,048 字节执行资源。保持 M64/N128/K512，权重按完整 N tile 分成至多 16 MiB 的 GEM，词表权重使用 31 个分片。分片直接写入命令地址，不增加 Matmul 提交次数。开启 IOMMU 时，分配和提交统一使用地址域 2。

缓存命中先匹配形状、权重地址、类型和版本，只锁定匹配项的生命周期；未命中时再清理失效条目。权重更新仍使旧计划失效，跨 M 的权重仍共享。默认缓存保持 256 MiB，默认生成仍为 CPU；以下运行显式使用 `--npu-decode --npu-cache-mib 2048`，计算为 NPU Matmul 加其余 CPU 算子。

板端在本轮实验期间发生外部重启，旧 `/tmp` 目录被清空；重启后的官方参考明显提速，因此重新测量了本方上一版、中间候选和官方参考，再用最终分片产物运行 9 个正式请求。配置为 ROCK 5T / RK3588、RKNPU 0.9.8、Qwen3.5-0.8B 文本 F16、相同 token ID、greedy、忽略 EOG、ctx 128、batch 64、CPU 4–7、4 线程、`OMP_WAIT_POLICY=ACTIVE`。每个工作负载完整预热、清空状态后测量，表中为三轮中位数，TTFT 不含加载与预热。

| 输入 / 输出 token | 上一版 TTFT ms | 本版 TTFT ms | 官方参考 TTFT ms | 上一版 token/s | 本版 token/s | 官方参考 token/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 / 8 | 351.18 | 351.84 | 367.36 | 12.47 | 13.73 | 14.75 |
| 72 / 8 | 456.40 | 449.28 | 615.00 | 12.29 | 13.85 | 14.71 |
| 64 / 64 | 353.77 | 350.86 | 369.21 | 12.53 | 13.74 | 14.44 |

本版生成率比上一版提高 9.7–12.7%，TTFT 比本轮官方参考缩短 4.2–26.9%；生成率为参考的 93.0–95.2%。至少 2 倍生成吞吐的目标继续推进。官方端是已有重建三核 FP16 程序加未经修改的 RKLLM 1.3.1 Runtime，本轮使用默认地址域 0，无包装器。

最终 9 次正式运行均与官方参考生成相同的 token，包括持续输出 64 token。首位置 248320 个 logits 对 CPU 的最大绝对误差为 0.06877、平均绝对误差为 0.01050，argmax 均为 99203。正式测量缓存未命中、权重上传和计划创建均为 0。64 输入时，prefill 提交从 186 增为 187；8 输出的 decode 从 1302 增为 1309 次，64 输出从 11718 增为 11781 次。

64 输入的常驻计划资源从 1,332,199,424 增为 1,844,459,520 字节；最终 9 次运行 RSS 峰值约 4.68 GiB，温度峰值 62.85°C。64 输出的 decode 中位 NPU 硬件时间为 3786.97 ms、提交等待为 3928.86 ms、CPU 输出合并为 70.71 ms。主要耗时已落在 NPU 执行和权重读取，下一步优先推进原生整数 Matmul，而不是继续扩大 FP16 展开量。

本轮筛掉了三个方案：单块约 485 MiB 权重映射和 64 MiB 分片在连续实验中出现 IOVA 分配失败，最终采用 16 MiB；取消 IOVA 大小对齐的实验触发提交超时，已撤回；K1024 在持续生成时从第 17 个 token 开始分歧，当前实现保留 K512。最终分片产物在宽词表数值探针之后连续完成 9 次整模型请求。

证据目录为 `artifacts/npu-throughput-20261023-6SfgZW/`：`performance-summary.json` 汇总对比，`sharded16-campaign.json` 保存最终命令，`sharded16-*.json` 保存报告与采样，`final-official-out*.stdout` 保存本轮官方参考。`sharded16-payload.sha256` 和 `source-sharded16.sha256` 标识产物与源码，最终 4 个本地可执行文件/模块与板端哈希一致。现有 48 项 Python 回归、AArch64 构建、五种格式 ggml 数值探针、宽词表探针、共享权重生命周期和缓存失效检查通过，未增加常驻测试。本轮未写入频率、governor 或温控配置；最终与参考处于同一次启动，42 项设置前后一致。

## 2026-10-23 K512 与官方 Runtime 同策略复测（历史）

这是板端重启前的一轮测量。重启后的官方三核 FP16 参考为约 14.4–14.8 token/s；以下约 11.4–11.6 的数据保留为历史记录，不再作为当前性能目标的对照。

Qwen3.5-0.8B 文本部分 F16，在同一块 ROCK 5T 上使用相同 token ID、greedy、忽略 EOG、128 上下文、4 个 CPU 大核（4–7）、batch 64、2048 MiB NPU 缓存。两端统一 `OMP_WAIT_POLICY=ACTIVE`，均按完整请求预热并清空状态后测量，每组取 3 轮中位数。自研端使用固定上游加现有 CONCAT 补丁、M64/N128/K512，开启 `--npu-decode`；实际执行为 NPU Matmul 加其余 CPU 算子。

| 输入 / 输出 token | 自研 TTFT(ms) | RKLLM TTFT(ms) | 自研 decode(token/s) | RKLLM decode(token/s) |
| --- | ---: | ---: | ---: | ---: |
| 64 / 8 | 348.14 | 418.80 | 12.79 | 11.44 |
| 72 / 8 | 458.89 | 696.00 | 12.49 | 11.48 |
| 64 / 64 | 354.92 | 418.96 | 12.75 | 11.61 |

这组 FP16 对照中，64 输入的首 token 提前约 17%，生成率提高约 12%；持续输出 64 token 时，TTFT 缩短约 15%，生成率提高约 10%。本方两种 K 分块的 18 次正式运行与官方对应的 9 次正式运行，生成 token 全部一致。官方端仍是已有重建三核程序加未经修改的 RKLLM 1.3.1 Runtime；这些比值仅对应本轮历史参考。

复测期间，默认 IOMMU 地址域无法为官方模型分配 1,502,609,408 字节映射。实验包装器仅通过公开 `RKLLMExtendParam.base_domain_id=1` 为其选择独立地址域，未修改模型或 Runtime。两端使用同一 OpenMP 等待策略；没有使用旧默认策略数据充当新策略的官方基线。

与同样使用 ACTIVE 的 K256 成对对照，64 输入 / 8 输出的 TTFT 从 418.25 降为 348.14 ms，decode 从 12.08 提高到 12.79 token/s。每请求 NPU 任务从 122,496 减为 61,248，常驻 NPU 缓冲从 1,587,863,552 减为 1,332,199,424 字节；prefill 结果合并中位耗时从 76.50 降到 43.07 ms。K512 九次正式运行的进程 RSS 峰值约 3.73 GiB，温度峰值 64.7°C。

最终构建补测中，256 输入 / 8 输出的单次 TTFT 为 CPU 3036.65 ms、NPU 1412.79 ms，两端 token 一致；对应 decode 为 13.14 与 12.60 token/s。CPU decode 仍保留为默认选项，NPU decode 显式开启。

本轮未执行频率、governor 或温控写入。官方复测后置快照检查记录了小核 policy0 的 `scaling_min_freq` 从 1416000 到 1800000 的变化，原始检查输出保留；基准所用 CPU 4–7 和 NPU 的设置相同。最终构建验证前后，42 项设置均与原快照一致，实验目录中的 12 个文件与本地构建校验值匹配。

证据目录为 `artifacts/npu-profile-20261023-1M5yqC/`：`performance-summary.json` 汇总结果与配置审计，`paired-campaign.json` 记录成对命令，`official-active-campaign.json` 记录官方命令，原始输出、逐阶段 JSON 和频率/温度/RSS 采样分别保留。现有 48 项 Python 回归、完整 AArch64 构建、五种格式 ggml 数值探针及 M=64/65 的 K 尾块探针通过。

## 2026-10-23 首轮官方 Runtime 对照

板子为 ROCK 5T / RK3588，RKNPU 0.9.8。使用 Qwen3.5-0.8B 文本部分 F16、同一份外部 token ID、固定输出 8 token、greedy、忽略 EOG，CPU 绑定 4–7 核、4 线程、batch 64。自研后端缓存设为 2048 MiB，分别运行 3 个独立进程，每次先 prefill 和 decode 一步、清空状态再测；官方 Runtime 为一次完整生成预热后测 3 轮。表中为中位数，TTFT 不包含模型加载和预热。频率 governor 和温控保持原设置；本轮各模式温度峰值为 57–65°C。

| 执行路径 | 64 输入 TTFT(ms) | decode(token/s) | 72 输入 TTFT(ms) | decode(token/s) |
| --- | ---: | ---: | ---: | ---: |
| llama.cpp CPU | 789.99 | 12.77 | 901.77 | 12.75 |
| 自研 NPU prefill / CPU decode | 592.58 | 12.76 | 705.28 | 13.09 |
| 自研 NPU prefill / NPU decode Matmul | 597.94 | 9.57 | 760.18 | 9.41 |
| 官方 1 核 FP16 导出模型 / RKLLM 1.3.1 | 608.61 | 5.25 | 986.73 | 5.30 |
| 已有重建 3 核程序 / 官方 RKLLM 1.3.1 | 443.23 | 10.59 | 739.27 | 10.37 |

三核参考模型使用此前重建的三核程序和官方 Runtime，不是未经改动的官方三核导出文件。公开 W8A8 表属于另一种精度与工作负载，当前目标先对齐这组 FP16 三核参考。

开启 NPU decode 后，每个 64-token 请求有 186 次 NPU prefill 提交、1302 次 NPU decode 提交（7 步 × 186），正式测量无计划创建或权重上传。本仓库的三种执行路径、两种输入的全部 18 次短输入运行，输出的 8 个 token 均与官方参考一致。该模式实际包含 NPU Matmul 和其余 CPU 算子；未开启 `--npu-decode` 的生成率仍是 CPU decode。

该首轮 64-token 的 NPU 生成吞吐为三核参考的 90.3%。后续 K512 与统一等待策略复测已完成这组 FP16 性能目标，结果见前一节。默认仍保留 CPU decode，NPU decode 由 `--npu-decode` 显式开启。

优化过程按相同阶段记录：

- 256 MiB 缓存、无预热的 64-token 单次对照：TTFT 从 31.17 s 降到 2.72 s，其中 GEM 分配从 28.25 s 降到 1.21 s。主要修正是任务缓冲不再强制申请连续物理内存。
- 权重常驻后的 M32 输出合并从约 461 ms 降到约 99 ms；M64 将 64-token prefill 的任务数由 29,952 减到 14,976。
- NEON 将预热后的激活转换从约 94 ms 降到约 10 ms。准备时间仍单独写入 `warmup_ms`，本轮约 2.2–2.4 s。
- 2048 MiB 是 NPU 计划预算，不是整进程内存上限。64-token 的进程峰值 RSS 约 3.9 GiB，NPU 常驻载荷约 1.44–1.48 GiB。
- 256-token 长输入单次对照：CPU TTFT 3203 ms，NPU prefill / CPU decode 为 2345 ms，732 次 NPU 提交、732 次缓存命中，输出的 8 个 token 相同。

复现 NPU decode 对照：

```bash
taskset -c 4-7 ./rk3588-run --model model-f16.gguf \
  --prompt-tokens input64.tokens --ctx-size 128 --batch 64 --threads 4 \
  --backend npu --require-npu --npu-decode --npu-cache-mib 2048 \
  --predict 8 --ignore-eos --warmup --report npu-decode.json
```

本轮证据位于 `artifacts/npu-performance-20261023-gS7AMy/`，汇总为 `performance-summary.json`，包含命令、各轮原始 JSON、CPU/NPU 分段、RSS/温度/频率采样和源码校验值。现有 48 项 Python 回归、五种格式矩阵探针、FP16 转换逐位检查及完整 AArch64 构建通过。

## 2026-10-20 板端结果

同一份 51-token prompt，Qwen3.5-0.8B text GGUF，CPU 与混合模式各运行一次，使用相同模板、greedy 采样、上下文和 batch。每种混合模式都有 **183 次真实 NPU prefill 提交、29952 个硬件任务**，decode 提交数均为 0；三个量化版本的量化来源提交计数也均为 183。

| GGUF | 本例 greedy 输出与 CPU | 最后 prompt logits 相对 L2 差异 | CPU / 混合 prefill 冒烟耗时 |
| --- | --- | --- | --- |
| F16 | 11 token 相同，均 EOG | 1.50% | 0.671 / 35.009 秒 |
| Q8_0 | 11 token 相同，均 EOG | 3.40% | 0.372 / 8.103 秒 |
| Q4_0 | 11 token 相同，均 EOG | 8.42% | 0.336 / 5.849 秒 |
| Q4_K_M | 不同，混合模式进入较长思考，256 token 达长度上限 | 9.11% | 0.496 / 6.037 秒 |

前三种本例均回答了法国首都是巴黎。四种最后 prompt logits 的 argmax 相同，但 Q4_K_M 后续生成已经分歧，不能标记为 greedy 一致或完成答案的质量验收。所有格式都完成了预填充与后续生成执行，未出现无穷/NaN logits。

这些不是控频 ABBA，计时也不能外推到其他输入；但足以说明**当前冷 NPU 路径没有性能优势，必须保持显式实验开关和默认 CPU**。没有把相同答案写成“精度无损”，也没有把成功运行写成“已加速”。

数值比较使用同一个 token 前缀、保存的 FP32 logits 文件与完整 token ID，不比较已经分歧的后续位置。相对 L2 是误差向量范数除以 CPU logits 范数，不是模型准确率指标。当前不把观察到的差异直接归因于任何单个算子或认定哪种路径更准确。

矩阵探针分别验证了 F16、Q8_0、Q4_0、Q4_K、Q6_K：以“ggml 解码权重 → FP16、相同 FP16 激活、CPU FP32 参考”为基准，每种执行四次并在中途更新权重，检查缓存命中与失效。五种最大绝对误差均不超过 5.01e-6。该参考用于区分展开/硬件计算与整模型数值模式差异，不冒充 CPU 原始量化内核。

另用单 token 原始 prompt 验证调度回退：NPU 模式正常生成，但报告 `execution=cpu`，所有 NPU 提交/任务计数为零；相同输入增加 `--require-npu` 后以状态码 1 明确拒绝，不把纯 CPU 执行伪装成 NPU 工作。已有 Python 回归 48 项全部通过。证据文件保存在忽略的 `artifacts/gguf-bringup-20261020-*` 目录。
