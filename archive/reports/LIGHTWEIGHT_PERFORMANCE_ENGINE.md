# MiniRK：轻量级、性能优先的 RK3588 LLM 引擎（设计草案）

> 一句话：不再包装官方 Runtime，用 1–2 万行 C++17 做一个 **“预填充上 NPU、解码上 CPU、投机解码跨两者”** 的混合引擎。先只做单模型、单请求、固定上下文，目标是把 Qwen3.5-0.8B 的解码推到 30–40 token/s、64 token TTFT 压到 200 ms 以内。

状态：历史草案 v0.1，不作为当前实施方案。2026-10-19 起改为 **复用 llama.cpp 模型层，在 ggml CPU / 开放 NPU 后端做底层优化**，不另写 GGUF 加载器、tokenizer、采样器、KV/session 或专用模型引擎。实施与实测见 [RK3588 GGUF 后端优化](RK3588_GGUF_ACCELERATION.md)。本文的架构设想与目标数字不能当作已实现能力或收益。

基线更正：Q4_0 CPU 已有约 30.24 token/s 的实测，不能把“支持 Q4、达到 30 token/s”计作新引擎收益；历史 512-token Q8 CPU / 开放混合 TTFT 约为 3404 / 2091 ms，约 6.9 s 对应的是 1024-token CPU 输入。W4A4 不等于 W4A16；下面 W4A16 相关内容仍是待实现、待质量验证的设想。

---

## 0. 结论先行

1. **单一后端不可能最优。** 预填充是算力利用率问题，解码是内存带宽问题；官方 Runtime 用同一套 NPU 路径覆盖两者，正好留下了架构空间。
2. **性能优势来自“分相 + 分引擎 + 常驻 + 融合 + 调度 + 自调优”**，而不是把 NPU 核数从 1 调到 3。
3. **最大的单点杠杆是投机解码**：把解码的 M=1 变成 M=K 的验证，权重只读一遍就服务多个 token，直接绕开带宽瓶颈。
4. **第一版不追求通用。** 只支持 Qwen3.5-0.8B / Qwen2.5 类 dense 模型、单请求、纯文本、贪心或简单采样；先证明性能，再扩功能。

---

## 1. 为什么可以更快：平台 roofline

### 1.1 解码是带宽/延迟瓶颈

Qwen3.5-0.8B 实测与反推：

| 路径 | 权重体积 | 实测解码 | 反推权重带宽 |
| --- | ---: | ---: | ---: |
| 官方 FP16 1 核 | 1.52 GB | 6.5 token/s | ~9.9 GB/s |
| 官方 FP16 3 核 | 1.52 GB | 14.4 token/s | ~21.9 GB/s |
| 开放 Q8 CPU 解码 | 0.78 GB | 21.2 token/s | ~16.4 GB/s |
| 开放 Q8 chain-three | 0.78 GB | 21.2 token/s | ~16.4 GB/s |

解码每 token 的计算量约 1.6 GFLOP，但需要把大部分权重从 LPDDR 搬一遍。按 6 TOPS INT8 粗算，计算只需约 0.27 ms；实测 47 ms/token，**差了两个数量级**。结论：解码优化的是“每 token 搬多少字节 + 有效带宽”，不是 NPU 算力。

### 1.2 预填充是算力利用率问题

64 token 预填充约 `2 × 0.8B × 64 ≈ 102 GFLOP`。按 6 TOPS INT8 理论约 17 ms，但实测：

| 路径 | 64 token TTFT |
| --- | ---: |
| 官方 FP16 1 核 | 486 ms |
| 官方 FP16 3 核 | 373 ms |
| 开放 Q8 单路 | 466 ms |
| 开放 Q8 chain-three | 288 ms |

即使最好的 288 ms，也只有约 **6%** 的算力利用率。小 M、任务切分、提交开销、权重/激活搬运、缺少融合、双缓冲不足，都是可优化项。预填充有 2–4× 的 TTFT 空间。

### 1.3 M=1 不要盲目上 NPU

已有单算子数据：

| 形状 | 四核 NEON | 单核 NPU 常驻 |
| --- | ---: | ---: |
| QKV M=1 | 0.731 ms | 1.536 ms |
| QKV M=16 | 4.071 ms | 1.670 ms |
| QKV M=128 | 14.847 ms | 3.408 ms |

M=1 时 CPU 更快，M≥16 时 NPU 才明显赢。**按形状路由，而不是按“NPU 一定更快”的信仰路由。**

### 1.4 结论

- 预填充：NPU 3 核、W8A8/W4A16、大 M、融合、双缓冲、减少 submit。
- 解码：CPU 4×A76、Q4/Q8、融合、量化 KV；只有 W4A16/3 核实测赢过 CPU 时才上 NPU。
- 投机解码：把 decode 的 M 从 1 抬到 K，让“带宽问题”变成“算力问题”。

---

## 2. 调研：别人怎么做的，我们借什么

| 项目 | 关键思想 | 可借用 | 不照搬 |
| --- | --- | --- | --- |
| [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) | 无依赖 C/C++、GGUF、1.5–8 bit 量化、CPU+GPU 混合、后端抽象 | GGUF 格式、量化块格式、CPU kernel 经验、单二进制思路 | 通用图/后端调度偏重；RK3588 NPU 不是它的第一目标 |
| [MLC-LLM](https://github.com/mlc-ai/mlc-llm) | TVM 编译、按目标生成高性能 kernel、量化 | 编译期特化、形状常量传播、调度模板 | 依赖 TVM 工具链，重量级 |
| [ExecuTorch](https://github.com/pytorch/executorch) | PyTorch 导出、delegate 分区、选择性构建 | 图分区/后端 delegate 的接口设计、可裁剪 runtime | 需要 PyTorch 导出链，不适合“轻量手写引擎” |
| [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) | 激活局部性、hot/cold 神经元、CPU/GPU 混合 | “热权重驻留、冷权重按需”的分层思想 | 依赖激活稀疏；dense Qwen 上收益不确定 |
| [iwagumi](https://github.com/fukumori/iwagumi) | 直接驱动 RK3588 NPU、FP16/W8A8/W4A4、常驻缓存、M=1 回退 CPU | 开放 NPU matmul、resident cache、质量门控 | 它只是 matmul 后端，不是完整引擎 |
| [RKNN-LLM](https://github.com/airockchip/rknn-llm) | 官方 `.rkllm`、Runtime、多核 N 拆分 | 模型格式/基准方法/多核拆分规则 | 闭源 Runtime 和编译器，调度不可改 |
| [MNN](https://github.com/alibaba/MNN) / [ncnn](https://github.com/Tencent/ncnn) | 移动端 CPU/GPU 推理、汇编 kernel、量化 | A76 NEON/汇编、内存规划、移动端工程化 | 面向 CNN/通用算子，LLM 调度不是重点 |
| [llama2.c](https://github.com/karpathy/llama2.c) / [tinygrad](https://github.com/tinygrad/tinygrad) | 极简实现、单文件/小核心 | “小到能读懂”的工程哲学、教学价值 | 性能不是它们的强项 |
| [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) | 生成式循环、多后端、连续解码 | 生成循环/采样接口、continuous decoding 设计 | 依赖 ONNX Runtime，偏重 |
| [TVM](https://github.com/apache/tvm) | 图编译、autoTVM/Ansor | 编译期调度搜索、成本模型 | 工具链太重 |

论文与规范：

- Speculative Decoding：[Leviathan et al., 2022](https://arxiv.org/abs/2211.17192)、[Chen et al., 2023](https://arxiv.org/abs/2302.01318)。核心：小模型提议、大模型并行验证，输出分布不变。
- PowerInfer paper：[2312.12456](https://arxiv.org/abs/2312.12456)。激活局部性 + hot/cold 分层。
- KIVI：[2402.02750](https://arxiv.org/abs/2402.02750)。KV cache 2-bit 非对称量化，长上下文场景值得借鉴。
- Roofline：[Williams et al., 2009](https://dl.acm.org/doi/10.1145/1498765.1498785)。本设计的性能判断基准。
- ARM Cortex-A76 优化指南：[developer.arm.com/documentation/101572](https://developer.arm.com/documentation/101572/)。NEON、dotprod、cache 行为。
- Orca continuous batching：[OSDI'22](https://www.usenix.org/conference/osdi22/presentation/yu)。多请求场景的 batching 参考。
- 本项目已有证据：[RK3588 完整模型优化](RK3588_EXTREME_OPTIMIZATION.md)、[性能实测](RK3588_PERFORMANCE_VALIDATION.md)、[程序生成研究](RKLLM_PROGRAM_GENERATION_RESEARCH.md)、[开放 NPU 后端](../native_npu/README.md)。

---

## 3. 设计原则

1. **性能优先，功能克制。** 不追求“支持所有模型/所有量化/所有平台”；先把一个模型、一块板、一个请求做到接近 roofline。
2. **静态化。** 固定上下文、固定量化、固定线程/核数；图在加载时特化，热路径不分配、不查表、不动态派发。
3. **分相。** Prefill 和 decode 用不同引擎、不同量化、不同线程策略。
4. **常驻。** 权重、KV、激活缓冲区一次分配、长期复用；不在 token 循环里 malloc/free。
5. **可测量。** 每个 op 的 CPU/NPU 时间、submit 数、DMA、带宽、温度都可导出；性能回归可 CI。
6. **轻量。** C++17 + pthread + Linux，无 Python/Torch 运行时依赖；目标 1–2 万行，单二进制，构建 < 1 分钟。
7. **可替换。** NPU 后端先接 iwagumi，之后用 REA 恢复的规则替换闭源编译器；CPU kernel 可逐层替换。

---

## 4. 总体架构

```mermaid
flowchart TD
    A[GGUF / HF 权重] --> B[离线量化与打包]
    B --> C[CPU 权重: Q4/Q8 预打包]
    B --> D[NPU 权重: W8A8/W4A16 + 程序]
    C --> E[加载器 / 内存映射]
    D --> E
    E --> F[静态图与执行计划]
    F --> G[分相调度器]
    G --> H[Prefill: NPU 3 核]
    G --> I[Decode: CPU 4×A76]
    G --> J[Speculative: draft + verify]
    H --> K[KV cache / 激活 arena]
    I --> K
    J --> K
    K --> L[采样 / 输出]
```

### 4.1 数据流

1. 离线：HF/GGUF → CPU 量化权重（Q4_K/Q8_0）→ NPU 权重（W8A8/W4A16）与程序（RLLM 任务/regcmd）。
2. 加载：`mmap` 权重；CPU 权重按 A76 布局预打包；NPU 权重上传到常驻 BO。
3. 预填充：整段 prompt 走 NPU matmul；CPU 处理 norm/RoPE/attention/GDN；写 KV。
4. 解码：CPU Q4/Q8 GEMV + 融合 attention；必要时把注意力 matmul 单独上 NPU。
5. 投机：draft 提议 K 个 token → target 一次 forward 验证 → 接受/回退。
6. 采样：temperature/top-k/top-p；输出 token。

### 4.2 模块边界

```text
engine/
  src/
    core/       arena, threadpool, gguf, tokenizer, sampler
    cpu/        q4/q8 gemv, gemm, rmsnorm, rope, attention, swiglu
    npu/        iwagumi wrapper, program cache, w8a8/w4a16, double buffer
    graph/      static IR, planner, dispatcher, cost table
    runtime/    session, kv cache, speculative, trace
  tools/        convert, quantize, pack, eval, bench
  tests/        kernel golden, logits, token match, perf
```

---

## 5. 核心模块

### 5.1 模型格式与量化

- **输入**：GGUF（复用 llama.cpp 生态）或 HF 目录（离线转换）。
- **CPU 权重**：Q8_0 先跑通，再上 Q4_K/Q4_0；按 A76 的 NEON dotprod 布局预打包，避免运行时重排。
- **NPU 权重**：W8A8（SmoothQuant 风格）或 W4A16（group-wise）；native layout；常驻 BO。
- **打包产物**：`model.mrk`（CPU 权重 + 元数据）+ `model.npu`（NPU 权重/程序）；可选直接读 GGUF。
- **质量门控**：Q4/Q8 用固定 prompt 集对比 FP16；投机解码保证采样正确性；W4A16 先只用于预填充，确认质量后再考虑解码。

### 5.2 静态图与执行计划

- 只实现 LLM 需要的 op：embedding、RMSNorm、matmul、RoPE、attention、SwiGLU、residual、sampler；Qwen3.5 再加 GDN/线性注意力。
- 加载时展开成静态 op 列表；每个 op 绑定 shape、量化、引擎、tile、线程数。
- 不引入通用 autograd/动态 shape；上下文长度固定（如 128/512/2048 各编译一份计划）。
- 计划中显式标注“CPU→NPU 激活拷贝”和同步点，避免隐式开销。

### 5.3 内存与权重驻留

- **单 arena**：激活、KV、临时 buffer 一次分配；按生命周期复用，不做 per-token malloc。
- **权重 mmap**：CPU 权重按需页入；`madvise(MADV_HUGEPAGE)`/`MADV_WILLNEED`。
- **NPU 常驻**：权重 BO、命令 BO、激活 BO 复用；双缓冲 DMA；避免每次 repack/upload。
- **零拷贝**：CPU/NPU 共享激活用 DMA-BUF；注意 cache 同步和 32-bit DMA 地址限制。
- **权重重复**：0.8B 允许 CPU Q4 + NPU W8A8 两份；更大模型按层分配引擎或流式加载。

### 5.4 CPU 引擎

- 4×A76 绑定，禁用 A55；持久线程池，避免每 token 创建线程。
- Q8/Q4 GEMV 用 NEON `sdot`/`fmla`；权重预打包；每线程处理连续 N 块，减少带宽争抢。
- 融合：RMSNorm+QKV、RoPE+attention、SwiGLU、residual；减少中间 tensor 和内存往返。
- KV cache：连续 arena，按 head 分块；长上下文可上 Q8/Q4 KV 量化（参考 KIVI）。
- 采样：小算子，CPU 即可；避免 GPU/NPU 往返。

### 5.5 NPU 引擎

- 先接 iwagumi（Apache-2.0）做 matmul 后端；后续用 REA 恢复的 task/regcmd 规则替换闭源编译器。
- W8A8/W4A16；3 核；大 M tile；K 分块；N 分块；PC chain；双缓冲。
- 常驻权重（resident cache）；批量提交；避免 per-call 分配；把 `sync/ioctl` 开销摊薄。
- 预填充：QKV、gate/up、down 用大 M；attention 的 QK/AV 视成本表决定 CPU/NPU。
- 解码：默认不用 NPU；只有 W4A16/3 核实测赢过 CPU Q4 时才路由。
- 失败回退：NPU 不可用/形状不支持/数值校验失败 → CPU，不静默降级。

### 5.6 分相调度器

- **Prefill**：NPU 3 核；CPU 只做 norm/RoPE/attention/GDN；尽量让 NPU 连续跑 matmul。
- **Decode**：CPU Q4/Q8；融合图；单请求 4 线程；多请求可以 batch。
- **形状级 dispatch**：M<8 CPU，M≥16 NPU；阈值由成本表实测，不写死。
- **重叠**：多请求时 NPU 预填充请求 B 与 CPU 解码请求 A 并行；单请求靠投机解码。
- **热/频感知**：监控温度/频率，必要时降核/降线程，避免降频后更慢。

### 5.7 KV cache

- 连续 arena，按层/head 布局；避免碎片。
- 预填充后一次性写入；解码只追加。
- 长上下文：Q8/Q4 KV 量化；attention 用 flash-style 分块，减少中间矩阵。
- 前缀缓存（多轮对话）可选；第一版单请求单轮可不做。

### 5.8 投机解码

- Draft：0.2–0.5B 小模型，CPU Q4 或 NPU W8A8；提议 K=4–8 个 token。
- Verify：target 一次 forward，M=K；输出接受/拒绝；贪心/采样都要保证分布正确。
- 收益：权重只读一遍，服务多个 token；decode 从带宽 bound 变成算力 bound。
- 目标：接受率 60–80% 时，解码 1.5–2×；与 Q4 CPU 叠加，目标 45+ token/s。
- 第一版可以先用同一模型做 self-speculation（草稿头）或直接上小 draft 模型。

### 5.9 自调优与遥测

- 加载时跑微基准：每个 projection 在 M∈{1,2,4,8,16,32,64,128}、CPU/NPU、不同量化下的延迟。
- 生成 dispatch table（JSON），运行时查表；板子/模型/量化变化时重跑。
- 记录每 op 时间、submit 数、DMA、带宽、NPU 利用率、CPU 频率、温度；输出 JSON trace。
- 性能回归：固定 case + ABBA + 中位数；与官方同量化对照。

---

## 6. 大胆但可落地的差异化

1. **Phase-specialized engine**：预填充 NPU、解码 CPU，而不是一个后端通吃。
2. **Speculative decoding first-class**：不是“以后再说”，而是核心路径；把 decode 的 M 抬到 K。
3. **Per-board autotuner**：官方给固定启发式；我们给每块板生成 dispatch table。
4. **开放 NPU 命令生成**：iwagumi + REA 恢复的规则，逐步替换 `librkllmc.so`。
5. **零拷贝 CPU/NPU**：共享激活 buffer，减少搬运和同步。
6. **Layer-wise mixed quantization**：预填充 W8A8/W4A16，解码 Q4/Q8；按层质量门控。
7. **单二进制、无 Python 运行时**：部署简单，启动快，调试可复现。
8. **可观测性优先**：每个 op 都有时间/带宽/提交计数，性能问题可定位而不是猜。

---

## 7. MVP 范围

### 7.1 做

- Qwen3.5-0.8B 语言部分（GDN + full attention）和 Qwen2.5 dense 类模型。
- 单请求、纯文本、贪心 + temperature/top-k/top-p。
- 上下文 128 / 512 / 2048 三档静态计划。
- CPU Q8 先跑通，Q4 再上；NPU W8A8 预填充；W4A16 后置。
- 投机解码作为 M4 里程碑，不阻塞前三个里程碑。

### 7.2 不做（第一版）

- 多模态、视觉、音频。
- 多 LoRA、训练、微调。
- 多用户 continuous batching（M5 可选）。
- Windows/macOS/Android；只做 RK3588 Linux aarch64。
- 通用 ONNX 模型；只做 LLM 图。

### 7.3 里程碑

| 里程碑 | 内容 | 验收 |
| --- | --- | --- |
| M0（1 周） | 骨架、GGUF 加载、BPE、CPU Q8 GEMV、tiny Llama | 与参考逐 token 一致；单测通过 |
| M1（2 周） | Qwen2.5-0.5B/1.5B dense；Q4/Q8；4×A76；融合 | 解码 ≥25 token/s；64 token TTFT <300 ms |
| M2（2–3 周） | NPU W8A8 预填充；混合调度；常驻权重 | 64 token TTFT <200 ms；512 token <800 ms |
| M3（2–4 周） | Qwen3.5-0.8B（GDN）；质量/性能对齐 | 输出质量不低于 Q8 参考；解码 ≥25 |
| M4（2–3 周） | 投机解码；draft + verify | 解码 ≥45 token/s（接受率达标）；输出分布正确 |
| M5（可选） | 自调优、continuous batching | 多请求吞吐提升；回归测试稳定 |

---

## 8. 性能目标与验收

| 指标 | 当前最好 | MiniRK 目标 |
| --- | ---: | ---: |
| Qwen0.8B 解码 Q4 CPU | ~30.24 token/s（已有实测） | 30–35 token/s（不是新增收益） |
| Qwen0.8B 解码 Q8 CPU | 21.2 token/s | 25–28 token/s |
| Qwen0.8B 投机解码 | — | 45+ token/s |
| TTFT 64 token | 288 ms（开放 Q8） | <200 ms |
| TTFT 512 token | ~3.4 s（Q8 CPU）；~2.1 s（开放混合） | <800 ms |
| 预填充 NPU 利用率 | ~6% | >25% |
| 解码有效带宽 | ~16 GB/s | >20 GB/s |
| 代码规模 | — | 1–2 万行 C++17 |
| 构建 | — | <1 min，无 Python 运行时依赖 |

验收方法：

- 固定 case（64/72/96/512 token）、固定上下文、贪心/固定采样、ABBA、中位数。
- 与官方同量化基线对比；不同量化必须单独标注。
- 输出质量：FP16 参考 token/困惑度 + 固定 prompt 集；投机解码验证采样正确性。
- 所有数字写入 JSON，附命令、模型 SHA、板端环境。

---

## 9. 工程约束

- C++17，CMake；`-O3 -march=armv8.2-a+dotprod+fp16`；pthread；无异常/无 RTTI 的热路径可选。
- 依赖：Linux、libc、可选 iwagumi（Apache-2.0）；不依赖 Torch/ONNX/llama.cpp 运行库。
- 二进制目标 <2 MB；启动 <200 ms（不含权重页入）。
- 代码风格：小模块、显式内存、错误码；热路径禁止 `std::function`/分配/锁竞争。
- 测试：kernel golden、逐层 logits、端到端 token、perf smoke；板端 CI 可通过 SSH 运行。

---

## 10. 风险

| 风险 | 影响 | 缓解 |
| --- | --- | --- |
| NPU 编程复杂（W4A16 quant params、N 拆分、task/regcmd） | 进度 | 先 W8A8/FP16；复用 iwagumi；REA 逐步替换 |
| iwagumi 直接 ioctl，可能挂内核 | 稳定性 | 失败回退 CPU；隔离进程；看门狗 |
| 权重双份（CPU Q4 + NPU W8A8） | 内存 | 0.8B 可行；大模型按层分配/流式 |
| Q4/Q8 质量下降 | 质量 | 固定评测集；质量门控；W4A16 先只用于预填充 |
| 热/频降 | 性能 | 监控 + 降核/降线程；性能测试记录温度 |
| 公平比较 | 结论可信度 | 同量化、同输出质量、ABBA；不同量化单独标注 |
| 范围蔓延 | 交付 | MVP 只做单模型/单请求；M5 再扩 |

---

## 11. 参考

- [llama.cpp](https://github.com/ggml-org/llama.cpp) / [ggml](https://github.com/ggml-org/ggml)
- [MLC-LLM](https://github.com/mlc-ai/mlc-llm) / [文档](https://llm.mlc.ai/docs/)
- [ExecuTorch](https://github.com/pytorch/executorch) / [架构](https://docs.pytorch.org/executorch/0.6/getting-started-architecture.html)
- [PowerInfer](https://github.com/Tiiny-AI/PowerInfer) / [论文](https://arxiv.org/abs/2312.12456)
- [iwagumi](https://github.com/fukumori/iwagumi)
- [RKNN-LLM](https://github.com/airockchip/rknn-llm)
- [MNN](https://github.com/alibaba/MNN) / [ncnn](https://github.com/Tencent/ncnn)
- [llama2.c](https://github.com/karpathy/llama2.c) / [tinygrad](https://github.com/tinygrad/tinygrad)
- [ONNX Runtime GenAI](https://github.com/microsoft/onnxruntime-genai) / [TVM](https://github.com/apache/tvm)
- [Speculative Decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192) / [Speculative Sampling (Chen et al.)](https://arxiv.org/abs/2302.01318)
- [KIVI KV cache quantization](https://arxiv.org/abs/2402.02750)
- [Roofline model](https://dl.acm.org/doi/10.1145/1498765.1498785)
- [ARM Cortex-A76 optimization guide](https://developer.arm.com/documentation/101572/)
- [Orca continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu)
- 本地证据：[RK3588 完整模型优化](RK3588_EXTREME_OPTIMIZATION.md)、[性能实测](RK3588_PERFORMANCE_VALIDATION.md)、[程序生成研究](RKLLM_PROGRAM_GENERATION_RESEARCH.md)、[开放 NPU 后端](../native_npu/README.md)
