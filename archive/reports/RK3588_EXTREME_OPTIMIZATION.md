# RK3588 完整模型性能优化研究

日期：2026-10-11。设备：Radxa ROCK 5T / RK3588，用户提供的实机。模型：Qwen3.5-0.8B 的语言部分。

本报告延续 [第一阶段性能验证](RK3588_PERFORMANCE_VALIDATION.md)，新增完整 GGUF CPU / 开放 NPU 对照、量化校验 GEMM 优化、侧车启动优化和长输入实验。第一阶段的单算子结论与原始数据保持独立。

## 实验口径

- 内核 `6.1.115-vendor-rk35xx`，RKNPU `0.9.8`；官方 RKLLM Runtime `1.3.1`。
- iwagumi 固定到 `8fafdbd28cce6eabb0ec2072bb549beb1035a141`，llama.cpp 固定到 `23b0202a189c44a54625aadcb37a946dd1d6278d`，KleidiAI `1.24.0`。
- 使用 CPU4–7 四个 A76，在创建进程之前绑定；CPU 大核频率上限分别 2.256/2.304 GHz，NPU 上限 1 GHz。未超频，保留内核温控。
- 短输入 24/64/96 token，上下文 128，微批 128，固定生成 16 token。每种输入预热一次，再正式测量三轮，遍历方向交替。
- 长输入 256/512/1024 token，上下文 1152，固定生成 8 token；同样预热一次、正式测量三轮，另比较微批 128/512 与 Flash Attention。
- 同一份源 tokenizer 生成外部 token IDs；贪心解码、关闭历史。TTFT 包含整个输入处理；解码吞吐为首末输出之间的 `N-1` 个间隔。
- 计时与跟踪独立。LD_PRELOAD / ioctl 跟踪、链路 CSV、有其他转换进程竞争的运行均不进入计时表。
- 模型与文件缓存未主动清空。`load_ms` 是模型和上下文初始化耗时；第一条请求还会建立执行缓存，因此另保留其 TTFT。不是断电后启动时间。
- 传感器采样间隔 200 ms。未用功率计测量，不能报告能效或宣称绝对性能上限。

## 路径与实现边界

```mermaid
flowchart LR
    A[原始语言权重] --> B[固定版本官方 llama.cpp GGUF 转换]
    B --> C[Q8 / Q4 量化 GGUF]
    C --> D[CPU 真实激活捕获]
    D --> E[W8A8 量化校验与侧车生成]
    E --> F[真机算子验证与 SAFE 策略]
    C --> G[llama.cpp 图执行]
    F --> G
    G --> H[CPU: GDN、归一化、注意力、逐 token 解码]
    G --> I[iwagumi: 预填充矩阵分块与寄存器编码]
    I --> J[RKNPU 内核驱动与 NPU]
```

开放路径的编码器、GGML 适配和命令链来自 iwagumi；完整模型执行来自 llama.cpp；CPU 微内核来自 llama.cpp / KleidiAI。本仓库新增的是实验工具、数值保持的校验 GEMM、常驻任务缓冲实验和生成器的部署裁剪补丁。

这条完整开放路径没有映射 `librkllmrt` / `librknnrt`，但仍通过板载 RKNPU 内核驱动访问 NPU。GDN、归一化、注意力及未卸载节点仍在 CPU。iwagumi 内部的 `cpu_fallback=0` 只表示被接收的矩阵未在执行时回退。

独立 `.rkllm` 转换器仍复用官方 `.rkplan` 中的 NPU 程序，并由官方 Runtime 推理。本轮完整 GGUF 路径是另一个实验执行入口，未接入网页界面。

## 已实现的校验计算优化

上游 CPU 参考 GEMM 按输出元素逐个扫描 K，`B[K,N]` 的访问跨度为 N。新增 [iwagumi_calibration_gemm.c](../tools/iwagumi_calibration_gemm.c) 将输出分成 `4×128` 小块，沿连续 N 向量化，在独立输出块之间使用 OpenMP。

每一个输出仍按 K 递增累加：整数使用 int32，浮点使用 FP64 累加后转 FP32；没有使用 fast-math。链接时使用 `--wrap=iwa_quant_w8a8_gemm_i32_ref` 和 `--wrap=iwa_quant_w8a8_gemm_f32_ref`，仅替换离线校验函数。

五个形状、四种变化输入包含 M/N 尾块和真实 Qwen 投影，整数结果及 FP32 输出位模式全部一致。参考计算每种方法测三次；以下为中位数。

| 形状 | 校验类型 | 原版 / ms | 分块单线程 / ms | 分块四线程 / ms |
| --- | --- | ---: | ---: | ---: |
| QKV，M16 K1024 N6144 | int32 | 1538.333 | 27.026 | 6.515 |
| 同上 | FP32 输出 | 3089.055 | 79.627 | 20.561 |
| gate，M96 K1024 N3584 | int32 | 1693.625 | 82.379 | 20.516 |
| 同上 | FP32 输出 | 6786.688 | 263.672 | 66.118 |
| down，M16 K3584 N1024 | int32 | 646.468 | 14.185 | 3.797 |
| 同上 | FP32 输出 | 787.725 | 40.381 | 10.295 |

完整 W8A8 slim 侧车在 70.369 秒内生成，不含采集、GGUF 量化和真机验证。原版完整生成进程暂停并清理，未获得其完成耗时，因此没有精确的全流程加速比。上述 236 倍等比例只适用于某个参考 GEMM。

## 常驻矩阵探针优化

[open_npu_resident_probe.c](../tools/open_npu_resident_probe.c) 新增可选模式：复用任务描述符 BO，并省掉由 GEMM 完整覆盖的 C 清零和上传。每次仍重建 / 同步描述符、验证 IOMMU 域并同步输出。

12 个投影形状上随机交错四种模式，每种 40 次，使用含正、负、零的四组变化激活。组合模式进一步降低局部耗时约 5–23%。例如 QKV M64 从 2.378 ms 降到 1.945 ms，M1 从 1.527 ms 降到 1.373 ms。

独立跟踪三轮变化输入：双方均成功提交 9 次，BO 创建从 21 次减到 15 次，最大绝对误差 `2.68e-7`。这些是实验探针的收益，尚未把此改动接入本轮上游完整模型后端。

## RKLLM 执行路径边界

单核 FP16 文件在输入长度 60/63/64/65/66/68/72 时，TTFT 中位数分别为 483.906 / 487.278 / 487.498 / 619.650 / 786.955 / 787.784 / 791.931 ms。

分阶段跟踪中，64 token 以内预填充为 181 次成功提交；65 为 334 次，66/68/72 为 358 次。每次后续解码为 157 次，所有提交都使用 core mask 1，没有失败。

解析已有 `.rkplan` 可见 159 个操作、481 个张量、4393 个任务、392264 个寄存器命令字，而且已经包含 M96/M128 profile。部分投影 M64→M96 的任务数增加，例如 QKV 1→2、ssm_out 2→4、down 4→6、词表投影 31→62。尚未将每次运行的 regcmd 与这些 profile 完整绑定，所以只能确认执行边界与提交增加，不能断言某种具体分块算法或认为 64 以上没有编译程序。驱动 `task_number` 也不是模型算子数。

CPU 线程实验中，四个 A76 优于一核、两核和全部八核。96-token TTFT：4核 834.88 ms、2核 1153.06 ms、1核 1771.32 ms、8核 1847.40 ms；对应解码约 6.53 / 6.53 / 6.40 / 5.7 token/s。线程增加并不自动带来收益。

## 回答质量与原始权重复核

四个 no-thinking 提问包括苹果定义、17+25、9×8和水的化学式。使用源 tokenizer 解码，保存全部原始输出，并在展示文本时截到首个 EOS。

原始权重使用 Transformers `5.19.0`、PyTorch `2.11.0+cu128`，在分析主机 CPU 上以 FP32 / eager attention 运行：给出苹果来自美国加州的错误描述、`17+25=52`、`9×8=64`，水回答 `$H_2O$`。本轮 llama.cpp F16 与 Q8 四条回答直到 EOS 的 token 都与这个原始权重对照相同。该复核耗时不计入开发板性能。

开放 W8A8 与低位量化会改变部分答案。Q4_0 在这两道算术上回答正确，但苹果定义依然错误；四个样本不足以排名模型质量。不能将固定工作量脚本的 `valid=true` 理解为答案正确，也不能把量化路径的速度比解释成保持相同输出质量的加速比。RKLLM 固定生成模式的 EOS 处理与 llama.cpp 手动贪心循环不等价，保留其 32-token 文本作为观察结果。

## 复现入口

完整结构化证据见 [优化测量 JSON](rk3588-optimization-20261011.json)。本地原始日志位于 `gui/runs/native-converter-research/optimization-20261011/`；模型、激活捕获、编译产物没有提交到仓库。

- [固定 token 输入准备](../tools/prepare_rkllm_benchmark_cases.py)
- [完整 llama.cpp 计时入口](../tools/benchmark_llama.cpp) 与 [配置执行器](../tools/run_llama_performance.py)
- [RKLLM 计时入口](../tools/benchmark_rkllm.cpp) 与 [线程 / 分阶段执行器](../tools/run_rkllm_sweep.py)
- [常驻模式测量](../tools/benchmark_npu_resident_modes.py) 与 [校验 GEMM 测量](../tools/benchmark_calibration_gemm.py)
- [侧车生成计时](../tools/run_iwagumi_sidecar_generation.py) 与 [显式裁剪补丁](../tools/iwagumi-skip-tensor.patch)
- [独立诊断入口](../tools/run_llama_diagnostics.py) 与 [提交跟踪器](../tools/rkllm_submit_trace.c)
- [四题输入准备](../tools/prepare_qwen35_quality_cases.py)
- [源权重质量复核](../tools/check_qwen35_source_quality.py) 与 [回答解码](../tools/decode_benchmark_quality.py)
- [结构化汇总](../tools/summarize_rk3588_optimization.py) 与 [出图工具](../tools/plot_rk3588_optimization.py)

构建时固定上游提交，应用 [GGML 接口适配补丁](../tools/iwagumi-ggml-23b0202.patch)。本轮主机 AArch64 sysroot 的 glibc 比开发板新，使用 [sqrtf 兼容封装](../tools/aarch64_glibc_math_compat.c)，同时设置 CMake 的 SHARED 与 MODULE linker flags；CPU 后端是 MODULE，只设置 SHARED 会导致插件无法加载。未替换板端系统库。

FP16 GGUF 使用上游 `convert_hf_to_gguf.py --outtype f16 --no-mtp`，语言部分 320 个张量、1,516,744,768 字节，SHA256 `7f81893cef9e0c4acca87f97eaca23bac8a0191a01f290cb473b87ce9a9a048d`。默认包含 MTP 的另一份文件未用于这里的模型基准。[GGUF 重建工具](../tools/rebuild_qwen35_gguf.py) 只是利用板端既有源权重减少传输，逐张量与整文件 hash 匹配后才使用。

侧车校准来自一个 96-token 水果输入，覆盖 187 个捕获权重，并非广泛校准集。原侧车真机验证为 179 SAFE、8 PROBE；裁掉词表投影后是 178 SAFE、8 PROBE。运行没有开启 `IWAGUMI_OFFLOAD_PROBE_FORPERF`。

```bash
# 在已有匹配运行库、模型和捕获的板端目录执行。
# binary 必须包含上述校验 GEMM 封装和裁剪补丁。
python3 tools/run_iwagumi_sidecar_generation.py \
  --binary ./iwagumi-soe-pruned \
  --model qwen35-0.8b-text-q8_0.gguf --captures q8-captures \
  --skip-tensor token_embd.weight --full --promote \
  --output q8-w8a8-pruned-full.soe

# configs 中完整记录模型、微批、线程、侧车和路由开关。
python3 tools/run_llama_performance.py \
  --binary ./benchmark_llama-fa --library-dir ./lib \
  --configs long-configs.json --cases long-cases.tsv \
  --context 1152 --rounds 3 --warmups 1 --new-tokens 8 \
  --output long-performance
```

`IWAGUMI_GEN_SKIP_TENSOR` 只省略一个精确名称的侧车条目，未修改 GGUF 权重。没有侧车条目的矩阵保留正常 CPU 路径。本轮词表投影只对最后一个 token 计算，live `MIN_M=2` 时不卸载，因此可省略；其他模型或策略应重新确认路由。
