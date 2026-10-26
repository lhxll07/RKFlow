# RKLLM 程序生成入口与多核拆分研究

日期：2026-10-18。目标是拆开官方 Toolkit 的转换链，找到"只依赖形状描述、不依赖权重 / Python / Torch"的 NPU 程序生成入口，并解释多核配置的真实实现方式。

本轮结论全部来自 Toolkit 1.3.1 的 `librkllmc.so`（SHA-256 `f2fec4d0d60b968a96d70265fe8dbca23c6ba2a7782cd9a6ceeb88e329d1896b`）和官方 Python 环境。编译器本身仍是闭源二进制；本轮没有重写指令生成。

## 结论

1. 官方编译器 `rknn_llm_build` 的 ABI 为：

   ```c
   int rknn_llm_build(const char *target,      // 固定 "v2"
                      int flag,                // 已观察配置均为 0
                      const char *descriptor,  // 输入 FlatBuffer 文件
                      const char *output);     // 输出 RLLM 程序文件
   ```

   官方 Python 扩展通过 libffi/ctypes 调用它。`num_npu_core=1/2/3` 时 `rsi` 始终为 0。

2. 输入描述是 `llmFbs.Model` FlatBuffer，包含 `version=1`、`target="v2"`、`coreMode` 和一组 `Operator`。每个算子只需要：

   - 名字（例如 `blk.0.attn_q.weight`）
   - 类型字符串 `"MatMul"`
   - `MatMulParams`：类型 `1`（FP16×FP16→FP32）和 `(M, K, N)` 形状列表
   - `InputA/InputB/OutputC` 的 layout（0=NORM、1=NATIVE、2=TP_NORM）

   **描述里没有权重、tokenizer、Runtime 状态或任务表。** 编译器输出的程序与权重无关，权重由后续导出步骤写入。

3. 用 `native_converter.compiler` 重建描述并直接调用编译器，输出与官方程序**逐字节一致**。官方 `.rkllm` 内嵌程序位于文件偏移 `74240`，本轮结果：

   | 核数 | 描述算子数 | 程序字节 | task 数 | regcmd 字 | 对比 |
   | ---: | ---: | ---: | ---: | ---: | --- |
   | 1 | 10 | 243112 | 236 | 24832 | 与官方逐字节一致，SHA `07492568c87e95c9…` |
   | 2 | 20 | 488008 | 472 | 49664 | 与官方逐字节一致，SHA `36eec3d2f2de98e5…` |
   | 3 | 30 | 731728 | 708 | 74496 | 与官方逐字节一致，SHA `d08ca51b62db4ecc…` |

4. **多核不是 per-submit core mask。** Toolkit 在进入编译器前按 N 维拆分权重算子，命名 `<name>_rkllm_spilt_<i>`（官方拼写为 `spilt`）；编译器看到的 `coreMode` 始终是 0。3 核拆分宽度：

   | N | 拆分 |
   | ---: | --- |
   | 64 | 32 / 16 / 16 |
   | 128 | 48 / 48 / 32 |
   | 256 | 96 / 80 / 80 |

   规则：`base = floor(N/cores)` 向下取整到 16，余数按 16 一块从第一组开始分配。2 核时即等分。注意力算子 `matmul_qk` / `matmul_qkv` 保持形状不变，按核复制（head 维在 Runtime 层拆分）。

   这解释了此前"启用多核配置却只观察到 core_mask=1"：每个 submit 仍是单核程序，多核来自多个拆分程序在 Runtime/驱动层的并行调度。

## 使用

`native_converter.compiler` 提供描述生成、拆分和编译器调用。依赖 `flatbuffers`（已加入 [requirements.txt](../native_converter/requirements.txt)）。

规格 JSON：

```json
{
  "operators": [
    {
      "name": "blk.0.attn_q.weight",
      "shapes": [[2, 128, 128], [4, 128, 128], [1, 128, 128]]
    },
    {
      "name": "matmul_qk",
      "shapes": [[2, 64, 32], [32, 64, 32]],
      "input_a_layout": 0,
      "input_b_layout": 2,
      "output_c_layout": 0
    }
  ]
}
```

生成 3 核程序：

```bash
python -m native_converter.compiler \
  --spec spec.json \
  --library /path/to/librkllmc.so \
  --cores 3 \
  --descriptor build.desc \
  --output program.bin
```

库的 SHA-256 默认必须等于 `f2fec4d0…`；仅研究其他版本时使用 `--allow-unknown-compiler`。输出已存在时拒绝覆盖，程序可再用 [inspect_npu_program.py](../tools/inspect_npu_program.py) 检查。

与官方程序做逐字节对照：

```bash
python tools/verify_program_generator.py \
  --spec tiny-llama-spec.json \
  --library /path/to/librkllmc.so \
  --reference official-n3.rkllm \
  --cores 3
```

输出 `{"match": true, ...}` 表示生成程序与官方 `.rkllm` 内嵌程序完全一致。本轮 1/2/3 核三组均返回 `match: true`。

## 完整合成与真机多核结果

### 1. 不依赖官方参考文件的完整合成

`tools/synthesize_rkllm.py` 从 HF 模型、算子规格和编译器直接生成完整 `.rkllm`：外层容器元数据、tokenizer 目录、张量目录、权重打包都由本仓库完成，不再需要官方参考文件。

对已验证的 tiny 配置（Llama h128/f256/l1，vocab 288，ByteLevel BPE）：

| 核数 | 文件字节 | 与官方参考 |
| ---: | ---: | --- |
| 1 | 693604 | **逐字节一致**，SHA `78007f6f…` |
| 2 | 938500 | 同结构；板端运行成功 |
| 3 | 1182220 | 同结构；板端运行成功 |

同配置 1/2/3 核在 ROCK 5T / Runtime 1.3.1 上均完成推理，输出 token 完全一致：
`[230,164,262,215,10,125,125,125]`。这是多核程序首次在真机上完成执行验证；tiny 模型耗时只有微秒级，不能用于性能结论。

### 2. Qwen3.5-0.8B 的程序重建与多核实测

从板端官方 1-core 参考程序恢复出 159 个算子的名字、`(M,K,N)` 形状和 layout，重新生成的 1-core 程序与参考**逐字节一致**（3,882,712 字节，SHA `f0bbbc0f…`）。随后生成 2/3 核程序：

| 核数 | 算子数 | 程序字节 | SHA |
| ---: | ---: | ---: | --- |
| 1 | 159 | 3882712 | `f0bbbc0f…` |
| 2 | 318 | 7678072 | `937fa041…` |
| 3 | 477 | 11455560 | `ad4e1e04…` |

2/3 核文件通过 [splice_program.py](../tools/splice_program.py) 把新程序替换进官方 1-core `.rkllm`，并把 `rkllm.core_num` 改为对应核数；权重、tokenizer、tensor 目录完全不变。

ABCCBA 交替顺序、每次 1 次预热 + 3 次正式测量、上下文 128、固定生成 8 token、贪心解码、4 个 A76 核心；中位数如下：

| 输入 token | 核数 | TTFT/ms | 解码/token·s⁻¹ | 相对 1 核 |
| ---: | ---: | ---: | ---: | --- |
| 64 | 1 | 486.26 | 6.492 | — |
| 64 | 2 | 391.42 | 11.415 | TTFT 1.24×，解码 1.76× |
| 64 | 3 | 373.09 | 14.583 | TTFT 1.30×，解码 2.25× |
| 72 | 1 | 790.34 | 6.496 | — |
| 72 | 2 | 652.15 | 11.348 | TTFT 1.21×，解码 1.75× |
| 72 | 3 | 623.53 | 14.428 | TTFT 1.27×，解码 2.22× |

所有模型的输出 token 在每个输入下完全一致。3 核的 TTFT 提升小于解码，符合预填充仍有较多串行/调度开销的预期；本轮没有把该结果外推到其他上下文、量化方式或模型。

### 3. 开放路径 vs 官方 FP16（Q8，非同量化）

同一模型、同一块板、同一 64/72 token 输入，开放 llama.cpp + iwagumi W8A8 预填充路径与官方 Runtime 的对照：

| 路径 | 量化 | 64 token TTFT/ms | 64 token 解码/token·s⁻¹ | 72 token TTFT/ms | 72 token 解码/token·s⁻¹ |
| --- | --- | ---: | ---: | ---: | ---: |
| 官方 1 核 | FP16 | 486.26 | 6.492 | 790.34 | 6.496 |
| 官方 3 核（本仓库生成程序） | FP16 | 373.09 | 14.583 | 623.53 | 14.428 |
| 开放 Q8 单路 | Q8 + W8A8 | 465.69 | 21.791 | 510.94 | 21.890 |
| 开放 Q8 chain-three | Q8 + W8A8 | 287.78 | 21.208 | 325.12 | 21.319 |

开放 chain-three 相对官方 3 核：64 token TTFT 1.30×、解码 1.45×；72 token TTFT 1.92×、解码 1.48×。路由记录为 1320 次真实 NPU 提交、无 CPU 回退。

**这不是同量化对照**：开放路径是 Q8_0 权重 + W8A8 NPU 预填充，解码在 4 个 A76 CPU 上；官方基线是 FP16，全部在 NPU 上。64 token 时 Q8 与 FP16 有 1 个输出 token 不同（72 token 完全一致）。所以这组数据说明"开放混合路径在这组配置下更快"，不能推广为"所有配置、同精度下都比官方快"。同量化的官方 W4A16/W8A8 对照尚未完成，因为 1.3 GB 的 W4A16 文件还没有传到板端（WireGuard 约 0.5 MB/s）。

结构化证据：[rk3588-open-vs-official-20261018.json](rk3588-open-vs-official-20261018.json)。

结构化证据：[rk3588-multicore-20261018.json](rk3588-multicore-20261018.json)。复现入口：[benchmark_multicore.py](../tools/benchmark_multicore.py)。

## 限制

- **`librkllmc.so` 仍是闭源编译器。** 本轮拆掉的是 Toolkit / Python / Torch / 官方参考文件，不是指令生成算法本身。
- 完整合成目前只实现普通 Llama + BPE/WordLevel 元数据；Qwen3.5 的容器元数据仍由官方参考或程序替换路径提供，尚未从 HF 配置直接合成。
- Qwen 2/3 核结果来自程序替换，不是从原始权重完整重新转换；权重与 tokenizer 未变，因此这组对照只衡量程序/多核调度差异。
- 目前只验证 FP16→FP32、RK3588、1/2/3 核。W8A8、W4A16、RK3576、partial-K、任务/regcmd 自生成尚未验证。
- 2/3 核程序仍由官方编译器生成；开放编码器（iwagumi）替换该二进制是下一阶段目标。

## 证据

仓库内：

- [compiler.py](../native_converter/compiler.py)：描述生成、N 拆分、直接调用编译器
- [synthesize_rkllm.py](../tools/synthesize_rkllm.py)：从 HF 模型直接合成完整 `.rkllm`
- [splice_program.py](../tools/splice_program.py)：替换已有 `.rkllm` 的程序并修改 `core_num`
- [benchmark_multicore.py](../tools/benchmark_multicore.py)：ABBA/ABCCBA 真机对照
- [verify_program_generator.py](../tools/verify_program_generator.py)：程序逐字节对照
- [rk3588-multicore-20261018.json](rk3588-multicore-20261018.json)：Qwen 1/2/3 核完整测量数据
- [test_compiler.py](../tests/test_compiler.py)：拆分规则、描述字段、编译器冒烟测试

本地被 Git 忽略的研究目录 `gui/runs/native-converter-research/descriptor-research-20261018/` 保存捕获描述、官方程序、tiny 规格、gdb 脚本和原始日志。板端 Qwen 2/3 核文件位于 `~/rkllm-qwen35-check-f74cS19p/qwen35-0.8b-rk3588-fp16-{2,3}core.rkllm`（2 GB 级，未提交）。

复现路线：官方 1-core 程序 → 恢复算子规格 → `native_converter.compiler` 生成 N 核程序 → `splice_program.py` 替换 → `benchmark_multicore.py` ABCCBA 对照。tiny 完整合成则用 `synthesize_rkllm.py`，1 核输出与官方参考逐字节一致。
