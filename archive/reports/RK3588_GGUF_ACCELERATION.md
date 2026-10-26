# RK3588 GGUF 后端优化：复用模型层，优化实际执行

日期：2026-10-19。目标是充分利用 RK3588，同时保留通用 GGUF 模型的执行能力。

## 实施方向

不另写 MiniRK 模型运行时，也不引入替代 GGUF 的必要格式。继续使用 llama.cpp 的模型实现、GGUF 加载、tokenizer、采样、KV/recurrent state 和图执行，在 ggml CPU / 开放 NPU 后端优化线程划分、内存布局、微内核与提交路径。

- 新模型与量化格式的支持边界继承所固定的 llama.cpp 版本，不写 Qwen 模型名特判。
- CPU 是完整可用的执行路径；NPU 是对已有子图的可选加速，不要求全部算子都上 NPU。
- 优先消除不必要的数据搬运、重排、串行循环和同步；先证明收益，再扩展异步调度。
- 原草案中的专用加载器、静态模型 IR、tokenizer、session 等重复建设不再实施。参见 [历史草案与基线更正](LIGHTWEIGHT_PERFORMANCE_ENGINE.md)。

## 第一项落地：CONCAT 布局与线程划分

节点诊断发现，Qwen3.5 卷积输入会拼接 `[3,6144,1,1]` 与时间/通道转置视图。上游 F32/I32 CONCAT 只沿维度 2 分配线程；这个实际形状的维度 2 等于 1，结果是四线程配置下只有一个线程执行主要拷贝。

[补丁](../tools/ggml-rk3588-concat.patch) 修改 ggml CPU 的 CONCAT：

1. 通用路径按展开后的行划分线程，不再只依赖维度 2；连续行直接拷贝，非连续视图按实际 stride 处理。
2. AArch64 的“连续前缀 + 转置输入、沿维度 0 拼接”路径按通道分块，以 NEON 4x4 转置改善读写局部性。
3. F32/I32 都按原始 32-bit 位模式搬运，包含 NaN 位模式，不做数值转换、重新量化或近似运算。
4. 其他布局保留通用路径，未改变 F16 路径。

这里的选择条件是类型、shape 和 stride，不是模型名称。

同一份探针、四线程下的独立算子中位数如下；这是 CONCAT 本身，不是完整模型加速比：

| 转置输入 token 数 | 原版 / us | 补丁 / us | 算子加速比 |
| --- | ---: | ---: | ---: |
| 1 | 50.751 | 12.250 | 4.14x |
| 64 | 1356.270 | 99.168 | 13.68x |
| 512 | 108462.000 | 6225.140 | 17.42x |

## 完整模型实测

设备为 ROCK 5T / RK3588，内核 `6.1.115-vendor-rk35xx`，RKNPU `0.9.8`。llama.cpp 固定到 `23b0202a189c44a54625aadcb37a946dd1d6278d`，iwagumi 固定到 `8fafdbd28cce6eabb0ec2072bb549beb1035a141`。

以下是 **只应用 CONCAT 补丁** 的同工具链重建对照，不混入第二项 GDN 实验：

| 路径 | 输入 token | 原版 TTFT / ms | 补丁 TTFT / ms | 延迟降低 | 原版 / 补丁解码 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 + W8A8 NPU 预填充 / CPU 解码 | 64 | 294.171 | 287.409 | 2.3% | 21.123 / 21.605 |
| 同上 | 512 | 2190.890 | 1943.745 | **11.3%** | 20.870 / 21.373 |
| Q4_0，纯 CPU | 64 | 358.843 | 338.097 | **5.8%** | 29.627 / 30.001 |
| 同上 | 512 | 2954.235 | 2694.065 | **8.8%** | 28.946 / 29.153 |

口径：同一份 Qwen3.5-0.8B 语言 GGUF、固定外部 token IDs、上下文 1152、微批 128、CPU4-7 四线程、生成 16 token；每次进程预热一轮、测量三轮，按 baseline/candidate/candidate/baseline 执行，每组每种输入有六次正式样本。

- 长输入 Q8 TTFT 样本范围：原版 `2189.59-2226.13 ms`，补丁 `1942.46-1989.51 ms`。
- 长输入 Q4 TTFT 样本范围：原版 `2932.42-3027.95 ms`，补丁 `2670.78-2721.96 ms`。
- 各路径内部原版/补丁所有输出 token 一致，包括预热；不要求 Q4 与 Q8 相互输出一致。
- NPU 组确有实际提交、被接收矩阵没有 CPU 执行回退，且未映射官方 RKLLM/RKNN 用户态 Runtime。非矩阵节点本来就在 CPU。
- 这是稳态、热文件缓存的请求耗时，不含加载、侧车生成或断电冷启动。
- 短输入 Q8 TTFT 和解码的改善较小；不能把这些样本解释为显著的普遍解码加速，更不能宣称已达到平台上限。
- 本表 CPU 微内核未启用 KleidiAI；它是隔离 CONCAT 改动的对照，不能据此宣称胜过所有已有 KleidiAI 配置。
- 200 ms 间隔采样中，大核分别保持 2.256/2.304 GHz，最高温度约 65.6 C；没有观测到频率下降。混合路径进程峰值 RSS 约 2.56 GiB，Q4 CPU 约 1.05 GiB，不能忽视双份权重和侧车的内存成本。

初次用原部署库做的独立长输入 ABBA 得到 `2125.075 -> 1924.720 ms`；随后重建对照确认同方向收益。两轮的上下文/生成长度不同，不合并统计。

原始报告、逐轮 token、加载日志及温度/频率/RSS 样本保存在本地忽略目录 `gui/runs/rk3588-backend-20261019/`，板端对应 `~/rk3588-backend-20261019/`。可分发摘要见 [证据 JSON](rk3588-backend-20261019.json)。

## KleidiAI 强基线复验

**后续发现的精度边界：** 固定版本的 KleidiAI Q8_0 预打包会把 GGUF 的分块 scale 改为整行 scale，再做一次有损量化。下表仅保留双方同样使用该旧路径的历史对照，不能当作相对原始 Q8_0 的无损微内核收益。默认候选构建已改为 Q8_0 保留原生 CPU_REPACK；接口修复、完整 logits 对照与故障注入见 [预打包后端与精度边界](RK3588_PACKED_WEIGHT_BACKEND.md)。

另用固定 KleidiAI `1.24.0`、双方相同 DOTPROD 内核重建。候选是 **CONCAT + 单 token GDN** 的实验组合，以下不能作为 GDN 单独收益，也不混入前面的 CONCAT 隔离实验。

| 纯 CPU 路径 | 输入 token | 原版 TTFT / ms | 组合 TTFT / ms | 延迟降低 | 原版 / 组合解码 token/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| KleidiAI Q8_0 | 64 | 279.888 | 257.880 | **7.9%** | 21.876 / 22.222 |
| 同上 | 512 | 2318.380 | 2049.815 | **11.6%** | 21.561 / 21.876 |
| KleidiAI Q4_0 | 64 | 360.262 | 339.169 | 5.9% | 29.463 / 30.408 |
| 同上 | 512 | 3013.915 | 2716.240 | **9.9%** | 29.127 / 29.300 |

口径仍是上下文 1152、生成 16 token、每组每种输入六个正式样本的 ABBA；各自原版/组合输出完全一致。KleidiAI 并非每个量化/shape 都优于原版 ggml，因此不能用开关名称代替实测选择。

**KleidiAI + iwagumi 混合配置没有通过验收。** 后端和侧车虽然成功加载，矩阵 `real_submits=0`，第一批结束后工具立即中止，没有产生可接受的混合摘要，不能把 CPU 推理冒充 NPU 加速。

源码检查发现的 `CPU_KLEIDIAI` buffer 准入缺口已在后续补丁中修复，并实现由原生 CPU 后端处理 packed 权重回退。直接开启旧 Q8_0 KleidiAI 路径未通过数值保真验收；阻止隐藏重量化后的最终组合通过了完整 logits 逐位对照，但没有新增性能提升。不能把接口打通等同于可默认发布的加速，详见上述后续报告。

## 正确性与诊断隔离

[CONCAT 探针](../tools/benchmark_concat.cpp) 在板端分别加载原版和候选库，186 个用例全部通过独立期望值的逐位对照：F32/I32、四个拼接轴、1/2/4 线程、连续/转置/带 padding 的视图、单维/尾块，以及真实大小的 1/64/512-token 输入。补丁也扩展了上游 `test-backend-ops.cpp` 的对应测试用例；这不等于执行过上游全部测试。

[节点诊断](../tools/ggml_node_profile.h) 使用 ggml evaluation callback，记录阶段、算子、shape、输入类型和 buffer。它会引入逐节点同步，只能定位瓶颈；其 JSON 明确标记 `diagnostic_only`。正式计时入口会拒绝这样的输出，不用诊断时长冒充真实 TTFT。

[ABBA 工具](../tools/run_gguf_abba.py) 校验进程退出状态、官方 Runtime 映射、实际 NPU 提交、完整轮次、所有输出 token 和有限正耗时。单元测试还覆盖不完整报告、错序、缺轮、重复轮、标签错误、token 改变及 NPU 回退。

[完整模型 benchmark](../tools/benchmark_llama.cpp) 不再用 Qwen 的固定 vocabulary 上界判断输入，而是加载后按实际模型词表校验 token IDs；模型执行仍完全走 llama.cpp 公共 API。

## 第二项实验：GDN 状态访问融合

在 [GDN 补丁](../tools/ggml-rk3588-gdn.patch) 中，将单 token、标量 gate 的状态衰减、key 点积、状态更新和 query 点积按状态行就近执行，复用已有 ggml 向量函数，不改点积内部的累计顺序。多 token 预填充及 KDA 路径保留原来的遍历方式。

先前“所有阶段都按行融合”的试验通过了 198 组逐位回归，但 64-token 四线程 GDN 微测从 `2994.59` 退步到 `3271.09 us`，因此没有把这个版本放进默认构建。当前补丁收窄为单 token 路径，也已通过 198 组完整输出逐位回归；不过独立微测的收益不稳定，不能宣布 GDN 加速成立。它仍是显式 opt-in 的实验补丁，默认不含 GDN：普通候选只应用 CONCAT，开启 KleidiAI 的默认候选另外包含 Q8_0 保真保护。

[GDN 探针](../tools/benchmark_gdn.cpp) 先用原版记录完整原始输出，再用候选库逐字节对照，检查 attention 输出与 recurrent state，而不仅比较最终 token。覆盖 head size 16/33/128、单/多 token、多序列、q/k head 与序列广播、转置视图、标量/vector gate、1/3 个 snapshot 槽及 1/4 线程；另包含 128x128、16 heads 的真实规模。

## 可复现构建和运行

主机构建依赖 `git`、`tar`、CMake 和 AArch64 Linux GCC/G++；不要求板子安装编译器。

```bash
SOURCE=gui/runs/native-converter-research/llama-cpp-source
python3 tools/build_rk3588_backend.py --source "$SOURCE" \
  --output gui/runs/rk3588-repro/baseline --baseline
python3 tools/build_rk3588_backend.py --source "$SOURCE" \
  --output gui/runs/rk3588-repro/concat
```

构建工具只归档固定 revision 的已提交源码，忽略源 checkout 的未提交改动；补丁与 benchmark 源码先复制快照，输出编译命令、工具链版本、源码/补丁/模块/binary SHA256 和许可证。不允许覆盖既有输出目录。ISA 为 `armv8.2-a+dotprod+fp16`，没有设置 RK3588 不支持的 i8mm。

归档源码位于本仓库下时，`git apply` 可能发现外层 Git 仓库并静默跳过路径。工具通过隔离 Git 仓库发现范围修复这一问题，并有真实临时仓库回归测试，不能只看构建退出码判断补丁生效。

KleidiAI 可通过 `--kleidiai-archive /path/to/kleidiai-v1.24.0-src.tar.gz` 开启；要求匹配固定 SHA256，使用本地源码归档，不隐式联网拉取新版本。默认候选另外应用 `ggml-kleidiai-preserve-gguf.patch`，拒绝会有损重量化的 Q8_0 packed 布局。`--baseline` 保持原样，显式 `--patch` 列表也不会被自动扩充；历史基线与新默认不能混为同一组合。

GDN 是独立可选实验，显式同时传入两个 `--patch`，不隐式替换模型：

```bash
python3 tools/build_rk3588_backend.py --source "$SOURCE" \
  --output gui/runs/rk3588-repro/concat-gdn \
  --patch tools/ggml-rk3588-concat.patch --patch tools/ggml-rk3588-gdn.patch
```

将构建产物部署到板端后，纯 CPU 对照示例：

```bash
python3 run_gguf_abba.py \
  --binary ./concat/benchmark_llama --library-dir ./baseline/lib \
  --baseline-dir ./baseline/lib --candidate-dir ./concat/lib \
  --model /path/to/model.gguf --cases /path/to/cases.tsv \
  --output ./comparison --context 1152 --new-tokens 16 --rounds 3
```

同时部署 `run_llama_performance.py`、`run_rkllm_performance.py`。启用现有开放 NPU 路径时增加 `--npu-backend /path/to/libggml-iwagumi.so --sidecar /path/to/matching.soe`；模型、侧车和后端必须匹配。`cases.tsv` 是“用例名 + 制表符 + 逗号分隔的合法 token IDs”。

本地回归：`python3 -m unittest discover -s tests -v`。实验临时固定频率但不超频，不禁用内核温控；完成后恢复原 governor。未测量功耗，不报告能效。

## 下一步优先级与边界

2026-10-19 的 decode 微内核、编译调度与大小核实验见 `doc/RK3588_DECODE_KERNEL_RESEARCH.md`。实验不自动加入默认构建；无收益和数值不等价的版本均不准入。

多位置目标验证的全 logits、快照回滚和单请求理想上限实验见 `doc/RK3588_DECODE_VERIFY_RESEARCH.md`。报告明确区分 oracle 上限与实际生成提速。

真实因果 n-gram 草稿、完整 greedy 输出对齐及 GDN 单状态拷贝实验见 `doc/RK3588_DECODE_SPECULATIVE_RESEARCH.md`。复制型正对照的收益不代表自由文本的通用倍率。

1. **保持权重数值，再选择最快内核。** packed buffer 准入和 CPU owner 安全回退已落地；Q8_0 的隐藏重量化被阻止。下一步只考虑保留原始分块 scale 的微内核，在更多 GGUF 类型上用完整数值对照验证，不能用量化语义变化换速度。
2. **解码的内存与缓存。** 从逐算子数据确定权重读取、GDN 状态、attention/KV 的贡献；先减少读写遍数，再考虑精度有损的 KV/权重量化。
3. **NPU 的固定开销。** 复用 resident BO、任务描述符与 shape-specific 计划；在完整模型中核实拷贝/同步/ioctl 次数。单矩阵探针的百分比不能直接作为完整模型收益。
4. **成本驱动的 CPU/NPU 分派。** 根据类型、M/K/N、驻留与同步成本实测阈值，而不是要求所有 GGUF 都转成一种 NPU 格式。不支持的 shape 保留 CPU 路径并报告回退。
5. **兼容性回归矩阵。** 在更多 conventional attention / GQA / MoE / recurrent 模型与 GGUF 量化上验证，然后才扩大兼容性声明。

本轮完整模型只验证了 Qwen3.5-0.8B 的语言部分及 Q8_0/Q4_0 路径；内核层回归不等于所有 GGUF 模型都已板测。W8A8 侧车相对原始 FP16 的质量变化沿用此前研究边界；这里的 token 一致只证明同一路径应用补丁前后未改变输出，不是完整质量评测。
