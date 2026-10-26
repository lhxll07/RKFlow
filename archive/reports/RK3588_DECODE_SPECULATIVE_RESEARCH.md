# RK3588 真实草稿生成实验

日期：2026-10-19。延续 `RK3588_DECODE_VERIFY_RESEARCH.md` 的 M=4 数值合格路径，这次不再回放未来参考 token，而是接入只读取已知历史的草稿器。

## 当前结论

- 最终版这组输入中，复制型正对照约 2.33 倍、JSON 约 1.23 倍；普通中文解释反而慢约 5%，不是通用 decode 两倍加速方案。
- 真实 greedy 接受、拒绝、循环状态回滚和继续生成已跑通；生成结果与同一 GGUF 的逐 token CPU 基线逐 token 比较。
- n-gram 不需要第二个模型，但它只预测重复结构，不能把复制型任务的收益外推到自由生成。
- 原来的约 3 倍是无草稿成本的验证上限，不是通用真实生成速度；本次测得的速度另列。
- 不改变 GGUF 权重、scale 或采样规则；本次只验证原始 greedy，不声称验证了随机采样的分布保持。
- 默认补丁选择和原部署不变，所有实验运行于独立目录。

## 实现边界

`tools/benchmark_decode_speculative.cpp` 直接复用固定版本上游 `common/ngram-mod.cpp`，不链接整套 server，也不重写推理运行时。草稿表为每请求 1,048,576 个 int32 条目，约 4 MiB，不在请求之间共享。

每轮只读取 prompt 和已经确定的输出；参考生成只用于计时后比较，不传入草稿器。首次建表和后续因果更新、3 个草稿查询、整词表 greedy 扫描、拒绝后 `llama_memory_seq_rm`、同步以及已计算但被拒绝的后缀均计入计时。模型加载、上下文分配和 prefill 不计入 decode 计时。每次请求都清状态、重新 prefill。

M=4 包含一个已确定但尚未送入目标模型的 token 和 3 个草稿。目标模型输出全词表 logits：逐位置匹配，遇到第一个拒绝便输出目标 token，保留已确定输入，删去后缀；全接受时输出目标模型的下一 token。每轮最多产出 4 个新 token，不重复计算 bonus。到达 EOG 就停止，不靠反复生成终止符提高命中率。

只在能够提出完整 3-token 草稿、且输出预算仍够 4 个 token 时使用 M=4，其余走 M=1。连续两次整轮零接受后，跳过后续 8 次查询；期间已确定历史仍更新。该简单门控是实验策略，不是通用最优阈值。

基线上下文 `n_rs_seq=0`，候选为 3。两者均为纯 CPU、4 线程、A76 核 4-7、`n_ctx=1152`、`n_ubatch=128`、关闭 Flash Attention，完整词表为 248320。首次输出来自 prefill，报告的 decode tokens 为完整输出长度减一；首次 greedy 扫描仍包含在计时中。

## 实验输入与数值边界

- llama.cpp：`23b0202a189c44a54625aadcb37a946dd1d6278d`。
- 模型：Qwen3.5-0.8B text Q8_0；SHA256 `a7832f712a50ecae78d1495149c9fac8ac67fed8cb12791f84e3b31baad22182`。
- 第一阶段 CPU：CONCAT + small-M FMA；SHA256 `8c6995cc0c7cde42e79a5693fcb5e8e046b207f9dd07a3d8960f4cdd6abc2cc0`。
- 每个候选只替换自己的 CPU 模块，非 CPU 库统一来自强对照 `fresh-candidate/lib`；不覆盖强对照和原运行时。
- 6 个小样例来自原有 64/512 输入，加中文解释、Python 代码、JSON 和复制型正对照。上限 96 个输出 token，遇 EOG 提前结束。这不是代表性质量或吞吐评测集。

复制型正对照的题目直接提供了待复制文本，因此能够从用户输入提出草稿，这是合法的因果 prompt lookup，但不能证明未知自由文本有类似可预测性。

## 16-token 匹配实测

每个样例 1 轮 ABBA warmup、2 轮正式 ABBA，共 48 个正式请求和 24 个 warmup。全部请求的完整输出与基线相同。本组各样例均输出到 96-token 上限，计时覆盖 95 个 decode token。

| 样例 | M=1 token/s | 真实草稿 token/s | 倍率 | 接受数/提案数 |
| --- | ---: | ---: | ---: | ---: |
| Python 代码 | 22.32 | 21.57 | 0.966 | 无完整草稿 |
| 复制型正对照 | 21.98 | 42.85 | 1.950 | 81.16% |
| 中文解释 | 22.26 | 21.71 | 0.975 | 无完整草稿 |
| 原 512 输入 | 21.99 | 21.14 | 0.961 | 无完整草稿 |
| 原 64 输入 | 22.25 | 21.66 | 0.973 | 无完整草稿 |
| JSON 记录 | 22.31 | 21.64 | 0.970 | 无完整草稿 |

“接受数/提案数”包含未走到的被拒绝后缀，**不是**之前预算公式中的独立条件接受概率 alpha。复制型正对照实际平均每次目标调用产出 2.436 个 decode token。

无命中时的退化不主要来自草稿查询：例如 48-token smoke 的草稿工作合计仅约 0.42 ms，而带快照的 M=1 路径整体约慢 3.8%。因此继续检查 GDN 快照内存路径，而不是只调草稿查表参数。

原始报告：`gui/runs/rk3588-backend-20261019/decode-speculative-ngram/match-16-summary.json`；完整 JSONL、二进制和源码 hash 在同目录。

## 4-token 匹配实测

相同 6 个输入、相同 96-token 上限，另做 48 个正式请求和 24 个 warmup，全部完整输出与基线相同。上游实现提醒过短匹配的质量风险，因此本组作为单独的短匹配探索，不把它静默设成通用默认值；目标模型仍逐 token 精确验证，草稿预测错误只影响时间，不直接成为输出。

| 样例 | M=1 token/s | 真实草稿 token/s | 倍率 | 接受数/提案数 | token/目标调用 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 代码 | 22.34 | 22.47 | 1.006 | 66.67% | 1.044 |
| 复制型正对照 | 22.04 | 51.43 | 2.334 | 83.33% | 3.167 |
| 中文解释 | 22.36 | 21.66 | 0.969 | 0% | 1.000 |
| 原 512 输入 | 22.03 | 21.55 | 0.978 | 16.67% | 1.011 |
| 原 64 输入 | 22.33 | 21.67 | 0.970 | 0% | 1.000 |
| JSON 记录 | 22.34 | 27.76 | 1.243 | 57.78% | 1.377 |

Python 的 0.6% 差异不应当作可靠新增提速。它只有很少的草稿机会；接受数/提案数看似较高，也不能代替覆盖率。复制型任务的提升是真实单请求 causal decode 的端到端计时，不是批吞吐，也不是 teacher forcing；但不能外推到普通问答。

普通解释和原有输入仍有约 2-3% 负收益，不能默认开启整条路线。JSON 获得约 24% 提升，但输入过少，尚不代表同类任务的普遍收益。

原始报告：`gui/runs/rk3588-backend-20261019/decode-speculative-ngram/match-4-summary.json`。两组正式 ABBA 合计 96 个测量请求、48 个 warmup；参考生成和额外 smoke 不包含在该计数中。

## GDN 单状态直接输出

`tools/ggml-rk3588-gdn-single-state.patch` 是独立、非默认的底层实验。

原 CPU GDN 实现只根据容量 K 判断是否使用 scratch。当上下文允许 3-token 回滚时 K=4，即使本轮只执行 M=1，也先在 scratch 更新状态，再复制到唯一实际输出的快照。实际上单位置只会生成 slot 0，其余 slot 仍由调用方保管。

最终补丁只在确切的单位置输入时绕过 scratch，即 `use_scratch = K>1 && n_tokens!=1`；单位置直接在 slot 0 计算，不改变每一行的浮点运算次序，也不删除未来 M=4 所需的快照能力。多位置和空输入均保持原逻辑。减少的是一次完整状态的额外复制，不是降低精度或假设回滚永不发生。额外检查空输入是为了不意外写入本应保持不变的快照区域。

源代码级减少拷贝不等于已测出 DDR 流量下降，未使用 PMU 或功耗数据作此声明。

初版另做独立跨 CPU 模块 ABBA：两边都带小 M FMA，只比较有无单状态补丁，64 个输出 token、原 64/512 输入、2 轮正式和 1 轮 warmup。无快照 M=1 decode 倍率分别约 1.0098 和 1.0001，完整 token 相同；0-1% 的差异只作为未见明显回退的 guard，不声称这是新增通用 M=1 提速。报告在初版目录的 `m1-guard-summary.json`。

最终候选 CPU SHA256：`38512596db9e441f7fdb7da7ba41cb94d212b297c65db50327d114cf609af9b9`。在复制、中文解释和 JSON 三个预先选定输入上，以 4-token 匹配、相同 96-token 上限，再做 24 个正式请求、12 个 warmup，得到：

| 样例 | 本组 M=1 token/s | 直接状态输出 + 真实草稿 token/s | 配对倍率 |
| --- | ---: | ---: | ---: |
| 复制型正对照 | 21.98 | 51.22 | 2.330 |
| 中文解释 | 22.30 | 21.18 | 0.950 |
| JSON 记录 | 22.27 | 27.44 | 1.232 |

JSON 本组约快 23%，复制型约快 133%，仍保持真实生成收益。**中文解释却慢约 5%，不能声称已经消除了低命中回退的开销。** 初版非空输入实验一度测得中文解释 1.010 倍、JSON 1.291 倍，但最终版复测没有稳定重现“回退持平”。初版数据保留在 `decode-speculative-direct-state/`，不与最终版混合取最好值。

这说明删除一次状态拷贝不足以证明整条快照图已经高效；当前只能确认源代码减少了该复制、数值通过，尚未确认稳定的整模隔离收益。需要继续拆分剩余状态搬运、图执行和缓存行为，不能无依据把差异全部归因于空输入 guard、温度或测量噪声。GDN 补丁和整条投机路径均不默认启用。

### 数值与停止条件

- 最终 GDN 探针共 966 组：头维 16/33/128，token 数 0/1/2/4/5，快照 1/3/4/8，序列数 1/2，连续/置换视图，标量 gate/KDA，1/4 线程，以及额外真实头宽的长输入。与原合格 CPU 后端比较，完整算子输出逐字节相同，包括预先填充的未写快照区域；其中 192 组专门覆盖空输入。初版的 774 组非空输入结果也全部通过。
- 完整模型：原 64/512 两个输入，各 32 步完整词表 logits；M=1、M=4 无快照、M=4 三快照均逐位相同。M=1 参考 `.f32` 与先前合格版本也逐字节相同。
- 每个输入 keep=1/2/3，故意构造错误后缀并回滚，恢复一步的完整 logits 与逐 token 及独立快照重放均逐位相同；这不等于比较了全部内部状态的逐字节内容。
- 真实生成三组输入的全部输出逐 token 相同。额外短算术输入在 3 个输出 token 后遇 EOG 停止，4 个正式请求和 4 个 warmup 均相同；没有以 96-token 上限填充终止符。这个极短输入只作停止条件检查，不作速度结论。

最终原始数据与验证 manifest 位于 `gui/runs/rk3588-backend-20261019/decode-speculative-direct-state-v2/`，其中 `selected-summary.json` 是真实生成计时，`verify-check.jsonl` 是独立全 logits/回滚校验，`gdn-check.jsonl` 是算子逐字节校验，`numerical-summary.json` 汇总数值资格。最终构建 manifest 已包含 966 组探针的工具快照和二进制 hash；`validation-manifest.json` 记录执行脚本、语料及额外严格语法检查参数。初版保留在不带 `-v2` 的目录，工具补充 manifest 不混用。

## 复现

```bash
python3 tools/build_rk3588_backend.py \
  --source gui/runs/native-converter-research/llama-cpp-source \
  --patch tools/ggml-rk3588-concat.patch \
  --patch tools/ggml-rk3588-q8-small-m-fma.patch \
  --patch tools/ggml-rk3588-gdn-single-state.patch \
  --output /path/to/new-build

python3 tools/prepare_decode_speculation_cases.py combined-cases.tsv cases.tsv
```

板端固定 CPU governor 前必须创建新的 `rk3588_perf_control.py begin` 快照，设置 EXIT 恢复；不要禁温控或改写原部署。在独立候选目录内运行：

```bash
export LD_LIBRARY_PATH="$PWD/lib"
export LLAMA_BENCH_BACKEND_DIR="$PWD/lib"
taskset -c 4-7 ./benchmark_decode_speculative "$MODEL" cases.tsv 96 2 1 16 adaptive > run.jsonl 2> run.log
python3 summarize_decode_speculative.py run.jsonl --output summary.json
```

最后两个参数分别为匹配长度、策略；完整接口是 `MODEL CASES STEPS ROUNDS WARMUPS MATCH ngram|adaptive|snapshot-only`，其中 `snapshot-only` 用于观察只开启回滚能力的 M=1 成本，`ngram` 不使用冷却门控。语料支持既有 token ID TSV，也支持 `text:` 开头、用 `\n` 转义换行的文本。

汇总器要求完成标记、所有样例完整 ABBA/warmup、逐 token 一致、计时合法，以及调用数/接受直方图/被丢弃输入的一致性；缺少结果不能进入性能报告。

本地回归：75 项，72 通过、3 项因环境依赖跳过。新增真实生成与扩展 GDN C++ 工具均完成实际交叉构建，并通过 AArch64 `-Wall -Wextra -Werror` 严格编译检查。默认性能补丁没有新增 FMA 或 GDN 实验，构建脚本仅纳入新的测量工具及固定上游 n-gram 源码 hash。

2026-10-19 21:53:12 +08:00 最终审计：没有遗留 benchmark/probe 进程，CPU governor 全部恢复 `ondemand`，NPU 为 `rknpu_ondemand`，强对照 CPU SHA256 仍为 `531e98ef2d637bee8f96e15572a826b6bffd49c8159be59c979e1e47c16fc04a`。没有覆盖原部署。审计记录位于最终版目录的 `final-audit.txt`。

## 下一步判断

这条路线证明目标验证内核的余量可以转化为真实生成收益，但不是所有任务都会自动受益。对普通自由文本，下一步需要更准确且足够便宜的草稿来源，同时继续定位低命中时快照图的额外成本；不能拿 oracle 的接受率做实际模型承诺。外部草稿模型、MTP 头、训练或蒸馏都必须单独核算资源和接受率，当前 GGUF 未验证存在可用 MTP 头。

兼容性仍需逐模型、逐量化验收。通用 llama API 和原 GGUF 加载方式不等于所有 GGUF 的小 M 数值语义已经验证；当前结果只属于上述 Q8_0 模型和这组输入。
