# RK3588 通用 GGUF 单请求解码：研究版图与候选突破口

调研截止：2026-10-19。对象：普通自由文本、单请求自回归 decode，优先保留用户提供的 GGUF、原量化含义与现有 llama.cpp 运行时。

本轮覆盖 23 项论文工作，以及作者仓库、官方微内核库和本项目已有证据。它是面向选题的广泛筛查，不是穷尽文献的系统综述，也没有证明某个候选问题“首次被提出”。本轮仅新增研究文档，没有构建新后端、运行新板端性能测试、修改频率或覆盖部署。

## 1. 结论先行

1. **值得继续，但不能把领域名称当作创新点。** 低比特查表、交错权重布局、量化算子编译、异构执行和词表检索，都有直接相关先例。[P01—P11、P18—P20]
2. **最适合先做的工程主线，是原生 GGUF 低比特计算和数据通路。** 需要比较已有 CPU_REPACK、适用的 KleidiAI 内核与查表方法，不能从朴素 GEMV 起步制造收益。[P01、P02、R01、R02、L01、L04]
3. **更接近“少读权重”的高风险候选，是带认证的输出头裁剪。** 它不依赖文本重复或第二个模型，但已有 CSV-Decode；量化数值、认证成本和真实剪枝率都需要重新验证。[P18]
4. **不把 Q8 无损压缩列为主线。** 浮点指数压缩的收益不能直接迁移到 GGUF；ZipNN 明确报告部分 GGUF 量化模型没有压缩收益。[P16、P17]
5. **共享 DDR 既不保证异构并行有效，也不能单凭这一点判其无效。** HeteroInfer 已研究异构内存利用与同步。我们还缺 RK3588 当前路径的分项和硬件计数证据。[P07、L01]
6. **还没有找到经过实测确认的论文级新贡献。** 下一步应先做三个小型、可证伪的实验，而不是继续扩展 GUI、重写运行时或承诺无损两倍。

本报告中的优先级、实验门槛与研究假设均为本项目判断，不是论文结论、国家级大创规定或性能保证。

## 2. 证据、访问深度与数值边界

### 2.1 来源分级

- **E1：本项目实板证据。** 仅说明记录中的模型、量化、输入和构建配置。
- **E2：论文正文相关章节及作者实现说明。** 本轮重点核对 T-MAC、Arm 内核、T-MAN、NeuZip、ZipNN、CSV-Decode；未重新实现或复现作者全部实验。
- **E3：论文摘要、官方会议页或作者项目页筛查。** 其他条目主要用于建立相关工作边界，不据此断言底层细节已经验证。

预印本与正式发表工作在来源表中区分；网页可访问、README 声明支持、论文报告收益和本项目复现成功是四件不同的事。可变仓库仅作调研入口，实施前必须固定提交、依赖、许可证和模型哈希。

HF CLI 查询本轮未在限定等待时间内返回可用内容，文献判断使用下文列出的论文原站、会议官网和作者仓库，不使用自动生成的论文摘要作为证据。

### 2.2 “不改模型”至少要拆成四层

| 层次 | 能承诺什么 | 不能自动推出什么 |
| --- | --- | --- |
| 权重保持 | 不改 GGUF 权重、分块 scale、offset 或码本 | 激活量化、累加顺序和输出都不变 |
| 算子数学保持 | 在实数或无溢出整数运算意义下计算相同函数 | 浮点结果逐位相同 |
| 执行数值保持 | 对约定参考路径保持量化、舍入、FMA 等规则，并通过对应验证 | 已覆盖所有模型、形状和采样器 |
| 输出契约保持 | 例如认证后的 greedy token 相同 | 全词表 logits 相同，或任意随机采样分布相同 |

查表整数分解可以精确，但把查表值再次量化、截断聚合或更换 activation 格式，可能引入新误差。T-MAC 正文明确将 table quantization 和 fast aggregation 作为误差来源；“质量评测接近”不能改写成“原参考逐位相同”。[P01]

## 3. 从本项目实测出发，而不是从理论 TOPS 出发

| 已有事实 | 对选题的约束 | 本地来源 |
| --- | --- | --- |
| 当前强 Q8 CPU decode 约 45—46 ms/token | 新方案必须对强基线，而非旧的低效部署 | L01、L02 |
| 输出头 K=1024、N=248320，Q8_0 权重含 scale 约 270 MB | 大词表输出投影值得单独研究 | L01 |
| 该输出头四大核约 12.67 ms，同缓冲区扫描约 12.26 ms | 仅减少乘加指令很难让这个形状翻倍；未证明硬件 DDR 绝对到顶 | L01 |
| 拆链、跨行流水、预取、固定 2:1 大小核划分没有稳定整模收益 | 不重复这些方案，除非新的测量揭示了不同机制 | L01 |
| 原生 Q4 已有约 30 token/s 的历史实测 | “支持 Q4、达到 30 token/s”不是新贡献；后续仍需同条件重测 | L04 |
| M=4 带快照约 61—62 ms/轮，数值验收只覆盖当前 Q8 模型和输入 | 可保留投机支线，但不能外推通用 GGUF | L02 |
| 最终 n-gram 实验普通中文约 0.95 倍，复制正对照约 2.33 倍 | 复制收益不代表普通自由文本收益 | L03 |

以 45 ms/token、12.67 ms 输出头作示意性 Amdahl 估算：输出头完全免费，整体上限约 1.39 倍；输出头减半，整体约 1.16 倍。这是预算估算，不是新的配对板测结论。

完整 FP32 logits 本身约 0.99 MB，而上述输出头权重约 270 MB。因此“融合 argmax、不输出 logits”主要省去的是结果物化与扫描，不会自动消除全词表权重读取，更不能据此承诺两倍。

## 4. 研究版图

### 4.1 低比特计算、布局与编译

| 工作 | 本轮核实的主要方向 | 对本项目的直接约束 |
| --- | --- | --- |
| P01 T-MAC | CPU 位级查表；与 llama.cpp 集成 | “第一次用 LUT 跑低比特 LLM”不成立；严格数值模式须独立设计和验证 |
| P02 Arm optimized kernels | 多输出交错布局、解包摊销、指令与寄存器优化；另含新码本量化 | 现有强后端已非朴素解量化；新量化收益不能混作原 GGUF 内核收益 |
| P03 T-MAN | NPU 统一低比特布局、查表和流水 | 基于 Snapdragon 向量单元的做法不能直接视作 RK3588 NPU 可执行内核 |
| P04 Vec-LUT | 面向并行 token 的向量查表与缓存访问 | 不是证明普通自回归 M=1 已经获得同样收益 |
| P05 FLUTE | GPU 上 LUT 量化权重的融合计算 | LUT 码本反量化与 T-MAC 的 activation 组合查表不是同一个算法 |
| P06 QFactory | 量化张量抽象、等价图变换及内存加载调度 | “自动生成量化内核”已有先例；简单 autotune 或 dispatch 表不是充分创新 |

固定源码中的 `ggml/src/ggml-cpu/repack.cpp` 已有 Q4_0、Q4_K、IQ4_NL 等重打包与 GEMV 路径；本轮未证明每条路径都在 RK3588 当前模型上被采用。KleidiAI 官方库也已有多种 ISA、tile 和融合变体。[R01、R02]

**候选缺口不是再写一种通用量化格式，而是：在 A76 实际 ISA、原始分块 scale 和参考数值契约约束下，哪些形状能从另一种计算/布局组合中受益？** 这是待验证问题，尚不是已证明的新颖性结论。

### 4.2 异构执行与内存系统

| 工作 | 本轮核实的主要方向 | 不应外推的结论 |
| --- | --- | --- |
| P07 HeteroInfer | GPU/NPU 计算和带宽利用、统一内存同步 | 芯片共享 DDR 不代表并行一定无收益；作者平台收益也不代表 RK3588 必然有收益 |
| P08 Fast on-device LLM / llm.npu | 固定 prompt 分块、outlier 分离及 NPU offload，重点是 prefill | 很高的 prefill 收益不是 M=1 decode 收益 |
| P09 When NPUs Are Not Always Faster | 分离通信、量化、计算和 fallback 成本 | “NPU 必然更快”以及“prefill 必然该上 NPU”都要实测 |
| P10 Is Your NPU Ready | 跨框架、跨后端及硬件微基准，强调执行和调度差异 | 理论 TOPS、单个算子时间和整模型效率不能等同 |
| P11 FlexNPU | Ascend 上透明虚拟化和 prefill/decode 共置 | 服务端多请求资源利用不是当前单请求延迟问题 |

P10 的所查版本为 2026-10-16 的 v2，在本报告截止日期内；页面注明未来会议录用信息，本报告不将其写成会议已经举行。

值得借鉴的是分项方法，而不是照搬加速比：必须分别记录 CPU 计算、NPU 执行、cache 同步、activation 量化、提交/等待和 fallback。仅有总时间无法判断优化应发生在哪一层。[P09、P10]

### 4.3 稀疏、预测和超内存执行

| 工作 | 本轮核实的主要方向 | 与原始 GGUF 精确执行的差别 |
| --- | --- | --- |
| P12 PowerInfer-2 | 面向手机的神经元级执行和异构/存储协同 | 依赖模型及工作负载特征，不能当作任意 dense GGUF 的通用无损开关 |
| P13 TEAL | 按幅度引入 activation sparsity，无需重新训练 | training-free 不等于 execution-exact，跳过小而非零的值改变函数 |
| P14 Deja Vu | 预测上下文相关的 attention/MLP 稀疏子集 | 近似输出与质量保持不等于原 logits 逐位相同 |
| P15 LLM in a flash | 超出 DRAM 容量时按需读取、窗口复用与连续加载 | 对比朴素 flash 加载的收益，不能搬到当前常驻内存的 0.8B 模型上 |

这类工作可以作为明确允许精度变化、模型转换或大模型超内存场景的支线。当前主线不将它们伪装为原模型无损提速。

### 4.4 无损权重压缩

| 工作 | 本轮核实的主要方向 | 对本项目的判断 |
| --- | --- | --- |
| P16 NeuZip | 利用浮点指数低熵做无损压缩；另有用于推理的有损 mantissa 变体 | 不应将论文所有推理结果归为严格无损，更不能自动迁移到 Q8/Q4 字节流 |
| P17 ZipNN | 浮点权重的无损表示与传输/存储压缩 | 论文明确报告其测试中的部分 GGUF 没有压缩收益；先测数据，不先写解码内核 |

需要纠正前期讨论的权重：**“对原 Q8 再压缩并融合解码”目前是低优先级的可压缩性检查，不是已经有根据的突破主线。** 若原生权重流几乎不可压缩，索引、分块和解码还会增加成本。[P17]

文件压缩率也不等于逐 token 的有效带宽收益：随机可访问性、分块元数据、额外内存占用及解码周期都必须计入。

### 4.5 大词表输出头

| 工作 | 本轮核实的主要方向 | 精确性判断 |
| --- | --- | --- |
| P18 CSV-Decode | 簇中心/半径上界、子词表、认证和 fallback | 区分 exact top-k 与有界误差 softmax；后者不是原随机采样分布严格不变 |
| P19 FlashHead | 聚类检索、候选探测、采样及选择性量化 | 保持评测准确率不等于每步 argmax 或完整分布精确保持 |
| P20 Vector index output embeddings | HNSW 候选检索，面向 CPU、小模型大词表 | 作者明确是 approximate retrieval，不能直接归类为无损输出头 |

因此，“把输出头变成向量检索”以及“用几何上界认证词表裁剪”都已有先例。真正可能继续研究的，是原生 GGUF 数值契约下的认证成本与内存收益，而不是重新命名上述方法。

CSV-Decode 公开材料需进一步审计：论文同时给出 exact top-k 和 epsilon-softmax 的停止分支，仓库示例也含草稿/目标模型参数。应先确认实际调用链只测试了哪个模式，不能把 README 的整体加速数字直接认作“单请求、无草稿、严格 greedy”收益。[P18、R04]

### 4.6 KV、线性状态与多 token 路线

| 工作 | 本轮核实的主要方向 | 当前适用边界 |
| --- | --- | --- |
| P21 KIVI | 非对称低比特 KV cache | 对长上下文/较大 batch 有意义；会改变 cache 数值，不能混作权重内核无损优化 |
| P22 TFLA | 线性 RNN/xLSTM 的分块及 GPU 中间状态 IO 优化 | 不能将长序列 GPU 内核收益直接推广到 A76 上 GDN 的 M=1 递推 |
| P23 Speculative sampling | 草稿与验证、拒绝纠正，保持目标分布的算法 | 保留支线；本地 greedy 工具尚不能声称任意随机采样分布保持 |

Qwen3.5 当前研究对象含 recurrent 与 attention 部分，不能把全模型都按传统 attention KV 增长分析，也不能反过来说 KV 完全不重要。需要按层类型和上下文长度分开计时。[L02、L03]

## 5. 哪些“创新点”现在不成立

| 想法 | 直接相关工作 / 现成基础 | 除非进一步证明，否则只是 |
| --- | --- | --- |
| 用 LUT 替代低比特乘法 | P01、P03、P04 | 移植或工程实现 |
| 权重交错、解包摊销、NEON 手写 | P02、R01、R02 | 微内核调优 |
| 自动挑 tile、内核和量化路径 | P01、P06 | 调参框架或 dispatch |
| CPU/NPU 混合执行、阶段路由 | P07—P10、本项目已有后端 | 已知系统设计的适配 |
| 权重常驻、buffer 复用、少提交 | 既有本地报告和运行栈 | 工程优化；仍有价值但不能直接称全新方法 |
| 用 ANN 跳过大部分输出词表 | P19、P20 | 已有近似检索路线 |
| 上界认证后跳过词表簇 | P18 | 已有算法思路，需寻找真实差异 |
| 将 Q8 变为 Q4 再比较速度 | 量化技术与现有 GGUF 支持 | 更换数值目标，不是同目标无损后端收益 |
| 普通界面、聊天、模型管理 | 现有应用层 | 展示与产品工程，不是底层研究贡献 |

“已有”不等于不值得做。应先复用它获得强对照，再判断是否存在已有方法没有解决的具体约束。

## 6. 推荐的三个可证伪实验

### 实验 A：原生 Q4 的精确整数 LUT 与现有点积路径对照

**研究假设：** 对部分真实 GEMV 形状，在保留原量化值、activation 量化及块级浮点累加规则时，整数查表与位平面布局可以降低解包/计算开销。

实施边界：

1. 从 Q4_0 开始，不宣称同样实现天然覆盖 Q4_K、IQ4_NL。保持每个 K32 的原始 scale；不添加 LUT 的二次有损量化。
2. 使用参考路径实际量化后的 activation 构表。整数域等价必须证明无溢出；块内可精确重组，块间保留参考 FMA 顺序。
3. 复用 ggml 的加载、量化、线程池和 fallback，只替换可验证的内核路径。避免新增第二个线程池。[P01]
4. 测真实 shape、缓存内外、单核/四大核、尾块和极值；将构表、activation 准备、packing 的成本分开并计入相应指标。
5. 对照现有 CPU_REPACK，以及语义匹配、ISA 可用的现成内核。不将 i8mm、SVE/SME 设备的成绩当成 A76 可达到的结果。

**继续条件：** 至少在有整模权重占比的形状上稳定胜出，且不是只在小缓存、单线程或不计构表时胜出。

**停止条件：** 严格模式的构表和宽整数查表抵消收益；只在改变数值目标后获胜；或输出头已受读取限制且其他形状不足以改变端到端结果。

这只是研究假设。T-MAC 已有 LUT，本实验首先确认是否存在值得研究的受约束空间，而不是先宣布发明新算法。

### 实验 B：量化感知的认证输出头，先离线否证

**研究假设：** 对当前大词表模型，可以不依赖草稿，在严格 greedy 契约下安全跳过部分原始输出头权重。

第一步不是写 NPU 内核，而是导出代表性自由文本轨迹的最终 hidden、参考 activation 量化结果和目标 logits，只作为离线分析集。以时间或请求分割校准/测试集，不读取待生成未来 token 作为线上决策信息。

先测：

- 簇/分块界在原始量化权重上的紧度、认证成功率与需要读取的权重比例。
- metadata、簇分数、索引、候选 gather 和 fallback 的总成本，而非仅看候选 token 数。
- 中文、英文、代码、数字、罕见词、长上下文等输入上的 p50/p95 和最坏回退。

严格模式必须覆盖原执行数值的舍入误差，处理并列 argmax、NaN/Inf、bias 和 logit 变换。若支持 grammar、重复惩罚或其他 sampler，认证必须针对变换后的分数；做不到就走完整输出头。

**必须区分：** 认证 greedy 相同不等于生成完整 logits，也不等于 softmax/top-p 分布完全相同。先只提供受限的 greedy 快路径，原 API 的全 logits 请求保持回退。

**继续条件：** 严格认证后仍能跳过足够多的实际权重读取，且整体成本明显低于当前约 12.7 ms 的完整输出头。

**停止条件：** 高维界过松、几乎全表展开，或访问离散化和认证成本吞掉节省；不通过放松正确性门槛来保住“无损加速”说法。

输出头单独优化的 Amdahl 上限见第 3 节，不能把这一条写成当前整模两倍主张。

### 实验 C：完整 M=1 数据通路与状态成本归因

**研究假设：** 除去必要的矩阵权重读取，当前路径仍有值得消除的重复访问、状态物化或同步。

采用节点、线程和内存三个视角：

- 节点：GEMV、activation 量化、norm、GDN/attention、CONCAT、logits/采样分项。
- 线程：有效计算与屏障等待，固定四大核和其他策略分开测。
- 内存：可用时记录 PMU 的 cache/TLB/周期事件；只有取得可解释的总线计数，才宣称 DDR 实测流量。探针扫描吞吐、静态字节估计与总线流量分别标注。

硬件/内核若不暴露某项计数，明确报告缺失，不用图权重体积替代。先验证 tracer 自身开销，性能准入使用无 tracer 构建。[L01、P09、P10]

根据结果选择一项局部融合或状态布局变更；只削减已定位成本。不预设“persistent executor”“零拷贝”这类名称必然带来收益，不把当前图执行器全部重写。

**继续条件：** 一个明确、可重复且可归因的开销项，在合法变换后稳定下降，并转化为完整模型收益。

**停止条件：** 开销实际很小、缓存局部性变差或融合破坏数值/可回退能力。此前 GDN 删除复制未确认稳定整模新增收益，必须作为负对照保留。[L03]

## 7. 优先级与依赖

| 顺序 | 工作 | 理由 |
| --- | --- | --- |
| 0 | 更新强基线和 M=1 成本分解 | 避免优化已有强内核已解决的问题；也是 A/B 的解释基础 |
| 1 | 实验 A，原生 Q4 小范围内核 | 最接近通用 GGUF、无需训练，现有工具最容易承接 |
| 2 | 实验 B，先做离线界和认证率 | 更可能真正少读权重，但高风险；失败应早发生 |
| 3 | 实验 C 中测得最显著的一项融合/状态优化 | 有明确归因后实施，不先造新执行器 |
| 后续 | 原语级条件满足后再研究异构协同 | T-MAN 的 NPU 向量查表前提不能无证据搬到 RKNPU |
| 旁线 | 已有投机、长上下文 KV、有损稀疏 | 分别保留功能和研究价值，不作为本轮原模型 M=1 主线 |

无损压缩仅先做小样本熵与压缩率检查，不投入一套新编码格式。自动代码生成也不是当前起点：先确认某个手工可验证的内核/数据流方案真的存在优势。

## 8. 从工程成果升级为研究成果，还缺什么

不能只写“我们比原版快”。需要同时补齐：

1. **具体差异。** 与 T-MAC、Arm 内核、QFactory 或 CSV-Decode 的关键差异是什么？不能只回答“换了板子”。
2. **可解释机制。** 为什么在特定形状/量化下胜出，为什么其他配置不胜出？
3. **贡献拆分。** 计算方法、权重布局、线程调度各贡献多少；不能只给组合最好结果。
4. **泛化边界。** 至少跨架构和量化验证；若主张 ARM 平台通用，还需第二种 ARM 设备。现在只有 RK3588 的结果不足以支撑跨平台结论。
5. **完整代价。** 报告构建/预打包时间、RSS、额外权重副本、冷启动与稳态，以及支持的采样模式。

在没有新实验前，建议暂用宽一些的项目题目“面向 ARM 边缘平台的 GGUF 量化推理优化与验证”，不要提前锁定“精确 LUT”“认证词表”必然成功。最终论文题目应由被验证的方法决定。

## 9. 统一实验协议

- **数值轴与性能轴分开。** 同一个原始 GGUF 对照；不同 bit-width、activation 或质量模式分别列组。严格参考要求不能被“这几个 token 一样”替代。
- **模型矩阵。** 当前混合 GDN/attention 模型外，增加可获得的纯 Transformer 对照；按内存预算选择小模型与较大模型。具体权重、许可证和 tokenizer 在下载前核对。
- **量化矩阵。** 先 Q4_0 与 Q8_0；再按实际代码支持扩展 Q4_K/IQ4_NL。不能用内核名称推断整模型所有层采用相同量化。
- **输入矩阵。** 中英文解释、开放问答、代码、数学、罕见 token；短/中/长上下文分组。复制和模板文本仅作正对照。
- **统计。** 串行 ABBA、warmup、多个独立请求，报告样本数、分布与端到端 ms/token。长上下文不同位置不能混为同一个固定工作量。
- **指标。** TTFT 与 decode 分开；内核时延与单请求延迟分开；多请求吞吐不冒充单请求加速。没有电源测量或可信能量计数，就不报节能百分比。
- **环境。** 固定构建、ISA、核绑定、模型/侧车 SHA、上下文与 sampler；不超频、不禁温控，临时 governor 修改必须新建快照并恢复。
- **部署。** 独立目录，不覆盖原部署和强对照；新路径明确 capability gate 和原生 CPU fallback。

## 10. 文献与实现索引

以下为原始来源入口。E2 表示核对了与本问题有关的正文段落/实现说明，不代表逐页审稿或成功复现；E3 仅表示摘要/官方简介筛查。除注明外，不凭 arXiv 页面存在认定正式发表。

### 10.1 论文

| 编号 | 工作 | 核查层级与标识 |
| --- | --- | --- |
| P01 | T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge | E2；EuroSys 2025；`https://arxiv.org/html/2407.00088v2` |
| P02 | Highly Optimized Kernels and Fine-Grained Codebooks for LLM Inference on Arm CPUs | E2；`https://arxiv.org/html/2501.00032` |
| P03 | T-MAN: Enabling End-to-End Low-Bit LLM Inference on NPUs via Unified Table Lookup | E2，架构与接口相关章节；`https://arxiv.org/html/2511.11248v1` |
| P04 | Vec-LUT: Vector Table Lookup for Parallel Ultra-Low-Bit LLM Inference on Edge Devices | E3 及正文动机；`https://arxiv.org/abs/2512.06443` |
| P05 | Fast Matrix Multiplications for Lookup Table-Quantized LLMs（FLUTE） | E3；`https://arxiv.org/abs/2407.10960` |
| P06 | QFactory: Accelerating Quantized Large Language Model Serving with Qtile Graphs | E3；USENIX ATC 2025；`https://www.usenix.org/conference/atc25/presentation/zhang-qihao` |
| P07 | Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference（HeteroInfer） | E3，承接前轮综述；`https://arxiv.org/abs/2501.14794` |
| P08 | Fast On-device LLM Inference with NPUs | E3，承接前轮综述；`https://arxiv.org/abs/2407.05858` |
| P09 | When NPUs Are Not Always Faster: A Stage-Level Analysis of Mobile LLM Inference | E3，承接前轮综述；`https://arxiv.org/abs/2605.27435` |
| P10 | Is Your NPU Ready for LLMs? Dissecting the Hidden Efficiency Bottlenecks in Mobile LLM Inference | E3；v2 于 2026-10-16 修订；`https://arxiv.org/abs/2607.05475v2` |
| P11 | FlexNPU: Transparent NPU Virtualization for Dynamic LLM Prefill-Decode Co-location | E3；`https://arxiv.org/abs/2606.04415` |
| P12 | PowerInfer-2: Fast Large Language Model Inference on a Smartphone | E3；`https://arxiv.org/abs/2406.06282` |
| P13 | Training-Free Activation Sparsity in Large Language Models（TEAL） | E3；`https://arxiv.org/abs/2408.14690` |
| P14 | Deja Vu: Contextual Sparsity for Efficient LLMs at Inference Time | E3；`https://arxiv.org/abs/2310.17157` |
| P15 | LLM in a flash: Efficient Large Language Model Inference with Limited Memory | E3；`https://arxiv.org/abs/2312.11514` |
| P16 | NeuZip: Memory-Efficient Training and Inference with Dynamic Compression of Neural Networks | E2，压缩方法与有损变体；`https://arxiv.org/html/2410.20650` |
| P17 | ZipNN: Lossless Compression for AI Models | E2，量化模型相关段落；`https://arxiv.org/html/2411.05239` |
| P18 | CSV-Decode: Certifiable Sub-Vocabulary Decoding for Efficient Large Language Model Inference | E2，几何界、认证算法与实现说明；`https://arxiv.org/html/2511.21702` |
| P19 | FlashHead: Efficient Drop-In Replacement for the Classification Head in Language Model Inference | E3；`https://arxiv.org/abs/2603.14591` |
| P20 | Accelerating LLM Inference via Vector Index Based Output Embeddings | E3；`https://arxiv.org/abs/2608.27460` |
| P21 | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | E3；`https://arxiv.org/abs/2402.02750` |
| P22 | Tiled Flash Linear Attention: More Efficient Linear RNN and xLSTM Kernels | E3；`https://arxiv.org/abs/2503.14376` |
| P23 | Accelerating Large Language Model Decoding with Speculative Sampling | E3，补充方法边界；`https://arxiv.org/abs/2302.01318` |

### 10.2 官方/作者实现

- R01：llama.cpp，`https://github.com/ggml-org/llama.cpp`。本项目数值与性能对照仍使用固定提交 `23b0202a189c44a54625aadcb37a946dd1d6278d`，不是把可变主分支假装成当前已测基线。
- R02：KleidiAI，`https://github.com/ARM-software/kleidiai`。所查 GitHub 首页声明为 Arm GitLab 仓库的只读镜像；实际采用时还需核对来源、版本和适用 ISA。
- R03：T-MAC/T-MAN，`https://github.com/microsoft/T-MAC`。仅作为作者实现入口，未在板端新增复现。
- R04：CSV-Decode，`https://github.com/FastLM/CSV-Decode`。本轮核对 README 与公开目录；未声称已经审计全部数值路径或复现其速度。

### 10.3 本地证据

- L01：`doc/RK3588_DECODE_KERNEL_RESEARCH.md`，含形状、内核负结果、扫描吞吐与数值资格。
- L02：`doc/RK3588_DECODE_VERIFY_RESEARCH.md`，含 M=4 的数值、快照与回滚验证。
- L03：`doc/RK3588_DECODE_SPECULATIVE_RESEARCH.md`，含真实文本生成、GDN 实验及最终负结果。
- L04：`doc/RK3588_GGUF_ACCELERATION.md`、`doc/LIGHTWEIGHT_PERFORMANCE_ENGINE.md`，含原生 Q4 与 CONCAT 基线。
- L05：`doc/RK3588_PACKED_WEIGHT_BACKEND.md`，含 KleidiAI 重量化边界与安全组合验证。
- L06：`doc/EDGE_NPU_RESEARCH_SURVEY.md`，前轮实现路线与 NPU 研究综述；本报告不替代其平台支持边界。

## 11. 仍未解决的问题

- 未复现 T-MAC/Vec-LUT 对当前强基线的实际收益，不能判断其在 A76、当前量化和模型上的最终优势。
- 未取得完整 M=1 路径的硬件内存计数，不能认定整板或整个模型已经达到 DDR 上限。
- 未确认当前 GGUF 输出头在严格量化数值界下有足够的可认证剪枝率。
- 未审计 CSV-Decode 全部代码和实验设置，不将其 README 的倍率作为本项目预算。
- 未证明候选 A/B/C 超越已有工作的具体新颖性，也未因此承诺论文、竞赛或项目立项等级。

**最终建议：以数据通路诊断为底座，优先验证原生低比特内核，把认证输出头作为高风险探索。先用小实验淘汰不成立的想法，再决定研究题目，而不是先决定“要发什么级别论文”再挑最好看的数字。**
