# 边缘 NPU 研究选题综述：RK3588 与 Ascend 310B

调研日期：2026-10-11。用途：为新疆大学本科大创选题比较研究问题、已有工作和实验可行性。

本轮覆盖6篇代表性论文、多条公开实现路线及相关官方支持文档。方法为公开论文、作者仓库、官方接口与本项目已有报告的交叉核查。本轮没有部署新的后端、安装驱动或执行硬件实验。下文的“推荐”“风险”属于选题判断，不是国家级立项保证。

## 1. 调研后的结论

1. RK3588已有多套开放运行栈、编译器和GGML后端。“让NPU运行大模型”“常驻权重”“CPU/NPU混合执行”本身不能作为未经比较的创新点。[R03—R08]
2. 昇腾310B存在有官方依据的接口支持缺口，尤其是Recurrent Gated Delta Rule；但这证明的是特定接口的目标产品不支持，不证明所有替代实现均不存在。[D01]
3. 通用异构调度、分块、数值与性能联合调优已被论文研究。需要限定到具体工作负载、约束和新增方法。[P01—P06]
4. 以当前设备和前期成果，RK3588仍适合先做低成本问题定位；310B更适合在落实设备与导师后做明确算子适配。
5. 建议保留两个有条件的主候选：RK3588混合注意力执行边界/状态管理，310B线性注意力递推核函数。前者还需发现未被现有实现解决的可复现问题，后者已有官方接口缺口证据但还没有本项目实测。

我对前一轮建议的调整是：不直接以“CPU/NPU协同调度优化”作为已经具有明显创新性的最终题目。它是技术领域，选题还需给出更具体的问题。

## 2. 证据等级与术语边界

| 证据 | 能说明什么 | 不能说明什么 |
| --- | --- | --- |
| 官方API产品支持表 | 某版本、某接口对某产品类别的支持情况 | 芯片在数学上完全不能执行对应运算 |
| 开源仓库代码与README | 存在公开实现路线、声明的能力与约束 | 所有模型可用、作者性能结果已被我们复现 |
| 论文实验 | 作者在指定设备/软件/输入下的结果与方法 | 相同速度、功耗或瓶颈在另一款NPU上必然成立 |
| 本项目板端报告 | 已测试配置和任务的结果 | 任意结构、长上下文、完整开放运行时均已可用 |

“接口补齐”“融合优化”“完整模型支持”“独立编译”“跨平台转换”是不同目标。尤其是：

- 可运行基础Matmul，不等于完整模型推理可运行。
- 有开放ONNX/JAX编译器，不等于能导出被官方RKLLM Runtime接受的`.rkllm`。
- 有某种精度的接口参数，不等于所有指令、形状和融合路径均支持该精度。
- 没有搜到社区实现，不构成“首次”的证据。

公开页面来自可变分支，结论反映本次读取的内容。正式复现前需固定代码提交、工具版本、驱动与模型文件哈希。

## 3. 实现路线：已有工作做到哪里

### 3.1 RK3588

| 实现路线 | 公开能力 / 本轮核查范围 | 与我们的研究的关系 |
| --- | --- | --- |
| 官方RKLLM | 本轮README仍标注1.3.1；更新记录包括线性注意力缓存复用。[R01] | 整模型基线；不要把缓存复用概念当作全新提出 |
| rk-llama.cpp / RKNPU2 | GGML后端、量化与多核等能力；通过RKNN用户态库执行。[R02] | 应比较的现成混合后端，公开代码不等于用户态执行链完全开放 |
| iwagumi | 直接使用RKNPU DRM；GGML适配、权重策略、常驻缓存；默认预填充NPU/单token解码CPU。[R03] | 我们已验证其矩阵API；已有缓存、路由和分块需作为基线 |
| OpenNPU | 作者提供ONNX/JAX图到寄存器命令的编译运行路线及GPT-2/SigLIP示例；README列出若干固定Matmul形状与内核补丁条件。[R04] | 独立图编译已经有先行实现；不能宣称“首个开放RK3588编译器” |
| Linux rocket + rocket-userspace + ggml-rocket | 内核负责缓冲与提交；用户态实现矩阵、归一化、激活及编码器等，GGML后端卸载部分计算。[R05—R07] | 开放基础算子覆盖已较广；内核/接口与我们现有BSP不同，部署兼容性要核实 |
| Mojo24x7 的 rk-llama.cpp 分支 | 作者报告MoE、跨板执行与混合模型集成，包含撤回的性能数字及方法修订。[R08] | 执行边界、融合失效和实验偏差已有具体案例，不能把同一个已修问题重做为原创贡献 |

这些行是实现路线概览，不是性能排名。不同仓库使用的模型、量化、频率、内核和CPU基线不同。

两项特别值得注意的作者记录：

- OpenNPU README中出现不同SigLIP速度对比，以及“CPU (RKLLM)”这类需要进一步澄清的基线说明；本报告不转引其加速比作平台结论。[R04]
- Mojo分支撤回过重复提示词造成的解码加速数字，指出页缓存可改变结果；同一README仍保留旧故障机制描述，但环境变量表已注明`LLAMA_RECURRENT_ON_CPU`在当前上游冗余、待移除。因此它是复现与对照入口，不能认定问题在当前版本仍未解决。[R08]

### 3.2 Ascend 310B

| 实现路线 | 公开能力 / 限制 | 选题含义 |
| --- | --- | --- |
| Ascend C / AscendCL / ATB | 有自定义算子路线；部分高阶接口限制目标产品，普通RMSNorm有ATB实现。[D02—D05] | 可从明确接口/形状/融合缺口入手，已有组合实现应做基线 |
| 官方PyTorch Adapter | 本轮源码安装支持列表将Atlas 200I/500 A2列为不支持。[R10] | 不应把普通TorchNPU安装当成已验证起点；单算子C++调用更易隔离问题 |
| Orange Pi vLLM社区适配 | 作者声明310B1上的模型适配及融合反量化内核；当前release对模型可用性有限制，部分Qwen可加载但输出异常。[R11] | 不能宣称310B完全没有大模型/量化矩阵实现；源码完整性和精度仍要核实 |
| CANN算子源码 | 官方GDN API给出了源码入口，但本轮GitCode仓库全文访问失败。[D01] | 已有算法实现与服务器版本可研究，310B适配不能说成新发明GDN算法 |

## 4. 代表性论文与重复工作风险

| 论文 | 研究对象与已有方法 | 对我们选题的提醒 |
| --- | --- | --- |
| Fast On-device LLM Inference with NPUs，ASPLOS 2025 [P01] | 高通手机；提示分块、异常值处理和异构块调度 | “分块+CPU/NPU调度”已有系统方法；不能直接复制并换平台名 |
| Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference，SOSP 2025 [P02] | 高通手机；层级/张量级异构执行和硬件特征分析 | 需定义与既有切分方法不同的约束与方案 |
| When NPUs Are Not Always Faster，2026预印本 [P03] | Snapdragon 8 Gen 3；算子调用开销、管线分解与回退分析 | 测量方法可参考；其预填充/解码结论不能外推到RK3588或310B |
| Budget-Constrained Multi-Stage Search…Ascend 310B，Applied Sciences 2026 [P04] | 310B1上的部署配置搜索，测试包含ResNet-18等网络 | “有限预算下自动搜索部署配置”已有直接310B相关研究 |
| Sereno，OSDI 2026 [P05] | 手机LLM与前台任务的共享带宽争用 | 联合工作负载/QoS也有先行研究；RK视频任务场景需另验证机制 |
| FlexNPU，2026预印本 [P06] | Ascend用户态虚拟化与P/D共置，包含910C大规模部署 | 不是310B算子实现证据；其规模和资源不能作为本科边缘设备课题的验收目标 |

P02的arXiv题目与较早索引中的HeteroLLM名称不同；当前v2标注SOSP 2025，系统名称为HeteroInfer。来源表以同一arXiv编号的当前页面为准。除明确可确认的会议/期刊信息，其他条目按预印本处理。

以上论文不是穷尽列表。没有据此宣布任何拟定方向“从未被研究”。

## 5. 可确认的310B接口缺口

下表中的310B目标类别均指官方支持表中的Atlas 200I/500 A2。具体板卡的软件配套仍须确认。

| 能力 | 已有官方证据 | 替代路线与限制 |
| --- | --- | --- |
| Recurrent Gated Delta Rule | CANN 9.1.X `aclnnRecurrentGatedDeltaRule` 标为不支持。[D01] | 可研究基础算子组合与自定义核函数；仍需确认软件包和社区现状 |
| Add + RMSNorm融合 | CANN 8.5.0 `aclnnAddRmsNorm`不支持；ATB 8.2.RC1限制普通NORM模式。[D02,D03] | 普通Add+RMSNorm是候选功能基线，性能收益未知 |
| 非连续张量RMSNorm | ATB 9.0 `RmsNormWithStrideOperation`不支持。[D04] | 先做连续化再归一化是候选基线；需证明真实模型存在拷贝开销 |

补充修正：不能把310B笼统描述为“不支持BF16”。CANN 8.5.0 Matmul文档对目标产品列出了BF16与FP32等数据组合，但具体API和指令有各自约束。[D05] 因此FP16输入/FP32状态只是可比较的设计选项，不是未经验证就必选的路线。

普通RMSNorm和普通RoPE均不能直接写成整个310B生态的缺失算子。有关未确认的卷积、SwiGLU或其他融合形式，暂不作为已确认研究缺口。

## 6. 推荐的候选研究问题

以下是候选方案；优先级是根据当前设备、前期工作和风险作出的判断。

### A. RK3588：混合注意力模型的执行边界与状态管理

**暂定题目：** 面向RK3588的混合注意力模型执行边界与状态缓存优化研究。

**问题依据：** Qwen3.5-0.8B具有18层Gated DeltaNet和6层完整注意力。[D06] 公开后端已有异构放置导致融合路径失效的历史案例，说明后端边界和算子是否支持不是同一个问题。[R08]

**拟研究方法：** 将状态所有权、连续布局、精度约束和融合边界纳入执行计划，尽量避免拆散必须共同放置的算子；在内存预算内决定缓冲复用与放置。

**关键前提：** 先在当前上游和现有后端复现未解决的新问题。若只能复现旧版本的已修bug，不能据此确定创新点。

**基线：** 固定CPU、现成混合后端、现有状态/融合策略。比较逐层误差、连续token状态、TTFT、TPOT、传输与分配次数、峰值内存。

**风险：** 我们尚未运行完整开放GGUF模型；现有官方Runtime测试仅上下文128。长提示词实验需扩展对应模型/计划或使用另外的完整后端，不能用现有文件冒充长上下文实验。

**当前判断：** 最适合先低成本定位问题，但尚不能声称已发现新的性能缺口。

### B. 310B：线性注意力递推核函数与状态缓存

**暂定题目：** 面向昇腾310B的线性注意力递推算子实现与状态缓存优化。

**问题依据：** 官方接口支持表给出明确缺口，与Qwen3.5模型需求相关。[D01,D06]

**首阶段范围：** 固定batch=1、单token、16个头、头维度128；核对源模型归一化、衰减、缩放、门控顺序和状态布局后，建立单步与多步CPU参考。是否采用FP16、BF16或FP32状态，由误差与性能实验决定。

**拟研究方法：** 状态矩阵分块、搬运与计算流水、更新融合、累加精度和缓冲复用。仅适配公开服务器代码形成移植贡献；若提出新Tiling/状态方法，还需要独立对照。

**基线：** CPU参考、设备基础算子组合、已有可用社区实现。用连续时间步误差、内存和端到端耗时评价；不能只用单次随机输入。

**风险：** 设备未落实，工具链/驱动组合未验证。接口缺失不保证核函数更快，也不保证补一个算子就能部署完整Qwen3.5。

**当前判断：** 问题证据比A更直接；落实设备与导师后可作为核心候选。

### C. RK3588：有限范围的RKLLM执行计划独立生成

**暂定题目：** RK3588 FP16语言模型执行计划生成与Runtime兼容性验证。

**问题依据：** 本项目转换仍复用官方程序。已有开放图编译器不能直接等同于已支持官方`.rkllm`程序生成。[R04,M01]

**首阶段范围：** 固定普通Llama、单核、FP16，依据结构和资源约束生成张量/任务/地址描述以及寄存器命令。最终允许至少一组不同于参考模型的新配置，证明不是只改权重。

**新增贡献应有：** 计划合法性约束、分块/缓冲方法、接口兼容性验证。编码、开放图编译等已有工作必须归属清楚。

**关键前提：** 本轮没有穷尽确认其他项目是否可生成官方格式，因此不宣称格式生成能力的“首次”。

**风险：** 需要跨越官方格式和Runtime加载约束；仍有未知字段和闭源执行行为。工作量和成功风险高于A/B，不宜承诺完整Qwen或完整Toolkit替代。

**当前判断：** 与原项目关联最强、技术深度高；适合作为高风险扩展候选。

### D. 310B：带Stride的归一化与门控融合

**范围：** 锁定具体图中的非连续输入和调用开销，以官方组合方式为基线，研究尾块处理、连续化融合和归约精度。[D03,D04]

**当前判断：** 适合先学习工具链、形成小型实验成果；若只支持一个对齐的FP16形状，作为主课题的研究贡献可能较弱。

### E. RK3588：推理与视频任务的共享带宽/QoS

**范围：** 在真实视频检测或解码工作负载与LLM共存时，测帧时延、尾延迟、TTFT/TPOT、带宽代理指标；研究可控批量和让出策略。

**当前判断：** 有现实场景，已有Sereno等先行研究。[P05] 只有验证RK3588上的实际干扰与机制差异后才值得继续，不能直接照搬手机硬件的NPU优先级解释。

## 7. 不建议单独作为研究创新点的内容

- 给已有后端增加界面、安装器或模型下载。
- 仅实现已有普通RMSNorm、RoPE或Matmul。
- 仅增加常驻权重缓存、固定分块或CPU/NPU阈值开关。
- 仅将现有仓库重新编译到另一块板。
- 仅挑选最好看的热缓存速度或提高NPU占用率。

这些工作可作为系统工程的一部分，仍有使用价值；研究贡献需要另外明确。若某项工程方法解决了此前未验证的兼容性或正确性问题，也可通过清楚的实验形成贡献，不能只按代码行数判断。

## 8. 问题筛选与验收建议

### 8.1 先设置继续/停止条件

| 候选 | 继续研究的条件 | 需要调整的情况 |
| --- | --- | --- |
| A：RK混合注意力 | 当前版本仍有可复现的放置、状态或开销问题，且可比较现有修复 | 只有旧bug，或当前默认方案已消除目标问题 |
| B：310B递推算子 | 获得稳定设备与配套工具，基础参考和调用可运行 | 工具版本无法支持目标，或已有实现可完整覆盖且无新问题 |
| C：RKLLM程序生成 | 能在受控样本上生成并加载一个合法任务/程序，逐步扩展 | 必需字段长期无法确认，目标范围无法收敛 |
| D：融合/stride | 真实图有重复布局拷贝/调用成本，并有同语义基线 | 布局已连续、现有融合覆盖，或代价不占主要部分 |

### 8.2 实验至少记录这些变量

- 芯片、内存、系统、驱动、编译器、代码提交和模型哈希。
- 相同输入token序列、聊天模板、停止规则和实际输出长度。
- 预填充与解码分开测量；加载时间和首次编译单独列出。
- 冷/热缓存状态；超内存模型需要不同提示词以识别页缓存偏差。
- CPU线程/绑定、频率、散热、NPU频率与功耗测量方法。
- Host端到端耗时与核函数耗时；同步位置、实际提交和回退路径。
- 峰值内存、缓冲与权重缓存大小，数值误差和模型质量。
- 重复测量、统计分布和失败案例；消融保持其他条件一致。

本节是未来实验设计，本轮没有新增或运行这些测试。

## 9. 平台选择与申报表述

现阶段建议：先利用已有RK3588建立当前后端的完整模型基线，验证A的具体问题；同时通过导师确认310B设备是否可持续访问。若A没有新问题而B资源到位，转向310B是合理的，不必因为已有RK代码而强行坚持。

申报书应明确分开“已完成前期工作”和“拟研究方法”。已有RK转换成果可以证明团队基础，不能写成已经完成310B算子适配。国家级项目的遴选与学校条件另行核实，本报告不以芯片品牌或工作量给出立项保证。

## 10. 来源与访问边界

只将官方文档、作者仓库和论文作为技术依据。帖子/综述用于发现入口，未作为关键事实的唯一来源。GitCode源码全文、个别GitHub raw文档与期刊全文访问有失败；对应结论限定为成功读取的支持表、README或出版方索引摘要。没有给出穷尽的学术查新结论，也没有复现他人的性能数字。

### 实现与官方资料

- [R01：官方 rknn-llm，README及1.3.1变更](https://github.com/airockchip/rknn-llm)
- [R02：invisiofficial RKNPU2 后端](https://github.com/invisiofficial/rk-llama.cpp/blob/rknpu2/ggml/src/ggml-rknpu2/README.md)
- [R03：iwagumi](https://github.com/fukumori/iwagumi)
- [R04：OpenNPU RK3588](https://github.com/poad42/opennpu_rk3588)
- [R05：Linux官方 rocket 驱动文档](https://www.kernel.org/doc/html/latest/accel/rocket/index.html)
- [R06：rocket-userspace](https://github.com/gregordinary/rocket-userspace)
- [R07：ggml-rocket](https://github.com/gregordinary/ggml-rocket)
- [R08：Mojo24x7 rk-llama.cpp](https://github.com/Mojo24x7/rk-llama.cpp)
- [R08b：该分支的基准记录](https://github.com/Mojo24x7/rk-llama.cpp/blob/rknpu2-current/BENCHMARKS.md)
- [R09：MLLM，llm.npu论文相关实现](https://github.com/UbiquitousLearning/mllm)
- [R10：Ascend PyTorch源码安装支持范围](https://github.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/building_from_source.md)
- [R11：Orange Pi / 310B vLLM适配](https://github.com/lenLRX/vllm_ascend_orangepi)
- [D01：RecurrentGatedDeltaRule，CANN 9.1.X](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnRecurrentGatedDeltaRule.md)
- [D02：AddRmsNorm，CANN 8.5.0](https://www.hiascend.com/document/detail/en/canncommercial/850/API/aolapi/context/ops-nn/aclnnAddRmsNorm.md)
- [D03：ATB RMSNorm，8.2.RC1](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/API/ascendtbapi/ascendtb_01_0266.html)
- [D04：ATB RmsNormWithStride，9.0支持表（索引可读）](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendtb/ascendtb_01_0253.html)
- [D05：Matmul数据类型支持，CANN 8.5.0](https://www.hiascend.com/document/detail/en/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0614.html)
- [D06：Qwen3.5-0.8B官方模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)

### 论文

- [P01：Fast On-device LLM Inference with NPUs，2407.05858](https://arxiv.org/html/2407.05858v2)
- [P02：Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference，SOSP 2025，2501.14794](https://arxiv.org/html/2501.14794)
- [P03：When NPUs Are Not Always Faster，2605.27435](https://arxiv.org/html/2605.27435v1)
- [P04：Budget-Constrained Multi-Stage Search for Deep Learning Deployment Configurations on Ascend 310B Edge NPU，Applied Sciences 16(18):9332](https://www.mdpi.com/2076-3417/16/18/9332)
- [P05：Sereno，OSDI 2026会议页面](https://www.usenix.org/conference/osdi26/presentation/xin)
- [P05b：作者的成果与论文入口](https://xtst.github.io/)
- [P06：FlexNPU，2606.04415](https://arxiv.org/abs/2606.04415)

### 本项目已有证据

- [M01：RKLLM独立转换与逆向](NATIVE_CONVERTER_REVERSE_ENGINEERING.md)
- [M02：Qwen3.5的ARM64转换与官方Runtime验证](NATIVE_CONVERTER_QWEN35_VALIDATION.md)
- [M03：开放NPU矩阵与程序格式验证](NATIVE_NPU_COMPILER_RESEARCH.md)
- [M04：310B定向调研](ASCEND310B_OPERATOR_RESEARCH.md)


## 11. 后续实测更新（同日另一轮实验）

[RK3588性能实测](RK3588_PERFORMANCE_VALIDATION.md)新增48次完整模型文件对照、39次预填充长度扫描，以及开放投影与CPU的性能对照。当前单核FP16计划在64→72个输入token区间出现明显时延台阶，同样输出2个token的进程NPU提交也增加。具体机制、其他优化配置是否已解决、完整开放模型是否存在同类问题仍待验证。这提供了执行计划分析的实测入口，没有将候选A或任何方向认定为已证明的新颖贡献。
