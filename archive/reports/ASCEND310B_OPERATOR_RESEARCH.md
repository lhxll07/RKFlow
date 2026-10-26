# Ascend 310B 边缘推理算子补齐调研

调研日期：2026-10-11。范围：公开产品文档、CANN / ATB API 支持矩阵、官方 PyTorch Adapter 文档及公开项目。此次没有安装 CANN、编译算子或连接昇腾设备，尚无本项目的 310B 实测结果。

## 结论

Ascend 310B 可以作为自定义算子与边缘推理优化的研究平台。建议从 Ascend C 核函数、Host Tiling 和 AscendCL 调用入手，围绕一个真实模型的接口缺口、形状限制或融合需求收敛课题。

不能仅凭某个接口文档的“不支持”断言整个芯片缺少对应数学运算。算子在 Ascend C 高阶 API、aclnn 单算子 API、ATB 加速库中的支持范围不同，版本间也有差异。已有组件应作为对照基线。

现有 RK3588 工作中的数值对照、模型张量分析和实验方法可以复用；RKNPU 寄存器编码、驱动和 `.rkllm` 格式不能直接用于昇腾。此方向仍需要华为的 CANN 编译与运行环境。

## 1. 设备型号要进一步确定

310B 是芯片系列信息，研究环境还需要确认具体 SoC 子型号、整机型号、内存、驱动/固件和配套 CANN / ATB 版本。

官方 Atlas 200I A2 模块文档区分了8T与20T算力配置，配套系统软件还包含具体驱动、固件与整机适配内容。[S1][S2] 本次未成功读取旧版开发者套件产品介绍PDF全文，因此不在此给出统一的内存与AI Core数量；应以实际板卡规格和设备查询为准。

因此，不应把 CPU 核数当作 AI Core 数，也不应先把“多 NPU 核调度”作为这个课题的核心承诺。对于整模型实验，实际可用内存和中间缓冲同样需要测量，不能只根据权重文件大小判断是否能运行。

## 2. 已核实的算子支持差异

下表保留核查时各文档的版本；并不代表这些版本都能直接安装在某块现有开发板上。

| 层 / 接口 | 文档版本 | Atlas 200I/500 A2 推理产品的公开支持信息 | 对选题的影响 |
| --- | --- | --- | --- |
| Ascend C Matmul | 商用版 8.5.0使用说明、社区版9.1.0-beta.2模板参数 | 支持；9.1.0-beta.2文档限定默认 Norm 模板，部分模板配置和扩展接口不支持 | 自定义核函数路线可行，不能照搬服务器产品示例的全部配置 |
| Ascend C 高阶 `RmsNorm` | 社区版 9.1.X | 标为不支持 | 该高阶调用接口存在适配边界，不等于底层基础运算无法实现 |
| `aclnnRmsNorm` | 社区版 9.1.X | 标为不支持 | 不能假设安装普通 aclnn 包即可直接调用此接口 |
| ATB `RmsNormOperation` | 社区版 8.2.RC1 | 支持受限配置：FP16、普通 NORM、指定非量化/INT8 量化类型，不支持动态量化；最后一维要求32字节对齐 | 普通 FP16 RMSNorm 已有基线；不能把从零实现普通 RMSNorm 宣称为首次补齐 |

依据为 [S3]、[S3b]—[S6]。例如，FP16 元素占2字节时，32字节对齐对应最后一维元素数量为16的倍数，这是由上述规格推导的条件，仍需真机检查其他约束。

这也提示一个具体候选：ATB 8.2.RC1 在该产品类别限制 `layerType=RMS_NORM_NORM`，融合归一化与残差、门控的接口和语义值得进一步核查。但是尚未对整个 CANN / ATB / 开源算子集合做穷尽检索，不能据此宣称所有版本都缺少对应融合实现。

### 2.1 本轮进一步核实的接口缺口

下面是有明确官方产品支持表依据的接口适配缺口，不是“数学运算在芯片上绝对做不了”的结论，也不表示社区从未实现过。

| 具体能力 | 官方文档与目标产品支持 | 实际补齐目标 | 替代路径与边界 |
| --- | --- | --- | --- |
| Recurrent Gated Delta Rule | CANN 9.1.X 的 `aclnnRecurrentGatedDeltaRule` 支持 A2/A3 训练/推理产品，对 Atlas 200I/500 A2 标为不支持 | 面向310B实现单步线性注意力输出与状态更新，建立可调用的Kernel | 可研究基础运算组合；官方接口的数据张量主要为BF16，310B实现的数据类型与累加精度必须重新设计和验证 |
| Add + RMSNorm 融合 | CANN 8.5.0和9.1.X的 `aclnnAddRmsNorm` 对目标产品不支持；ATB 8.2.RC1限定普通NORM层类型 | 将残差加法与归一化融合为目标设备上的一次执行 | 普通Add与普通RMSNorm可能组合实现同一数学功能；收益需与未融合路径对照，不能提前宣称加速 |
| 非连续张量RMSNorm | ATB 9.0的 `RmsNormWithStrideOperation` 对目标产品不支持 | 直接处理shape/strides/offset描述的输入，或将布局整理与归一化融合 | 先整理成连续张量再归一化是应验证的基线；是否值得单独开发取决于模型中的实际拷贝开销 |

来源为 [S10]—[S12]。这里的版本号仅表示核查文档版本，不表示现有板卡已经安装或能够直接升级到该版本。

Qwen3.5-0.8B官方模型卡明确给出24层中的混合布局：6组“3个Gated DeltaNet层+1个Gated Attention层”；线性注意力QK和V各16个头，头维度128。[S13] 因此，Gated Delta Rule接口缺口与我们已研究模型的计算需求确实相关。

可将第一阶段目标具体定义为batch=1、单token、16个头、头维度128的递推状态核函数。官方接口公式覆盖带衰减的状态更新和当前输出，但与源模型的归一化、缩放、门控顺序、状态布局是否完全一致，还需按参考实现逐项核对。可探索FP16输入与FP32状态/累加；这属于拟研究方案，不是已验证的310B能力。

本轮公开检索没有找到可直接确认对应310B实现的材料。搜索未命中不能证明社区没有实现，也不能作为“首次补齐”的依据。最终还需核对所装工具包、开源算子代码及真机行为。

## 3. 框架集成路线

官方 Ascend/pytorch 的源码安装文档，在硬件支持列表中将 Atlas 200I/500 A2 推理产品列为不支持。[S7]

这是官方支持范围，不能推导出社区移植绝对不可行。已找到 `lenLRX/vllm_ascend_orangepi`：作者提供 Orange Pi / Ascend 310B1 适配，当前 README 限定本 release 的可用模型范围，并明确提示部分 Qwen 模型可加载但输出异常。其核函数源码指向仓库外路径，不能把前端公开仓库视为全部核函数实现已经公开。[S8]

推荐顺序：

1. 以 C++ / AscendCL 直接调用自定义算子，建立固定输入与CPU参考输出的对照。
2. 验证数据类型、连续/非连续输入、对齐、尾块和边界条件。
3. 选定需要的集成方式：单算子调用、ATB子图，或图解析/ATC模型流程。
4. 接入实际模型或模型block，检查逐层输出与最终结果。

Kernel正确、算子注册成功、ONNX模型能够编译和完整模型输出正确，应分别作为验收项。

## 4. 候选研究方向

跨平台选题与已有论文对照见[边缘NPU研究选题综述](EDGE_NPU_RESEARCH_SURVEY.md)。下文将归一化融合列为工具链入门顺序；综述将递推线性注意力列为更有条件成为核心课题的候选，二者用途不同。

以下为课题建议，尚未确认属于完整软件栈的缺失算子。

### 第一优先级：归一化与门控 / 残差的融合及形状适配

候选包括 Gated RMSNorm，以及在目标模型语义下的残差与归一化融合。首先记录ATB或基础算子组合的支持情况与性能，再决定独立实现是否有必要。

可以形成的研究问题：

- 如何根据行数、归一化维度和本地缓冲资源选择Tiling？
- 如何处理尾块、非对齐维度和不同序列长度？
- 怎样安排归约与累加精度，控制误差？
- 融合后减少多少中间结果写回与Kernel调用？

基线应包含相同数学语义的官方实现（可用时）以及未融合的基础算子组合。提前固定误差容差，不能用降低精度掩盖实现错误。

### 第二优先级：线性注意力的状态更新

结合现有 Qwen3.5 张量分析工作，可以调研因果卷积缓存及 Gated DeltaNet 相关状态更新。风险更高：涉及状态、时间步顺序、数据布局和累计误差。首次目标宜限定为单层单步与短序列对照。

本轮已确认官方 `aclnnRecurrentGatedDeltaRule` 在目标产品类别的接口适配缺口，见2.1节。因果卷积及其他线性注意力子算子的全栈支持状况仍需分别核查，不能从这个接口的限制外推全部操作。

### 第三优先级：小M矩阵与反量化融合

值得研究的变量包括权重布局、分块、缓存和反量化开销。但Ascend C已有Matmul接口，社区也存在相关量化矩阵内核。直接封装Matmul接口不足以形成独立优化结论，应有清楚的新增方法和基准。其工作量与精度风险高于第一方向。

## 5. 研究验收设计

建议围绕一组核心算子建立以下材料：

- **支持矩阵**：芯片子型号、CANN/ATB版本、接口、类型、形状与实际成功/失败结果。
- **正确性**：CPU高精度参考、常规值/极端值/边界形状，状态算子还需跨时间步对照。
- **性能**：预热后Kernel与Host端到端耗时、缓冲占用、数据搬运量；记录预热与首次编译成本。
- **消融**：分别关闭融合、缓冲复用、Tiling策略，解释改进来源。
- **模型效果**：接入一个block，再接入能稳定运行的小模型；检查逐层结果与整体质量。
- **来源说明**：标明官方工具、上游代码和本项目新增方法。

官方Ascend C概览提供CPU/NPU孪生调试路线。[S9] CPU调试或仿真可以作为前置检查，最终精度、同步行为和性能结论需要对应310B真机。可用仿真目标和库路径也应按所装工具版本核查。

## 6. 对大创选题的建议

建议题目暂定为：

> 面向昇腾310B边缘推理的归一化与门控融合算子适配及优化研究

核心贡献应落在明确的形状/语义扩展、资源约束下的Tiling方法或减少搬运的融合策略上，并通过对照和消融实验说明效果。本轮明确了Gated Delta Rule的官方接口缺口后，也可考虑更深入的题目“面向昇腾310B的线性注意力递推算子实现与状态缓存优化”。归一化融合可作为较小的先行工程阶段。这些是研究方向建议，不是国家级立项保证，也不能在核实既有实现之前声称“填补空白”。

## 7. 下一步所需信息

- 实际板卡/整机型号、SoC子型号与内存。
- 操作系统、驱动、固件、CANN和ATB版本及配套关系。
- 是否可以访问310B真机。
- 第一阶段要接入的模型或模型block。

本次仅完成资料调研。还没有替现有 RKLLM 工作台增加昇腾转换能力，也没有验证 Qwen3.5 在310B上运行。

## 来源

- [S1：Atlas 200I A2 25.3.RC1 产品简介与整机配置](https://www.hiascend.com/document/detail/zh/Atlas%20200I%20A2/253RC1/RC/driverdevelopmentguide/topic_0000002406494545.html)
- [S2：Atlas 200I A2 25.5.0 环境与软件包说明](https://www.hiascend.com/document/detail/zh/Atlas%20200I%20A2/2550/RC/driverdevelopmentguide/atlasdg_11_0010.html)
- [S3：Ascend C Matmul 使用说明，CANN 8.5.0](https://www.hiascend.com/document/detail/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0614.html)
- [S3b：Matmul 模板参数，CANN 9.1.0-beta.2](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910beta2/API/ascendcopapi/atlasascendc_api_07_0615.html)
- [S4：Ascend C RmsNorm，CANN 9.1.X](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/advanced_api/normalization/RmsNorm.md)
- [S5：aclnnRmsNorm，CANN 9.1.X](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnRmsNorm.md)
- [S6：ATB RmsNorm 规格约束，CANN 8.2.RC1](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/82RC1/API/ascendtbapi/ascendtb_01_0266.html)
- [S7：Ascend/pytorch 官方源码安装文档](https://github.com/Ascend/pytorch/blob/master/docs/zh/installation_guide/building_from_source.md)
- [S8：作者的 Orange Pi vLLM 适配仓库](https://github.com/lenLRX/vllm_ascend_orangepi)
- [S9：Ascend C 概览及支持产品，CANN 8.1.RC1](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/81RC1beta1/opdevg/Ascendcopdevg/atlas_ascendc_10_0001.html)

- [S10：aclnnRecurrentGatedDeltaRule，CANN 9.1.X](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-transformer/aclnnRecurrentGatedDeltaRule.md)
- [S11：aclnnAddRmsNorm，CANN 9.1.X](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/aolapi/context/ops-nn/aclnnAddRmsNorm.md)
- [S11b：aclnnAddRmsNorm，CANN 8.5.0](https://www.hiascend.com/document/detail/en/canncommercial/850/API/aolapi/context/ops-nn/aclnnAddRmsNorm.md)
- [S12：RmsNormWithStrideOperation，ATB 9.0](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/API/ascendtb/ascendtb_01_0253.html)
- [S13：Qwen3.5-0.8B官方模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)
