# REA 与 RK3588 逆向调研

日期：2026-10-13。已完成能力调研、REA/Ghidra 环境配置、官方转换库的第一轮实际反编译，以及 K 分块规则的独立实现与原函数对照。板端 Runtime 的实际反编译和新寄存器程序的硬件验证尚未开展。

## 结论

REA 可以辅助追踪官方转换器和用户态 Runtime。它通过 MCP/CLI 编排 Hopper、Ghidra、IDA，提供函数、汇编、伪代码和引用信息。恢复算法仍需要人工与模型分析、输入差分和真机验证。

官方 rknn-llm 仓库提供 rknpu_driver_0.9.8_20241009.tar.bz2。读取归档确认含 rknpu_ioctl.h、rknpu_job.c、rknpu_drv.c；因此内核侧首先读源码并比对板端 BSP。版本号相同不保证与板端已安装模块逐字一致。

## 适用目标

| 目标 | 建议研究内容 | 验证方式 |
| --- | --- | --- |
| x86_64 librkllmc.so | 从 rknn_llm_build 入口追踪图构建、分块、布局和寄存器生成 | 最小模型、形状差分、输出程序比较 |
| ARM64 librkllmrt.so | 模型加载、缓冲管理、调度与提交参数 | 已有 ioctl 跟踪、实际运行 |
| RKNPU 内核驱动 | 提交 ABI、子核任务、同步、中断和内存管理 | 源码与实际 BSP、提交记录对应 |
| .rkllm 内 NPU 程序块 | 任务与寄存器的含义、地址重定位 | 寄存器差分、开放引擎对照、数值检查 |

Ghidra 的 CPU 反编译器并不能把 NPU 寄存器流自动变成模型算子。需要分析生成该寄存器流的 CPU 代码，再用真机证明推断。

## 平台与动态分析边界

REA 当前 Ghidra 文档列出 Linux x64/arm64 与 macOS x64/arm64 主机；Linux ARM64 需要匹配的原生 decompiler。当前文档要求 Ghidra 12.1.x 与其声明的完整 JDK。raw-binary 文档列出 x86_64 和 arm64 语言设置，足以说明它并非只面向单一 CPU 家族；尚未以本项目库验证导入与分析成功。

Windows Ghidra 目前写明为 experimental P0，文档范围主要是 x86/x86-64 PE；不能推断它在原生 Windows 下同样支持本次 Linux ELF 分析。

native-investigation.md 中 observe_native_calls 的流程为新启动 Mach-O 进程并使用 LLDB。不能据此认定 REA 已支持 Linux ARM64 上的通用动态调用/驱动跟踪。本项目已有的 Linux ioctl tracer 与真机数值实验仍需保留。

## 后续研究方向

已把 `rknn_llm_build` 与输入描述、动态矩阵构建、模型计划组装和程序输出函数对应。下一步沿硬件参数选择和编译器的虚函数调用，恢复最小 FP16 矩阵的寄存器生成规则。

对性能研究中“启用多核配置但观察到 core_mask=1”的问题，先核实板端加载库及哈希、配置解析、提交结构，再使用 REA 追踪闭源 Runtime 中的多核条件。单核 mask 本身不能证明 NPU 只支持单核或上游实现必然有 bug。


## 实际执行环境

- REA npm 包固定为 **6.4.0**，安装于被忽略的项目研究目录。
- Ghidra **12.1.4**，使用已有的 64 位 OpenJDK **25.0.4.1**。
- Ghidra 官方发布归档的 SHA-256：`ddac49f903da9d5bac833e5cc79395098b9c33cfd3279be5f31bd00387d2d4db`，下载后核对一致。
- 分析目标：Toolkit 1.3.1 的 `librkllmc.so`，x86_64 ELF，SHA-256 为 `f2fec4d0d60b968a96d70265fe8dbca23c6ba2a7782cd9a6ceeb88e329d1896b`。
- 本轮调用 REA 的 MCP stdio 接口，共保存 14 次函数/调用关系查询。没有修改目标 ELF，也没有执行 `rknn_llm_build` 或在开发板运行新程序。

### 反编译规则修正

初次结果把 C++ `operator new/delete` 和 `std::ios_base` 构造函数误判为不返回，导致入口函数、输入解析和矩阵构建路径截断。只修正分配函数后，矩阵构建伪代码仍约 9 KB；补充标准库导入标记后，扩展到约 121 KB。长度变化本身不能证明算法已经完全恢复。

[rea-ghidra-returning-cxx.patch](../tools/rea-ghidra-returning-cxx.patch) 扩展 REA 随包的 no-return 修正脚本，通过原始 ELF 导入名精确识别 118 个具有正常返回路径的 C++ 标准库入口，保留 13 个异常抛出/终止入口。清单保存于本地 `returning-imports.json`。这只修改 Ghidra 的临时分析数据库，目标文件保持原始字节。

部分伪代码仍含不可达块、无效指令及调用不返回的标记，例如输入解析中的 `memmove`。不能把这轮伪代码视为完整原始源码。K 分块器另用实际原函数对照，因此其已验证范围不依赖这些上层分支是否完整。

REA 上游分析 profile 的 no-return 标签没有编码本项目补丁身份。`investigation-index.json` 额外保存补丁和 Java 桥接源文件哈希；复现或比较结果时须包含它们。

## 恢复出的构建链

这轮 Ghidra 导入基址为 `0x100000`。下表同时列出 ELF 虚拟地址与 Ghidra 地址，避免混用；这些都不是进程 ASLR 后的运行地址。

| 环节 | ELF 虚拟地址 | Ghidra 地址 | 已观察到的行为 |
| --- | --- | --- | --- |
| `rknn_llm_build` | `0x1256e0` | `0x2256e0` | 读取构建描述；按算子调用动态矩阵构建；组装计划；输出程序；释放矩阵上下文 |
| 输入描述解析 | `0x120b10` | `0x220b10` | 从文件读取 FlatBuffer；提取目标、算子、矩阵属性和形状列表；组成 120 字节内部记录 |
| 动态矩阵构建 | `0xeffc0` | `0x1effc0` | 检查布局、类型和形状；选择对齐/分块参数；构建内部图；进入下层编译路径 |
| K 边界规划 | `0xf74b0` | `0x1f74b0` | 根据 K、上限、对齐及布局条件生成切分边界 |
| 模型计划组装 | `0x1216e0` | `0x2216e0` | 汇集矩阵上下文与算子描述；处理张量、任务、命令及地址关系 |
| 图编译路径 | `0x35e120` | `0x45e120` | 处理图、权重和命令张量；含后端虚函数调用，具体寄存器降低规则尚未恢复 |
| 程序输出 | `0x10c530` | `0x20c530` | 序列化 RKRK Model；生成 RLLM 头；拼接三个区段并写出文件 |

`rknn_matmul_create_dynamic_shape` 同样调用 `0xeffc0`，说明 LLM 构建链与这个矩阵入口共用下层构建实现。尚不能据此认为当前公开矩阵头文件的每个字段都与此库 ABI 相同。

```mermaid
flowchart TD
    A[rknn_llm_build] --> B[读取 FlatBuffer 构建描述]
    B --> C[动态矩阵构建]
    C --> D[K 分块和对齐选择]
    C --> E[内部图与后端编译]
    E --> F[模型计划组装]
    F --> G[RKRK 序列化]
    G --> H[RLLM 头及三段数据]
```

以上是静态调用和数据处理观察；图中的后端编译尚未恢复为独立指令生成器。

## 独立实现一：K 分块规则

实现：[native_npu/tiling.py](../native_npu/tiling.py)。`partition_k` 只使用 Python 标准库，不加载官方库。它尚未接入 `OpenNPU` 后端。

从矩阵构建函数的调用参数可见，被切分的是 K 维度；等分条件来自输入 A 的布局值是否为 2。目标相关的上限和对齐由另外的函数选出，当前 API 要求调用方显式传入。

- K 不超过上限时，边界为 `[0, K]`。
- 普通切分：按上限递增，最后一块可以更短。
- 等分切分：从 `ceil(K / limit)` 个分块开始查找，要求 K 能整除分块数，每块不超过上限且满足对齐；选择第一个符合条件的分块数。
- 独立实现限制在已恢复的正数、无有符号 32 位加法溢出的输入域。无解或非法输入抛出 Python 异常；不调用原函数的终止路径。

例：`K=1024, limit=384, alignment=32`。

| 方式 | 边界 | 分块大小 |
| --- | --- | --- |
| 普通 | `[0, 384, 768, 1024]` | `384, 384, 256` |
| 等分 | `[0, 256, 512, 768, 1024]` | `256, 256, 256, 256` |

### 原函数对照

[probe_rkllmc_k_partition.py](../tools/probe_rkllmc_k_partition.py) 在 Linux x86_64 上加载准确哈希的参考库，根据已导出的构建入口计算加载基址，再调用内部 K 分块函数。硬编码地址仅对这份库开放；C++ 整数向量读取后使用同一库解析出的 `operator delete` 释放。

**698 组参数全部精确一致**：198 组固定组合和 500 组固定种子随机组合，覆盖普通/等分方式、16/32/64 对齐和多种 K/上限。固定组合包含 K=1024/3584/6144/8192/16384。对照过程调用官方二进制作为 oracle，没有导入 Toolkit Python、Torch 或 Transformers，也没有执行 NPU。

这证明已恢复的 K 边界算法在这些样本上的一致性，不证明上限选择、分块后的累加、量化或寄存器编码已完成。

## 独立实现二：程序块封装

实现：[assemble_rkllm_program.py](../tools/assemble_rkllm_program.py)。输出函数的代码确认：

```text
256 字节头（整体先清零）
u64 magic = 0x4D4C4C52
u64 version = 1
u64 model_bytes
u64 task_bytes
u64 register_bytes
u64 reserved = 0
其余头字节为 0
RKRK FlatBuffer Model
任务数组
64 位寄存器命令数组
```

使用 5 份现有官方小模型程序中的三段数据独立重组，输出全部逐字节一致；其中包含两种 BPE 模型配置及不同权重种子。命令行工具还调用现有标准库解析器做结构检查，再以独占写入方式保存新文件。

**验证输入仍是已有区段。** 封装器可以写出新提供的区段，但不生成 FlatBuffer 模型内容、任务或寄存器指令；这一结果不能称为支持全新模型结构。

## 驱动源码与程序结构对应

公开 RKNPU 0.9.8 源码的 `rknpu_task` 是 packed 的 40 字节结构：8 个 u32 加 1 个 u64。与现有程序解析器的 `<8IQ` 布局一致。

- 文件中最后的 u64 按现有解析器作为寄存器区段偏移读取；内核接口中的同一位置是设备命令地址。运行时重定位仍是独立步骤。
- `rknpu_job_subcore_commit_pc` 从任务中取得命令地址和配置数量，写入 NPU 的 PC 控制寄存器并启动执行。
- 单/双核读取 `subcore_task[core_index]`；三核读取 `subcore_task[core_index + 2]`，对应索引 2、3、4。
- `core_mask=7` 的提交路径会依次启动三个子核；`core_mask=1` 只进入核 0 提交路径。这是公开源码的行为，尚未以板端实际模块逐项核对。

5 份样本的任务区段均能按 40 字节整除，寄存器区段均与 64 位命令数量一致。此对照没有解决上轮多核开关仍提交 mask=1 的原因。

## 复现与证据目录

研究根目录：`gui/runs/native-converter-research/rea-research-20261013/`，被 Git 忽略，二进制与工具包不提交。

主要材料：

- `investigation-index.json`：目标、环境、补丁哈希、14 次查询的 Evidence ID 与限制。
- `session-build/`：未修正规则的初次结果。
- `session-build-fixed/`：只修正 C++ 分配/释放入口的中间结果。
- `session-build-cxx-fixed/`：本轮主要结果，包含原始回复、伪代码、Evidence 导出和快照。
- `k-partition-verification.json`：698 组逐项对照。
- `program-assembly-verification.json`：5 份程序的完整字节对照。
- `driver-program-layout.json`：源码哈希、任务字段布局、区段计数。

保持单个 REA 会话的工具：[analyze_rkllm_with_rea.py](../tools/analyze_rkllm_with_rea.py)。通过请求目录里的 JSON 文件提交实际工具名及参数；创建 `STOP` 文件后导出 Evidence、保存快照并关闭。

```bash
REA_RESEARCH_DIR="$PWD/gui/runs/native-converter-research/rea-research-20261013"

# 新安装时使用锁定包，并在该包目录应用本项目补丁。
npm install --prefix "$REA_RESEARCH_DIR/tooling" --no-audit --no-fund --save-exact rea-agents@6.4.0
patch -p1 -d "$REA_RESEARCH_DIR/tooling/node_modules/rea-agents" < tools/rea-ghidra-returning-cxx.patch

# Ghidra 需另行下载并校验，放在上述 tooling 目录。
# 复现已有数值对照：输出报告文件必须尚不存在。
python tools/probe_rkllmc_k_partition.py \
  --library gui/runs/native-converter-research/sdk-1.3.1/rkllm/lib/librkllmc.so \
  --report /path/to/new-k-partition-report.json

# 用自行生成或已提取的三个区段封装程序。
python tools/assemble_rkllm_program.py \
  --model /path/to/model.fb --tasks /path/to/tasks.bin \
  --commands /path/to/registers.bin --output /path/to/new-program.bin
```

安装/补丁命令用于干净环境；已应用补丁的目录不应重复应用。REA 快照保留查询结果，不等同于可直接继续修改的完整 Ghidra 数据库。

## 本轮结论与待办

- 已回答：REA 能在本项目环境实际反编译目标库；已定位构建链与程序输出；已独立实现并验证一段 K 分块规则。
- 部分回答：图编译路径、目标参数选择与计划合并可观察；部分分支及虚函数目标仍需人工校核。
- 未回答：最小矩阵的全部寄存器生成、数值计算/累加、完整新结构模型的官方 Runtime 兼容性，以及板端多核开关未生效的原因。

下一阶段以一个 FP16 小矩阵为目标，解析目标参数表和后端虚函数表，恢复命令生成规则；再用参考命令差分与真实 NPU 数值结果验证。当前结果没有取消转换器对匹配官方程序的依赖。

## 原始来源

REA 固定提交：c6503edfc4afdc0de6812ba3f7cd0909df5555f7；package.json 版本 6.4.0。

下载来源、字节哈希及本地副本见 `../gui/runs/native-converter-research/rea-research-20261013/sources.json`。该研究目录被 Git 忽略。

- REA README.md：工具定位与 native provider。
- REA docs/native-investigation.md：原生分析、调用观察与平台边界。
- REA docs/installation.md：Ghidra 与 JDK 配置要求。
- REA docs/raw-binary.md：CPU 架构与导入语言。
- REA docs/cli.md：CLI 分析命令。
- aiRockchip rknn-llm 的 rknpu-driver 目录与驱动源码归档。

本地既有研究依据：NATIVE_CONVERTER_REVERSE_ENGINEERING.md、NATIVE_NPU_COMPILER_RESEARCH.md。
