# RKFlow

面向 RK3588 的 GGUF 异构推理引擎，让 CPU 与 NPU 各尽其用。

RKFlow 复用 llama.cpp/ggml 的模型与 CPU 执行，自行实现 NPU 用户态后端。

项目从 `rknn-llm-gui` 的底层研究中拆分。官方模型转换、环境管理和网页 GUI 留在相邻仓库，这里负责 GGUF 运行、CPU 基线和独立 NPU 执行。

## 阶段结论

截至 **2026-10-26**，完整模型执行、NPU 矩阵后端、整数精度路径和同板性能测量已完成阶段收尾。

当前定位是 **CPU/NPU 异构分工与能效探索**，不再以单一 TPS 超越官方若干倍作为下一阶段主线。NPU 矩阵合批具备较大吞吐余量，整条流水线则受 CPU 状态更新、张量整理及跨后端交互影响。后续评价同时看吞吐、延迟、CPU 占用和每 token 能耗；功耗数据尚未实测。

## 已实现

- **模型运行**：`rk3588-run` 直接加载 GGUF，使用 llama.cpp 的分词、模板、采样及会话状态。
- **独立 NPU 后端**：基于现有 RKNPU DRM 驱动，支持常驻 FP16/INT8 权重、分块 Matmul、最多三核提交和片上输入复用，不链接官方 RKNN/RKLLM 用户态推理库。
- **ggml 集成**：可选动态插件，包含计划缓存、共享权重和分阶段耗时记录；默认 NPU 模式为 NPU prefill / CPU decode，可显式开启 NPU Matmul decode。
- **板端模型验证**：Qwen3.5-0.8B 的 F16、Q8_0、Q4_0、Q4_K_M GGUF 已完成整模型执行。
- **CPU 工具链**：固定上游构建、CPU 优化补丁、数值探针和 ABBA 基准。
- **研究原型**：MTP 多 token 预测/验证与独立会话合批，源码和测量结果保存在本地实验目录，尚未接入活动 runner。

NPU 当前执行连续二维矩阵乘法，注意力、循环状态与其他算子继续由 CPU 执行。默认 NPU 精度为 FP16，`--npu-w8a8` 使用动态 INT8；Q4_K_M 和 W8A8 已记录生成差异，格式支持与数值结果分别见 `docs/GGUF_RUNTIME.md`。

## 最近实测

2026-10-25，RK3588、Qwen3.5-0.8B，64-token 输入 / 64-token 输出；三轮同板测量，greedy、CPU4–7 / 4 线程、预热后计时：

| 执行路径 | 单会话 token/s | 首 token 延迟 ms |
| --- | ---: | ---: |
| 本项目 W8A8 runner | 21.39 | 256.52 |
| 本项目 W8A8 + MTP 原型 | 25.11 | 263.78 |
| 官方 RKLLM Runtime 1.3.1 W8A8 | 22.53 | 342.94 |

MTP 原型的持续吞吐比这组官方参考高 11.5%，输出与本项目原生 W8A8 一致；本项目与官方采用各自的 W8A8 量化，输出存在差异。

独立会话合批另做一次并发扫描：8 路合计 **60.13 token/s**，64 路 **79.26**，128 路 **80.67**，128 路每会话为 **0.63 token/s**。高并发时主要时间转向 CPU 侧；矩阵段单独折算约 1100–1200 token/s，与整模型吞吐分开记录。

单会话测量条件、内存占用和原始证据见 `docs/GGUF_RUNTIME.md`，合批与分段计时见 `docs/NPU_BACKEND.md`。

## 目录导航

当前工作目录沿用 `rk3588-llm/`，命令入口保留 `rk3588-run`。

```text
rk3588-llm/
├── include/rk3588/     NPU 公共接口与 ggml 插件接口
├── src/rknpu/         设备、缓冲、矩阵分块和命令提交
├── src/ggml-rknpu.cpp  ggml 动态后端
├── tools/             构建、runner、探针、基准和板端控制工具
├── tests/             活动 Python 回归
├── docs/              当前架构、使用说明、测量记录和路线
├── third_party/       固定上游的本地 checkout
├── archive/           迁入的历史代码与报告，不参与活动构建
├── build/             本地编译产物和临时实验工具
└── artifacts/         构建包、板端日志、报告和证据指针
```

阅读入口：`docs/README.md`。工具入口：`tools/README.md`。上游 checkout、`build/`、`artifacts/`、模型及运行库均不进入 Git；历史测量路径保持原样。

## 构建

主机依赖 Python 3.10+、Git、CMake、GNU Make，以及支持 `armv8.2-a+dotprod+fp16` 的 AArch64 GCC/G++。以下使用 `aarch64-linux-gnu-` 交叉编译工具链，生成的程序在 RK3588 Linux 板端运行；当前 NPU ABI 为 RKNPU DRM 0.9.8。

### 1. 获取固定上游

新环境执行：

```bash
git clone https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
git -C third_party/llama.cpp checkout --detach 23b0202a189c44a54625aadcb37a946dd1d6278d
```

已有 checkout 保留工作区修改。构建器从固定提交归档源码，不读取未提交的实验修改。

### 2. 构建 CPU 基线

```bash
python3 tools/build_rk3588_backend.py \
  --source third_party/llama.cpp \
  --output artifacts/cpu-baseline --baseline
```

输出目录须为新目录。省略 `--baseline` 时构建默认 CONCAT 补丁候选；其他 CPU 实验补丁通过 `--patch` 显式选择。

### 3. 构建 NPU 后端与文本入口

```bash
cmake -S . -B build/npu -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DRK3588_GGML_SOURCE="$PWD/artifacts/cpu-baseline/source" \
  -DRK3588_GGML_LIBRARY_DIR="$PWD/artifacts/cpu-baseline/lib"
cmake --build build/npu -j4
```

产物为 `rk3588-run`、`libggml-rknpu.so`、`probe_rknpu` 和 `probe_ggml_rknpu`。只构建独立矩阵运行时时，省略两个 `RK3588_GGML_*` 参数，使用单独的构建目录即可。

### 4. 组装板端目录

```bash
mkdir -p artifacts/payload/lib
cp build/npu/rk3588-run artifacts/payload/
cp build/npu/libggml-rknpu.so artifacts/payload/lib/
cp -a artifacts/cpu-baseline/lib/*.so* artifacts/payload/lib/
cp artifacts/cpu-baseline/LLAMA_LICENSE artifacts/payload/
```

将 payload 复制到板端独立目录，模型另行提供，保留可执行文件旁的 `lib/` 布局。

## 运行

板端 CPU 执行：

```bash
./rk3588-run --model model.gguf --prompt '请简短介绍一下自己。' --predict 64
```

显式启用 NPU W8A8 Matmul，包含合格的 decode 矩阵：

```bash
./rk3588-run --model model.gguf --prompt-file prompt.txt \
  --backend npu --npu-w8a8 --npu-decode --require-npu \
  --ctx-size 128 --batch 64 --threads 4 --npu-cache-mib 2048 \
  --predict 64 --warmup --report run.json
```

不加 `--npu-w8a8` 使用 FP16；不加 `--npu-decode` 则保留 CPU decode。报告分别记录 NPU 提交与 CPU 执行。更多参数和探针用法见 `docs/GGUF_RUNTIME.md`、`docs/NPU_BACKEND.md`。

## 检查与资料

```bash
python3 -m unittest discover -s tests -v
```

活动测试在主机运行，不需要模型或 NPU。历史研究有独立入口，见 `archive/README.md`。

后续候选工作按实际需要展开：能耗与 CPU 占用测量、减少状态与张量整理成本、MTP 的最小集成。当前实现、原型和历史数据分别保留，具体见 `docs/ROADMAP.md`。

迁入文件保留原有许可，根目录 `LICENSE` 沿用来源仓库文本；llama.cpp/ggml 及构建包中的上游许可分别适用。拆分过程见 `docs/MIGRATION.md`。
