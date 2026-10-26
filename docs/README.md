# RKFlow 文档导航

项目入口和构建运行步骤见根目录 `README.md`。本轮于 2026-10-26 收尾，最近板端测量日期为 2026-10-25。

| 文档 | 内容 |
| --- | --- |
| `ARCHITECTURE.md` | CPU/NPU 分工、矩阵执行、缓存与资源契约 |
| `GGUF_RUNTIME.md` | GGUF runner 参数、格式验证、单会话与官方对照、MTP 结果 |
| `NPU_BACKEND.md` | NPU 接口、构建、精度、硬件分段计时与多会话合批结果 |
| `ROADMAP.md` | 已完成阶段、收尾结论和后续候选工作 |
| `MIGRATION.md` | 从 GUI 仓库拆分的来源、许可和文件边界 |

## 本地证据入口

`artifacts/current-*.txt` 保存对应实验目录的路径；现有指针同时有绝对路径和仓库相对路径，相对路径从仓库根目录解析。

| 指针 | 测量主题 |
| --- | --- |
| `artifacts/current-gguf-bringup.txt` | GGUF 完整模型执行 |
| `artifacts/current-npu-integer.txt` | 原生 INT8 与动态 W8A8 |
| `artifacts/current-official-w8a8.txt` | 官方 W8A8 同板对照 |
| `artifacts/current-npu-mtp.txt` | 片上输入复用和 MTP 成对测量 |
| `artifacts/current-npu-transfer-profile.txt` | 输入准备、提交、硬件执行和结果归并 |
| `artifacts/current-npu-row-sweep.txt` | 固定权重的小批量矩阵对照 |
| `artifacts/current-npu-multistream.txt` | 独立会话合批、CPU 诊断与矩阵吞吐折算 |

这些证据、模型和二进制保存在被忽略的本地目录中。历史迁入材料单列于 `archive/README.md`；活动工具索引见 `tools/README.md`。
