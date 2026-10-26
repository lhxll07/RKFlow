# 2026-10-20 仓库拆分

来源仓库为本机同级的 `rknn-llm-gui`，来源 HEAD 为 `e7631e5`。迁移以实际工作区内容为准，包含来源中尚未提交的研究代码；没有 reset、提交或改写来源历史。

## 迁入

- 活动 CPU 构建、ggml 补丁、数值探针、汇总器和相应测试迁入根目录。
- 独立 RKLLM 转换器、官方编译器 ABI 研究及相关工具归入 `archive/legacy-rkllm/`。
- 原研究报告和摘要归入 `archive/reports/`，不得视为独立 NPU 后端已实现的证据。
- llama.cpp 原有 checkout 迁入被忽略的 `third_party/llama.cpp/`，其未提交实验修改保持不变。

## 删除

活动旧后端封装、构建工具、专属补丁、侧车生成和探针已移除；CPU 基准入口不再包含旧 NPU 适配逻辑。

不篡改历史报告以消除旧实现名称；历史引用不构成当前执行依赖。

## 原仓库保留

官方转换工具链、环境安装管理、GUI、官方示例/SDK 文档和 GUI 回归保留原位置。GUI 用户的转换任务和输出没有迁入新项目。

## 备份与历史工件

操作前保存了源工作区压缩包、未提交 diff、Git 状态、来源 revision 和 llama.cpp 工作区补丁。历史大工件从 GUI 的 runs 目录移入两个仓库外的本地拆分备份，不上传、不参与构建，也不作为新仓库的运行依赖。

本机备份位置记录于被忽略的 `.migration-backup`。备份中的 `migration-manifest.json` 记录移动前文件哈希、去向与移除记录。板端部署、governor 和强对照文件未修改。

此拆分不包含 Git 提交或推送；远端创建状态以实际命令结果为准。

## 拆分验收

2026-10-20 的本机检查结果：

- 原 GUI 仓库 23 项活动测试通过；本仓库 48 项活动测试通过。
- 归档编译器测试运行 8 项，其中 5 项通过、3 项因未安装 FlatBuffers 跳过。
- 全部活动 Python 工具的 `--help` 和 Python 编译检查通过。
- 无补丁 CPU 基线及默认 CONCAT 候选均完成 AArch64 交叉编译，各生成 CPU 动态库和 6 个基准程序。输出分别位于被忽略的 `artifacts/split-validation/`、`artifacts/split-validation-candidate/`。
- 校验 120 条文件备份哈希及归档转换器源码；除清理依赖的两个基准入口和对应测试外，迁移文件保持不变。llama.cpp 的未提交 diff 与拆分前备份一致。
- 本地新仓库已初始化为 `main`，`origin` 指向 GitHub 私有仓库 `lhxll07/rk3588-llm`。远端已确认是空仓库，未提交或推送代码。

本轮未在板端执行新构建，没有新增性能结论，也没有实现新的 NPU 后端。详细迁移后哈希记录保存在仓库外备份的 `verification-after.json`。
