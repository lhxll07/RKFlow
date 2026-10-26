# 上游源码

仅复用 llama.cpp/ggml 模型层、CPU 路径和后端接口；本目录下的源码 checkout 默认被忽略。

当前固定 llama.cpp 提交：`23b0202a189c44a54625aadcb37a946dd1d6278d`。

本次本地迁移保留了原 checkout 的未提交实验修改。构建器从固定提交执行 `git archive`，不会暗中编入这些工作区修改。

新机器的获取和构建命令见根目录 README。上游源代码许可证由构建器随产物保留。
