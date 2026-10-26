# RK3588：预打包权重、NPU 调度与 GGUF 精度边界

日期：2026-10-19。延续 [GGUF 后端优化](RK3588_GGUF_ACCELERATION.md)，本轮直接修改 ggml 后端接口和权重布局准入，不新建模型运行时。

## 改动一：权重归 CPU 所有，矩阵按能力交给 NPU

[iwagumi 补丁](../tools/iwagumi-cpu-packed-weights.patch) 在固定版本的后端中实现：

- 从已注册 CPU 后端取得 `CPU_REPACK` 和 `CPU_KLEIDIAI` 的真实 buffer type 指针。不凭名称信任外部 buffer；同名伪造类型也会被拒绝。
- 在现有 `IWAGUMI_KEEP_CPU_REPACK_WEIGHTS=1` 策略下允许调度器把这些权重对应的、runtime 已准入的矩阵交给 NPU。GGUF 加载、权重预打包和 CPU 解码仍由 ggml 负责。
- NPU runtime 按已绑定模型、tensor 名和 shape 查询独立侧车，执行接口不接收 ggml 权重指针。因此无需把 CPU 预打包权重解包再复制到 NPU；这不代表消除了侧车、激活或 NPU BO 的内存成本。
- NPU 执行失败时，预打包权重对应的单节点图交还已注册的 ggml CPU 后端执行。CPU 后端延迟创建、复用工作区，沿用线程数，并随 iwagumi backend 释放；不再让手写标量 GEMM 把 packed payload 当原始 GGUF 读。
- capture 和实验性 `MUL_MAT_ID` 的原始权重读取路径拒绝 packed 权重。无法识别或 CPU 无法访问的布局返回失败，而不是生成伪结果。
- 跨后端许可仅针对权重；激活、expert index 和输出仍须为可按原始布局访问的 host tensor。不能因为后端接受一种 packed buffer，就把其他位置的 payload 也当作 F32/I32 使用。

没有放宽 sidecar、安全策略、dtype、shape、设备能力或最小 M 的限制。未准入的节点仍由调度器保留在 CPU；不是所有 GGUF 都因此获得 NPU 加速。原有量化感知的自动 placement 默认值也未在本轮重写，板测显式使用 keep-weights 策略。

## 改动二：阻止 Q8_0 的隐藏有损重量化

板测发现，直接组合旧 KleidiAI CPU 与新 NPU 后端时，64-token 输入的贪心生成从第 13 个 token 开始分叉，严格 ABBA 工具立即中止。这不是可以直接忽略的末位浮点误差。

检查固定 llama.cpp `23b0202a189c44a54625aadcb37a946dd1d6278d` 中 `ggml/src/ggml-cpu/kleidiai/kleidiai.cpp` 的 `repack()`：Q8_0 路径先按 GGUF 的每 32 个元素共享 scale 解码，随后计算**整行共享的 scale**，再次 `lround`、clamp 到 int8，交给 per-channel Q8 内核。权重数值发生了第二次有损变化，不只是字节重排。

在相同 teacher-forced 解码输入下，旧 KleidiAI 混合路径相对 CPU_REPACK 混合参考的完整 logits 差异如下：

| 输入 token | 对照步数 | top-1 相同 | logits 最大绝对差 | RMSE |
| --- | ---: | ---: | ---: | ---: |
| 64 | 16 | 14 | 1.403213 | 0.207230 |
| 512 | 16 | 16 | 1.478514 | 0.187460 |

长输入 top-1 恰好相同不等于权重或 logits 保真；不能用它覆盖短输入的失败，也不能仅凭相似度推断下游质量无损。

[保真补丁](../tools/ggml-kleidiai-preserve-gguf.patch) 在 CPU buffer 选择阶段拒绝把 Q8_0 放进该 KleidiAI 布局，让 ggml 继续选择原生 blockwise `CPU_REPACK` / CPU 路径。保留 KleidiAI 的其他既有类型能力，不按模型名称特判、不另写量化内核。将来接入真正保留 GGUF Q8_0 分块 scale 的内核后，才能重新开放此类型。

`build_rk3588_backend.py` 的 KleidiAI **默认候选构建**现在同时应用 CONCAT 和保真补丁。`--baseline` 仍是未打补丁的研究对照；显式 `--patch` 完全按调用者指定的列表执行，不能误当作默认保真组合。

## 回归与故障注入

[buffer 探针](../tools/test_iwagumi_buffers.cpp) 在正常和 capture 两个独立进程中，各通过 48 组逐位检查：

- 两类 packed buffer、Q4_0/Q8_0、K=128/256、M=1/4/17、1/4 线程；预打包回退结果与直接执行原生 ggml CPU 相同。
- 有效的 raw capture / raw MoE 正对照，以及 packed capture / packed MoE 拒绝检查。
- 同名未注册 buffer 被拒绝；直接强送未知 packed buffer 到 compute 时返回失败，输出的 NaN 哨兵保持不变。
- 直接强送 packed 激活或 packed 输出同样失败，且不写输出。

这些 Q8_0 legacy-packed 测试故意使用修复前的 KleidiAI 库，以覆盖后端对已有 packed 布局的安全处理；不把那种布局认定为 GGUF 保真格式。

另构建了**仅用于诊断**的链接包装模块，在 runtime 已准入之后强制 `iwa_execute_mul_mat` 返回失败。使用 [完整 logits 探针](../tools/probe_llama_logits.cpp)，固定相同 prompt 和后续 token，逐步保存 248320 维 logits：

- 未注入的 CPU_REPACK 路径：改动前后 64/512 输入、共 32 个完整 logits 向量逐位相同。
- 全部注入失败的 packed 路径：经 CPU owner 回退与纯 KleidiAI CPU 的同样 32 个向量逐位相同。
- 旧 KleidiAI + NPU 路径确有 **875 次实际 NPU 提交，runtime 回退为 0**，排除了“只是后端加载成功”的假阳性；但没有通过与 CPU_REPACK 参考的数值保真验收。

上述探针和故障注入不产生可用于性能结论的计时。正式 runner 拒绝 `[iwagumi-test]` 标记，不把故障模块纳入 ABBA。

## 非 KleidiAI 控制组

同一 CONCAT CPU 库、同一 GGUF 和 W8A8 侧车，只替换新旧 iwagumi 适配器，运行完整 ABBA。每种输入、每个版本六个正式样本，预热和正式输出 token 全部一致；四个进程各有 3500 次实际提交、无 runtime 回退、未映射官方用户态 Runtime。

| 输入 token | 原适配器 TTFT / ms | 新适配器 TTFT / ms | 原 / 新解码 token/s |
| --- | ---: | ---: | ---: |
| 64 | 282.961 | 277.403 | 21.778 / 21.894 |
| 512 | 1934.585 | 1948.955 | 21.532 / 21.466 |

这些小幅、相反方向的变化不作为性能提升。这个控制组证明接口修复没有改变原有输出和 offload 行为；本轮不能宣称仅靠开放 KleidiAI buffer 就取得新的模型加速。

## 最终保真组合验收

最终模块增加激活/输出布局保护后，再次完整 ABBA。基线是 CONCAT + CPU_REPACK + 原适配器；候选是 CONCAT + 开启 KleidiAI 但阻止 Q8_0 重量化 + 新适配器。模型、W8A8 侧车、输入、生成长度和计时设置不变。

| 输入 token | 基线 TTFT / ms | 候选 TTFT / ms | 基线 / 候选解码 token/s |
| --- | ---: | ---: | ---: |
| 64 | 279.998 | 286.540 | 21.529 / 21.428 |
| 512 | 1937.515 | 1946.975 | 21.192 / 21.189 |

- 32 次请求，包括预热，全部输出 token 一致；每种输入、每个版本有六个正式样本。四个进程各 3500 次实际 NPU 提交、runtime 回退为 0、未映射官方 Runtime。
- 最终候选的 64/512 输入、各 16 个 teacher-forced 步骤、每步 248320 维 logits，使用板端 `cmp` 与原 CPU_REPACK 混合参考逐字节一致，而不只看 top-1。
- 最终故障模块与纯 KleidiAI CPU 的相同完整 logits 也逐字节一致。诊断模块 SHA 与性能模块不同，未混用于计时。
- 正式样本最高温度 65.615 C，采样的大核频率保持 2.256/2.304 GHz，NPU 1 GHz；峰值 RSS 约 2.56 GiB。已恢复 CPU `ondemand` / NPU `rknpu_ondemand`，未禁用温控或覆盖原部署。

**本轮没有新的模型性能提升。** 候选短输入 TTFT 中位数反而慢约 2.3%，长输入慢约 0.5%，样本范围重叠；不把它包装成加速，也不据此扩大质量/兼容性结论。Q8 的已测部署继续选择原生 CPU_REPACK 强基线；本轮收益是安全的后端组合能力和消除隐藏精度变化。默认构建不强制开启 KleidiAI，显式开启时也不再暗改 Q8_0 权重。

保真 CPU 库下的同一 buffer 探针会跳过其明确不支持的 KleidiAI Q8_0 组合，而不是继续强塞权重；legacy 库仍覆盖这些布局的安全回退。

## 复现

先构建默认保真的 CPU 组合，再构建固定 iwagumi 模块。下面的两个 source 参数分别指已存在的固定版本 Git checkout；build 脚本归档已提交版本，忽略 checkout 的未提交改动。

```bash
python3 tools/build_rk3588_backend.py --source /path/to/llama.cpp \
  --output gui/runs/repro/kai-preserve \
  --kleidiai-archive /path/to/kleidiai-v1.24.0-src.tar.gz

python3 tools/build_iwagumi_backend.py --source /path/to/iwagumi \
  --ggml-source gui/runs/repro/kai-preserve/source \
  --ggml-lib gui/runs/repro/kai-preserve/lib \
  --output gui/runs/repro/iwagumi-packed
```

iwagumi 构建脚本检查固定 revision、配套 ggml 头文件和 CPU 模块 manifest，保存源码归档、补丁/工具快照、构建命令、许可证及 SHA256；交叉编译时排除宿主机 pkg-config/libdrm 头文件，避免 ABI 污染。`--baseline` 只应用 ABI 适配；`--inject-execute-failure` 生成明确标记的诊断模块。输出目录不能覆盖。

ABBA 的 `--candidate-npu-backend` 可指定不同的候选 NPU 模块；不传则双方使用相同模块。侧车和模型保持相同，不能用不同量化策略制造加速比。

原始日志、完整 logits、故障注入库和构建快照位于主机/板端的 `rk3588-backend-20261019` 实验目录，不覆盖原部署。完整模型仍只验证 Qwen3.5-0.8B 语言部分，不等于所有 GGUF 的兼容性或质量矩阵。

可分发的原始摘要、完整数值对照结果与构建哈希见 [本轮证据](rk3588-packed-20261019.json)。后续性能工作应转向保留分块 scale 的微内核、激活搬运/量化、输出 scatter 和 NPU 驻留复用，不继续把有损重编码包装成预打包收益。
