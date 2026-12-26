# 主流推理框架底层原理、缺陷与本机适配分析

> 目标机器：联想拯救者 R7000P 2020H（82GR）｜AMD Ryzen 7 4800H（8C16T，Zen 2，AVX2/FMA，无 AVX-512/AVX-VNNI）｜32 GB DDR4-3200 双通道（实测纯读 ~35 GB/s）｜NVIDIA RTX 2060 Laptop 6 GB（Turing SM 7.5，264 GB/s，FP16/INT8/INT4 Tensor Core，无 BF16/TF32/FP8）｜Vega 7 核显已启用并接管显示｜2× NVMe SSD｜Windows 11 + WSL2（Ubuntu 24.04）。

本文只讨论与“在这台机器上跑 MoE 本地推理”直接相关的底层机制与缺陷，不罗列营销参数。

---

## 1. 推理负载的第一性约束

对自回归 decode（batch=1）而言，每生成一个 token 的耗时近似由三部分组成：

```
T_token = T_GPU_serial + T_CPU_experts + T_sync_launch + T_head
```

- **GPU 部分**（注意力投影 Q/K/V/O、KV、路由、共享专家、lm_head）：每 token 需要读取的权重字节数 ÷ 显存带宽。RTX 2060 的 264 GB/s 决定了 2~3 GB 权重/token 的读取下限约 10~12 ms。
- **CPU 专家部分**（MoE 路由专家）：激活专家权重字节数 ÷ 内存带宽。Hy-MT3-30B-A3B 每 token 激活 8/128 个专家 × 47 层，约 1.15 GB 量化权重；双通道 DDR4-3200 实测读带宽上限 ~35 GB/s，理论下限 ~33 ms。本机当前 CPU 全核频率仅 ~1.6–1.9 GHz（受电源/温度/后台负载影响），实际指令吞吐成为第二约束。
- **同步/发射开销**：Windows WDDM 下每次 CUDA kernel/图发射约 50–100 µs，47 层每层 3 次发射就是 7–14 ms。这是很多框架在 Windows 上“看起来算力够但速度上不去”的隐藏主因。

MoE decode 的本质是 **带宽受限 + 调度受限**，不是算力受限；而 prefill 是算力受限（所有 prompt token 的专家计算都要做），这决定了 MoE 需要与 dense 模型完全不同的优化策略。

---

## 2. 主流框架逐一剖析

### 2.1 llama.cpp / ggml（Ollama、LM Studio 的内核）

**原理**
- 静态计算图（ggml cgraph）+ 多后端调度器（CPU / CUDA / Vulkan / Metal…）；张量按 `ggml_type` 分块量化存储。
- CPU 上对激活做 **Q8_K 动态量化**（每 256 元素一块：fp32 scale + int8[256] + 16 个 int16 部分和），权重 Q4_K/Q6_K 与 Q8_K 用 `vpmaddubsw`+`vpmaddwd`（AVX2）做整数点积；AVX-512/VNNI 机器有更快路径。
- CUDA 后端：注意力/稠密权重常驻显存（Q4_K/Q6_K 或反量化到 FP16），MoE 专家通过 `--n-cpu-moe` 或 tensor override 留在主机内存；CUDA MMQ（int8 Tensor Core 量化矩阵乘）、FlashAttention（FA_QUANTS 支持 q8_0 KV）等。
- 解码时每个 MoE 层：GPU 算注意力 + 路由 logits → 拷回主机 → CPU 逐专家（或按张量）算 GEMV → 结果拷回 GPU 累加。
- 实测本机基线（b13602，`-ngl 99 -ncmoe 99 -fa on -t 8`）：pp64 **25.6 tok/s**，tg32 **14.3 tok/s**（约 70 ms/token）；`D:\AI\services\hymt3\start.bat` 记录其旧版 b13132 服务约 11–12 tok/s。

**与本机相关的缺陷**
1. **CPU 专家并行方式低效**：按行/张量切分每个专家、逐专家同步；同一时刻 8 个专家并没有各自独占核心并行流式读取，线程间 barrier 多，每个线程的预取深度不足，难以吃满 35 GB/s。
2. **GPU 小矩阵 GEMV 带宽利用率低**：warp-per-row 1 行/warp 的写法在 5120×2048/2048×4096 上只有 ~180 GB/s（峰值 264），小矩阵（K/V、共享专家）只有 100–125 GB/s；每层十余个 kernel，WDDM 发射开销显著。
3. **共享专家与 CPU 专家没有真正重叠**：路由 logits 回传后才能选专家，框架在 GPU 上串行执行共享专家与注意力，CPU 专家阶段 GPU 大量空闲，反之 CPU 在 GPU 阶段空等。
4. **专家卸载是静态的**：`-ncmoe N` 只能按整层把专家留在 CPU，无法利用 6 GB 显存中剩余的 1.5–2 GB 缓存热点专家；也无法根据当前 token 动态把部分专家交给 GPU。
5. **prefill 在 CPU 专家上退化为逐 token 的 GEMV**：pp64 只有 25.6 tok/s；对 30B-A3B 的 prompt 处理时间远高于 GPU 应有的算力。（本引擎第三轮通过专家聚合多 token 汇编内核 + 热点专家批量 GPU 卸载 + 批量 tiled GEMM 将 prefill 提升到 82–92 tok/s，约为其 3.2–3.6×。）
6. **每次 MoE 层都做主机同步**：GPU→CPU 的 logits/激活回读 + 下一层继续，形成逐层“气泡”。
7. Windows/WDDM 下默认不支持 CUDA Graph 跨主机同步，kernel 发射延迟被放大。
8. CPU 侧量化激活需要额外 Q8_K 量化（本机 ~0.3–1 ms/token 级），且 AVX2 整数点积在 Zen 2 上受 1.7 GHz 左右频率限制。

**值得借鉴**：Q4_K/Q6_K 存储格式、Q8_K 激活量化 + `vpmaddubsw` 内核、混合 CPU/GPU 放置、FlashAttention 量化 KV。

### 2.2 Ollama / LM Studio / Jan 等封装

- 本质是 llama.cpp 的进程/服务封装（Ollama 用 Go server + llama.cpp 引擎；LM Studio 用 llama.cpp + 自家 runtime）。
- **缺陷**：默认参数面向通用场景（默认 GPU 全量 offload，MoE 在 6 GB 卡上会自动回退或 OOM）；难以细粒度控制 `-ncmoe`、KV 量化、批处理、专家分布；后台服务与模型扫描增加内存/磁盘开销；没有针对本机的 MoE 专门调度。

### 2.3 vLLM

**原理**
- **PagedAttention**：KV cache 按固定大小 block 分页管理，消除连续显存预分配碎片，支持高并发连续批处理（continuous batching）。
- **FlashAttention / FlashInfer / Triton 内核**；CUDA Graph 捕获 decode 图；MoE 用 Triton grouped GEMM / fused MoE 内核按 token 分组做专家 GEMM。
- 张量并行/流水并行面向多卡。

**本机缺陷**
1. 官方要求 compute capability ≥ 7.5（RTX 2060 刚好达标），但 Turing 上 FlashAttention 需要 SM80+，自动回退到 Triton/FlexAttention；**Triton 在 SM<80 上不使用 Tensor Core**，prefill 可慢一个数量级。
2. V1 引擎大量假设 Ampere+ 特性（异步拷贝、BF16、更大 shared memory）；Turing 上支持脆弱，需 SM75 分支/补丁。
3. **无法把 30B MoE 的 15.8 GB 专家放进 6 GB 显存**；vLLM 不支持 CPU 专家卸载，无法运行本机主力模型。
4. 预分配 KV/激活池、Python 调度、Triton JIT 编译时间，对单用户 30B-A3B 是纯开销。

### 2.4 SGLang

**原理**
- **RadixAttention**：用 radix tree 在前缀间共享 KV，配合压缩状态机做高并发前缀复用。
- **Overlap scheduler**：CPU 调度与 GPU 计算重叠；集成 FlashInfer、Triton、CUDA Graph。

**本机缺陷**
- 面向大显存、高并发；FlashInfer/Triton 新内核默认 SM80+；6 GB 显存连 30B-A3B 的 KV+激活池都吃紧，更无法容纳专家；无 CPU 专家卸载；Windows 需走 WSL2，进一步引入虚拟化开销。单用户场景下 Radix 前缀缓存收益有限。

### 2.5 TensorRT-LLM

**原理**
- 离线构建 TensorRT 引擎：按目标 GPU 架构特化 kernel、层融合、量化（FP8/FP4/INT8/INT4）、in-flight batching、paged KV。
- 性能上限通常最高，但依赖 NVIDIA 新架构特性。

**本机缺陷**
- 重点优化 Ada/Hopper/Blackwell 的 FP8/FP4、TMA、异步拷贝；Turing 不支持 BF16/TF32/FP8，能用的融合/量化路径有限。
- 30B 专家无法放入 6 GB；没有 CPU MoE 混合执行；引擎构建耗时长、对 GGUF 新架构（如 `hy_v3`）支持滞后；闭源组件多。

### 2.6 ExLlamaV2 / ExLlamaV3（EXL2 / TabbyAPI）

**原理**
- EXL2 混合比特量化（按层/张量敏感度分配 2–8 bit）；手写 CUDA dequant+GEMV/GEMM 内核；分页式 KV 缓存；batch size=1 调度极致优化。
- V2 支持 CC≥7.0（含 Turing）；V3 转向 Ampere+。

**本机缺陷**
- V2 已归档；Turing 上 FlashAttention-2 不可用，回退 xformers，prefill 慢。
- 纯 GPU 推理：6 GB 放不下 30B-A3B 的 15.8 GB 专家；没有 CPU/GPU 混合专家执行；EXL2 量化工具链对 `hy_v3` 这类新架构适配慢。

### 2.7 MLC-LLM / TVM

**原理**
- 编译器路线：TVM Relax 图优化 + 代码生成（CUDA/Vulkan/Metal/WebGPU），GroupQuant 量化，运行时轻量。

**本机缺陷**
- 对 SM75 的手工调优 kernel 少（更多面向 Ampere+ 的 Tensor Core MMA 与 async copy）；MoE 动态形状/专家 gather 支持有限；模型转换与编译流程对新架构跟进慢；无 CPU 专家混合卸载。Vulkan 后端可跑（本机 Vulkan prefill 比 CUDA 快约 15–30%，但 decode 慢 ~12%），仍受 6 GB 显存限制。

### 2.8 KTransformers / PowerInfer / Mixtral-offloading / FlexGen 等“异构/卸载”方案

**原理**
- KTransformers：GPU 放注意力和共享/稠密权重，CPU 放 MoE 专家，CPU 侧使用 AMX/AVX-512 优化的专家内核 + 专家缓存，是“CPU+GPU 混合 MoE”的代表。
- PowerInfer：利用神经元激活稀疏性，把热神经元放 GPU、冷神经元放 CPU。
- FlexGen/Mixtral-offloading/AirLLM：层/专家换入换出、LRU 缓存、量化压缩，以延迟换显存。

**本机缺陷**
- KTransformers 的 CPU 内核深度绑定 Intel AMX/AVX-512，AMD Zen 2 只有 AVX2；Windows 支持弱，主要走 Linux/WSL；对 6 GB Turing 的专家热缓存策略不够细。
- PowerInfer 需要稀疏激活模型与离线 profile；对 dense 激活比例高的 MoE 收益有限。
- 换页方案依赖 PCIe/SSD，解码延迟高，不适合交互式。

### 2.9 PyTorch / ONNX Runtime / OpenVINO / DirectML

- **PyTorch eager / torch.compile**：Python/调度器开销大，WDDM 下逐算子发射；无 CPU MoE 协同；不适合 6 GB + 30B 混合。
- **ONNX Runtime**：CUDA/TensorRT/DirectML EP 对 dense 模型成熟；MoE 需要导出为动态 gather 图，专家数量大时图/内存开销高；ORT 1.31 本机默认只有 CPU EP。
- **DirectML**：可同时驱动核显/独显（本机核显已启用），适合 ONNX CNN/编码器；对 30B MoE 不可行。
- **OpenVINO**：Intel 专用优化，AMD 核显/CPU 无优势。

### 2.10 其它：DeepSpeed / Megatron / DeepEP / Tutel / FasterMoE

- 面向多卡/多机训练或大显存推理：专家并行（EP）、All-to-All、分组 GEMM、通信-计算重叠；依赖 NVLink/RDMA 与大显存，对单台 6 GB 笔记本 + 32 GB 内存无直接可用性。其“按 token 分组做专家 GEMM”“专家负载均衡”的思想可借鉴到单机 CPU 批处理。

---

## 3. 共性缺陷总结（针对本机）

| # | 缺陷 | 影响 | 我们的对策 |
|---|---|---|---|
| 1 | MoE decode 受 CPU 内存带宽限制，但框架 CPU 内核/并行方式低效 | 14.3 tok/s（llama.cpp）离 33 ms 下限仍有距离 | 手写 AVX2 汇编 Q4_K/Q6_K×Q8_K GEMV；8 专家 × 2 线程（SMT 对）并行；futex 同步；16 worker |
| 2 | GPU 小 GEMV 带宽利用率低（~180 GB/s） | 注意力/共享专家/头投影耗时偏高 | 4 行/warp GEMV（实测 205–237 GB/s）；QKV 合并、gate/up 合并 |
| 3 | 每层十多个 kernel + 每层同步，WDDM 发射开销 50–100 µs/次 | 7–14 ms/token 纯开销 | 每层一张 CUDA Graph；把上一层的 MoE 汇总+残差+下一层 RMSNorm 融进下一层图；GPU 侧 `k_wait_ready` 等待 CPU 专家，主机提前发射下一层图隐藏发射延迟 |
| 4 | 共享专家与 CPU 专家串行、GPU 空闲 | 每层浪费 GPU 并发机会 | 图内顺序：注意力→路由→写标志→共享专家；CPU 专家与共享专家并行；主机用 mapped pinned memory 标志轮询，替代 cudaEvent 同步 |
| 5 | 显存未用于专家（静态全 CPU） | 2 GB 显存闲置 | 设计中的热点专家 GPU 缓存（FP16/INT8，校准统计覆盖 ~20–30% 选择）作为下一步 |
| 6 | 每层路由/激活回读同步开销 | 每层 50–100 µs 级 | 路由 logits 与 ffn_x 由 GPU 直接写入 mapped pinned host memory，GPU 写标志，主机轮询 |
| 7 | 激活 Q8_K 量化与 top-k 标量实现慢 | ~2 ms/token | AVX2 量化 + 插入式 top-8（实测降到 0.33 ms/token） |
| 8 | prefill 逐 token 走 CPU 专家，极慢 | 42 token prompt 需 ~3 s | 已做（第三轮）：按专家聚合的多 token 汇编 GEMV（≤4 token 复用权重）+ GPU 批量 tiled GEMM/因果注意力 + 热点专家批量 GPU 卸载；42–47 token prompt 3× 提速至 ~0.54 s（82–88 tok/s） |

---

### 3.1 落地情况（第二轮迭代后）

- 缺陷 1（CPU 专家内核/并行低效）→ 已做：SIMD scale 解码汇编内核（Q4_K ~22.9 GB/s、Q6_K ~26.4 GB/s）+ 16 worker 按余数分配（所有核心满载）+ futex barrier。
- 缺陷 2（GPU 小 GEMV 带宽低）→ 已做：4 行/warp GEMV（178→237 GB/s）；QKV/共享 gate-up 合并；注意力投影与 lm_head 改用 int8（`__dp4a`）权重，读取量再减半。
- 缺陷 3/6（每层多 kernel、逐层同步、路由回读）→ 已做：每层单 CUDA Graph；`HotUpload` 单次 pinned H2D；mapped pinned 标志轮询 + GPU 侧 `k_wait_ready` + 主机提前发射下一层图；GPU 热点专家阶段 `g_hot[l]` 位于共享专家之后、下一层 wait 之前，与 CPU 专家完全并行。
- 缺陷 4（共享专家与 CPU 专家串行、GPU 空闲）→ 已做：图内顺序 注意力→路由→写标志→共享专家，标志到达后 CPU 专家立即启动。
- 缺陷 5（显存闲置、静态全 CPU 专家）→ **已做（第二轮核心）**：GPU 热点专家缓存（Q4_K/Q6_K 原始量化字节，700 槽 ≈ 2.0 GiB，CUDA `__dp4a` 内核，在线 LFU + 热度表持久化），实测 GPU 命中 38–41%，CPU 专家时间 44.6 → 30–32 ms/token，端到端 17.35 → 23.5–24.9 tok/s。
- 缺陷 7（激活量化/top-k 慢）→ 已做：AVX2 Q8_K 量化 + 插入式 top-8（select+quant 2.0 → 0.33 ms/token）。
- 缺陷 8（prefill 逐 token 极慢）→ **已做（第三轮核心）**：多 token 汇编内核（gemv_q4k/q6k_q8k_multi，M=1..4，按专家聚合复用权重）+ GPU 批量内核（T tiled GEMM、批量 QK-Norm/RoPE/KV、因果注意力、router、SwiGLU、finish）+ WorkerPool 动态任务队列（LPT 排序）+ 热点专家批量 GPU 卸载（按 item 计，与 CPU pool 并行）+ prompt 分块（默认 64，上限 128）。47-token prompt prefill 2.5 s（19 tok/s）→ 0.54 s（82–88 tok/s）；109-token prompt 5.39 s（20.2 tok/s）→ 1.18 s（92 tok/s），已远超同机 llama.cpp pp64 25.6 tok/s；decode 路径不变（~23–25 tok/s）。

## 4. 为什么不是“直接用 llama.cpp 改”？

- llama.cpp 的 CUDA 后端、调度器、GGUF 加载非常成熟，但它的 **MoE CPU 执行路径、GPU 小 GEMV 内核、逐层同步模型** 是为“通用兼容”设计的，且受上游代码结构约束，难以把“CPU 专家与 GPU 注意力/共享专家流水线重叠 + 每层单图 + 热点专家缓存”做成默认路径。
- 本项目的定位是 **针对 `hy_v3`（Hy-MT3-30B-A3B）与这台 4800H + RTX 2060 6GB 的专用推理引擎**：只支持这一种架构，换取极致的调度与内核特化；GGUF 直接读取，不需要转换；在相同模型、相同精度族（Q4_K/Q6_K + Q8_K 激活）下与 llama.cpp 逐 token 对照验证。

---

## 5. 关键数值对照（本机实测）

| 项目 | 数值 |
|---|---|
| 内存纯读带宽（8T/16T） | 35.5 / 36.7 GB/s |
| FP32 FMA（1T/8T/16T） | 65–72 / 350–430 / 590–640 GFLOPS |
| RTX 2060 1-row/warp GEMV（5120×2048） | 117.7 µs，178 GB/s |
| RTX 2060 4-row/warp GEMV（5120×2048 / 2048×4096） | 88.4 µs（237 GB/s）/ 72.3 µs（232 GB/s） |
| 1-row/warp lm_head（120832×2048） | 1983 µs，250 GB/s（已接近峰值） |
| llama.cpp b13602 基线 | pp64 25.6 tok/s；tg32 14.3 tok/s（~70 ms/token） |
| moe-forge（16 worker，ctx512/4096） | **16.78–16.88 tok/s**（59.3–59.6 ms/token），见 BENCHMARKS.md |
| 正确性 | “Hello” 前 6 个贪心 token 与 llama.cpp 完全一致；3 条翻译样例输出与 llama.cpp 完全一致 |


---

## 6. Qwen4-35B-A3B（qwen4exp）专项分析（2026-12-23 第四轮）

### 6.1 与 hy_v3 的关键差异

- 模型规模同一量级（35B-A3B，40 层主干、256 专家 top-8 + 共享专家），但注意力是 **30 层 GatedDeltaNet 线性循环 + 10 层 QSA 稀疏全注意力**，而不是全 attention；另有每层 HC 混合、层 1 的 3-gram PLE/Engram 大表（10.73 GiB IQ4_NL）以及逐层不同的专家量化（IQ4_XS/Q4_K/Q5_K/Q6_K 四种）。通用框架（llama.cpp）对这些组件都有实现，但 CPU/GPU 路径是通用泛化实现；本机瓶颈从 hy_v3 的“Q4_K/Q6_K 单一类型 + 全注意力”变为“4 种专家量化混合 + GDN/QSA/PLE 大量小 kernel + 显存受限的热点缓存”。
- 模型权重（Qwen4 UD-Q4_K_M，33 GiB 左右分布在 2 个 shard，另有 1.47 GiB MTP）已超过 32 GiB 物理内存，不能像 hy_v3 那样整模型常驻 mmap 页缓存；本引擎选择 GPU 只常驻 2.6–2.9 GiB 的注意力/共享/ router/HC/lm_head（Q8_0→36B 块），专家原始字节通过 mmap 按需读取，1.0–1.9 GiB 显存用于热点专家缓存，PLE 表保持 mmap 仅按 token 读取 16 行。

### 6.2 本机对比（同模型、同 GGUF、贪心）

| 项目 | llama.cpp b13132（llama-completion -no-cnv） | moe-forge-qwen4（10 workers，HIGH） | 加速 |
|---|---:|---:|---:|
| 原始 France prompt 5 tok 评测 | 3.04 tok/s | 22–29 tok/s（后续 token 稳态） | 7–9× |
| 原始 prompt decode（gen 23–64，受温度/后台） | 7.2–10.3 tok/s | 21–35 tok/s（持续重载下 21–29；轻载/冷机 33–35） | 3–4.5× |
| 聊天模板 prompt prefill（36–61 tok，逐 token） | 约 3–5 tok/s（llama prompt eval） | 18–27 tok/s | 4–7× |
| 生成文本（France 原始 prompt） | “ Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The” | 冷路径逐 token 相同；热路径在 Spain/France/Italy/Germany 近并列（logits 差 <0.4）处翻转为 “ Spain is Madrid … Italy … Germany” | 允许的数值翻转 |

- llama.cpp 基线命令：`llama-completion.exe -m shard1 -no-cnv -p ... -n 24 --temp 0 -ngl 99 -ncmoe 40 -t 8 -fa on --no-warmup -c 512`；在 16 GB 以上 RAM/6 GB VRAM 下 llama.cpp 需要把大部分专家放 CPU，且 GDN/QSA/PLE 与 40 层小 kernel 均有通用调度开销。
- 本引擎为什么快：① 每层一张 CUDA Graph，把 GDN conv+norm、QSA indexer prep/pool/select、HC、router、共享专家、热点专家全部捕获进图，消除 WDDM 每 kernel 50–100 µs 的发射开销；② 先发射下一层图再唤醒 CPU worker，把 GPU 热点阶段与 CPU 专家并行，并避免满核时主机发射被抢占（单层 0.23 ms → 0.04 ms）；③ hand-written CUDA 融合 kernel（GDN step/conv_norm/norm_gated_quant、HC rmsnorm_quant/down_inj/mix_quant、QSA bitonic top-k）；④ 手写 NASM Q5_K/IQ4_XS×Q8_K 内核，补齐 Qwen4 独有的两种低比特专家格式；⑤ 变长热点槽把 3 种专家尺寸精确打包，1788 MiB 放 952 个专家（固定槽只能 802 个），profile 固定集合避免早发提升带来的抖动；⑥ 32 GB 内存下页预取消除每 token 1.8 万次软页错误。

### 6.3 仍存在的差距与原因

1. **无批量 prefill**：Qwen4 路径是逐 token 前向（每条 prompt token 都走完整 40 层 decode 流水），36–61 token 聊天/翻译 prompt 需 1.2–2.5 s（18–27 tok/s）。hy_v3 的 multi-token GEMV + GPU tiled GEMM 需要为 GDN 循环状态、QSA indexer、PLE 3-gram 和 HC 重写，尚未实现；这是当前最大可优化点。
2. **CPU 专家在持续重载/高温下明显波动**：本机后台进程（opencode-desktop/msedgewebview2/audiodg 等）常占 1 个以上逻辑核，且 4800H 在 CPU+GPU 同时满载时降频；实测 hot decode 在 21–35 tok/s 间波动，no-hot 在 12.7–20.4 tok/s 波动。HIGH 优先级与 worker 数 10 能消除 10–70 ms 的屏障长尾，但不能消除降频。
3. **内存压力**：预取全部专家页后 WS≈21 GiB，系统可用物理内存仅 0.5–1 GiB；同时开浏览器/IDE 会加剧内存调度和后台竞争。Qwen4 的 33 GiB 权重超过物理内存，这是 32 GB 机器的硬限制。
4. **热点缓存容量**：6 GB 显存中主干 GPU 权重已占 2.6–2.9 GB，留 128 MiB 余量后约 1.79 GiB 给热点专家（952 个）；profile 匹配时命中 73.9%（实际 64 层生成 16319/22080 picks），不匹配时靠 LFU 驱逐/提升适应，首跑更慢。
5. **数值近并列**：路由 top-8 离散选择与 MoE 累加顺序差异会被近并列 logits 放大；France 第 6 token 在 top-4 差距 <0.4 时热/冷/llama.cpp 会选不同国家（后续仍连贯，但热路径可能进入不同改写）。GPU-hot 与 CPU 单专家相对误差仅 3.3e-7–6.0e-7，说明不是 kernel 语义 bug，而是正常浮点精度差。
6. **其他未做**：MTP 层 40 未用于投机解码；ctx 上限已扩到524288（512K：raw ring + host-mapped KV 10GiB + pooled 671MB显存 + 跳过预取）（indexer select 改全局 scores + radix top-k；64K 下 KV/indexer 约1.7GB，热缓存缩到约99–130槽，需长ctx profile）；未做 Tensor Core int8 批量 GEMM。


### 6.4 二阶段结果更新（2026-12-23，最终）

- 热点 GPU row-dot 按“128 B 连续合并访存”重写（Q4_K/Q5_K/IQ4_XS/Q6_K 四格式；Q5_K `__vcmpeq4`、IQ4_XS warp 寄存器 LUT、Q6_K 16 lane/块+SWAR 减 32），8 专家 GPU-hot 单层自测 0.374–0.664 → 0.150–0.184 ms，热点阶段不再拖慢关键路径。
- 融合同步推进：combine+RMSNorm/量化、共享门 sigmoid+加和+combine+量化、HC up 从 f32 块内 shared 量化、共享 SwiGLU+量化、GDN step 状态 shared 缓存（4 MB vs 8 MB 全局流量/层）、GPU argmax 只回传 4 B token id。各层图节点约 36/42 → 25/31，cudaGraphLaunch 主机耗时随节点数下降；head+sync 2.60→2.33 ms。
- 热点表训练改为 run_counts 固定点迭代：952 槽命中 73.9%→**84.3%**（18607/22080 picks，0 promotions），平均 CPU 专家 2.09→1.15/层；与 no-hot 路径相比仅在近并列国家 token 换序，文本连贯；no-hot logits 与融合前 max_abs=0。
- 最终实测（France 原始 prompt，gen 64，10 workers，HIGH 优先级）：ctx512 hot **39.6–39.9 tok/s（25.0–25.3 ms/token）**，ctx4096 hot **40.2–41.3 tok/s（24.2–24.9 ms/token）**；no-hot 20.8–22.0 tok/s；llama.cpp 7.2–10.3 tok/s → 约 **4–5.7×**；同批 hot 分项：gpu-attn+flag 13.7 ms、select 0.30、cpu-moe 8.6、head+sync 2.33。
- 文本前端仍逐 token prefill：30–61 token prompt 1.3–2.6 s（23–24 tok/s，约 llama prompt eval 的 5–7×）；语义样例正确（en→zh 保留 “lengthy”、zh→en 与中文问答正确）。
- 试过但否决：自旋 worker 池/barrier、绑核、主线程参与分片、稠密 Q8_0→Q6_K 压缩（权重误差 2.26%，logits cos 0.66）等，原因见 BENCHMARKS Q4-6.4 与 DESIGN §15.8。后续若继续追“质变”，最大方向为 Qwen4 批量 prefill（目前 30–61 token 需 1.3–2.6 s）与 MTP 投机解码，二者都需要多 token 批量 GDN/QSA/PLE/专家内核，工作量远大于单 token 路径优化。

### 6.5 异步发射与单 token 理论极限（最终）

- LaunchHelper 专用 HIGHEST 线程（绑 CPU15，主线程避开）与主线程 CPU 专家派发并行执行 cudaGraphLaunch，cpu-moe 8.6–8.8 → 6.6–7.7 ms，净提速约 1.4 ms/token；token 末尾 wait_launch 修掉了 D2H 早于 g_final 提交的竞态。默认 workers=8。
- 最终实测：ctx512 39.7–42.6 tok/s，ctx4096 gen64 42.25 tok/s（23.7 ms/token），热点命中 84.3%，输出 token 与同步版一致。
- 单 token 硬件下限：GPU 每 token 显存读取 ≈3.18 GB（稠密 2.08 + 热点 0.53 + lm_head 0.572），实测 GEMV 233–255 GB/s，GPU R≈13.0 ms；加上不可重叠的 CPU 专家（~6.6 ms）与 head/sync（2.3 ms），理论理想极限约 16–18 ms（60–65 tok/s）。当前 23.7 ms 已接近该极限的 ~70%；再要 2× 只能多 token 批量/投机（MTP），且按 Q4-6 的 MTP lm_head 成本模型需要 T≥8 且接受率≥85% 才有望 2×，单 token 优化已接近封顶。

### 6.6 256K 上下文硬件分配调度（2026-12-24）

- 分层：host pinned KV 5 GiB（不 memset）+ GPU pooled indexer 320 MiB + 剩余显存热专家缓存 818 槽/1528 MiB；256K 专用 818 槽 profile 命中 80.5%（默认 952 条截断仅 43.9%）。
- RAM：`partial_preload` 预留 2 GiB，按 `cold_profile_qwen4_256k.txt` 频次预取非 hot 冷专家（1644 ranked），余量轮转预热其余冷专家（约 4400），共约 11.1 GiB；WS≈19.9 GiB、available≈2 GiB。
- Host-KV QSA：选中 K/V 行 gather 到紧凑显存 staging（每行跨 PCIe 一次），再跑与旧内核同序的 scores/softmax/V；PCIe 320→40 MB/token，满 top-2048 稳态 3.541→0.749 ms/层（4.73×），10 层 35.4→7.5 ms/token，单测与端到端 logits 对旧 host-KV 路径 max_abs=0.0。
- 端到端 ctx262144 France gen64：旧默认 9.77 tok/s（102.4 ms）→ 新策略 39.7–40.7 tok/s（24.6–25.2 ms），约 4.1×；仅 profile 匹配不预取 30.6–31.0 tok/s。
- 限制/修正：多块 radix indexer top-k 把满 65536 组从 3.42→0.38 ms/层（10层 34→3.8ms/token）；ctx262144 下实测 4105-token 深度端到端 gen32 **28.41 tok/s（35.2ms；prefill 4105 tok 132.3s=31.0 tok/s）**，满 256K 深度推算约 **37ms/token（~27 tok/s）**；512K 仍需各自槽数 profile。

### 6.7 与 llama.cpp 的 256K 实测对比与根因（2026-12-24）

- 同 GGUF/同 prompt/同机：llama.cpp b13132 `-ngl 99 -ncmoe 40 -t 8 -fa on -c 262144` FP16 KV **7.45–8.15 tok/s（122.7–134.2ms）**；本引擎 **39.7–40.7 tok/s（24.6–25.2ms）→ 4.9–5.4×**。llama.cpp `-nkvo` 1.71 tok/s；有损 q8/q4 KV 9.76/10.71 tok/s（仍慢 3.7–4.1×）。本引擎无 GPU 热缓存（冷预取）仍 21.88 tok/s，无热缓存/无预取 18.24 tok/s。
- 根因1专家放置：llama 全部 19.2GiB 专家 CPU_Mapped、320 次/token 全 CPU、无热点缓存；本引擎 1.5GiB 显存热缓存覆盖 80.5% picks（CPU 专家降至约 1.56/层）。
- 根因2 CPU 内核/内存：自写 NASM AVX2 GEMV + 8 workers + 冷专家频次预取（~11GiB）使全 CPU 专家仅 30.2ms（无热）/7.5ms（热）；llama 通用 ggml CPU 路径+mmap 页失效使基线约 123–134ms。
- 根因3 KV/Indexer/QSA：llama 在 6GB 卡上虚拟分配 6.4GiB KV/indexer 触发 CUDA 系统内存回退，`-nkvo` 又每 token 全容量 k-pool 映射/扫描（随 ctx 线性变慢）叠加 host KV 读取；本引擎 pinned host KV 5GiB + GPU pooled 320MiB + 紧凑 staging QSA（PCIe 320→40MB/token，7.5ms/token@top2048）+ 多块 radix indexer（0.38ms/层@65536组）。
- 根因4 调度/专用化：CUDA Graph、异步 LaunchHelper 重叠、HC/GDN/共享专家/热点 MoE 融合；llama.cpp 通用逐 token 图与 CPU↔GPU 串行协调。反面代价：本引擎只支持 Qwen4 固定结构。
- 公平性：本引擎用 HIGH 优先级与 France 训练 profile/cold profile（40 tok/s 配置的一部分）；去掉热缓存仍快 2.7–2.9×（FP16）。vLLM/SGLang 等 GPU 常驻框架无法在 6GB 显存容纳 22GiB 模型+5GiB KV，未作可运行基线；LM Studio/Ollama 同属 llama.cpp/ggml。
