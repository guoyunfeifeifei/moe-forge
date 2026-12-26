# moe-forge

A self-written C++/CUDA/x86-64 NASM local inference engine for Qwen4-35B-A3B (UD-Q4_K_M) and Hy-MT3-30B-A3B. The Qwen4 batch engine runs 256K context on a 6GB RTX 2060 Laptop + 32GB RAM machine with exact FP16 KV, a native-format GPU hot-expert cache, host-pinned KV, batched prefill, hybrid GPU KV prefix, and prefix snapshots.

- English build and benchmark write-up with figures: [x-article/article.md](x-article/article.md)
- Qwen4 batched build: `build_qwen4_batch.cmd` -> `build\moe-forge-qwen4-batch.exe`
- Preserved single-token version: `versions\v1_single_20261224\`

## Setup notes

- Put the GGUF shard files in `models/` or set `QWEN4_MODEL` to the first shard path (the engine finds the second shard next to it).
- Build prerequisites: Visual Studio C++ build tools, NVIDIA CUDA Toolkit (`nvcc`), NASM, Python 3. Python packages: standard library only.
- Hot/cold profile text tables are in `build/*.txt` (small frequency tables, no model weights).
- The files in `versions\v1_single_20261224\` and `versions\v2_batch_20261224\` are source snapshots; rebuild executables with the included `.cmd` scripts.

---

# moe-forge

**面向联想拯救者 R7000P 2020H（Ryzen 7 4800H + RTX 2060 6GB + 32GB DDR4-3200）的 Hy-MT3-30B-A3B（hy_v3）与 Qwen4-35B-A3B（qwen4exp）专用混合 MoE 推理引擎。** 两个架构各有独立可执行文件：`build\moe-forge.exe`（hy_v3）与 `build\moe-forge-qwen4.exe`（qwen4exp），共用 GGUF/量化/汇编内核。

- **CPU 专家内核**：手写 x86-64 汇编（NASM，AVX2+FMA），Q4_K/Q6_K × Q8_K 整数点积，SIMD scale 解码；Q6_K×Q8_K 聚合带宽 25–26 GB/s。
- **GPU 注意力/共享专家**：手写 CUDA（SM 7.5），4 行/warp GEMV、QKV 合并、gate/up 合并、融合 QK-Norm+RoPE+KV、融合残差+RMSNorm 与 MoE 汇总；注意力投影与 lm_head 采用 int8 量化权重（`__dp4a`）。
- **GPU 热点专家缓存**：GGUF 原始 Q4_K/Q6_K 专家字节常驻显存（默认 700 槽 ≈ 2.0 GiB），CUDA `__dp4a` 内核按需计算被路由到的热点专家（实测命中 38–41%）；在线 LFU 提升/驱逐、pinned staging 环形缓冲异步拷贝、`--hot-load/--hot-save` 跨进程持久化热度表。
- **流水线**：每层 CUDA Graph + GPU 侧 wait 节点 + 主机提前发射下一层图；主机用 mapped pinned 内存标志轮询路由结果，GPU 共享专家/热点专家与 CPU 专家并行；GPU 热点阶段与 CPU 阶段通过每层独立 `g_hot[l]` 图重叠；`HotUpload` 合并 plan+激活为单次 pinned H2D。
- **Worker 调度**：16 个 worker 按 `16/n_cpu` 余数分配到所有 CPU 专家，futex barrier；主进程 ABOVE_NORMAL 优先级。
- **批量 prefill**：`gemv_q4k/q6k_q8k_multi` 多 token 汇编内核（M=2..4，权重一次解包供多 token 复用）；GPU 批量 tiled GEMM（64×TN 分块，int8/FP16 权重反量化到共享）、批量 QK-Norm+RoPE+KV、因果注意力、router、SwiGLU、融合 finish；WorkerPool 动态专家任务队列（LPT 排序）；热点专家按 item 批量卸载到 GPU 与 CPU pool 并行；prompt 分块默认 64（上限 128，0 回退逐 token）。
- 直接读取 GGUF，无需转换。


## Qwen4-35B-A3B（qwen4exp）专项（2026-12-23 第四轮）

- **独立引擎**：`src/engine_qwen4.cpp` + `src/gpu_qwen4.cu/.h` + `build_qwen4.cmd` → `build\moe-forge-qwen4.exe`（hy_v3 的 `src/engine.cpp`/`build.cmd` 保持不变）。直接读取两分片 UD-Q4_K_M GGUF（主干 40 层；PLE/Engram 表 10.73 GiB 保持 mmap；MTP 层 40 未启用）。
- **完整 qwen4exp 架构**：Hyper-Connections（4 路，低秩 256）、30 层 GatedDeltaNet 线性注意力 + 10 层 QSA 稀疏全注意力（GQA 16Q/2KV、head_dim 256、partial RoPE 64 维、indexer 4 头×128 维、分组 top-512 bitonic GPU 选块）、层 1 PLE 3-gram Engram（主机哈希查表+IQ4_NL 反量化）、MoE 256 专家 top-8 ffn=512 + 共享 512（sigmoid gate）、Q8_0 lm_head。
- **手写 CPU 汇编内核**：`src/kernels.asm` 新增 `gemv_q5k_q8k_f32` 与 `gemv_iq4xs_q8k_f32`（AVX2/FMA，Q5_K 176 B 块 qh 位展开 + SIMD scale 解码；IQ4_XS 136 B 块 `vpshufb` LUT + `vpsrlvd` 高位 scale 提取 + `vpsignb` 有符号乘加），配合原有 Q4_K/Q6_K 汇编内核覆盖该模型 4 种逐层不同的专家量化（IQ4_XS/Q4_K/Q5_K/Q6_K）。`--selftest` 相对去量化 float 参考误差 2.1–3.3e-3（Q8_K 激活量化噪声）。
- **手写 CUDA 内核（本轮重写热点关键路径）**：SM 7.5。
  - **热点专家 row-dot 2–4× 提速**：Q4_K/Q5_K 改为 warp 内 32 lane 各取 4 字节、单次读满 128 B qs 的完全合并访存映射（Q5_K 用 `__vcmpeq4` 展开 qh 第 5 位）；IQ4_XS 改为 128 B 合并 qs + `__shfl_sync` warp 寄存器 LUT 查表；Q6_K 采用 16 lane/256 块（2 块/warp）合并 ql/qh 读取与 SWAR 字节减 32 消除 bs/min 项；`--selftest` 8 专家 GPU-hot 单层耗时 **0.374–0.664 ms → 0.150–0.184 ms**，数值相对 CPU 3.3e-7–7.4e-7；热点阶段完全被 CPU 专家计算掩盖。
  - **融合**：GatedDeltaNet step 用 16 KB shared 缓存整块状态（128×32），单次全局读+单次全局写（状态流量 8 MB→4 MB/层）；HC combine + 下一层分组 RMSNorm/Q8_0 量化融合；add_shared_gate + sigmoid gate 点积 + HC combine + RMSNorm/量化融合；HC up 投影在 block 内 shared 量化 lo 并从 f32 直接计算（去掉单独 quant_lo 内核）；共享专家 SwiGLU+量化融合。
  - **GPU argmax**：贪心解码在图上追加两段 argmax（128 线程/64 块归约），仅 D2H 4 字节 token id（不再回传 993 KB logits、不再主机扫描 248320 logits）；head+sync 2.60 → **2.33 ms**。
- **异步图发射线程**：专用 HIGHEST 线程（绑 CPU15，主线程避开该核）并发执行 `cudaGraphLaunch`，主线程同时唤醒 CPU worker；发射开销不再串行在 CPU 专家之前（cpu-moe 8.6–8.8 → 6.6–7.7 ms，gpu-attn+flag 13.7 → 14.2 ms，净省 ~1.4 ms），默认 workers 调为 8。
- **每层 CUDA Graph + 热点缓存**：分层图捕获全部 GPU 计算与 GPU 侧 `gpu_wait_ready`；热专家阶段嵌入下一层图开头与 CPU 专家重叠；主机**先 `cudaGraphLaunch` 再唤醒 CPU worker**（满核时单层发射 0.23 ms → ~0.05 ms）。变长热点槽按 3 种专家字节大小（1,835,008 / 1,900,544 / 2,301,952 B）精确打包，ctx512/ctx4096 均可装 952 个专家（1782 MiB；固定 2.3 MB 槽仅 802 个）；节点融合（去掉 quant_lo/dot_sigmoid 等独立内核）降低 graph 节点数与发射开销。
- **热度表训练修正与固定点**：保存 profile 改为统计**本次进程实际 picks**（`run_counts`）而非累加 LFU 计数；对目标 prompt 迭代训练到固定点后，952 槽命中 **84.3%（18607/22080 picks）**、0 promotions、CPU 专家约 **45.9 picks/生成 token（≈1.15/层，比初始 2.09 减 45%）**；且生成 token 与 no-hot 路径语义一致（仅近并列国家顺序不同）。`--hot-load/--hot-save`。
- **CPU worker**：默认 10 workers（`workers/n_cpu` 行分片 + 两阶段 futex barrier + 归约）；默认 HIGH 优先级 + worker HIGHEST。验证过纯自旋调度/barrier、atomic WaitOnAddress、线程亲和性绑定与主线程参与计算：在有后台负载时均不如现有 cv+futex 方案（自旋会拖慢 GPU 驱动/中断处理，affinity 长尾更大），故保留原方案。
- **文本前端**：`tools/qwen4_text.py`（llama-tokenize BPE 编码，仅文本前端；GGUF 词表解码；Qwen4 chat 模板单轮默认 reasoning_effort=off；默认加载 `build/hot_profile_qwen4.txt`）。

### 实测结果（Qwen4-35B-A3B UD-Q4_K_M，贪心，France 原始 prompt，gen 64）

| 配置 | 生成速度 | ms/token | 分项（每 token，ms） | 热点命中 |
|---|---:|---:|---|---:|
| ctx512，no-hot | 20.8–22.0 tok/s | 45.4–48.0 | gpu-attn+flag 12.3，select 0.32，cpu-moe 30.3–32.7，head+sync 2.3 | 0% |
| **ctx512，hot profile（952 槽）** | **39.6–39.9 tok/s**（同批；负载尖峰时 32.1） | **25.0–25.3** | gpu-attn+flag 13.7，select 0.30，cpu-moe 8.6–8.8，head+sync 2.33 | **84.3%** |
| **ctx4096，hot profile（952 槽）** | **40.2–41.3 tok/s** | **24.2–24.9** | gpu-attn+flag 13.7，select 0.28–0.30，cpu-moe 7.8–8.5，head+sync 2.32 | **84.3%** |
| llama.cpp b13132 同机基线（`-ngl 99 -ncmoe 40 -t 8 -fa on`） | 7.2–10.3 tok/s | 97–138 | prompt eval 3.0–5.0 tok/s | — |

- 热缓存 decode 相对 llama.cpp **约 4–5.7×**（41.3 vs France 7.23 tok/s）；相对本引擎 no-hot **约 1.8–1.9×**。本轮相比上轮最终实测（33–35 tok/s）提升约 **+18–20%**，核心来自热点 row-dot 重写（−2.1 ms）、融合/argmax（−0.4 ms）与 profile 固定点把命中从 74% 提到 84.3%（cpu-moe 12–18 → 8 ms）。
- 文本前端（逐 token prefill，无批量）：30–61 token 聊天/翻译 prompt 预填 1.3–2.6 s（**23–24 tok/s**，约为同机 llama.cpp prompt eval 的 5–7×）。「用一句话解释什么是量子纠缠。」输出：量子纠缠是指两个或多个粒子之间形成的一种特殊关联，使得对其中一个粒子的测量会瞬间影响其他粒子的状态，无论它们相距多远。zh→en 翻译正确；en→zh 输出“委员会经过 lengthy 辩论后批准了该提案，但实施工作被推迟到下一财年。”（"lengthy" 未翻译，热/冷路径与改前一致，属模型输出特性）。
- 正确性：原始 "Hello"（20 token）与数字计数（20 token）热/冷路径逐 token 与 llama.cpp 一致；France 提示词 no-hot 与 llama.cpp 逐 token 一致（` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid...`），hot 路径在 Spain/France/Italy/Germany 近并列（top-4 logits 差 <0.4）处选 Spain，后续同样连贯（` Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin...`）；no-hot logits 与改前保存 logits 对比 max_abs=0（融合/GDN shared/量化均保持数值一致）。
- 波动说明：系统同时运行浏览器/桌面助手/音频服务等后台进程时，hot decode 会在 32–41 tok/s 间波动（本表为同批实测；此前轻载最好 41.3 ctx4096）。表中分项来自 `--profile`（gpu-attn+flag、select、cpu-moe、head+sync）。
- 已知限制：Qwen4 仍为逐 token prefill（未做批量 prefill/multi-token GEMV）；「--ctx」支持到 65536（64K）：indexer select 已改为全局 scores 多 block 打分 + radix top-k，移除原 16384 共享内存限制；MTP 层 40 未用于投机解码；预取后 WS≈21 GiB（33 GiB 权重超出 32 GB 物理内存），建议测速时关闭后台高内存/CPU 占用应用；热点 profile 对未覆盖 prompt 命中会下降，建议用「--hot-save」迭代保存固定点 profile。详细分项、内核实验与优化时间线见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md) 第四轮；设计见 [docs/DESIGN.md](docs/DESIGN.md) §15。


## 64K 上下文支持（最新）

- 移除 indexer select 的 4096 组共享内存上限：拆分为 `k_q4_idx_score`（多 block 并行按组打分到全局 scores）+ `k_q4_idx_select_radix`（4 轮 8-bit radix 选 top-512 组 + shared 512 bitonic 排序）。ctx512 下新旧内核 logits max_abs=0.0。
- `--ctx` 范围扩展为 64..65536；`--ctx 65536` 实测可加载并生成：free before cache=315 MiB，自动热缓存 99 槽（187 MiB），WS 20.5 GiB。
- 长上下文需按实际槽数重训 profile（64K 约 99–130 槽；ctx≤4096 保持 952 槽/84.3% 命中/42–44 tok/s）。


## 256K 上下文硬件分配与调度（最新，2026-12-24）

- **显存/主机内存分层**：256K（262144）时 static KV 用 `cudaHostAllocMapped` pinned 主机内存（FP16 精确，10 full 层 ×K/V = **5 GiB**），写入前不 memset（位置按顺序先写后读）；pooled indexer keys 留在显存（**320 MiB**）保证 indexer 打分；剩余显存在 128 MiB 安全余量下自动给热点专家缓存（实测 **818 槽 / 1528 MiB**，free before cache 1669 MiB）。
- **256K 专用热点 profile**：热槽数 818 与默认 952 条 profile 不匹配会导致路由序列分叉（命中仅 43.9%）；按 818 槽训练固定点 profile `build/hot_profile_qwen4_256k.txt` 后命中 **80.5%**、0 次在线提升，平均 CPU 专家降到约 1.56/层。
- **主机 RAM 自适应冷专家预取**：大 ctx 不再简单跳过预取。`--cold-load build/cold_profile_qwen4_256k.txt` 提供全量专家出现频次，`partial_preload` 预留 2 GiB 给系统后，把剩余可用物理 RAM 按频次优先预取“未进 GPU 热缓存的冷专家”（跳过 hot），再用轮转方式预热其余未观察冷专家；256K 实测可用 13.1 GiB → 预算 11.1 GiB → 预取 1644 个 ranked + 约 4400 个 uniform 冷专家（约 11.1 GiB），WS≈19.9 GiB、剩余可用≈2 GiB。
- **Host-KV QSA 零重复 PCIe 读取**：新增 `q4_attn_qsa_host`：64×256 gather 内核把 top-2048 被选中的 K/V 行**各跨 PCIe 搬一次**到紧凑显存 staging（2×2064×256×FP16 ≈ 4 MiB）→ 每 kv-head 8 个 query head 共享 K 行打分（dim3(32,2)×256）→ softmax（16×256）→ 精确顺序 V 累加（64×64，每维一线程）。PCIe 流量从旧实现每层 32 MB（16 头重复 2 KV head）降到 **4 MB**，256K 满 top-2048 时全 token 320 MB → **40 MB**；与旧 `k_q4_attn_qsa` 逐位一致（单测 max_abs=0.0；ctx256K 端到端 logits 对旧 host-KV 路径 max_abs=0.0）。稳态微基准（ctx=262144，n_sel=2048）：旧直读 host **3.541 ms/层** → 新路径 **0.749 ms/层（4.73×）**，10 个 full 层 35.4 → **7.5 ms/token**。
- **256K 实测（France prompt，gen 64，贪心）**：旧 512K 通用策略（默认 952 profile 截断到 823 槽 + 跳过预取 + 旧 QSA）**9.77 tok/s（102.4 ms/token；命中 43.9%，cpu-moe 86.1 ms）**；新策略 **40.2–40.7 tok/s（24.6–24.9 ms/token；gpu-attn+flag 14.3–14.6 ms，select 0.29–0.30 ms，cpu-moe 7.5–7.9 ms，head+sync 2.31 ms）**，约 **4.1×**；仅 profile 匹配但不预取为 30.6–31.0 tok/s（32.3–32.7 ms）。多块 radix indexer top-k 优化后，满 65536 组 0.38 ms/层（旧单块 3.42 ms/层）；真实 4105-token 深度端到端 28.41 tok/s（35.2 ms/token，QSA top-2048 已满），推算满 256K 深度约 **37 ms/token（~27 tok/s）**。
- 前端 `tools/qwen4_text.py` 在 `65536 < ctx <= 262144` 自动选用 256K profile + cold-load；新增 `--cold-load/--cold-save`。512K（524288）仍支持，且同样受益于新的 host-KV QSA 路径；超过 256K 或换任务域建议按实际槽数重训 profile。

## 一键启动本地 API（256K，自研引擎）

前置：模型/引擎/profile 已在本仓库构建；不依赖 llama.cpp server。

- Windows 一键启动：双击 `start_qwen4_api_256k.cmd`，或命令行：
  ```cmd
  cd /d moe-forge
  start_qwen4_api_256k.cmd
  ```
- 直接命令（等价）：
  ```powershell
  cd F:\AICoding\Rust\x\moe-forge
  python tools\qwen4_api.py --ctx 262144 --host 127.0.0.1 --port 8080
  ```
- 启动流程：Python 自写 BPE tokenizer 读取 GGUF 词表 → 启动 `build\moe-forge-qwen4.exe --serve --ctx 262144 --hot-load build\hot_profile_qwen4_256k.txt --cold-load build\cold_profile_qwen4_256k.txt`（常驻进程，加载约 7–10s）→ 监听 `http://127.0.0.1:8080/v1`。推理 100% 走自研 C++/NASM/CUDA 引擎，HTTP/OpenAI 适配与 tokenizer 也为自研代码（无 llama.cpp/vLLM 运行时）。
- 接口：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（支持 `stream:true` SSE、`tools`、`tool_choice`、`role=tool` 结果回传）、`POST /v1/completions`。模型名 `qwen4-35b-a3b-ud-q4_k_m`；默认贪心 `temperature=0`、`max_tokens=512`、`reasoning_effort=off`（可传 `low/high/xhigh`）。
- OpenCode 适配：
  - **工具调用**：按 Qwen4 官方模板把 `tools` 渲染进 system block，解析模型输出的 `<tool_call><function=...><parameter=...>` 为 OpenAI 结构化 `tool_calls`（`finish_reason="tool_calls"`），支持回传 `role="tool"` 结果，SSE 流式同样输出 `delta.tool_calls`。
  - **256K 前缀快照缓存**：引擎常驻内存保存“系统/工具前缀快照”和“上一轮完整 prompt 快照”。OpenCode 每轮发完整历史，API 自动复用最长前缀，只对新增 token 做 prefill；agent 工具循环每轮只增量 prefill。缓存超过约 760 MiB/个或可用内存不足时自动跳过并回退普通 prefill。
  - 实测（ctx131072/262144）：首请求保存系统快照；同系统前缀不同用户请求由 10.4s 降到 0.85–1.3s；多轮对话命中 `source=last` 只 prefill 新增 23–25 tokens；工具调用返回正确 `tool_calls`，工具结果回传后正常生成回答。
  - 引擎空闲时使用条件变量等待（不再忙等占 CPU）；prefill 每 1024 token 在日志输出 `PROGRESS`；API 日志输出 prompt/prefix/token 统计与是否命中快照。
- 调用示例（PowerShell）：
  ```powershell
  Invoke-RestMethod http://127.0.0.1:8080/health
  $body = @{ model='qwen4-35b-a3b-ud-q4_k_m'; messages=@(@{role='user'; content='The capital of France is'}); max_tokens=64; temperature=0 } | ConvertTo-Json -Depth 8
  Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
  ```
- OpenAI SDK：`base_url="http://127.0.0.1:8080/v1"`，`api_key="sk-local"`，`model="qwen4-35b-a3b-ud-q4_k_m"`。多轮对话由客户端发送完整 `messages` 数组，服务端每次请求重置引擎状态并重算 prompt；支持最长 262144 token 上下文（prompt+生成受 ctx 限制）。默认仅监听本机 127.0.0.1；局域网访问可加 `--host 0.0.0.0` 并放行防火墙 8080 端口。

## 与 llama.cpp 对比（256K，同一 UD-Q4_K_M，2026-12-24）

- 基准命令：llama.cpp b13132 `-no-cnv -ngl 99 -ncmoe 40 -t 8 -fa on --temp 0 -c 262144`，同 5-token prompt（"The capital of France is"），贪心，short-prompt gen24/12；本引擎同 prompt gen64。
- **FP16 KV 对齐结果**：llama.cpp 默认 KV offload **7.45–8.15 tok/s（122.7–134.2 ms/token）**；本引擎 **39.7–40.7 tok/s（24.6–25.2 ms/token）→ 约 4.9–5.4×**。llama.cpp 加 `-nkvo`（KV 放主机）暴跌到 **1.71 tok/s（583.6 ms）**；改用有损 KV q8_0/q4_0 也只到 **9.76 / 10.71 tok/s**（仍慢 3.7–4.1×，且输出序列改变）。
- **根因**：llama.cpp 将全部 40 层专家（CPU_Mapped 19.2 GiB）放 CPU，320 次专家调用/token 全走通用 ggml CPU 路径且无热点缓存/冷专家预热；本引擎 818 槽 GPU 热缓存命中 80.5%（仅 ~62 次 CPU 专家），QSA 只把被选行各跨 PCIe 一次（40 MB vs 320 MB），indexer 仅扫已完成组并在满 256K 时并行 radix top-k；llama.cpp 还在 6 GB 显卡上虚拟分配 6.4 GiB KV+indexer 触发系统内存回退（显式 `-nkvo` 时每 token 全容量 k-pool 扫描/上传导致随 ctx 线性变慢）。即使本引擎关掉 GPU 热缓存（冷专家预取后 21.88 tok/s）仍比 llama.cpp FP16 快 2.7–2.9×。

## 512K 上下文支持

- `--ctx` 扩展到 **524288（512K）**：indexer select 全局 scores 缓冲支持 131072 组；indexer raw 缓存改为 4 槽环形（仅在当前 4-token 组内使用），在 512K 下节省 2.62 GB 显存。
- **硬件资源调度**：static KV 缓存在 ctx>65536 时自动放到主机 pinned mapped 内存（FP16 保持精确；512K 共 10 GiB，GPU 通过 PCIe 直接读取被选中的 top-2048 cells），pooled indexer keys 留在显存（671 MB）保证 indexer 打分速度；ctx>65536 自动跳过 20.5 GiB 专家页预取以把 RAM 留给 KV；热缓存按剩余显存自动缩放。
- 正确性：新的 raw 环形缓存在 ctx512 与旧版 logits **max_abs=0.0**；host-mapped KV 在 ctx131072 与 ctx512 的 logits **max_abs=0.0**（完全相同，token 11751）。
- 512K 实测：加载 9.5s；free before cache=1357 MiB；自动热缓存 656 槽（1229 MiB）；WS 13.8 GiB，可用物理内存 7.0 GiB；可正常前向/生成。因跳过专家预取且默认 profile 被截到 656 条，gen8 冷启动较慢（6.2 tok/s，cpu-moe 144 ms 主要是 CPU 专家页缺失），长上下文场景需针对 656 槽重新训练 profile；速度按需求可接受较慢。

## 实测结果（本机，2026-12-23 第二轮）

| 配置（gen 96，ctx512，贪心） | 生成速度 | ms/token | 说明 |
|---|---:|---:|---|
| 第一轮等价（`--gpu-hot 0 --gpu-int8 0`） | 17.35 tok/s | 57.6 | 对照基线 |
| + GPU int8 权重（`--gpu-int8 1`） | 19.39 tok/s | 51.6 | GPU 注意力 10.2→7.8 ms，头/同步 2.2→1.3 ms |
| + 热缓存在线学习（空 profile） | 20.91 tok/s | 47.8 | 870 次提升，GPU 命中 36.8% |
| **+ 热缓存匹配 profile（默认）** | **23.47 tok/s** | **42.6** | GPU 命中 41.0%；GPU 7.6 ms，CPU 专家 32.2 ms，头 1.4 ms |
| **+ ctx4096 匹配 profile（gen 64）** | **24.92 tok/s** | **40.1** | 683 槽；GPU 7.7 ms，CPU 专家 30.0 ms |
| llama.cpp b13602 同机基线 | 14.3–14.7（轻后台）/ 8.8–11.8（重后台） | 68–114 | `-ngl 99 -ncmoe 99 -fa on -t 8` |
| 第一轮 moe-forge（2026-12-22） | 16.78–16.88 | 59.3–59.6 | 无热缓存/无 int8 |

正确性：Q4_K/Q6_K/Q8_K 内核单测全部 PASS；3 条翻译样例（en→zh、zh→en、zh→ja）语义正确，其中 zh→en、zh→ja 与上一轮逐 token 一致；en→zh 因 int8/热点众数舍入差异出现同义近并列 token 翻转（"下一财年" / "下一财政年度"）。

## 实测结果（本机，2026-12-23 第三轮：批量 Prefill）

| Prefill 配置（贪心；short=47 token，long=109 token） | short 47 tok | tok/s | long 109 tok | tok/s |
|---|---:|---:|---:|---:|
| 逐 token prefill（R2 路径，`--gpu-hot 0 --prefill-batch 0`） | 2.512 s | 18.7 | 5.391 s | 20.2 |
| 逐 token prefill + hot profile（`--prefill-batch 0`） | 1.957 s | 24.0 | 4.415 s | 24.7 |
| 批量 prefill（默认 b=64/128，`--gpu-hot 0`） | 0.86–1.07 s | 44–55 | 1.75–1.97 s | 55–62 |
| **批量 prefill + 热点批量 GPU 卸载（默认，hot profile）** | **0.536–0.584 s** | **80–88** | **1.181–1.200 s** | **91–92** |
| 分块批量（109 tok，b=64=64+45，hot 卸载） | — | — | 1.405 s | 77.6 |
| 翻译样例 en→zh（43 tok prompt，`tools/hy_text.py`） | **0.530 s** | **81.2** | — | — |
| llama.cpp b13602 同机 pp64 基线 | 2.50 s | 25.6 | — | — |

- 相对第二轮逐 token prefill（42–48 token prompt 约 1.5–1.8 s，23–28 tok/s）：**3.0–3.7×**；相对无热缓存逐 token（18–20 tok/s）：**4.3–4.7×**。
- 生成阶段（decode）路径未改动：匹配 profile 的 "Hello" gen96 ctx512 为 **25.24 tok/s（39.6 ms/token）**（空 profile 首跑 20.65 tok/s，870 次提升）。
- 分项（`--profile`，每层平均）：short 47：cpu-pool-moe 8.6–9.5 ms（热点卸载 35.3–35.5% picks）、gpu-attn+router 2.0–2.2 ms、select+quant 0.19–0.22 ms、reduce+finish 0.34–0.44 ms；long 109：cpu-pool 20.5–20.8 ms（卸载 24.0%）、gpu-attn+router 3.5–3.7 ms、select 0.42 ms、reduce+finish 0.55 ms。
- 正确性：多 token 汇编内核 M=2/3/4 单测 PASS（相对误差 ≤5e-7）；批量/逐 token logits 余弦 0.995–0.9998、argmax 与 top-5 全部一致（差异来自近并列路由专家的离散翻转）；分块 b=64 与 b=128 贪心 8 token 完全一致；3 条翻译样例语义正确（en→zh 逐 token 与 R2 一致）。

详细数据与分项见 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)；框架原理/缺陷分析见 [docs/FRAMEWORK_ANALYSIS.md](docs/FRAMEWORK_ANALYSIS.md)；设计细节见 [docs/DESIGN.md](docs/DESIGN.md)。

## 快速使用

```powershell
# 1) 构建（需要 VS2022、NASM、CUDA 12.8；路径在 build.cmd 顶部调整）
.\build.cmd

# 2) 文本翻译（自动套用 Hy-MT3 chat 模板 + 词表解码；自动读写 build\hot_profile.txt 热度表）
python tools\hy_text.py --translate "The committee approved the proposal after a lengthy debate, but implementation was postponed until the next fiscal year." --to Chinese --gen 48

# 3) 直接测速（token 16883 = "Hello"）
build\moe-forge.exe --model <HY_MT3_MODEL_GGUF> --tokens "16883" --gen 96 --ctx 512 --workers 16 --bench --profile --hot-save build\hot_profile_hello.txt
#    再用同一热度表运行（匹配 profile，最快）：
build\moe-forge.exe --model D:\AI\models\Hy-MT3-30B-A3B-GGUF\Hy-MT3-30B-A3B-Q4_K_M.gguf --tokens "16883" --gen 96 --ctx 512 --workers 16 --bench --profile --hot-load build\hot_profile_hello.txt

# 4) 内核自测
.\build_test.cmd

# 5) 构建 Qwen4 引擎（生成 build\moe-forge-qwen4.exe）
.\build_qwen4.cmd

# 6) Qwen4 文本问答/翻译（默认加载 build\hot_profile_qwen4.txt；--bench/--profile 测速）
python tools\qwen4_text.py --prompt "用一句话解释什么是量子纠缠。" --gen 64 --ctx 512 --workers 10
python tools\qwen4_text.py --translate "The committee approved the proposal after a lengthy debate, but implementation was postponed until the next fiscal year." --to Chinese --gen 64 --ctx 512

# 7) Qwen4 直接测速（France 原始 prompt token）
build\moe-forge-qwen4.exe --model <QWEN4_MODEL_GGUF> --tokens "760 6511 314 9338 369" --gen 64 --ctx 512 --workers 10 --bench --profile --hot-load build\hot_profile_qwen4.txt
```

常用参数：`--gpu-hot N`（缓存槽数，0 关闭，默认自动 min(700, (空闲显存-330MiB)/3.06MB)）、`--gpu-int8 0|1`（GPU 注意力/lm_head 权重量化，默认 1）、`--promo-budget N`（每 token 最多提升次数，默认 48）、`--hot-load/--hot-save <file>`、`--prio 0|1|2`（NORMAL/ABOVE_NORMAL/HIGH）、`--stats`、`--profile`。 `--prefill-batch N`（批量 prefill 分块大小，默认 64，上限 128，0 回退逐 token prefill）。

Qwen4 常用参数：`--hot-load/--hot-save`、`--cold-load/--cold-save`、`--serve`、`--gpu-hot N`、`--no-hot`、`--promo-budget N`、`--no-preload`、`--prio 0|1|2`（默认 2=HIGH）、`--workers N`（默认 8，8–14 实测最优）、`--ctx 64..524288`（默认 4096，512K 支持）、`--bench/--profile/--stats/--selftest`、`--dump-logits`。

## 目录

- `src/kernels.asm`：x86-64 AVX2/FMA 汇编 GEMV 内核（Q4_K/Q6_K/Q8_0/BF16，FP32 与 Q8_K 两条路径；SIMD scale 解码）
- `src/gpu.cu` / `src/gpu.h`：CUDA 内核与启动器（FP16 GEMV、int8 GEMV、融合 QK/RoPE/KV、MoE 汇总、热点专家 Q4_K/Q6_K×Q8_K 内核、热点阶段图）
- `src/engine.cpp`：GGUF 加载、int8/fp16 权重上传、worker 池、CUDA Graph 捕获、热点缓存管理（LFU/提升/驱逐/profile）、流水线、采样、CLI
- `src/gguf.*`、`src/quant_ref.*`、`src/common.h`：GGUF 解析、反量化/量化参考实现
- `src/kernel_test.cpp`、`src/ref_check.cpp`、`src/gpu_bench*.cu`：内核测试、纯 CPU 参考实现、GPU 微基准
- `tools/hy_text.py`：文本前端（llama-tokenize 编码，GGUF 词表解码，chat 模板，默认热度表）
- `src/engine_qwen4.cpp`：Qwen4-35B-A3B（qwen4exp）专用引擎（HC/GDN/QSA/PLE、CPU 专家 pool、CUDA Graph 流水、变长热点缓存/LFU/profile、采样、CLI）
- `src/gpu_qwen4.cu` / `src/gpu_qwen4.h`：Qwen4 CUDA 内核（HC/GDN/QSA/PLE/热点专家/信号）
- `build_qwen4.cmd`：构建 `build\moe-forge-qwen4.exe`；`tools/qwen4_text.py`：Qwen4 文本前端；`build/hot_profile_qwen4.txt`：952 专家示例热度表
- `src/kernels.asm` 新增 `gemv_q5k_q8k_f32`、`gemv_iq4xs_q8k_f32`（Qwen4 专家量化）
- `docs/`：分析、设计、实测报告

## 当前限制与路线图

- **prefill 已批量**（第三轮）：按专家聚合的多 token 汇编内核 + GPU 批量 tiled GEMM/因果注意力 + 热点专家批量 GPU 卸载；42–47 token prompt 约 0.53–0.55 s（82–88 tok/s），109-token prompt 约 1.18 s（92 tok/s）。CPU 专家 pool 仍占 prefill 时间 60–75%（热点命中率受 profile 限制：短 prompt 35%、长 prompt 24%），后续可做 Q6K multi 指令优化、批量阶段 CUDA Graph 化与 int8 Tensor Core 批量 GEMM。
- 热点专家缓存依赖 `hot_profile.txt` 与实际负载的匹配：profile 与当前 prompt/生成长度差异大时命中率会下降（在线 LFU 会自动用更高计数的专家替换冷条目），冷启动第一次运行会花 ~0.4 s 做提升拷贝。
- int8 注意力/lm_head 权重与 FP16 GPU 路径相比会引入约 0.4% 权重误差（近并列 token 可能翻转）；可用 `--gpu-int8 0` 回退。
- 仅支持 `hy_v3` 架构；仅 Windows（WDDM/CUDA Graph/mapped pinned/futex）。
- 性能受 CPU 全核频率（~1.1–1.4 GHz 16T 重载、~1.6–2.1 GHz 8T）与后台负载影响明显；`--prio 2` 或 Fn+Q 野兽模式可对抗后台竞争。

- Qwen4-35B-A3B（qwen4exp）：当前仅逐 token prefill（36–61 token prompt 18–27 tok/s），逐 token decode 热缓存 21–35 tok/s（后台/温度影响大）；`--ctx` 支持到 524288（512K），MTP 层未使用；预取后 WS≈21 GiB，33 GiB 权重超出 32 GB 物理内存，建议关闭后台高内存/CPU 占用应用。


## 批量 Prefill 版本（batch，2026-12-24）

- **独立可执行文件**：`build\moe-forge-qwen4-batch.exe`，源码 `src\engine_qwen4_batch.cpp` + `src\gpu_qwen4_batch.cu/.h`，构建脚本 `build_qwen4_batch.cmd`。原有单 token 版本 `versions\v1_single_20261224\`（源码/二进制/API/构建脚本）保持不变；旧版仍可通过 `--engine build\moe-forge-qwen4.exe` 或 `start_qwen4_api_256k_single.cmd` 使用。批量版当前完整副本保存在 `versions\v2_batch_20261224\`。
- **实现内容**：
  - 按 T 个 token 逐层批量 prefill（默认 T=64，CLI `--prefill-batch 32`，API 默认 64，最大 128；`0` 回退逐 token）。大矩阵投影/router/共享专家用 GPU tiled 批量 GEMM；HC、PLE、GDN 卷积/递推、MoE 汇总均为批量 CUDA 内核；CPU 冷专家按专家分组、每 4 token 复用一次权重的 multi-token 汇编内核，WorkerPool 并行；GPU 热点专家按 item 批量 gate/up/swiglu/down。
  - **256K 混合 KV**：大上下文（`--ctx > 65536`）仍将完整 5 GiB FP16 KV 放在 host pinned mapped 内存，同时默认给前 `--gpu-kv-prefix 16384` 个 token（约 320 MiB）分配 GPU KV 前缀；`pos < 16384` 的前缀 prefill/decode 走原 GPU KV 路径（批量注意力），跨过前缀后自动用 GPU+host 混合 gather；解码图预捕获双套 CUDA Graph 按位置选择。可用 `--gpu-kv-prefix 0` 关闭回退纯 host KV。
  - **批量 QSA**：前 16K token 的 indexer top-k 用单 block radix；full-attn 改成 `grid=(16 heads, T tokens)` 的批量稀疏注意力内核，显著减少每 token kernel 发射并提升 GPU 占用。超过前缀后回退混合 host-KV gather 路径，数值与旧 host-KV QSA 一致。
  - **运行时热点自适应**：批量 prefill 根据本 prompt 实际路由计数（`run_counts`）按 LFU 提升/替换 GPU 热点槽（每 chunk 最多 48 次、每层最多 3 次），并同步 `hot_ecnt`；对与静态 profile 不匹配的长 prompt 可把热命中从 ~5% 提到 ~30%，decode 也能直接复用新增热点。`--hot-save` 现在能统计批量 prefill 的 picks。
  - **前缀快照修复与验证**：快照新增保存 `h_argmax` 与 logits，避免同一 prompt 二次命中快照时返回陈旧 token；快照保存/恢复覆盖 GPU KV 前缀 + host KV 两段。直接协议验证：19-token 完整 prefill 保存后 LOAD 再生成、11+8 拆分 prefill 生成，三者输出完全一致（`[21047,13,561,6511]`）；在 `--gpu-kv-prefix 8` 跨边界前缀下同样一致。
- **API/OpenCode 集成**：`tools\qwen4_api.py` 默认优先使用 batch 可执行文件（不存在时回退旧 exe），新增 `--prefill-batch` 参数（默认 64，传给 batch 引擎；旧 exe 自动不传）；支持 `/v1/chat/completions`、SSE `stream`、`tools` → `finish_reason=tool_calls`、`role=tool` 续轮。实测（ctx4096，batch 引擎）：普通问答 `Rome.`；`Say hello in one word.` 流式返回 `Hello!`；带 `get_weather` 工具请求正确解析 `{"city":"Paris"}`，`role=tool` 续轮可继续生成。ctx262144 下验证前缀缓存：第二次相同请求日志 `source=last loaded=68 prefilled=0 prefill=0.04s`，且两次输出逐字一致。
- **实测性能（同机 RTX 2060 6GB + R7 4800H + 32GB，贪心）**：
  - ctx512 5-token France prompt，batch64/static profile：`11751 13 561 6511 314 9338 369 524`（与旧单 token 的 `...17163 369 23327` 仅在 country 近并列处不同，均语义连贯）；中文/聊天测试 `chat_tokens("What is the capital of Italy?...") → 49 617 13 ("Rome.")` 与 batch=0/8/64 完全一致。
  - ctx4096，515 tokens（France 循环）batch64：**68.0 tok/s（7.57s）** vs 旧单 token **30.56 tok/s（17.2s）**，同 prompt 约 **2.2×**；加入 hybrid/batched-attn/自适应后 ctx262144 515 tokens 为 **8.18s（62.95 tok/s）**。
  - ctx4096，2060-token README prompt，batch128 + 自适应热缓存：**35.44s（58.12 tok/s）**（无热点 no-hot 为 41.19s/50.01 tok/s）。
  - ctx262144，10,796-token prompt，batch128 + 256K profile + cold preload + hybrid GPU KV prefix：prefill **194.31s（55.56 tok/s）**，wall 212s（含 load/preload）；优化前同 prompt 批量版 293.0s，原单 token 版实测 11,590-token OpenCode 请求 553.3s（约 21 tok/s，不同 prompt 仅供参考）。分项（每 128-token chunk，稳态）：hc 72ms、gdn 135ms、qsa 300ms、moe_prep 128ms、hot ~160ms、cpu ~1.1s、combine 20ms；前 ~3 个 chunk 有磁盘/页缓存冷启动（首 chunk CPU 6.6s），热启动后稳态约 67 tok/s。
  - 自适应热缓存对 512/2060-token 多样文本命中约 28-30%（固定 France profile 对该文本仅 ~5-7%），总 CPU 专家读取量下降；当前 CPU 专家执行仍是长上下文 prefill 最大瓶颈（~55% 稳态时间），受笔记本 DDR4 带宽与 33GB 权重超出 RAM 限制。后续可继续做 M>4 多 token 汇编/CPU 专家更大 batch 与磁盘持久化系统前缀快照。
- **构建**：`cmd /c build_qwen4_batch.cmd` → `build\moe-forge-qwen4-batch.exe`；旧版构建 `build_qwen4.cmd` 与 `versions\v1_single_20261224\` 未改动。API 启动：`start_qwen4_api_256k.cmd`（默认 batch），旧版：`start_qwen4_api_256k_single.cmd`。


### 缓存修复与命中率提升（2026-12-25）

- **问题定位**：运行日志中每个请求都是 `source=fresh+sys ... save_full=False`。原因是 `save_prefix_snapshot` 的物理内存阈值检查（`ullAvailPhys < est+700MiB`）在长 prefill 后系统可用物理内存仅 ~0.5 GiB 时必然失败，导致系统前缀快照和完整对话快照从未保存；每次请求都重新 prefill 11,226-token 系统前缀 + 全部历史。
- **修复**：
  - 快照保存不再因可用物理内存偏低直接放弃；空间不足时对进程调用 `SetProcessWorkingSetSize` 回收可换出的 mmap GGUF 页，再分配快照；新快照创建前先释放同类的旧快照，避免峰值双份内存；快照上限提升到 1200 MiB，并捕获 `bad_alloc` 安全失败。
  - 新增 **系统前缀快照磁盘持久化**（`--snapshot-dir`，默认 `build/qwen4_snapshots`，`--no-snapshot-disk` 可关）；serve 协议下的快照日志改用 `PROGRESS` 前缀，避免污染 `SAVE/LOAD/OK` 协议。
  - API 在 fresh 路径 prefill 系统前缀前先尝试 `LOAD sys:*`，因此服务重启后也能直接命中磁盘系统快照；命中完整对话快照时只 prefill 新增 token。OpenAI 响应 `usage` 新增 `prompt_tokens_details.cached_tokens`，可直接观察前缀缓存命中。
  - 引擎在 PREFILL/GENSTEP 结束后输出 `PROGRESS hot-prefill picks ...` / `hot-total picks ...`，运行日志可直接看到 GPU 热点缓存命中率（不再需要等到退出）。
- **热点自适应修复**：原自适应促销预算 `64/chunk` 被前 16 层按层顺序耗尽，17–39 层几乎一直保留不匹配的静态 profile 专家。改为每层独立最多 4 个促销/替换名额（`layer_promo=4`），先到先得不再饿死高层。实测：
  - ctx4096 512-token 文本：热命中 **40.4%**（同长度 top-512 理论上限约 40.2%）；promotions=640。
  - ctx4096 2060-token 文本：热命中 **45.6%**，prefill **29.06s（70.90 tok/s）**（同配置修改前 35.44s / 28.0% / 58.12 tok/s）。
- **前缀缓存验证（合成 489-token prompt，ctx262144）**：
  - 同进程第 1 次 `source=fresh+sys loaded=469 prefilled=20 save_full=True`；第 2 次相同 prompt `source=last loaded=489 prefilled=0 prefill=0.01s`，输出完全一致；仅换 user 内容时 `source=sys loaded=469 prefilled=20 prefill=0.46s`。
  - 停止并重启 API/引擎后，新进程首次请求日志显示 `PROGRESS [snap] loaded sys:... from disk` 且 `source=sys loaded=469 prefilled=20`，不再重算系统前缀。
- **API 默认批量 prefill 块大小**：batch 引擎默认 128（`--prefill-batch` 可调）；ctx262144 启动默认 `--gpu-kv-prefix 16384`、`--snapshot-dir build/qwen4_snapshots`。
- 说明：运行中的 OpenCode 服务重启后，首次全新请求仍需生成并保存系统前缀快照（一次），之后所有请求应命中 `source=last` 或 `source=sys`，只 prefill 新增 token；同一系统前缀在后续重启中都能从磁盘快照恢复。


### 2026-12-25 流式首 token、取消与缓存目录修复

- **发现的问题**：
  - 原 API 的 SSE 虽然使用 `stream=True`，但实现是**等整个 GENSTEP 生成完才一次性发送所有 chunk**；长请求 max_tokens=32000 时模型陷入重复循环，生成 32000 tokens 耗时约 1290s，客户端在整个 21 分钟里收不到任何字节，看起来就是“没有反应/首 token 半天不来”。
  - 默认磁盘快照目录在 F: 盘，而 F: 仅剩 ~0.2 GiB；系统前缀快照（~300 MiB）写入必然失败，服务重启后只能重新 prefill 11K 系统前缀（~200s）。快照写失败静默返回 false，日志中看不到错误。
  - 旧流式 handler 未处理客户端断开，重复请求在 `ENG_LOCK` 后排队，继续做无效生成。
- **修复**：
  - **真正的增量 SSE**：`/v1/chat/completions` stream 路径立即发送响应头和 role delta，然后在 `ENG_LOCK` 内边从引擎读取 `TOK` 行边解码并发送 content delta；检测到 `<tool_call>` 后暂停文本流，结束时发送完整结构化的 `tool_calls` chunk；支持 stop 序列提前结束和尾部补发。
  - **引擎取消协议**：新增无回复的 `CANCEL` 命令；GENSTEP 每生成一个 token 前用 `PeekNamedPipe` 检查 stdin 是否有待处理命令，有则立即中断并输出当前 `DONE`，随后主循环静默消费 `CANCEL`，协议不产生错位。
  - **客户端断开取消**：流式写入遇到 `BrokenPipe/ConnectionReset/ConnectionAborted` 时立即 `ENGINE.cancel()` 并排空引擎输出直到 DONE；下一个请求可直接正常执行，不再被 32000-token 僵尸生成阻塞。
  - **重复输出守卫**：`generate_iter` 检测最近 32 tokens 与任意周期（1..32、48、64、96、128）前段完全相同，触发后自动发送 CANCEL 并完成当前请求，避免无限重复循环（OpenCode 长 max_tokens 下尤其重要）。
  - **快照目录改到 E: 盘（禁止写 C 盘）**：默认 `--snapshot-dir ./qwen4_snapshots`（E: 有 35 GiB 空闲，禁止写入 C 盘）；`build/qwen4_snapshots` 旧内容弃用。系统前缀快照可真正持久化并在重启后秒级加载。
  - 非 stream 路径同样经过重复守卫。
- **验证**：
  - 直接引擎协议：GENSTEP 10000 在第 1 个 TOK 后发送 `CANCEL`，0.05s 内返回 `DONE 2 6`，随后 `PING` 仍返回 `PONG`（协议无错位）。
  - API 流式：`Say hello in one word.` 真增量 chunk；tool 流式请求可正常发送 content chunk 并以 usage/finish 结束；流中途断开连接后引擎日志 `PROGRESS gen canceled`，随后普通请求正常返回 `Rome.`。
  - 5-token `France`/ctx4096 与 1893-token/4535-token 长 chat 的 batch128 输出与 sequential（batch=0）一致（`The capital of Italy is Rome.` / `The capital of France is Paris.`），确认批量 prefill 长序列正确性。
  - 生产服务快照路径 E: 写入与命中：见启动后日志 `PROGRESS [snap] saved ./qwen4_snapshots/sys_...bin`、后续相同请求 `source=last cached=... prefilled=0`。
