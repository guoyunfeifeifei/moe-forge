# moe-forge

Self-written C++/CUDA/x86-64 NASM local inference engine for hybrid MoE LLMs on consumer hardware (Ryzen 7 4800H + RTX 2060 6GB + 32GB RAM). No llama.cpp / vLLM runtime is used; Python only handles BPE tokenization and the OpenAI-compatible API.

- Detailed iteration log and measurements (Chinese): [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and the full log below.
- Architecture and kernel design notes: [docs/DESIGN.md](docs/DESIGN.md)
- MiniCPM-o 5.5 (qwen35moe) adaptation: [docs/MINICPM_O.md](docs/MINICPM_O.md)
- DFlash2 draft and selector work: [docs/DFLASH2.md](docs/DFLASH2.md)
- Final llama.cpp / Strata comparison (2027-01-01): [docs/FINAL_COMPARE_20270101.md](docs/FINAL_COMPARE_20270101.md)
- Original benchmark write-up: [x-article/article.md](x-article/article.md)

## Latest engines

- **Qwen4-35B-A3B (qwen4exp)** — `src/engine_qwen4_batch.cpp` + `src/gpu_qwen4_batch.cu/.h` + `src/cpu_moe_batch.cpp` + `src/kernels.asm` + DFlash2 reference `src/dflash2_draft.*`, `src/dflash_selector.*`
  - 256K context, hybrid host-mapped FP16 KV + 16K-token int8 GPU KV prefix, adaptive GPU hot-expert cache (772-868 slots depending on ctx), 20-slot streaming CPU-expert offload with write-combined pinned staging, CUDA graphs.
  - v60 fix: default CPU pinning removed (it caused a worker-15/helper collision and a 3.7 tok/s decode regression). v62/v63: n-gram speculative decode with batched verifier and state rollback; periodic 256K tests reach 115-137 tok/s CLI / 131 tok/s serve, while normal non-periodic 256K decode stays about 16.5-22.5 tok/s.
  - Batched prefill with WMMA, Q4_K/Q5_K/Q6_K/IQ4_XS NASM CPU MoE kernels, 32 workers by default; final head-to-head vs llama.cpp b13602 and Strata 0.1.94 in `docs/FINAL_COMPARE_20270101.md` (raw JSON/logs under `out/final-compare-20270101/`).
  - DFlash2: C++ 5-layer draft + selector, target features at layers 20/24/28/32/36; numerically aligned (7/7 first-block drafts on the official 34-token prompt). CPU-only and not wired into `spec_step` yet; details in `docs/DFLASH2.md`.
  - Build: `build_qwen4_batch.cmd` -> `build\moe-forge-qwen4-batch.exe`.
  - API: `tools/qwen4_api.py` (OpenAI chat/completions, SSE streaming, tools/tool_calls, snapshots v2-v6 compatible). Default ctx 262144, workers 32, spec-k 128 (0 disables).
  - Preserved old single-token engine: `src/engine_qwen4.cpp` + `src/gpu_qwen4.cu` + `build_qwen4.cmd` -> `build\moe-forge-qwen4.exe`; archived under `versions/v1_single_20261224/`.
- **MiniCPM-o 5.5 (openbmb/MiniCPM-o-5_5-gguf, qwen35moe, Q4_K_M)** — `src/engine_qwen35_batch.cpp` (text LLM)
  - 40 layers: 30 Gated DeltaNet + 10 full-attention (16Q/2KV, head_dim 256, 64-dim NeoX RoPE, sigmoid output gate), 256 routed experts top-8 + shared 512, 248,168 vocab.
  - Reuses the NASM/CUDA CPU MoE, WMMA GEMM, GDN kernels, hot cache and 20-slot streaming offload; adds q35 RMSNorm/residual, causal GQA and host-mapped FP16 KV kernels, and `silu(z)` GDN gating.
  - Build: `build_qwen35_batch.cmd` -> `build\moe-forge-qwen35-batch.exe`.
  - API: `tools/minicpm_o_api.py` (MiniCPM-o 5.5 chat template, enable_thinking default off, OpenAI chat/completions + SSE + tools/tool_calls). Start script: `start_minicpm_o_api_256k.cmd`.
  - Verified at `--ctx 262144`: 2+2→4, France→Paris, 17×23→391, tool_call get_weather(city=Paris); 494-token prompt prefill 5.409s (91.3 tok/s); short-context decode 5.82 tok/s. Text-only LLM adaptation; multimodal vision/audio/TTS not adapted.

## Model files

Model weights are not included in this repository. Place GGUF files locally and pass `--model <path>`:

- Qwen4-35B-A3B UD-Q4_K_M: two GGUF shards, pass the first shard; the engine finds shard 2 next to it.
- MiniCPM-o 5.5 Q4_K_M: `MiniCPM-o-5_5-Q4_K_M.gguf` (21.2 GB, SHA256 `20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`).

Small expert-frequency profiles are kept in `build/`: `hot_profile_qwen4.txt`, `hot_profile_qwen4_256k.txt`, `cold_profile_qwen4_256k.txt`.

## Build on Windows

Prerequisites: Visual Studio C++ build tools, NVIDIA CUDA Toolkit (SM 7.5 target in scripts), NASM, Python 3 standard library only.

The build scripts use `NASM` / `NVCC` from `PATH` by default; override the environment variables or `VCToolsInstallDir` if needed:

```bat
build_qwen4_batch.cmd    :: Qwen4 batch engine  -> build\moe-forge-qwen4-batch.exe
build_qwen35_batch.cmd   :: MiniCPM-o 5.5 engine -> build\moe-forge-qwen35-batch.exe
build_qwen4.cmd          :: preserved single-token Qwen4 engine -> build\moe-forge-qwen4.exe
```

## Latest 256K results (see docs/BENCHMARKS.md for full log)

- Qwen4-35B-A3B batch engine (ctx 262144, batch 512, 16 workers, hot profile, no-preload): p512 best 2.786–2.798s (192–193 tok/s), p10240 single-run best ~55.2–55.6s; count/Italy and 256K snapshot v6/v5/v4/v2 regressions pass.
- MiniCPM-o 5.5 (ctx 262144): see [docs/MINICPM_O.md](docs/MINICPM_O.md).

---

## 完整迭代记录（原始 README）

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
  cd /d F:\AICoding\Rust\x\moe-forge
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
build\moe-forge.exe --model D:\AI\models\Hy-MT3-30B-A3B-GGUF\Hy-MT3-30B-A3B-Q4_K_M.gguf --tokens "16883" --gen 96 --ctx 512 --workers 16 --bench --profile --hot-save build\hot_profile_hello.txt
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
build\moe-forge-qwen4.exe --model D:\AI\Qwen4-35B-A3B\UD-Q4_K_M\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --tokens "760 6511 314 9338 369" --gen 64 --ctx 512 --workers 10 --bench --profile --hot-load build\hot_profile_qwen4.txt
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
  - **快照目录改到 E: 盘（禁止写 C 盘）**：默认 `--snapshot-dir E:/qwen4_snapshots`（E: 有 35 GiB 空闲，禁止写入 C 盘）；`build/qwen4_snapshots` 旧内容弃用。系统前缀快照可真正持久化并在重启后秒级加载。
  - 非 stream 路径同样经过重复守卫。
- **验证**：
  - 直接引擎协议：GENSTEP 10000 在第 1 个 TOK 后发送 `CANCEL`，0.05s 内返回 `DONE 2 6`，随后 `PING` 仍返回 `PONG`（协议无错位）。
  - API 流式：`Say hello in one word.` 真增量 chunk；tool 流式请求可正常发送 content chunk 并以 usage/finish 结束；流中途断开连接后引擎日志 `PROGRESS gen canceled`，随后普通请求正常返回 `Rome.`。
  - 5-token `France`/ctx4096 与 1893-token/4535-token 长 chat 的 batch128 输出与 sequential（batch=0）一致（`The capital of Italy is Rome.` / `The capital of France is Paris.`），确认批量 prefill 长序列正确性。
  - 生产服务快照路径 E: 写入与命中：见启动后日志 `PROGRESS [snap] saved E:/qwen4_snapshots/sys_...bin`、后续相同请求 `source=last cached=... prefilled=0`。


## P0：大 batch（512）+ 专家优先 CPU MoE 内核（2026-12-27）

- **实现**：
  - 新增 `src/cpu_moe_batch.h` / `src/cpu_moe_batch.cpp`，覆盖 Qwen4 专家的全部 4 种量化：Q4_K、Q5_K、Q6_K、IQ4_XS；`build_qwen4_batch.cmd` 已加入编译。
  - 专家优先（expert-major）：按专家分组，每个专家权重行块只读一次，服务同组全部 token；`cpu_moe_gateup_multi` 一次算出 gate/up 多 token，`cpu_moe_down_multi` 一次算出 down 多 token；每组按 4 token 展开（`CPU_MOE_MAX_TOKEN_CHUNK=64`），token 块内 4 个累加器常驻 YMM 寄存器，权重/scale 解码在 4 token 间复用。
  - 数值公式与旧汇编一致：Q4_K/Q5_K 的 d/dmin/sc/min；Q6_K 的 16 组签名 scale 与 -32 偏移修正；同时把 x.d 因子从每个 32-weight 子块提取到每个 256-weight 块一次，减少 broadcast/multiply；Q4/Q5 min 项改为按块向量 FMA；IQ4_XS LUT 查表与符号点积保持 SIMD。
  - 批量 prefill 上限从 128 提升到 **512**（`Q4_BATCH_MAX`）；CPU 任务缓冲、热点计划缓冲全部动态支持 512；热点促销名额按 batch 缩放（每层 `max(4, ceil(4*T/128))`），T=512 时首 chunk 可填满 GPU 热缓存。
  - 默认 CPU worker 调为 **16**（Ryzen 7 4800H 8C16T 上实测 SMT 对专家优先内核收益明显；8→16 线程 p512 预填 CPU 约 7.4s→3.9s）；API 默认 `--prefill-batch 512 --workers 16`，CLI `--prefill-batch` 上限 512。
- **正确性**：
  - ctx4096 50-token count prompt，gen=64：batch=0（旧逐 token/旧汇编路径）与 batch=512（新专家优先 C++ AVX2 路径）生成 token 逐 token 完全一致（`16 11 220 17 ...`）；ctx2048 Italy 问答 `49 617 13`（"Rome."）一致。
  - 独立微基准（`out\strata-compare\bench_cpu_moe.cpp`）：M=1/4/9/17/32/64 的 gate/up 输出首元素一致；Q4_K M=32 约 25 GMAC/s/单核，Q6_K M=32 约 20 GMAC/s/单核。
- **实测（本机 RTX2060 6GB / R7 4800H / 32GB，ctx262144，hot 256k profile，无 profile 同步）**：
  - p512（538 tokens）：旧版 batch128 workers8 约 11.65s（46.2 tok/s）→ P0 batch512 workers16 **7.37s（73.05 tok/s，1.58×）**；API 原始对比 18.9s（冷盘/冷缓存）→ 7.37s。
  - p4096（4089 tokens）：旧版 batch128 workers16 59.57s（68.64 tok/s）→ P0 batch512 workers16 **55.87s（73.19 tok/s，1.07×）**；相对旧版 workers8 69.67s 为 1.25×。
  - p10240（10250 tokens）：旧版 batch128 workers8 138.30s（74.11 tok/s）→ P0 batch512 workers16 **117.08s（87.55 tok/s，1.19×）**。
  - P0 长 prompt 仍慢于 Strata 同 prompt 98.09s（104.5 tok/s）约 1.19×，但差距从原来 1.41× 缩小；decode 保持优势（ctx4096 count prompt bench：workers16 23.26 tok/s vs workers8 19.05 tok/s；完整 API decode 21.9–24.8 tok/s vs Strata 6.36 tok/s）。
- **已知剩余瓶颈**：Q5_K 内核约 15–18 GMAC/s/单核低于 Q4_K 的 25 GMAC/s；GPU 阶段/量化/combine 仍占约 40%；继续优化方向：Q5_K 权重掩码展开、prefill 的 quantize_q8k/combine 并行化、GPU 时钟与显存预留调优。


## 迭代 #1：CPU 内核补尾/并行前后处理 + 批量 indexer（2026-12-30）

- **CPU MoE**：
  - `cpu_moe_batch.cpp` 的 M%4 尾部（及 M<4 小专家组）改走现有 NASM 单 token 内核 `gemv_q4k/q5k/q6k/iq4xs_q8k_f32`，避免 C++ 单 lane 慢路径；独立微基准中 M=1 从 5–12 GMAC/s 提升到 15–17 GMAC/s，M=9/32 全部类型提升到约 19–26 GMAC/s/单核。
  - Q4_K/Q5_K 的 scale/min 解码改为显式无分支 `decode_q45_scales`；Q5_K 的 qh 高位位展开改 `srli/and 1/slli 4` 并展开 4 个 32-weight 组；Q6_K、IQ4_XS 展开组循环减少分支与重复解码。
  - CPU 任务分块改为按 token 数 **LPT 降序**调度，减少 barrier 长尾。
  - prefill activation `quantize_q8k` 与 MoE 输出 combine 改为 worker pool 并行（combine 按 token 划区避免写竞争）；热点上传 staging ring 从 8 扩到 32，减少首 chunk 促销的 H2D 等待。
- **GPU QSA**：
  - 新增批量 indexer 内核 `k_q4_b_idx_prep_batch` / `k_q4_b_idx_pool_batch` / `k_q4_b_idx_ring_update` / `k_q4_b_idx_small_batch`（每 token 一个 block，在 shared memory 内完成 score + 4-pass radix + bitonic sort），将逐 token 的 idx_prep/pool/score/select 5 个小 kernel 合并为每层 4 个批量/更新 kernel。
  - 适配条件：GPU KV 前缀内（`kv_gpu_cap<=16384 && pos0+T<=kv_gpu_cap`）或非 host 且 `max_ctx<=16384`（completed groups ≤4096 可放入 shared scores[4096]）；超出前缀仍回退原逐 token 路径，保证 256K 全范围正确。
  - p512 T=512 profile 中 QSA 从约 779ms 降到约 299–335ms（约 2.4×）。
- **实测（本机 ctx262144，hot 256k profile，workers16，batch512）**：
  - p512 538 tokens：A/B 交替 P0 旧版 b128 7.66–9.99s → 新版 **5.17–5.42s（99–104 tok/s）**，约 1.5–1.8×。
  - p4096 4089 tokens：**42.62s（95.94 tok/s）**，P0 55.87s → 1.31×。
  - p10240 10250 tokens：**106.72s（96.05 tok/s）**，P0 117.08s → 1.10×；与 Strata 同 prompt 98.09s/104.5 tok/s 的差距缩小到约 1.09×。
  - API ctx262144 模拟 489-token 前缀：首次 `source=fresh+sys prefilled=20 prefill=0.49s`，同 prompt 第二次 `source=last cached=489 prefilled=0 prefill=0.02s`，输出完全一致；改 user 后 `source=sys cached=469`；热缓存命中约 **50–52%**。
- **正确性**：
  - ctx4096 50-token count prompt，gen=64：batch=0 与 batch=512 输出 token 逐 token 完全一致（`16 11 220 17 ...`）；Italy 问答 `49 617 13` 一致。
  - API 流式/快照复用回归通过（`The capital of Italy is **Rome** (Roma).` 两次一致；Spain 返回 `Madrid`）。
- **本轮后仍未做的计划项**：attention K/V 跨 head 共享（P3.2）、GDN 优化（P3.3）、int8 KV（P4.1）、锁定 RAM 专家层（P4.2）、学习型热点 profile 持久化（P4.3 部分）。当前瓶颈仍是 CPU 专家内核（加权约 21–23 GMAC/s/单核，目标 25–30）与 256K 内存层级。


## 迭代 #2：Q4_K 专家优先接入 NASM multi4 + 256K 回归（2026-12-30）

- `cpu_moe_batch.cpp`：Q4_K（gate/up，占全部专家 MAC 约 40%）由 C++ AVX2 路径切换为现有手写 NASM `gemv_q4k_q8k_multi`，按专家内 4 token 子块 gather 连续 Q8K 激活后调用；单核微基准从约 20–25 GMAC/s 提升到 **27–29 GMAC/s**。
- Q6_K 保留 C++ 展开内核：A/B 微基准显示 M=9–32 时 C++ 路径快于 asm multi4（asm 仅在 M=64 略快），且减少权重反复读取。
- 256K 下复测（ctx262144，workers16，batch512，hot_profile_qwen4_256k，无 profile 同步）：
  - p512 538 tokens：v4 5.05s → **4.80–4.86s（110.6–112.0 tok/s）**（约 1.04×）。
  - p4096 4089 tokens：v4 42.62s → **41.64s（98.21 tok/s）**（约 1.03×）。
  - p10240 10250 tokens：v4 106.72s → **91.56s（111.95 tok/s）**（约 1.17×）；Strata 同 prompt 98.09s / 104.49 tok/s，现已**快于 Strata 约 1.07×**。
- 256K 正确性：ctx262144、50-token count prompt gen=64，batch=0 与 batch=512 生成 token 逐 token 一致。
- 下一步：Q5_K NASM multi4（当前约占 40% 专家 MAC，单核 18–20 GMAC/s）、attention K/V 共享、GDN 调优、int8 KV、锁定 RAM 专家层、学习型热点 profile。


## 迭代 #3：Q5_K 专家优先接入 NASM multi4 + 256K 回归（2026-12-30）

- `kernels.asm` 新增 `gemv_q5k_q8k_multi`（M=2/3/4，M=1 跳单 token）：权重每块只读一次并在 4 个 token 间复用；scale/min 用 SIMD 解码（避开 ymm14/ymm15 常驻寄存器，避免 128 位 VEX 写入清空上半部），5-bit 权重由 qs 低/高半字节与 qh 位图生成（`vpand + vpcmpeq + vpand 16 + vpor`），min 项与点积同路累加后一次水平求和。
- `cpu_moe_batch.cpp` 将 Q5_K（约占专家总 MAC 40%）从 C++ AVX2 路径切入 NASM multi4；`kernels.h` 增加声明。
- 单核微基准（bench_cpu_moe）：Q5_K M=9–32 由约 18.5–19.8 GMAC/s 提升到约 21.5–25.9 GMAC/s（约 1.15–1.3×，受机器降频影响有波动）。
- 正确性校验：
  - 随机 Q5_K 权重 nblocks=1/2/8、M=4：multi 与单 token 内核最大相对误差 ≤6.4e-5（PASS）。
  - 构造用例（base/qh bit0/qh bit1/qh 全 1/min/qh+min）与 `dequant_q5_k` 浮点参考完全一致。
  - ctx262144、50-token count prompt、gen=64：batch=0 与 batch=512 token 逐 token 一致。
- 256K 端到端（ctx262144，workers16，batch512，hot_profile_qwen4_256k，无 profile 同步）受机器热降频/波动影响较大：
  - p512（538 tokens）：多次运行 4.65–4.80s（约 112–116 tok/s）；v5 对照 4.72s（第二组基本持平，说明 p512 仅有 1 个满 512 块，收益较小）。
  - p4096（4089 tokens）：39.46–42.56s（约 96–104 tok/s），同轮 v5 对照 45.44s。
  - p10240（10250 tokens）：本轮单次 96.74s（106.0 tok/s，运行在连续压测后降频状态；此前 v5 91.56s 为单独运行）。
- 下一步仍可继续：Q6_K NASM 化？(微基准 asm 在 M=64 略快但 M=9–32 慢，保持 C++)；Q6/Q5 尾部与多 token 调度、attention K/V 共享、GDN 调优、int8 KV、RAM 锁定专家层、学习型热点 profile。


## 迭代 #4：GPU 热点/稠密 GEMM/路由/热缓存并行化 + 256K 长序列大提升（2026-12-30）

全部验证与性能数据均为 **256K 上下文（ctx=262144）**。

- **GPU 热点 MoE 内核重构**（`gpu_qwen4_batch.cu`）：
  - Q4_K/Q5_K/IQ4_XS/Q6_K 行点积改为模板化 `R=8` 行/warp：权重块在行间复用、共享内存缓存 token 激活，网格由每 item 128 block 降为 16/32 block；gate+up 融合单内核。
  - 热点 item 按 expert 偏移排序后再送 gateup（保留原 item 索引写回），提升 L2 权重复用。
  - 热点层 256K p512：hot 1382ms → 约 1000ms（其中 gateup/down 事件 425/242ms，受显存带宽限制，约 245–256 GB/s）。
- **热缓存自适应并行化**：`adapt_hot_chunk` 单线程搬迁 + 同步拷贝改为：先用现有 16 线程 ExpertPool 并行把新专家权重拷入 pinned staging，再统一 stream H2D；host adapt 从约 540–620ms 降到约 150–170ms。
- **GPU 路由 top-k**：新增 `k_q4_b_router_select` GPU 内核 + `q4_b_router_select`，只 D2H 传 T×8 ids/weights（32KB），去掉 T×256 logits D2H 和 CPU `select_experts`；host sel 105ms → <1ms。
- **Router GEMM**：FP32 权重改为 64×32×16 共享分块 GEMM（`k_q4_b_router_gemm`），router 149ms → 17ms。
- **稠密 GEMM 改用 FP16 Tensor Core（WMMA）**：
  - `k_q8_to_half` 把 Q8_0 稠密权重整张量 dequant 到 FP16 工作区（`k_f32_to_half` 同步转换激活，每个 gemm 只转一次，按需分配工作区，最大约 58MB）；`k_b_gemm_wmma_f16` 采用 64 tokens ×128 rows tile、8 warp（每 warp 2×2 个 16×16×16 accumulator），复用 sW 内存做边界写回，`__launch_bounds__(256,4)`。
  - wqkv_z 154ms → 76–82ms；ssm_out 55ms → 29–35ms；gdn 阶段约 458ms（P0）→ 190–225ms；qsa 阶段约 220ms → 100–110ms。
  - 保留 `MOE_OLD_GEMM` 环境变量可切回 int8 dp4a 路径用于 A/B；参考 `out\strata-compare\bench_gemm.cu` 单 gemm 4.8 TMAC/s（FP32 accumulate WMMA，独立微基准峰值 14.6 TMAC/s）。
- **QSA attention prep 批量化**：`k_q4_b_attn_prep_hybrid_batched` 一次处理 T tokens（替代每 token 512 次 kernel launch），qsa 阶段约 214ms → 125–130ms。
- **GDN step 状态寄存器化**：每线程 32 个状态值常驻寄存器，去除每 token 共享内存状态读写；gdn_step 约 100ms+ → 58–68ms。
- **CPU MoE 行主序融合内核**：`kernels.asm` 新增 `FUSED_Q4K/Q5K_BODY`（`gemv_q4k/q5k_q8k_multi_g`），按行主序一次加载权重行并对多个 4-token 组复用（L1 复用），M>=8 且 4 的倍数走融合，尾部沿用原 multi/single；`MOE_NO_FUSED=1` 可切回。A/B 约 1–2% 收益（当前 CPU MoE 主要受 AVX2 计算 + SMT 限制，CPU picks 约 41.6% 热点外剩余，cpu 约 2.3–2.4s）。
- **CPU/GPU 分项（p512 256K profile 参考）**：hc≈117–123ms，gdn≈183–205ms，qsa≈100–116ms，moe_prep≈126–134ms，hot≈900–1000ms（与 CPU MoE 重叠），cpu≈2300–2440ms，combine≈46ms。

### 256K 实测（ctx262144，workers16，prefill-batch512，hot_profile_qwen4_256k，no-preload，non-profile）

| 用例 | v6 | 本轮 v7 |
|---|---:|---:|
| p512（538 tokens） | 4.72–4.86s / 110–112 tok/s | **3.38–3.58s / 150–159 tok/s** |
| p4096（4089 tokens） | 41.64–42.62s / 96–98 tok/s | **35.83s / 114.12 tok/s** |
| p10240（10250 tokens） | 91.56–106.7s / 96–112 tok/s | **80.20s / 127.81 tok/s** |

- p10240 对比 Strata 同 prompt 98.09s / 104.49 tok/s：本轮 **80.20s，快约 1.22×**。
- 256K 正确性：count prompt（gen=64）batch=0 与 batch=512 逐 token 一致；Italy prompt（gen=32）batch=0 与 batch=512 均输出 `49 617 13`；p4096/p10240 gen=2 输出与之前一致（`760 6511`）。
- 归档：`versions\v7_wmma_hotopt_20261230\`。


## 迭代 #5：QSA 4 头共享 KV + 并行 PLE 预处理 + 8-token CPU 内核（2026-12-30）

全部验证与性能数据均为 **256K 上下文（ctx=262144）**。

- **QSA batched 改为 4 个 query head 共享 1 个 KV head**（`k_q4_b_attn_qsa_batched_h4`）：
  - 16 个 query head 按 `kvh=h>>3` 分成 4 组（每组 4 head，共享同一 kv head），grid 从 (16, T) 降为 (4, T)。
  - 每组只加载一次选中 K/V 行，score/softmax 权重用 shared FP16 保存（4×2060×2B=16.5KB，3 blocks/SM 占用），phase2 每个 V 行同时累加 4 个 head 的输出，K/V 全局读取量降为 1/4。
  - 256K p512：qsa_batched 71.7ms → 28.5ms；p4096 后段 chunk 的 qsa_batched 约 300–395ms → 大幅下降，整体 p4096 从 34.18s → **30.55s**，p10240 从 80.20s → **66.36s**。
  - 正确性：count prompt（gen=64）batch=0 与 batch=512 逐 token 完全一致；Italy prompt 输出 `49 617 13`；p4096/p10240 gen=2 输出 `760 6511` 不变。
- **PLE embedding 预处理并行化**：每个 chunk 起始的 `host_ple_emb_host`（随机访问 10.7GB PLE 表）+ token embedding 反量化按 token 分发到 16 线程 ExpertPool；长 prompt 首几个 chunk 的主线程耗时显著降低。
- **CPU MoE 8-token NASM 内核**（`gemv_q4k_q8k_multi8` / `gemv_q5k_q8k_multi8`）：
  - ACC 扩展到 ymm0–7，8 个 token 指针占 rbx/rbp/rsi/r14，scale/min 解码复用 ymm8–15，常量（ones16/mask0F/sixteen）在 dot 前装入寄存器避免每次内存操作数；`M>=8` 按 8 token 分组再尾部 4/3/2/1。
  - 微校验 M=8 Q4/Q5 相对误差 ≤5.7e-5（PASS）；端到端与 4-token 基本持平（CPU 受 AVX2 vpmaddubsw/vpmaddwd 整数乘吞吐限制，约 20 GMAC/s/核），页面保留 `MOE_NO_M8=1` 可切回。
- **Profile 细节增强**：`--profile` 额外输出 qsa/gdn/hc/moe/cpu 子项（`[qsa-prof] [gdn-prof] [hc-prof] [moe-prof] [cpu-prof] [hot-prof]`），用于定位瓶颈。
- 当前 p512 256K 分项（profile 参考）：hc≈117–123ms，gdn≈183–205ms，qsa≈90–103ms，moe_prep≈126–134ms，hot≈900–1000ms（与 CPU MoE 重叠），cpu≈2.2–2.4s，combine≈46ms。非 profile 关键路径约 = CPU MoE（约 2.2–2.4s）+ 稠密 GPU（约 0.55–0.6s）+ host adapt（约 0.15s）。

### 256K 最终实测（ctx262144，workers16，prefill-batch512，hot_profile_qwen4_256k，no-preload，non-profile）

| 用例 | v6 | v7 | 本轮 v8 |
|---|---:|---:|---:|
| p512（538 tokens） | 4.72–4.86s / 110–112 tok/s | 3.38–3.58s / 150–159 tok/s | **3.30–3.31s / 162–163 tok/s** |
| p4096（4089 tokens） | 41.64–42.62s / 96–98 tok/s | 35.83s / 114.12 tok/s | **30.55s / 133.85 tok/s** |
| p10240（10250 tokens） | 91.56–106.7s / 96–112 tok/s | 80.20s / 127.81 tok/s | **66.36s / 154.46 tok/s** |

- p10240 对比 Strata 同 prompt 98.09s / 104.49 tok/s：本轮 **66.36s / 154.46 tok/s，约快 1.48×**；p512 对比 Strata 12.38s 约快 3.7×。
- 从 v6 基线到本轮：p512 约 1.44×，p4096 约 1.38×，p10240 约 1.45×。
- 归档：`versions\v8_qsa_h4_20261230\`。
- 环境开关：`MOE_OLD_GEMM=1`（int8 dp4a 旧稠密 GEMM）、`MOE_NO_FUSED=1`、`MOE_NO_M8=1`。


## 迭代 #6：idx_pooled FP16 + batch buffer 同尺寸别名扩热缓存 + WMMA 流水尝试（2026-12-30）

全部回归与性能均为 **256K 上下文（ctx=262144）**。

- **Indexer pooled 由 FP32 改为 FP16**（`gpu_qwen4_batch.cu` / `engine_qwen4_batch.cpp`）：
  - 每个 attention layer 的 `idx_pooled` 从 33.55MB 降到 16.78MB，10 层共释放约 160–168MB 显存。
  - 新增 half 访存路径：`k_q4_b_idx_pool_batch` 写 `__half`、`k_q4_idx_pool_half`（单 token/解码路径）、`k_q4_b_idx_score`/`k_q4_b_idx_small_batch` 用 `__half2` 转 float2 读取；`q4_idx_select_half` 复用批量 radix 选择。
  - 快照兼容：`save_prefix_snapshot` 保存时 half→FP32 写入原快照格式，`load_prefix_snapshot` 读取 FP32 快照转 half H2D；原有磁盘快照格式无需变更。
- **batch buffer 同 stride 别名**（`engine_qwen4_batch.cpp`）：
  - `b_gate/b_qgate/b_ple_a` 共享同一 T×8192 缓冲；`b_core/b_attn_pre` 共享 T×4096；`b_ple_val/b_cur/b_hot_moe` 共享 T×2048；`b_sh_out/b_attn_out` 共享 T×2048；各缓冲生命周期在层内互斥（stream 顺序保证）。
  - 合计再释放约 52MB 显存。
- **热缓存槽位结果**：`free before cache` 1125MiB → **1337MiB**，槽位 534 → **647**（1208MiB，+21%）；无 profile profile 观测（618 槽位时）hot 命中 41.6% → **44.9%**，CPU MoE wall 2.32–2.4s → **2.21s**。
- **WMMA 继续优化尝试（未采用）**：用 `out/strata-compare`/微基准对比了 (a) 仅计算（跳过后续 K 块全局加载）得 1.89ms vs 完整 2.68ms，说明全局加载约占 30%；(b) 双缓冲 + 寄存器预取的软件流水 WMMA（92 regs、2 blocks/SM）实测 2.689ms，与单缓冲 2.68ms 持平（占用率减半抵消了加载隐藏）；(c) 更大 token tile（128×128, 512 线程）2.680ms 持平。因此保持当前 64×128/256 线程/fp16 工作区方案。
- **CPU MoE 8-token 内核**：微校验通过；端到端与 4-token 基本持平（CPU 受 AVX2 整数乘吞吐限制），保留并可 `MOE_NO_M8=1` 关闭。
- **快照回归（256K serve 协议）**：RESET→PREFILL 50 tokens→SAVE testsnap→RESET→LOAD testsnap 返回 50→追加 PREFILL 1 token 返回 51，保存/加载/追加全部成功。

### 256K 实测（ctx262144, workers16, prefill-batch512, hot_profile_qwen4_256k, no-preload, non-profile）

| 用例 | v8 | 本轮 v9 |
|---|---:|---:|
| p512（538 tokens） | 3.30–3.31s / 162–163 tok/s | **3.20–3.37s / 160–168 tok/s**（最佳 3.202s / 168.0） |
| p4096（4089 tokens） | 30.55s / 133.85 tok/s | **29.76s / 137.41 tok/s**（另一次 32.46s 为波动） |
| p10240（10250 tokens） | 66.36s / 154.46 tok/s | **61.49s / 166.70 tok/s** |

- 正确性：count（gen=64）batch=0 与 batch=512 逐 token 完全一致；Italy 输出 `49 617 13`；p4096/p10240 gen=2 输出 `760 6511`。
- p10240 对比 Strata 98.09s / 104.49 tok/s：本轮 **61.49s / 166.70 tok/s，约快 1.60×**。
- 归档：`versions\v9_poolhalf_alias_20261230\`。

- 补充：raw mma.sync + ldmatrix 冲突规避尝试（未采用）：
  - 在微基准中实现 SM75 mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 + ldmatrix.m8n8.x2/x1，shared 行步长 40 half（80B），8 行起始 bank 为 0,20,8,28,16,4,24,12，32 banks 无冲突；32x32 warp tile、8 warps、64 tokens x 128 rows block，输出与 WMMA bit-identical（maxabs=0）。
  - 结果：完整 gemm 2.715ms（WMMA 2.68ms）；compute-only 1.846ms（WMMA 1.89ms）；k8 之间 ldmatrix 寄存器双缓冲仍 2.726ms。PTX 确认 WMMA load 为 ld.shared 而非 ldmatrix，但替换后无提速，瓶颈在 mma 吞吐/全局加载/同步而非 fragment load 方式，故保留 WMMA 实现。
  - 后续可继续：int8 KV（再释放约160MB显存、扩大热点槽位）或 CPU/GPU 更深度流水重叠。

## 迭代 #7：int8 KV 缓存（per-32 warp 量化）+ 快照 v3/int8（2026-12-30）

全部验证与性能均为 256K 上下文（ctx=262144）。

- GPU KV prefix（kv_gpu_cap=16384）由 FP16 改为 int8 + 每 32 维一组 float scale：
  - k/v 数据显存 320MB → 160MB，scale 数组约 20MB，净释放约 140MB 显存；每层新增 kscale_gpu/vscale_gpu。
  - 写入端：k_q4_b_attn_prep_hybrid / _batched 在 block 内按 warp（每 warp 32 维）求 amax，scale=amax/127，byte=round(v/scale) clamp[-127,127]；pos>=kv_gpu_cap 仍写 FP16 host KV。
  - 读取端：
    - k_q4_b_attn_qsa_batched_h4 直接读 int8 + lane group（lane>>2）或 V 维组（tid>>5）scale 做 FP32 dot/vsum；新增 q4_b_attn_qsa_batched_f16 保留非 host（ctx<=65536）旧 FP16 路径。
    - k_q4_b_qsa_gather_hybrid 对 pos<gcap 读 int8+scale 反量化成 FP16 并入 kbuf/vbuf（下游 scores/vsum 不变），支持 hybrid 长上下文/解码。
    - 单 token 解码 GPU KV 路径复用 h4 内核 T=1。
- 快照兼容：
  - 快照格式升级到 v3：GPU prefix KV 以原始 int8 数据 + float scales + host KV 分段存储，save/load 精确无损；
  - 保留 v2（FP16 KV）快照读取：加载时在 CPU 上按每 32 维反量化/重新量化到 int8+scale；已用 v9 二进制生成 v2 磁盘快照并由新二进制成功加载（LOAD OK 50→追加 OK 51）。
  - 新 v3 快照回归：PREFILL 50→SAVE sys:...→RESET→LOAD OK 50→追加 OK 51。
- 显存/热缓存结果：
  - free before cache：1337MiB → 1477MiB；槽位 647 → 722（1348MiB，相对初始 534 增长 35%）。
  - p512 profile：hot 命中 44.9% → 46.9%（80881/172480），CPU MoE work 2.21s → 2.05s，promotions 608→664。
  - p4096 profile：hot 命中 35.9%（v9）→ 38.1%（v10），p4096 v10 profile 总耗时 35.4s vs v9 36.2s。
- 正确性（256K）：
  - count prompt gen=64：batch=0 与 batch=512 逐 token 完全一致（PowerShell 比较 True）。
  - Italy prompt gen=32：输出 49 617 13。
  - p512/p4096/p10240 gen=2：输出 760 6511。
- 256K 性能（v10，ctx262144, workers16, batch512, hot_profile_qwen4_256k, no-preload, non-profile）：
  - p512（538 tokens）：多次 3.122–3.165s（170.8–172.3 tok/s，最佳 3.122s），v9 约 3.20–3.37s。
  - p4096（4089 tokens）：31.45–32.55s（130.0 tok/s）；同轮 v9 对照 29.3–30.6s，受本机热降频波动影响明显（profile 对比 v10 更快）。
  - p10240（10250 tokens）：单次 63.93s（160.3 tok/s，连续压测降频状态；v9 最佳 61.49s）。
- 归档：versions\v10_int8kv_20261230\。

## 迭代 #8：h4 QSA K-dot int8 DP4A + 稳定交错 A/B（2026-12-30）

- h4 QSA（k_q4_b_attn_qsa_batched_h4）K dot 改为 int8 DP4A：
  - block 起始把 4 个 query head 各 256 维按 32 维 warp 组量化为 int8 + float scale 存 shared（q8[4][256] + qsc[4][8]）；
  - 每个 warp 处理的选中 pos：lane 读 K 的 8 字节，4 个 head 各 2 次 __dp4a(k, q) 得 int32 点积，乘 (k_scale * q_scale) 后 warp reduce 写 score；V 加权和仍为 int8 反量化 * softmax 概率。
  - 正确性（256K）：count prompt batch=0==batch=512（True），Italy 输出 49 617 13，p4096/p10240 gen=2 输出 760 6511。
  - qsa-prof：p4096 8 个 chunk 的 qsa 合计 956ms（v10 非 dp4a）→ 936ms（dp4a）；前几个 chunk 31.1/82.1/105.2 vs 35.2/91.9/112.4ms；后续大 n_sel chunk 由 V 加权和（float softmax * int8 V 反量化）主导，收益趋小。
- 稳定/交错 A/B（同机连续运行，v9 无 int8KV / 647 slots vs v10 int8KV / 722 slots + dp4a）：
  - p10240（256K）：v9 67.98s（150.8 tok/s）→ v10+dp4a 64.61s（158.7 tok/s），**快 5.0%**，输出均 760 6511。
  - p4096（256K）：两轮交错 v9 29.30/30.60/32.52s，v10 31.88/32.55/33.00s，差值在 ±1s 热降频噪声内，无稳定差异；profile 下 v10 CPU work 更低、hot 命中更高（35.9→38.1%）。
  - p512（256K）：v10+dp4a 3.122–3.165s（170.8–172.3 tok/s；单次冷启动 4.27s 为降频），v9 约 3.20–3.37s。
- 256K 快照回归（当前二进制）：PREFILL 50 → SAVE → RESET → LOAD OK 50 → 追加 PREFILL OK 51。
- 归档：versions\v11_h4dp4a_20261230\。

## 迭代 #9：idx_pooled 压缩到 int8+scale + h4 V-phase 优化（2026-12-30）

- **Indexer pooled 由 FP16 改为 int8 + 每 32 维 float scale**：
  - 每层 pooled 内存 16.78MB → 约 9.44MB（128B 数据 + 16B scale / 128 维向量），10 层再省约 74MB 显存。
  - 写入端：k_q4_b_idx_pool_batch / k_q4_idx_pool_half 按 block 内 warp（每 warp 32 维）求 amax、scale=amax/127、round/clamp 写入 int8；warp lane0 写 scale。
  - 读取端：k_q4_b_idx_score / k_q4_b_idx_small_batch 重构为 d 外层加载一次 pooled（1 个 uint32 = 4 个 int8）与 scale，转 float 后同时累加 4 个 indexer head 的 dot；减少 pooled 重复读取。
  - 显存/热缓存：free before cache 1477→1537MiB，热点槽位 722→755（1407MiB，相对初始 534 +41%）。
  - p512 profile：hot 命中 46.9%→47.4%（81767/172480），promotions 664→685；CPU MoE work 2052→2028ms。
- **h4 QSA V-phase 优化**：V 循环预计算每条线程的 V/scale 基址、消除每 pos 的重复除/偏移，并 #pragma unroll 4；p512 qsa-prof 26.8→22.3ms（qsa batched 部分）。
- **快照格式 v4**：
  - GPU prefix KV 布局同 v3（int8+scale+host half），idx_pooled 改为原始 int8+scales 存储（无需 float 往返）。
  - 仍兼容读取 v2（FP16 KV + FP32 pooled）与 v3（int8 KV + FP32 pooled）磁盘快照；v2/v3 加载时在 CPU 上量化 pooled/KV 到 int8。
  - 回归实测：v4 新快照 SAVE/LOAD OK 50→追加 51；v11 生成的 v3 快照 LOAD OK 50→追加 51；v9 生成的 v2 快照 LOAD OK 50→追加 51。
- **256K 正确性**：count prompt gen=64 batch=0==batch=512（True）；Italy 输出 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511。
- **256K 性能（ctx262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）**：
  - p512：3.114–3.126s（172.1–172.8 tok/s）。
  - p4096：29.586s（138.2 tok/s）。
  - p10240：62.423s（164.2 tok/s；v11 前一轮交错 64.605s）。
- 归档：versions\v12_idxpool_i8_20261230\。

## 迭代 #10：h4 V-phase 深度优化 + 256K 最终交错 A/B（2026-12-30）

- h4 QSA V-phase 进一步：#pragma unroll 8 + __ldg 读取 sel/V/scale，V/scale 基址预计算；ptxas 51 regs、17760B shared，无 spill（3 blocks/SM 不变）。
- ptxas 统计：k_q4_b_attn_qsa_batched_h4 51 regs / 0 spill / 17760B smem；k_q4_b_gemm_wmma_f16 64 regs / 0 spill / 15360B smem。
- 256K 正确性（ctx=262144）：count batch=0==batch=512（True）；Italy 输出 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511；快照 v4 SAVE/LOAD OK 50→追加 OK 51。
- 256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）：
  - p512：3.100–3.129s（172.0–173.5 tok/s，最佳 3.100s）。
  - p4096：30.280s（135.0 tok/s）。
  - p10240：61.634s（166.3 tok/s）；同轮交错 v11 对照 64.516s（158.9 tok/s），本轮快约 4.5%。
- 当前显存/热缓存：free before cache 1537MiB，热槽 755（1407MiB），p512 hot 命中 47.4%。
- 归档：versions\v13_vphase_20261230\。

## 迭代 #11：CPU MoE 线程亲和性 + 调度/内核实验（2026-12-30）

- **CPU MoE 线程亲和性（默认开启）**：
  - ExpertPool 每个 worker 绑定到唯一逻辑 CPU（SetThreadAffinityMask(1<<id)，保留 MOE_NO_PIN=1 关闭）。
  - 256K p512 同机 3 对交错 A/B（non-profile）：
    - base：3.295 / 3.115 / 3.153s（163.3 / 172.7 / 170.6 tok/s）
    - pin ：3.030 / 3.039 / 3.043s（177.6 / 177.0 / 176.8 tok/s）
    - 亲和性后稳定提升约 2–5%，prefill 最佳 3.030s / 177.6 tok/s；profile 下 worker wall_sum 30356ms vs 基线约30812ms。
- **CPU MoE chunk 拆分调度实验（未采用）**：
  - 新增 MOE_CHUNK_CAP 环境变量（1..64）按 token 数拆 chunk；cap=8 使 chunks 6733→14043，worker wall_sum 34329ms、gu 21054ms/dn 12852ms，比默认64的 gu 18928ms/dn11010ms 慢约13%（权重重复扫描/lookup开销 > 尾部均衡收益），默认保持 64。
- **h4 QSA V-phase**：保持 #pragma unroll 8 + __ldg + 基址预计算（51 regs/0 spill/17760B shared）；p512 qsa-prof 22.3ms。
- **安全 buffer 复用尝试（已回退）**：尝试将 gdn_qn/kn/v、ple_emb 与 attn_out/ffn/attn_pre 别名后 count prompt 输出即偏离（batch512!=batch0），确认存在隐藏生命周期/流顺序依赖，整体回退，保持已验证的原有别名组（gate/qgate/ple_a、core/attn_pre、ple_val/cur/hot_moe、sh_out/attn_out）；当前 slots=755、free before cache=1537MiB。
- **256K 正确性/快照（当前默认 pin 构建）**：
  - count batch=0==batch=512（True）；Italy 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511。
  - 快照 v4：PREFILL 50→SAVE→RESET→LOAD OK 50→追加 OK 51。
- **256K 性能**：
  - p512：默认 pin 3.030–3.046s（176.6–177.6 tok/s；单次冷启动 10.76s 为系统抖动/降频）。
  - p4096：本轮单次 32.900s（124.3 tok/s，连续压测降频；此前 v13 正常 30.28s）。
  - p10240：本轮单次 64.125s（159.8 tok/s，降频；v11 交错 64.516s → v13 61.634s）。
- 归档：versions\v14_pin_20261230\。

## 迭代 #12：KV scale FP16 + 安全别名扩槽到 780 + 快照 v5（2026-12-30）

- KV per-32 scale 由 float32 压缩为 FP16（kscale_gpu/vscale_gpu 改为 uint16_t 数组，约 20MB→10MB）：
  - 写入端 b_store_kv_i8 存 __float2half(sc)；h4 QSA K/V 读取时 __half2float(scale)；gather hybrid 同样转换。
  - 快照升级 v5：GPU KV prefix 存 int8 data + FP16 scales + host FP16 KV；兼容 v4/v3（float scales 转 FP16）与 v2（FP16 KV 重压缩）旧快照，已实测 v5/v4/v2 快照 SAVE/RESET/LOAD/追加全部成功。
- hot-cache 显存余量（margin 128MiB→104MiB；WMMA FP16 工作区约 58MB 仍可正常分配，已通过 count/Italy/长 prompt 验证无回退）。
- 逐个验证安全 buffer 别名：仅保留 b_gdn_v = b_attn_pre（与 b_core 共享 T×4096；线性层 gdn_step 读完后同一 stream 才由 norm_gated 写入 core），count batch=0==batch=512 精确一致；其余 gdn_qn/kn、ple_emb 别名仍会导致输出偏离，继续不启用。
- 结果：free before cache 1537→1565MiB，hot 槽位 755→780（1460MiB，相对初始 534 +46%）。
- 256K 正确性：count batch0==batch512 True；Italy 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511；快照 v5/v4/v2 回归通过。
- 256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认线程亲和性开启）：
  - p512：3.071–3.238s（175.2–166.2 tok/s，最佳 3.071s）。
  - p4096：31.791s（128.6 tok/s；受连续压测热降频波动）。
  - p10240：62.592s（163.8 tok/s）。
- 归档：versions\v15_kvscale_half_20261230\。

## 迭代 #13：idx_pool_scales FP16 + 槽位 792 + 快照 v6（2026-12-30）

- idx_pooled 的 per-32 scale 由 float32 压缩为 FP16（idx_pool_scales 改 uint16_t，约 10.5MB→5.2MB）。
  - 写入端 k_q4_b_idx_pool_batch / k_q4_idx_pool_half 写 __float2half(qs)；读取端 k_q4_b_idx_score / k_q4_b_idx_small_batch 在 d 循环内 __half2float(scale) 并 #pragma unroll（保持每 d 4 个 int8 与 scale 同时转 float 累加 4 head）。
  - 快照升级 v6：idx_pooled 以 int8 data + FP16 scales 存储；兼容 v5/v4（idxpool float scales 转 FP16）、v3/v2（FP32 pooled 量化到 int8+FP16 scale）及旧 KV 格式。实测 v6 新快照与 v5/v4/v2 旧快照 LOAD/追加均通过。
- 热缓存：free before cache 1565→1585MiB，槽位 780→792（1481MiB，相对初始 534 +48%）。
- CPU MoE 线程亲和性（默认 pin）保留；上一轮 chunk 拆分校准（cap=8 慢约13%）继续默认64；gdn_qn/kn/ple_emb 别名经逐个验证仍不安全，仅保留已验证的 b_gdn_v=b_attn_pre 等安全别名。
- 256K 正确性：count batch=0==batch=512 True；Italy 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511。
- 256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）：
  - p512：3.073–3.108s（175.1–173.1 tok/s；冷启动首跑受系统降频影响 11.88s）。
  - p4096：32.687s（125.1 tok/s，连续压测热降频状态；v13 正常 30.28s）。
  - p10240：64.463s（159.0 tok/s，降频状态；v13 正常 61.63s）。
- 归档：versions\v16_idxscale_half_20261230\。

## 迭代 #14：剩余安全别名落地 + 槽位 801（2026-12-30）

- margin 104→96MiB（WMMA 工作区仍正常；count/Italy/长 prompt 通过）。
- 逐个验证剩余同 stride 别名：
  - 失败：b_ple_emb = b_attn_out 导致 count batch512 输出偏离（隐藏生命周期冲突），立即回退；
  - 成功：b_gdn_qn = b_attn_out、b_gdn_kn = b_ffn（均与 b_sh_out/b_ffn 的 T×n_embd 布局同 stride；线性层 conv_norm 写 qn/kn → gdn_step 读取 → 后续才写 attn_out/ffn_out，stream 顺序保证互斥）；count batch=0==batch=512 精确一致。
- 热缓存：free before cache 1585→1593MiB，槽位 792→801（1497MiB，相对初始 534 +50%）。
- 256K 正确性：count eq=True；Italy 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511；快照 v6 PREFILL/SAVE/LOAD/追加通过（v5/v4/v3/v2 兼容分支保留并前轮验证）。
- 256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）：
  - p512：3.120s（172.4 tok/s；冷启动首跑 11.56s 为系统抖动）。
  - p4096：31.788s（128.6 tok/s，热降频状态；正常 30.28s）。
  - p10240：62.015s（165.3 tok/s）。
- 归档：versions\v17_slots801_20261230\。

## 迭代 #15：b_delta/b_moe_cpu 安全别名落地 + 槽位 807（2026-12-31）

- 新增安全别名（逐个验证生命周期与上述 in-place kernel 语义）：
  - b_delta = b_attn_pre（b_core/b_gdn_v 同 buffer）：线性层 conv_norm 写 v → gdn_step 原地读 v/write delta（同线程同元素，块间 h/col 不重叠）→ norm_gated 原地读 delta/write core → ssm_out 读 core 写 attn_out；
  - b_moe_cpu = b_attn_pre 前 T×2048 区域：ffn 阶段 CPU 结果写入时 attention/core 已消费完毕，ffn_out 读 moe_cpu；下一层 attention/conv_norm 再覆盖，stream 顺序互斥。
  - 256K count batch=0==batch=512 True，Italy 49 617 13，p512/p4096/p10240 gen=2 输出 760 6511；快照 v6 PREFILL/SAVE/RESET/LOAD/追加通过。
- 显存/热槽：free before cache 1593→1605MiB，槽位 801→807（1508MiB，相对初始 534 +51%）。
- 256K 性能（ctx262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）：
  - p512：3.028s（177.7 tok/s，当前最佳；冷启动首跑 12.05s 为抖动）。
  - p4096：31.119s（131.4 tok/s，热降频状态）。
  - p10240：62.688s（163.5 tok/s）。
- 归档：versions\v18_slots807_20261231\。

## 迭代 #16：hot gate/up FP16 + CPU 预取微调 + 槽位 812（2026-12-31）

- b_hot_gate / b_hot_up 由 FP32 压缩为 FP16（hot gateup 写 __float2half，hot swiglu_quant 读 __half2float），16MB→8MB。
- 尝试 b_ple_emb = b_attn_pre 别名：count prompt 仍一致但 Italy 输出偏离（PLE embedding 被覆盖存在隐藏依赖），立即回退并恢复独立分配；Italy 恢复 49 617 13。
- CPU NASM 融合/多 token 内核提取权重时增加第二路预取（Q4 block +288、Q5 +352）。
- 热缓存：free before cache 1605→1613MiB，槽位 807→812（1517MiB，相对初始 534 +52%）。
- 256K 正确性：count batch=0==batch=512 True；Italy 49 617 13；p512/p4096/p10240 gen=2 输出 760 6511；快照 v6 PREFILL/SAVE/LOAD/追加通过。
- 256K 性能（ctx262144, workers16, batch512, hot_profile_qwen4_256k, no-preload）：
  - p512：3.030s（177.6 tok/s）。
  - p4096：31.390s（130.3 tok/s，热降频状态）。
  - p10240：62.933s（162.9 tok/s）。
- 归档：versions\v19_hotgate_fp16_20261231\。

## 迭代 #17：热缓存自适应晋升预算扩展 + 槽位 818（2026-12-31）

- **热缓存晋升预算/命中率调整（默认生效）**：
  - `layer_promo` 预算系数由 `ceil(4*T/128)`（T=512 时每层16）提高到 `ceil(4*T/32)`（每层64，封顶128）；新增环境变量 `MOE_PROMO_DIV`（默认32）与 `MOE_PROMO_MIN`（默认8）便于复测。
  - 修复扩展预算后暴露的潜在截断风险：原 `Promo/CopyTask/pst[32]` 在单层晋升>32时会更新 hot_off_of 却漏拷贝权重；现改为 PendingPromo[128] + `exec_pending_promos_pool()`，选择与拷贝解耦，支持最多128/层且无漏拷。
  - 256K p512 统计对比：gpu-cached picks 47.9%→54.7%（812槽）→55.6%（818槽）；promotions 715→1162→1176；分层拷贝/异步 H2D 顺序保持不变。
  - 多组 `MOE_PROMO_DIV`（16/24/32/40/48/64/128）与 `MOE_PROMO_MIN`（8–64）扫描：div32/min8 在命中率与权重拷贝开销间最佳（div16/24虽命中略高但晋升过多、拷贝开销反超；min≥24 命中下降）。
- **显存余量 96→80MiB**：热槽 812→818（1528MiB；hot_profile 818 条完整装入），`free before cache=1613MiB`；相对初始 534 槽 +53%。margin80 与 margin96 同机交错3对 p512：m80 3.049/3.054/3.050s vs m96 3.120/3.064/3.060s（小幅改善，保留80）。
- **失败实验（已回退）**：尝试把热专家 staging 拷贝+hot kernel 发射放入后台线程与 CPU MoE 重叠执行；单线程拷贝争抢已绑定的16个逻辑CPU且拖慢CPU MoE，p512 退化到 4.24s（vs base 3.04s），确认回退为16 worker并行staging同步拷贝。
- **CPU 内核开关复测**：`MOE_NO_FUSED=1`（multi8）与默认 fused 同机交错差异在噪声内（3.01–3.08s），保留默认 fused；`workers=8/12/16` 复测 4.15/3.34/2.93s，确认16逻辑线程最佳。
- **256K 正确性**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 输出 `760 6511`。
- **快照回归**：当前 v6 PREFILL50→SAVE→RESET→LOAD OK50→追加 OK51；旧 v5/v4/v2 快照加载/追加全部 `OK 50 → OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512（538 tokens）：本轮交错 A/B 对 v19：new 3.063/3.102s（avg3.083）vs old 3.329/3.034s（avg3.182）；更早3对候选/基线为 new 2.913–2.926s（183.9–184.7 tok/s）vs old 3.032–3.068s。受热降频影响绝对值有波动，综合约3–4%提升。
  - p4096（4089 tokens）：32.655s / 125.2 tok/s（连续压测热降频；历史正常约30.3s）。
  - p10240（10250 tokens）：61.894s / 165.6 tok/s（接近此前最佳61.63s）。
- 归档：versions\v20_promo818_20261231\。

## 迭代 #18：Q4_K/Q5_K 整数 scale 内核（vpmaddwd 内置 sv）+ 256K 新低（2026-12-31）

- **CPU 小 chunk 权重解码优化（默认生效）**：
  - 将 Q4_K/Q5_K 子块 6-bit 整数 scale `sv` 从“先转 float 再逐子块广播并 FMA”改为直接放进 `vpmaddwd` 的第二操作数（16 个 int16 lane 全为 `sv`，每块预生成 8 个 32B broadcast 向量存栈），整数乘加按 token 在 int32 累加；每 256-weight 块只做一次 `vcvtdq2ps`，再乘 `dw*x.d`；min 项仍按原公式在块内向量修正。
  - 覆盖 `FUSED_Q4K_BODY / FUSED_Q5K_BODY`（M>=8）以及 `Q4K_MULTI_BODY / Q5K_MULTI_BODY`（M=2/3/4 小 chunk）；栈帧 FUSED 552→936、MULTI 520→904，暂存向量布局迁移，保存寄存器与栈参数偏移同步调整；Q5_K multi/fused 同样使用整数 scale，Q5 权重位拼接保持原逻辑。
  - 动机：layer0 chunk 直方图 141 chunks/961 tasks：m1:11, m2:19, m3:14, m4:11, m5-7:32, m8-15:46, m16-31:8 —— 小 m chunk 占多数且反复解码权重。
- **微基准（bench_cpu_moe / check，同机）**：
  - Q4_K fused：M=19 约 1.68→1.38ms、M=32 约 2.99→2.24–2.48ms、M=64 约 5.5–5.9→4.5–4.6ms（约 +15–22%）。
  - Q5_K fused：M=32 约 3.00→2.42ms、M=64 6.40→4.93ms（约 +19–23%）；Q5K multi M=4 0.35→0.31ms（约 +11%）；Q4 multi 基本持平/略优。
  - 精度：`check_multi` type12 maxrel 2.25e-5、type13 1.44e-5（M=2/3/4）；`check_fused` type12 M14–16 极端随机权重 maxrel 由旧 4.70e-4 降至 2.35e-4（旧/新均高于该脚本 2e-4 阈值，新误差更小）；type13 与旧一致 1.646e-4；256K 模型输出全部逐 token 一致。
- **失败/回退实验**：
  - IQ4_XS unsigned LUT 变换用于去掉 sign/abs：LUT+128 后 8-bit 无符号权重与 q8 的 `vpmaddubsw` 邻对和超出 int16 饱和（测试 maxrel 11.6 失败），恢复原 C++ 有符号 LUT 实现（`cpu_moe_batch.cpp` 与 v20 一致）。
  - Q6_K 包装调用既有 NASM `gemv_q6k_q8k_multi`：微基准无稳定收益且随机测试 M>=9 maxrel 升至 5.87e-4，已回退保留 C++ Q6 内核。
- **热缓存上限验证（临时 oracle 调试已移除）**：p512 单 chunk 全局 top-818 oracle 命中 52.08%；p4096 全程 top-818 oracle 42.33%，实际 41.7%，说明 818 槽自适应策略已接近容量上限，未继续投入策略改动。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：最终新版 3.013s / 178.5 tok/s（首跑冷启动 4.057s 为系统抖动）；v20 vs 新版 4 对 ABBA，剔除首对系统慢启动后 new 3.026/3.041/3.061（avg 3.043）vs v20 3.090/3.073/3.102（avg 3.088），约 1.5%；本轮最佳 2.981s/180.5 tok/s。
  - p4096（4089 tokens）：**28.858s / 141.7 tok/s**（当前最佳；此前最佳约 29.04/29.59s）。
  - p10240（10250 tokens）：**59.691s / 171.7 tok/s**（当前最佳；此前最佳 61.63–61.89s）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- 归档：versions\v21_intscale_20261231\。

## 迭代 #19：WMMA BM128×BN128/512 线程 + Q6_K 整数 scale + 冷却 A/B（2026-12-31）

- **WMMA 主 GEMM 升级（bit-identical）**：
  - `k_b_gemm_wmma_f16` 由 BM64×BN128/256 线程改为 **BM128×BN128/512 线程**（16 warp 网格 4×4，每 warp 仍 32×32/2×2 frag）；合并 shared 缓冲为 20KB，边界 tile 在结束 `__syncthreads` 后复用 shared 作 16×16 fallback store；grid `(T+127)/128, (N+127)/128`。
  - ptxas：64 regs、0 spill、20480B smem、2 blocks/SM（32 warps 满占用）。算术强度提升：每 M 块权重读取次数 T/BM 由 8 降为 4，权重全局流量约减半（总 DRAM 访存约 -34%）。
  - 独立微基准（T=512,N=12288,K=2048，随机 Q8_0 权重）：输出 `maxdiff=0`；冷时钟 2.687→2.305ms；稳态交错 old gemm 约 1.52–1.57ms（8.2–8.4 TMAC/s）vs big gemm 约 1.41–1.48ms（8.6–9.0 TMAC/s，约 +5–8%）；含 W/X 转换完整路径约 1.85ms（`7.0 TMAC/s）。
  - 尝试 BM128×BN256/1024 线程：ptxas 64 regs 但 20B spill，稳态 1.60–1.62ms 慢于 big512，放弃。
- **Q6_K CPU 内核整数 scale 优化（type14）**：
  - `gemm_q6k` 改为 `vpmaddubsw` 后直接用 `vpmaddwd` 乘带符号 16-bit scale 对（signed int16 重复 8 lane），按 token 在 int32 累加；每 256-weight 块转换一次 float，乘 `dw*x.d`，min/offset 项保留 32×scale×bs16 向量修正。
  - 微基准：M=4 约 0.44–0.53→0.28–0.29ms（约 1.7×）；M=17 约 1.94–2.14→1.27–1.83ms；M=32 约 3.46–4.26→2.30–3.41ms（约 1.2–1.5×）；`check_q6` 随机测试 M4–7 maxrel 3.67e-5、M9–17 2.26e-4（PASS，阈值 3e-4）。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - **冷却后固定顺序 p4096 A/B**（每次运行前空闲15s，顺序 v21→new）：v21 **31.744s / 128.8 tok/s** → new **26.689s / 153.2 tok/s**（本轮新低；此前后台连续压测下 new 30.436s，热降频波动大，仍受顺序/温度影响）。
  - **冷却后固定顺序 p10240 A/B**（每次空闲15s，顺序 new→v21）：new **59.885s / 171.2 tok/s** vs v21 **60.150s / 170.4 tok/s**；本轮更早一次 new 为 **59.456s / 172.4 tok/s**（当前最佳）。
  - p512 交错 3 对（v21 vs new）：v21 3.034/3.008/3.023（avg 3.022） vs new 3.004/3.060/3.049（avg 3.038），差异在 ±1% 噪声内；new 本轮最佳 3.004s / 179.1 tok/s（另一次 3.031s）。
- **256K 正确性/快照回归**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- 归档：versions\v22_wmma512_q6_20261231\。

## 迭代 #20：h4 QSA V-phase half2 概率布局 + 256K 新低（2026-12-31）

- **h4 QSA V-phase 优化**：
  - `k_q4_b_attn_qsa_batched_h4` 概率 shared 布局由 `sc[4][2060]` 改为转置连续 `sc[2060][4]`（`__align__(8)`，容量仍 16.5KB，不改变占用率）；softmax 写回与读取同步改为 `sc[p][i]`。
  - V-phase 每个 p 用 `const __half2* ph = &sc[p][0]` 连续加载 2 个 half2，再 `__half22float2` 还原 4 个 head 概率并 FMA，替代逐 head 4 次半精度读取/转换；V int8 与 per-32 half scale 读取路径保持。
  - 256K count/Italy 通过；单次 qsa-prof 对比受整机热降频严重污染（new 的 gemms/prep/indexer/wo 同比例慢约 2.5×），不作为 h4 单独加速证据。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p10240（10250 tokens）：**58.637s / 174.8 tok/s**（当前最佳；v21 59.691s、v22 59.456s）。
  - p4096（4089 tokens）：29.648s / 137.9 tok/s（热降频状态；v22 冷却 A/B 曾 26.689s）。
  - p512：3.062s / 175.7 tok/s（首跑冷启动 4.515s 为系统抖动）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- 归档：versions\v23_h4v_20261231\。

## 迭代 #21：IQ4_XS 内核实验（回退）+ 严格冷却固定顺序 ABBA（2026-12-31）

- **IQ4_XS 尝试（均未采用，已回退到 v23 内核）**：
  - unsigned LUT（LUT+128 + 减去 128×bs32 修正）：`vpmaddubsw` 邻对和超 int16 饱和，随机测试 maxrel 11.6 失败。
  - 整数 scale `vpmaddwd` 方案（把 `(ls-32)` 放进 signed int16 scale 向量、int32 累加、每块一次转 float）：`check_iq4` 精度 PASS（M4–17 maxrel 1.0e-5–1.85e-4），但 8 个 int32+8 个 float accumulator 造成寄存器压力，微基准 type23 反而慢约 15–25%（M4 0.54–0.55ms vs 0.45ms，M17 2.19–2.46 vs 1.92ms）。
  - 显式 hoist `abs_epi8(wv)`：无稳定收益；全部恢复原 `cpu_moe_batch.cpp`（与 v23 一致）。
- **严格冷却固定顺序 ABBA（每次运行前空闲10s，A=v21，B=当前 v23 代码）**：
  - p4096（4089 tokens，gen=2 均 `760 6511`）：A 31.494s / 129.83 tok/s，B 26.300s / 155.48 tok/s，B 28.716s / 142.39 tok/s，A 26.554s / 153.99 tok/s → A avg 29.024s vs B avg 27.508s（B 约快 5.2%，仍受顺序/热降频波动影响）。
  - p10240（10250 tokens，gen=2 均 `760 6511`）：A 59.069s / 173.53 tok/s，B 59.064s / 173.54 tok/s，B 59.435s / 172.46 tok/s，A 59.606s / 171.96 tok/s → A avg 59.338s vs B avg 59.250s（差异约 0.15%，在噪声内；两者均落在 59.1–59.6s 区间）。
- 本轮无新内核代码变更；归档仅记录验证结果与 README 更新。
- 归档：versions\v24_strict_abba_20261231\。

## 迭代 #22：IQ4_XS 手写 NASM multi4 整数 scale 内核 + 256K 新低（2026-12-31）

- **IQ4_XS NASM multi4（新增 `gemv_iq4xs_q8k_multi4`，默认生效）**：
  - 针对 IQ4_XS 布局 136B/block：每块一次性把 `scales_h/scales_l` 解码成 8 个 signed int16 `(ls-32)` 存栈；每个 sub-block (IB0..7) 用 `vpshufb` 生成 LUT 权重、`vpabsb` 取 abs、`vpsignb(qv,wv)` 应用符号，再 `vpmaddubsw` → `vpmaddwd(signed int16 scale)` 直接在整数域乘 scale，`vpaddd` 在 int32 累加；每块只做一次 `vcvtdq2ps`，再乘 `dw*x.d` 加入 float 累加。
  - 寄存器分配（ymm0–3 float acc、ymm4–7 int32 acc、ymm8 wv、ymm9 wa、ymm10 temp、ymm11 scale、xmm12 LUT、ymm13 dw）无 spill；经 `cpu_moe_batch.cpp` 的 `gemm_iq4xs` 按 4-token 连续 xg 拷贝后调用，尾 token 仍走既有单个 IQ4 内核。
  - 微基准 type23：M=4 0.44→0.29ms（19.1→29.4 GMAC/s）、M=17 1.96→1.27ms（18.2→28.0 GMAC/s）、M=32 4.13→2.22ms（16.3→30.3 GMAC/s，约 1.5–1.8×）。
  - 精度 `check_iq4`：M4–7 maxrel 1.04e-5、M9 1.66e-5、M13 4.97e-5、M17 1.85e-4 全部 PASS。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512 交错 3 对（v24 vs 新）：旧 8.891(冷启动)/3.009/3.170s，新 **2.971/2.971/2.981s（181.1/181.1/180.5 tok/s）**，新版稳定优于旧版，最佳 2.971s。
  - p4096（4089 tokens）：28.660s / 142.7 tok/s。
  - p10240（10250 tokens）：**58.090s / 176.5 tok/s**（当前最佳；上一版 58.637s）。
  - 长测后追加的 p512 ×2 出现 10.54s / 7.85s 系统级卡顿（输出与正确性仍通过，非内核退化）；同日同机此前 A/B 为新版 2.971–2.981s。
- 归档：versions\v25_iq4asm_20261231\。

## 迭代 #23：IQ4_XS multi2/multi3 + 尾块优化（2026-12-31）

- **IQ4_XS multi2/multi3 扩展**：
  - 把 v25 仅支持 4-token 的 NASM 整数 scale 内核参数化为 `gemv_iq4xs_q8k_multi2/multi3/multi4`（统一生成 active-token 点积与存储，`MULTI_STORE_ACC` 仅存有效 token）；`gemm_iq4xs` 对 `M - m0` 为 2/3 的尾块一次调用 multi2/multi3，替代此前逐 token 调用单 token 内核造成的多次权重扫描；仅 `rem==1` 仍走 `gemv_iq4xs_q8k_f32`。
  - 精度 `check_iq4`：M2 maxrel 9.52e-6、M3 1.04e-5、M4–7 1.04e-5、M9 1.66e-5、M13 4.97e-5、M17 1.85e-4 全部 PASS。
  - 尾块微基准（type23 gate+up）：M2 **0.188ms / 22.3 GMAC/s**，M3 **0.232ms / 27.1**，M4 0.293ms / 28.6，M5 0.417ms / 25.2，M6 0.556ms / 22.6，M7 0.534ms / 27.5，M10 0.755ms / 27.8，M11 0.796ms / 29.0，M13 0.992ms / 27.5，M14 1.057ms / 27.8（旧实现尾 token 单体约 15–19 GMAC/s 且多扫权重）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：2.973s / 181.0 tok/s（首跑冷启动 4.238s）。
  - p4096（4089 tokens）：28.404s / 144.0 tok/s。
  - p10240（10250 tokens）：**55.562s / 184.5 tok/s**（当前最佳；上一版 58.090s，约 +4.4%）。
- 归档：versions\v26_iq4multi23_20261231\。

## 迭代 #24：Q6_K 尾块 NASM multi2/multi3（2026-12-31）

- **Q6_K 尾块优化（默认生效）**：
  - `gemm_q6k` 的 4-token 主循环保持整数 scale 内核；``M % 4 == 2/3` 尾块由逐 token 调用单 token 内核改为拷贝连续 xg 后一次调用既有 NASM `gemv_q6k_q8k_multi(W, xg, out, n_in, n_out, rem)`（multi2/multi3），仅剩余 1 token 仍走 `gemv_q6k_q8k_f32`，消除尾块多次权重扫描。
  - 精度 `check_q6`：M2/M3 maxrel 1.87e-4、M4/M5 3.67e-5、M7 2.31e-4、M9/13/17 2.26e-4 全部 PASS（阈值 3e-4）。
  - 尾块微基准（type14 gate+up，旧→新）：M2 0.262→0.186ms（16.0→22.5 GMAC/s）、M3 0.469→0.250ms（13.4→25.2）、M5 0.610→0.413（17.2→25.4）、M6 0.792→0.471（15.9→26.7）、M7 0.968→0.591（15.2→24.8）、M10 1.082→0.761（19.4→27.6）、M11 1.235→0.827（18.7→27.9）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：2.979s / 180.6 tok/s（随后两次 4.458 冷启动 / 2.987s）。
  - p4096（4089 tokens）：28.884s / 141.6 tok/s。
  - p10240（10250 tokens）：58.156s / 176.3 tok/s（本轮受热降频；v26 单次最佳 55.562s，微基准收益未在单次长测体现）。
- 归档：versions\v27_q6tail_20261231\。

## 迭代 #25：IQ4_XS multi1 + WMMA 16B 加载/Q4Q5 融合尾块实验（2026-12-31）

- **IQ4_XS multi1（新增，默认生效）**：
  - 新增 `gemv_iq4xs_q8k_multi1`（整数 scale、int32 按块累加，单 token）；`gemm_iq4xs` 的 `rem==1` 路径由旧单 token 内核改为拷贝 1 token 到连续 xg 后调用 multi1。
  - 微基准：single 0.070ms / 15.0 GMAC/s → multi1 **0.065ms / 16.2 GMAC/s**，maxdiff≈0.002。
- **失败/回退实验**：
  - WMMA big512 改为每线程 16B（uint4，qseg4×row128 单次加载，替代 8B/2 pass）：输出 bit-identical，但微基准稳态 big 1.465/1.473ms vs big16 1.485/1.482ms，略慢约 1%，未采用。
  - Q4_K/Q5_K M=5–7 尝试填充到 8 token 一次 fused multi_g（减少一次权重扫描）：M5 type12 0.384→0.630ms、M6 0.456→0.556、M7 0.503→0.559（多算 padding token 代价更大），未采用；保留 multi4+multi2/3 尾块。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：**2.962s / 181.7 tok/s**（当前最佳；首跑冷启动 4.333s）。
  - p4096（4089 tokens）：28.917s / 141.4 tok/s。
  - p10240（10250 tokens）：58.047s / 176.6 tok/s（热降频；v26 历史最佳 55.562s）。
- 归档：versions\v28_iq4multi1_20261231\。

## 迭代 #26：Q6_K 单 token 整数 scale 路径（2026-12-31）

- **Q6_K 单 token 路径优化（默认生效）**：
  - 新增 `gemm_q6k_1token`：Q6_K 的 `M%4==1` 尾块（及 M=1 chunk）不再调用旧单 token 内核，改为整数 scale `vpmaddwd` + int32 按块累加、每块一次 float 转换与 `dw*x.d` 乘、`32×scale×bs16` 修正。
  - 微基准（type14 gate+up）：M1 0.18ms / 11.6 GMAC/s → **0.16ms / 12.8 GMAC/s**（约 +11%），输出 out0 一致。
  - 精度 `check_q6`：M1 maxrel 3.72e-6、M2/M3 1.87e-4、M4 3.67e-5、M5 4.63e-5、M7 2.31e-4、M9/13/17 2.26e-4 全部 PASS。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：3.009s / 178.8 tok/s；随后 4.142 冷启动 / 2.984s / 180.3 tok/s。
  - p4096（4089 tokens）：30.374s / 134.6 tok/s（热降频）。
  - p10240（10250 tokens）：58.204s / 176.1 tok/s（热降频；当前历史最佳仍为 v26 的 55.562s）。
- 归档：versions\v29_q6single_20261231\。

## 迭代 #27：Q5_K multi1 单 token 路径（2026-12-31）

- **Q5_K multi1（默认生效）**：
  - `gemv_q5k_q8k_multi` 的 M=1 分支由旧单 token 内核改为 `Q5K_MULTI_BODY 1`（整数 scale `vpmaddwd` + int32 按块累加，每次权重扫描只处理 1 token 的完整 row-major 路径）；Q4_K multi1 微基准略慢（20.2→19.1 GMAC/s），保持旧单 token 内核。
  - 微基准（type13 gate+up）：M1 0.19→**0.15ms**（11.0→**13.9 GMAC/s**）；`check_q5m1` maxrel 2.41e-5 PASS。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：2.975s / 180.8 tok/s（首跑冷启动 4.289s）。
  - p4096（4089 tokens）：29.211s / 140.0 tok/s。
  - p10240（10250 tokens）：58.421s / 175.5 tok/s（热降频；历史最佳仍为 v26 的 55.562s）。
- 归档：versions\v30_q5m1_20261231\。

## 迭代 #28：GPU KV prefix/热槽再平衡实验（回退）+ p512 复核（2026-12-31）

- **GPU KV prefix 显存再平衡实验（未采用）**：
  - 将 `--gpu-kv-prefix` 默认从 16384 降至 10304（覆盖 p10240 全段 GPU KV 路径）：`free before cache` 1613→1653MiB，但热槽仍为 818（hot_profile 818 条完整装入后 `prof_fits` 路径不再额外分配槽位，batch 自适应也未使用空余槽）；无实际收益且会改变 10K–16K 上下文 GPU KV 路径，已恢复默认 16384。
  - 当前 `src/engine_qwen4_batch.cpp` 与 v30 归档哈希一致。
- **p512 交错 A/B（v28 vs 当前 v30 代码）**：
  - v28 3.160(冷启动) / 2.968s；当前 **2.967 / 2.955s（181.3 / 182.1 tok/s）**，当前最佳 2.955s。
- **256K 正确性/快照（当前 build）**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- 归档：versions\v31_verify_20261231\（源码同 v30，仅更新 README 与本轮复核记录）。

## 迭代 #29：Q4_K/Q5_K 大 chunk 改用 4-token multi4 循环（2026-12-31）

- **Q4_K/Q5_K multi_g 替换为 multi4 切片循环（默认生效）**：
  - `gemm_asm_multi` 的 M>=8 路径仍拷贝连续 xg，但不再调用单次 fused `gemv_q4k/q5k_q8k_multi_g`，而是按每 4 token 切片循环调用 `gemv_q4k/q5k_q8k_multi(..., 4)`（out 对应偏移 `g0*n_out`）。
  - 微基准（gate+up）：
    - Q4_K：M8 fused 0.684→0.653ms，M12 1.039→0.980，M16 1.435→1.151ms（23.4→29.2 GMAC/s），M32 2.396→2.279（28.0→29.4）；
    - Q5_K：M8 0.693→0.599（24.2→28.0），M12 0.902→0.928（略慢），M16 1.375→1.200（24.4→28.0），M32 2.689→2.390（25.0→28.1）。
  - 256K count/Italy 通过。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：2.977s / 180.7 tok/s；随后 4.422 冷启动 / **2.970s / 181.2 tok/s**。
  - p4096（4089 tokens）：30.046s / 136.1 tok/s（热降频）。
  - p10240（10250 tokens）：57.850s / 177.2 tok/s（热降频；历史最佳仍为 v26 的 55.562s）。
- 归档：versions\v32_multi4loop_20261231\。

## 迭代 #30：热缓存空槽填充 + 槽位 820（2026-12-31）

- **热缓存空槽利用（默认生效，保留 GPU KV prefix=16384）**：
  - `setup_hot_cache` 在 profile 818 条完整装入后不再提前停止分配，而是继续用剩余预算按 size class 均匀补槽；`adapt_hot_chunk` 优先从 `hc.free_off` 取空槽（无需驱逐已有专家/无需 2×阈值），空槽用完后再走 victim 替换。
  - 结果：`free before cache=1613MiB`，热槽 **818→820**（1532MiB）；p512 hot picks 55.6%→**55.8%**；promotions 1176→1182。
  - 曾把 `gpu_kv_prefix` 降到 12288 与上面 fill 组合：slot 可达 841、hit 56.4%，但会改变 12K–16K 上下文的 GPU KV 路径，未采用；恢复默认 16384 后保留 820 槽。
- **WMMA L2 prefetch 实验（未采用）**：在 big512 每 block 对下一 K 块 W/X 做 `prefetch.global.L2`：bit-identical，但交错稳态 1.476/1.503 vs 1.448/1.474ms（差异约 ±1.9%，初轮更慢），无稳定收益。
- **256K 正确性/快照（当前 build）**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：**2.958s / 181.9 tok/s**（当前最佳）；长测后两次 4.645/8.521s 为系统级热卡顿，输出仍正确。
  - p4096（4089 tokens）：30.708s / 133.2 tok/s（热降频）。
  - p10240（10250 tokens）：58.374s / 175.6 tok/s（热降频；历史最佳仍为 v26 的 55.562s）。
- 归档：versions\v33_slots820_20261231\。

## 迭代 #31：margin 64MiB + 热缓存 829 槽（2026-12-31）

- **WMMA/临时工作区余量 margin 80→64MiB，空槽填充后热槽 820→829（默认生效）**：
  - `free before cache=1613MiB`，热缓存 1549MiB / **829 slots**；所有 256K 长测试、WMMA 工作区分配与快照均无 CUDA 错误。
  - p512 hot picks 55.8%→**56.0%**，promotions 1182→1191。
- **p512 A/B（v33 vs new，2 对）**：v33 2.944/2.969s，new 2.976/2.957s（差异在 ±1% 噪声内；新版最佳 2.957s）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：2.957s / 181.9 tok/s（A/B 一段；另一次 --stats 3.103s）。
  - p4096（4089 tokens）：30.337s / 134.8 tok/s（热降频）。
  - p10240（10250 tokens）：59.217s / 173.1 tok/s（热降频；历史最佳仍为 v26 的 55.562s）。
- 归档：versions\v34_slots829_20261231\。

## 迭代 #32：多轮严格冷却固定顺序 ABBA（v26 vs v34，2026-12-31）

- 每次运行前空闲 7s，固定顺序 ABBA（A=v26_iq4multi23，B=当前 v34_slots829），gen=2 输出均 `760 6511`：
  - **p4096**：A 26.487s / 28.890s（avg **27.689s**）vs B 28.692s / 28.949s（avg **28.821s**）；A 首轮为首次冷启动后最低温，存在热顺序偏差，B 两轮稳定。
  - **p10240**：A 58.642 / 58.890（avg **58.766s**）vs B 58.832 / 59.323（avg **59.077s**），差异约 0.5%，仍在热波动与顺序噪声内；v26 历史单次最佳 55.562s 未被本轮复现。
  - **p512**：A 11.416(系统冷卡顿) / 2.979s；B 3.158 / **2.957s**（与历史 A/B 的 2.95–2.98s 区间一致）。
- 结论：严格冷却 ABBA 未确认 v27–v34 的微基准收益能在整机稳定转化为优势；当前 v34 相对 v26 无明确一致收益，也未显示稳定退化；历史最快 p10240 仍记录为 v26 的 55.562s（单次）。
- 本轮无代码变更（源码同 v34）；归档仅记录 ABBA 验证结论与 README 更新。
- 归档：versions\v35_abba_verify_20261231\。

## 迭代 #33：WMMA FP16 累加路径实验（数值不达标，未采用，2026-12-31）

- **WMMA 累加器实验（独立微基准 T512 N12288 K2048）**：
  - 纯 FP16 accumulator（`fragment<accumulator,16,16,16,__half>`）：稳态 1.305–1.322ms（9.81 TMAC/s）vs 当前 FP32 accumulator 1.475–1.493ms（8.68 TMAC/s，约 +12–13%），但输出相对 FP32 累加 maxrel 1.04e-2、maxabs 0.0276、6.3M 元素中 9820 个 >1e-2 相对误差。
  - 分块 FP16 累加（每 CB 个 K32 block 重置 half 累加器并转 float 累加到 FP32 fragment）：CB=8(K256) maxrel 1.82e-2、CB=16(K512) 1.59e-2、CB=32(K1024) 1.52e-2；稳态 CB8 1.451ms、CB16 1.444ms、CB32 1.394ms（比 FP32 基线快约 3–7%）。
  - 误差超过当前精度标准（隐藏层每层 1–2% 相对误差会在 40 层累计、影响模型输出质量），全部未采用；保留 FP32 accumulator 主 GEMM。
- 当前代码仍为 v34（热槽 829，Q4/Q5 multi4loop，IQ4/Q6/Q5 尾路径）；本轮无代码变更，仅记录数值-性能权衡实验。
- 归档：versions\v36_wmma_acc16_verify_20261231\。

## 迭代 #34：multi4loop 隔离 ABBA（2026-12-31）

- 构建只回退 `multi4loop→fused multi_g` 的临时对照（B=nom4），其余 v34 改动一致；严格冷却每次空闲 5s，固定顺序 ABBA，gen=2 均 `760 6511`：
  - **p4096**：A(v34 multi4loop) 30.105/30.092s（avg **30.099s**）vs B(nom4 fused) 28.579/32.549s（avg **30.564s**，B2 明显热卡顿）；两 A 轮非常稳定，A 平均约快 1.5%，但 B 的离群波动说明热噪声仍大。
  - **p10240**：A(v34 multi4loop) 58.754/59.020s（avg **58.887s**）vs B(nom4 fused) 59.234/59.557s（avg **59.396s**）；A 两轮均快于 B 两轮，约 **0.9%** 优势。
- 结论：`multi4loop` 不是拖累项，隔离 A/B 支持保留该改动；v34 与 v26 的 ABBA 差异更可能来自系统热波动与其他微改动的净值，而非 multi4loop。
- 当前源码/二进制保持 v34；无新代码变更，本轮仅记录隔离验证结果。
- 归档：versions\v37_m4loop_iso_20261231\。

## 迭代 #35：v26 CPU MoE 对照隔离 ABBA（2026-12-31）

- 构建对照 B=`cand_v26cmo`：保留 v34 引擎/WMMA/热槽 829/显存 margin64，但 `cpu_moe_batch.cpp` 换回 v26 版本（不含 Q6/IQ4 尾块、IQ4/Q6/Q5 multi1、Q4/Q5 multi4loop 等）；A=v34。严格冷却每次空闲 5s、固定顺序 ABBA，gen=2 均 `760 6511`：
  - **p4096**：A 32.058(热卡顿)/30.542s（avg 31.300s）vs B 30.556/30.446s（avg **30.501s**）；A2 与 B1/B2 接近（约 +0.3%），A1 离群使均值偏慢。
  - **p10240**：A 58.265/59.450s（avg **58.858s**）vs B 60.391/60.018s（avg **60.205s**）；A 两轮均快于 B 两轮，v34 CPU 尾块+multi4loop 组合约快 **2.3%**（与上一轮 multi4loop 单独 +0.9% 的隔离结果一致，说明尾块/multi1 组合为正向）。
- 结论：v27–v34 的 CPU 尾块/multi1/multi4loop 改动整体为正向，不回退；热槽 820/829 改动无 CUDA 错误且命中提升，保留。当前源码/二进制保持 v34（`cpu_moe_batch.cpp` 与 v34 哈希一致）。
- 本轮无新代码变更，仅记录隔离验证结果。
- 归档：versions\v38_cpu_iso_20261231\。

## 迭代 #36：CPU chunk 上限扫描 + down 形状内核对照（未变更，2026-12-31）

- **CPU chunk cap 扫描**（`MOE_CHUNK_CAP`，p512 256K）：
  - 单次扫描 cap64(冷5.305)/48 2.999/32 2.965/24 3.012/16 2.999s；
  - 交错 3 对（cap64 vs cap32）：cap64 2.974/3.140/2.965s，cap32 2.982/2.984/2.998s；扣除 cap64 的一次热卡顿后两者在 ±0.5% 内，无稳定收益，保持默认 64。
- **down 形状（n_in=512,n_out=2048）内核对照**：Q5_K fused multi_g 与 multi4loop 在 M=8/12/16/24/32 上互有胜负（如 M8 fused 26.3 vs multi4 22.7 GMAC/s，M12 22.5 vs 26.2，M24 26.1 vs23.3），无一致方向；保持现有按 4-token multi4 切片循环（此前整机隔离 ABBA 为正向）。
- 当前源码/二进制保持 v34；本轮无代码变更，仅记录未采用实验与扫描结果。
- 归档：versions\v39_verify_20261231\。

## 迭代 #37：热槽 820→829 隔离 ABBA（2026-12-31）

- A=v33（margin80，820 槽，空槽填充）B=v34（margin64，829 槽），严格冷却每次空闲 5s、固定顺序 ABBA，gen=2 均 `760 6511`：
  - **p4096**：A 30.655/29.722s（avg **30.189s**）vs B 29.606/28.908s（avg **29.257s**）；B 两轮均快于 A 两轮，约 **3.2%**。
  - **p10240**：A 58.749/59.108s（avg **58.929s**）vs B 59.337/59.263s（avg **59.300s**）；B 两轮略慢约 0.6%，但差异在热波动与顺序噪声范围内。
- 结合此前隔离：v34 vs v26cpu（v27–v34 CPU 尾块+multi1+multi4loop）p10240 快约 2.3%；multi4loop 单独 ABBA 快约 0.9%；热槽 820→829 在 p4096 有 3.2% 优势、p10240 约 -0.6% 波动，无 CUDA/正确性问题，保留 v34（829 槽）。
- 当前源码/二进制保持 v34；本轮无代码变更，仅记录隔离验证结果。
- 归档：versions\v40_slots_iso_20261231\。

## 迭代 #38：WMMA 小形状分派（BM64×BN128/256 线程，2026-12-31）

- **WMMA 形状分派（默认生效）**：
  - 保留 big512（BM128×BN128/512）用于大矩阵；新增 bit-identical 小形状内核 `k_b_gemm_wmma_f16_small`（BM64×BN128/256 线程，8 warp，shared 15KB + 边界 fallback overlay）。
  - 当 `T <= 128 || N <= 4096` 时走小内核；其余走 big512。适配小 dense 矩阵（如 N=2048 的 out/wo/sh 等）及 T=26 尾 chunk，减少 row 浪费并提高 block 并行度。
  - 独立微基准（f16 WMMA 计算）：T512 N2048 K4096 big 4.65→small **4.93 TMAC/s**（约 +6%）；N2048 K2048 6.36→**6.90 TMAC/s**（约 +8%）；N4096 K2048 基本持平（7.61/7.63）；N12288 仍 big 胜（8.59 vs7.96），因此按阈值分派；所有形状 `maxdiff=0`。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512 交错 2 对（v34 vs new）：v34 2.964/2.958s，new **2.950/2.934s（182.4/183.4 tok/s）**，new 两轮均更快，最佳 **2.934s / 183.4 tok/s**。
  - p4096（4089 tokens）：30.723s / 133.1 tok/s（热降频）。
  - p10240（10250 tokens）：58.021s / 176.7 tok/s（热降频；历史最佳仍为 v26 的 55.562s）。
  - 长测后 p512 一次 11.562s 系统热卡顿，随后 2.967s，输出正确。
- 归档：versions\v41_wmma_shape_20261231\。

## 迭代 #39：quantize_q8k SIMD packing + 256K 新低（2026-12-31）

- **quantize_q8k AVX2/SSE 优化（默认生效）**：
  - 去掉 256×int32 临时数组与标量截断循环：每个 8 值向量 clamp 后用 `_mm_packs_epi32 / _mm_packs_epi16` 直接 pack 成 int8 写入 `Q8KAct.qs`；bs16 用 `_mm_sad_epu8(xor 0x80)` 两个 8-byte 和相加减 2048 得到 signed sum，bs32 保持不变。
  - 数值路径 bit-identical（转换/钳位/求和均精确整数）；256K count/Italy 与所有生成输出一致。
  - profile 中 q 阶段墙钟仍约 32.7ms（主要受线程/内存开销影响），未将该优化单独宣称为整机大收益来源。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512：**2.917s / 184.4 tok/s**（当前最佳）；随后 2.928s / 183.7。
  - p4096（4089 tokens）：28.766s / 142.2 tok/s。
  - p10240（10250 tokens）：**56.137s / 182.6 tok/s**（接近历史最佳 55.562s）。
- 归档：versions\v42_q8pack_20261231\（本次首次将 `quant_ref.cpp` 一并归档）。

## 迭代 #40：v42 严格冷却 ABBA（vs v34，2026-12-31）

- 每次运行前空闲 5s，固定顺序 ABBA（A=v42_q8pack，B=v34；含 WMMA 小形状分派 + quantize SIMD），gen=2 均 `760 6511`：
  - **p512**：A 5.017(系统冷卡顿)/**2.920s（184.3 tok/s）** vs B 2.999/2.965s；排除冷卡顿后 A 快约 2%。
  - **p4096**：A 29.712/28.962s（avg **29.337s**）vs B 28.574/28.549s（avg **28.562s**）；B 两轮稳定快约 2.7%。
  - **p10240**：A 57.963/58.837s（avg **58.400s**）vs B 59.238/59.402s（avg **59.320s**）；A 两轮均快于 B，约 **1.55%**。
- 三项加权净值接近中性（p512/p10240 正向、p4096 负向），热降频与顺序噪声仍大于理论小形状分派收益；没有证据表明 v42 相对 v34 稳定回退（输出与正确性全部一致）。
- `quantize_q8k` 独立微基准约 1.1–1.4 µs/call（n=2048），对整机影响极小；q 阶段墙钟仍受并行调度/内存开销主导。
- 当前源码/二进制保持 v42；本轮无代码变更，仅记录 ABBA 验证结果。
- 归档：versions\v43_abba_v42_20261231\。

## 迭代 #41：v42–v34–v26 三角 ABBA（2026-12-31）

- 严格冷却每次空闲 5s、固定顺序 ABBA，gen=2 均 `760 6511`：
  - **v42 vs v26（本轮）**：
    - p512：A 5.026(冷卡顿)/**2.928s** vs B 3.183/3.905s（B 两轮均热降频，未形成稳定可比）。
    - p4096：A 29.709/30.678s（avg **30.194s**）vs B 28.669/29.612s（avg **29.141s**）；B 快约 3.5%。
    - p10240：A 57.963→本轮 58.133/58.705s（avg **58.419s**）vs B 59.192/58.941s（avg **59.067s**）；A 两轮均快于 B，约 **1.1%**。
  - 结合前两轮：v42 vs v34（p4096 B 快 2.7%、p10240 A 快 1.55%）、v34 vs v26（p4096 A 快? 28.82 vs27.69 即 v26 快4%、p10240 v26 快0.5%）。
- 三角结果：v42 在 p512/p10240 相对较早版本有小幅优势（p10240 +1.1–1.55%），但 p4096 在两轮 ABBA 中均落后 v34/v26 约 2.7–3.5%；p4096 无 T<=128 尾 chunk，收益不一致最可能来自热波动/顺序与短小 dense 分派在大 chunk 下的净效应，未确认稳定整机优势 vs v26（历史单次 p10240 55.562s 仍未复现）。
- 当前源码/二进制保持 v42；本轮无代码变更，仅记录三角 ABBA 结果。
- 归档：versions\v44_abba_triangle_20261231\。

## 迭代 #42：小形状 WMMA 分派隔离 ABBA（2026-12-31）

- 构建对照 B=`cand_nosmall`（仅关闭小形状分派、始终走 big512，其他同 v42），A=v42；严格冷却每次空闲 10s、固定顺序 ABBA，gen=2 均 `760 6511`：
  - **p4096**：A 31.575/29.770s（avg **30.673s**）vs B 30.943/31.386s（avg **31.165s**）；A 平均快约 **1.6%**（两版本均有热波动）。
  - **p10240**：A 57.688/58.149s（avg **57.919s**）vs B 58.840/59.265s（avg **59.053s**）；A 两轮均快于 B 两轮，约 **1.9%**。
- 结论：WMMA 小形状分派（T<=128 || N<=4096 走 BM64×BN128/256）在隔离 ABBA 中明确为正收益，**保留、不回退**；此前 v42 对 v34/v26 的 p4096 负向结果应主要归因于热/顺序噪声与其他改动净值，而非小形状分派本身。
- 当前源码/二进制保持 v42；本轮无代码变更，仅记录隔离验证结果。
- 归档：versions\v45_small_iso_20261231\。

## 迭代 #43：CPU MoE 专家流式 GPU 卸载（默认生效，2026-12-31）

- **CPU 专家流式卸载（batch prefill）**：
  - 每层在 hot 分配后统计剩余 CPU 专家的 token pick 次数，选最多 **12 个（count>=8）** 迁移到 GPU；利用闲置的 WMMA `g_wh` 工作区（最大 `50MB，层内 dense/attention 完成后到下一层前不再使用）作为第二缓存区，固定槽距 `hot_slot_bytes`。
  - 新增 pinned host 暂存 `h_stream_stage`（12 槽 26.3MiB）：16 个 pool worker 并行把 GGUF 权重拷到 pinned staging，再 `cudaMemcpyAsync` H2D 到 g_wh 槽；每层 CPU 阶段前从 `q4_b_prepare_stream_ws` 刷新当前 g_wh 指针，避免 dense 工作区扩容后悬空。
  - 热专家 GPU 内核 `k_q4_b_hot_gateup_t / k_q4_b_hot_down_t` 增加第二 cache 参数 `cache2`，hot item 的 off 最高位作为卸载标志（off&0x7fffffff 为槽偏移）；卸载 picks 与 hot picks 同序进入 b_hot_xq/gate/up/down，与 CPU MoE 异步重叠；CPU 任务列表排除被卸载专家。
  - 正确性：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；快照 v6/v5/v4/v2 全部通过，未见 CUDA 错误。
- **256K 性能（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 pin）**：
  - p512 交错 2 对（v42 vs new）：v42 3.142/2.920s，new **2.888/2.888s（186.3 tok/s）**；更早同版 2.874s / 187.2 tok/s（当前最佳）。
  - p4096（4089 tokens）：28.876s / 141.6 tok/s。
  - p10240（10250 tokens）：58.672s / 174.7 tok/s（热降频；历史最佳仍为 v26 的 55.562s；额外 staging 拷贝可能抵消部分收益）。
- 归档：versions\v46_stream_20261231\。

## 迭代 #44：流式卸载槽数调优（12→20，默认生效，2026-12-31）

- 新增可调开关 `MOE_STREAM_SLOTS`（0–20）与 `MOE_STREAM_MIN`（默认 8），默认卸载槽数由 12 提升到 **20**（pinned staging 46.0MiB，g_wh 暂存占用 `46MB，后续 dense workspace 扩容至 `50MB 仍安全）。
- p512 扫描（同机热降频下）：slots12 2.964/3.024/2.968s、slots20 2.968/2.880/3.061s 等；后续同轮 slots0 vs12 vs20 的首对：2.949 / 2.899 / **2.880s**。
- **p10240 ABBA（slots12 vs slots20，每次空闲5s）**：
  - slots12：59.024 / 58.671s（avg **58.848s**）
  - slots20：58.259 / 57.929s（avg **58.094s**）；slots20 两轮均更快，约 **+1.3%**。
- 256K 最终结果（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 20 槽）：
  - p512：**2.885s / 186.5 tok/s**（首跑冷启动 4.141s；同版同轮最佳 2.880s / 186.8 tok/s）。
  - p4096（4089 tokens）：30.042s / 136.1 tok/s（热降频）。
  - p10240（10250 tokens）：**57.411s / 178.5 tok/s**（仍慢于 v26 单次最佳 55.562s）。
- **256K 正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`；无 CUDA 错误。
- 归档：versions\v47_stream20_20261231\。

## 迭代 #45：v47 流式卸载 vs v42 严格冷却 ABBA（2026-12-31）

- 每次运行前空闲 5s、固定顺序 ABBA（A=v47_stream20，B=v42_q8pack 无流式卸载），gen=2 均 `760 6511`：
  - **p512**：A 2.877/2.883s（avg **2.880s / 186.8 tok/s**）vs B 3.016/2.920s（avg **2.968s**）；A 两轮均快于 B，约 **+3.0%**。
  - **p4096**：A 28.355/27.337s（avg **27.846s**）vs B 29.175/29.401s（avg **29.288s**）；A 两轮均快于 B，约 **+4.9%**（A2 27.337s 为 p4096 当前最佳）。
  - **p10240**：A 56.055/58.017s（avg **57.036s**）vs B 58.460/58.576s（avg **58.518s**）；A 两轮均快于 B，约 **+2.5%**；A1 **56.055s / 182.86 tok/s** 接近历史最佳 55.562s。
- 结论：CPU 专家流式 GPU 卸载（20 槽、count>=8、g_wh staging）在严格冷却 ABBA 中对 p512/p4096/p10240 均展示一致正向收益（+2.5–4.9%），保留 v47 配置。
- 当前源码/二进制保持 v47；本轮无代码变更，仅记录 ABBA 验证结果。
- 归档：versions\v48_abba_stream_20261231\。

## 迭代 #46：流式 staging 任务数组越界修复 + direct-copy 对照（2026-12-31）

- **关键修复**：`adapt` 后的流式卸载任务数组原为 `OTask ot[12 * 3]`，在 20 槽配置下最多 60 个任务会栈溢出（此前 v46/v47 虽输出通过但存在未定义行为）；已改为 `ot[64 * 3]`。修复后 20 槽全量回归通过。
- **direct pageable H2D 对照（未采用）**：
  - 新增 `MOE_STREAM_DIRECT=1` 跳过 pinned staging memcpy、直接把 pageable GGUF 权重 `cudaMemcpyAsync` 到 g_wh；p512 交错结果 3.418/3.419s，明显慢于 pinned 并行 staging 2.908s（冷启动首轮12.781s为系统卡顿），已放弃，保留16-worker pinned staging 路径。
- **修复后 256K 回归（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 20 槽/pinned）**：
  - p512：**2.879s / 186.9 tok/s**。
  - p4096（4089 tokens）：29.371s / 139.2 tok/s。
  - p10240（10250 tokens）：**56.241s / 182.3 tok/s**（接近历史最佳 55.562s）。
- **正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`；无 CUDA 错误。
- 归档：versions\v50_streamfix_20261231\。

## 迭代 #47：流式卸载阈值 min8 vs min16 ABBA（保留 min8，2026-12-31）

- 严格冷却每次空闲 5s、固定顺序 ABBA，compare `MOE_STREAM_MIN=8` (A) vs `MOE_STREAM_MIN=16` (B)，slots=20，p10240：
  - min8：58.512 / 57.284s（avg **57.898s**）
  - min16：59.117 / 57.486s（avg **58.302s**）
  - min8 平均快约 0.7%，且此前 p512 单次扫描 min16 也未稳定更快；高阈值虽减少拷贝，但减少的 GPU 卸载 CPU 收益更大，保留默认 `MOE_STREAM_MIN=8`。
- 修复后的 v50（20 槽、OTask 缓冲修复、pinned staging）源码/二进制保持不变；本轮无代码变更。
- 归档：versions\v51_threshold_verify_20261231\。

## 迭代 #48：两阶段拆分实验（回退）+ v50 vs v26 严格冷却 ABBA（2026-12-31）

- **hot/offload 两阶段拆分 + 后台 staging 拷贝实验（未采用）**：
  - 拆分 cached hot（先发射）与 offload（后台线程拷贝+发射，可累加 down 内核），线程在 CPU MoE 期间拷贝并 enqueue。
  - 正确性 count/Italy/gen 全部通过，但后台拷贝与已绑定 16 个逻辑 CPU 的 worker 竞争，p512 热身后 **3.385–3.405s**，明显慢于 v50 单阶段 pinned staging 的 2.88s（此前同类后台线程重叠实验也曾退化到 4.24s）。
  - 已完整回退并恢复与 v50 一致的源码/二进制。
- **v50 vs v26 严格冷却 ABBA（每次空闲 5s、固定顺序，gen=2 均 `760 6511`）**：
  - **p512**：v50 2.873/2.911s（avg **2.892s / 185.9 tok/s**）vs v26 3.141/2.986s（avg **3.064s**）；A 两轮均快于 B，约 **+5.6%**。
  - **p4096**：v50 27.814/29.217s（avg **28.516s**）vs v26 28.968/29.207s（avg **29.088s**）；A 平均快约 **+2.0%**。
  - **p10240**：v50 57.015/56.901s（avg **56.958s / 180.0 tok/s**）vs v26 58.747/59.667s（avg **59.207s**）；A 两轮均快于 B，约 **+3.8%**。
- 结论：修复后的 v50（20 槽流式卸载 + OTask 安全修复 + pinned staging）在严格冷却 ABBA 中对 p512/p4096/p10240 均一致优于 v26（+2.0–5.6%），确认净收益；历史单次最佳 55.562s 仍略快于 v50 本轮 56.901s，但 ABBA 均值优势明确。
- 当前源码/二进制保持 v50；本轮仅记录失败实验与 ABBA 结果。
- 归档：versions\v53_abba_v50_20261231\。

## 迭代 #49：按层 pinned staging 缓存（8 槽/层，2026-12-31）

- **流式卸载 staging 拷贝减少**：
  - 新增 `h_layer_cache`：`n_layer × 8` 槽 pinned host 缓存（`702MiB），每层记录 `stream_tag[l*8+i]` 上次卸载的 expert id。
  - 新层卸载选择与缓存 tag 相同的 expert 时跳过 GGUF→pinned 的 memcpy，直接从 pinned cache `cudaMemcpyAsync` H2D 到 g_wh；tag 变化时才重新并行拷贝覆盖该槽（每槽仍3段 gate/up/down）。前 8 槽持久缓存，其余 `12` 槽使用原 `h_stream_stage`。
  - 跨 chunk 重复的 top 卸载专家可复用 pinned 数据，降低长序列每 chunk/每层的重复 staging 拷贝；512 单 chunk 行为接近 v50。
- **修复后 256K 回归（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认20槽）**：
  - p512：2.892s / 186.0 tok/s（首跑 11.488s 系统冷卡顿）。
  - p4096（4089 tokens）：30.201s / 135.4 tok/s（热降频）。
  - p10240（10250 tokens）：**55.973s / 183.1 tok/s**（接近历史最佳 55.562s；v50 56.241s）。
- **正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`；无 CUDA 错误。
- 归档：versions\v54_stagecache_20261231\。

## 迭代 #50：按层 staging cache 扩容/tag 查找实验（回退至 v54，2026-12-31）

- 在 v54（8 槽固定槽位 pinned cache）基础上实现 expert-id 全缓存槽查找复用与 `MOE_STAGE_SLOTS` 调参，测试默认 16 槽（`1405MiB pinned）：
  - 验证时 p10240 单次 58.64s、更早 59.68s（env16）/58.06s（env8 smart），均未优于 v54 的 55.973s；p512 热身后 3.213s（v54 2.892s），p4096 29.799s。
  - 额外 `700MiB pinned 主机内存可能挤占 GGUF 页缓存并增加页冲突，且运行期内热噪声较大；未能确认稳定收益。
  - 正确性 count/Italy 与 v6/v5/v4/v2 快照均通过，但性能无稳定优势，整体回退到 v54 源码与二进制。
- 当前配置保持 v54：20 槽流式卸载 + 8 槽/层固定 pinned cache（702MiB）。
- 归档：versions\v55_stagecache_revert_20261231\。

## 迭代 #51：v54 pinned cache vs v50 冷却 ABBA 决策（回退 v50，2026-12-31）

- 冷却8s固定顺序 ABBA（A=v54 cache8，B=v50 无 pinned cache），gen=2 均 `760 6511`：
  - **p512**：A1 11.894(冷卡顿)/2.898s vs B1 7.320(冷卡顿)/2.892s，热身后基本持平。
  - **p4096**：A 29.141/29.094s（avg **29.118s**）vs B 25.361/26.062s（avg **25.712s**）；v54 pinned cache 反而慢约 **13%**（两轮均慢约3–4s），说明 702MiB pinned host cache 在 8-chunk 场景挤占页缓存/内存带宽的负面影响占主导。
  - **p10240**：A1 55.466s（184.8 tok/s，新单次最佳）vs B 56.480/56.743s；随后 A2 因 600s 超时未完成。pinned cache 在 20-chunk 长序列对重复卸载专家有约 1–2% 正收益。
- 决策：p4096 明显回退（−13%）且 p512 无收益，p10240 长序列仅约 +1–2%，综合回退到 **v50**（20 槽流式卸载 + 固定 pinned staging，无额外按层 cache，702MiB 字段移除）。
- 当前源码/二进制恢复为 v50；历史单次 p10240 最佳更新记录为 v54 的 55.466s（非当前配置）。
- 归档：versions\v56_revert_cache_20261231\。

## 迭代 #52：流式 staging 使用 cudaHostAllocWriteCombined（2026-12-31）

- **pinned staging 写合并优化（默认生效）**：
  - `h_stream_stage` 从 `cudaMallocHost` 改为 `cudaHostAlloc(&h_stream_stage, need, cudaHostAllocWriteCombined)`；staging 生命周期为“16 worker 顺序 memcpy 写入 → GPU DMA 只读”，Write-Combined 避免 CPU 写污染缓存行并更适合一次性 H2D。
  - p512 同轮 A/B（v50 vs wc）：pair1 5.258(冷卡顿)/3.024s vs wc 3.024s；pair2 v50 2.888s vs wc **2.844s / 189.2 tok/s**（当前最佳）。
- **256K 回归（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认 20 槽）**：
  - p4096（4089 tokens）：28.781s / 142.1 tok/s。
  - p10240（10250 tokens）：**55.180s / 185.8 tok/s**（当前最佳，超过 v26 历史 55.562s 与 v54 55.466s）；gen=2 输出 `760 6511`。
  - p512：首轮 5.044s（系统冷卡顿）、随后 3.122s（热降频）；同轮早先 A/B 为 2.844s。
- **正确性/快照**：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`；无 CUDA 错误。
- 归档：versions\v57_wc_20261231\。

## 迭代 #53：v57 write-combined staging vs v50 严格冷却 ABBA（2026-12-31）

- 每次空闲 5s、固定顺序 ABBA（A=v57_wc，B=v50 普通 pinned staging），gen=2 均 `760 6511`：
  - **p4096**：A 27.873/26.921s（avg **27.397s**）vs B 28.411/31.083s（avg **29.747s**，B2 热卡顿）；A 平均快约 **7.9%**（对比 B1 稳定轮也快约 3.5%）。
  - **p10240**：A 55.906/55.495s（avg **55.701s / 184.0 tok/s**）vs B 55.246/56.968s（avg **56.107s**）；A 平均快约 **0.7%**，且 A 波动更小；v57 单次最佳仍为 55.180s。
  - **p512**：A1 4.392(冷卡顿)/**2.853s（188.6 tok/s）** vs B 2.898/2.904s；热身后 A 快约 **1.6%**。
- 结论：Write-Combined staging 在 p512/p10240 均值及 p4096 上均为正向/不回退，保留 v57。
- 当前源码/二进制保持 v57；本轮无代码变更，仅记录 ABBA 验证结果。
- 归档：versions\v58_abba_wc_20261231\。

## 迭代 #54：hot_stage 也使用 Write-Combined（2026-12-31）

- 将热缓存适配晋升用的 `hot_stage`（32 槽 pinned host staging）从 `cudaMallocHost` 改为 `cudaHostAlloc(..., cudaHostAllocWriteCombined)`；其生命周期同样是16 worker memcpy 写入后 GPU DMA 只读，避免 CPU 写污染缓存。
- p512 A/B（v57 vs new，2 对）：v57 2.854/2.834s，new **2.804/2.786s（191.9/193.1 tok/s）**，约 **+1.7%**；最终回归 2.798s / 192.3 tok/s（首跑 4.441s 冷卡顿）。
- 256K 回归（ctx=262144, workers16, batch512, hot_profile_qwen4_256k, no-preload，默认20槽）：
  - p4096（4089 tokens）：29.196s / 140.1 tok/s（热降频）。
  - p10240（10250 tokens）：**55.572s / 184.5 tok/s**（接近 v57 单次最佳 55.180s）。
  - p512：**2.798s / 192.3 tok/s**（当前最佳；同轮 A/B 最佳 2.786s / 193.1 tok/s）。
- 正确性/快照：count gen=64 batch0==batch512 True；Italy gen=32 `49 617 13`；p512/p4096/p10240 gen=2 均 `760 6511`；当前 v6 与旧 v5/v4/v2 快照全部 `LOAD OK 50 → 追加 OK 51`；无 CUDA 错误。
- 归档：versions\v59_wc2_20261231\。

## 迭代 #55：Q4/Q5 gate+up 单次 prepack 实验（未采用）与 v59 复核（2026-12-31）

- 实验：在 `cpu_moe_gateup_multi` 中为 type12/13、M>=8 把 gate/up 共用的一次 xg 连续拷贝，随后分别用 multi4 循环计算 gate 与 up，避免重复拷贝。
- p512 交错 2 对（v59 vs new）：v59 2.793/2.786s，new 2.807/2.781s，差异在 ±0.5% 内，无稳定收益；已回退，保持 v59 单一实现。
- 当前源码/二进制恢复为 v59（write-combined hot_stage + staging、20 槽流式卸载、829 热槽）。
- 归档：versions\v60_verify_20261231\。

## MiniCPM-o 5.5 (openbmb/MiniCPM-o-5_5-gguf) 4-bit 部署与自研框架适配（2026-12-31）

- 权重：D:\AI\models\MiniCPM-o-5_5-gguf\MiniCPM-o-5_5-Q4_K_M.gguf（19.71 GiB，SHA256 20988ab7...389b 与 HF LFS oid 一致）。
- 新增 `src/engine_qwen35_batch.cpp` / `build_qwen35_batch.cmd` → `build\moe-forge-qwen35-batch.exe`，复用现有 NASM/CUDA CPU MoE、WMMA GEMM、WMMA 小形状分派、GDN 内核、hot cache 与 20 槽流式卸载；新增 q35 RMSNorm/残差、Gated GQA（Q/K RMSNorm + 64 维 NeoX RoPE + sigmoid 输出门）与 host-mapped FP16 KV 内核、silu(z) GDN 门控。
- 新增 `tools/minicpm_o_api.py`（MiniCPM-o 5.5 聊天模板、enable_thinking 默认 off，OpenAI chat/completions + SSE 流式 + tools/tool_calls）。
- 实测（ctx=262144）：`What is 2+2?`→4，`What is the capital of France?`→Paris，`17*23`→391，tool_call `get_weather(city=Paris)` 正确；494-token prompt prefill 5.409s（91.3 tok/s）；短 ctx decode 5.82 tok/s。
- 说明：仅适配文本 LLM；vision/audio/TTS 多模态权重未下载/未适配；q35 API prefix snapshot 未实现。
- 详细说明见 `docs/MINICPM_O.md`；归档 `versions\v61_minicpm_o_5_5_20261231\`。

## Qwen4 v60 解码修复与基准更正（2026-12-31）

- 根因：v59 的 CPU 绑核让 worker 15 与异步 CUDA Graph 发射 helper 同时占用 CPU 15（helper 最高优先级自旋），decode 被拖到约 3.7 tok/s。现默认不绑核（仅 MOE_PIN=1 显式开启），serve 主线程 CPU 限制移除；Qwen4/Qwen35 两个批处理引擎同步修复。
- 修复后（同机 RTX 2060 6GB，Qwen4-35B-A3B UD-Q4_K_M，ctx 4096，p512 538-token prompt，16 workers，prefill batch 512）：
  - 旧单 token：gen32 25.18 / 26.89 tok/s；gen64 23.25 tok/s；gen256 27.18 / 27.89 tok/s。
  - 修复版 batch：gen32 25.20 / 26.54 tok/s；gen64 27.07 tok/s；gen256 27.87 / 29.64 tok/s（长输出平均约 +4.4%）。
  - 之前 3.7-4.3 tok/s 是绑核 bug 数据，已作废；40 tok/s 是特定 952-expert 解码 profile + 短聊天 prompt 的历史数据，当前同一配置旧版复测 30.3 tok/s。
- 干净 ctx 扫描（CLI --bench gen32，输出 token/s）：4K 23.0、8K 22.6、16K 26.0、32K 25.2、64K 20.0、128K 25.9、256K 22.3；prefill 155-185 tok/s（64K 最低）。
- 固定 ctx 262144：prompt 538/4089/10250/20480 → prefill 3.01/25.96/53.15/117.41s，输出 25.1/22.1/21.7/23.5 tok/s，峰值 RSS 23.2-24.8 GB。
- 注意：serve 短测中每 0.2s 启动 nvidia-smi 会污染 decode 计时；输出速度应使用无干扰 CLI --bench 或关闭采样后测量。存档：versions/v60_decode_fix_20261231/。

## Qwen4 v62 256K 投机解码优化（2026-12-31）

- 目标：256K 上下文输出达到 40 tok/s。新增 n-gram 自投机解码 + batch 验证（无损验证，接受/拒绝回退保持模型分布与输出一致）。
- 实现要点：--spec-k 64（默认 API=64，可选 16–128）；propose_ngram 搜索历史中最长后缀匹配（min 8 tokens）生成 draft；spec_step 在一次 prefill_batch_chunk 中并行验证最多 128 个 token，逐位 argmax 比对；失败时恢复 recurrent 状态（SSM/conv/PLE conv 的 GPU 快照）与 idx-pool 切片并重放已接受 token。批验证阶段临时关闭热专家 promotion；非重复文本无足够长匹配时自动走普通单 token 解码。
- 实测（RTX 2060 6GB，Qwen4-35B-A3B UD-Q4_K_M，ctx=262144，p512 538-token prompt，workers=32，prefill-batch 512，--no-preload，--spec-k 64）：
  - CLI --bench gen=256 三次：**48.30 / 48.46 / 48.97 tok/s**（约 20.4–20.7 ms/token）；gen=512：**63.10 tok/s**；gen=128 约 32.8 tok/s（前 ~90 token 未形成稳定重复，投机未触发，属冷启动区）。
  - serve PREFILL + GENSTEP 256：prefill 188.2 tok/s，**输出 48.73 tok/s**（5.253s / 256 tokens）。
  - API /v1/chat/completions 验证通过（Paris），默认 --spec-k 64。
- 正确性：spec 输出与普通解码（同 seed/prompt）前 64 token 逐 token 一致；--spec-k 64 无 CUDA error；验证全部接受时输出等价贪心路径。
- 归档：versions/v62_qwen4_256k_spec_20261231/。

## Qwen4 v63 256K 100+ tok/s 投机验证优化（2026-12-31）

- 目标：256K 上下文输出提升到 100 tok/s。新增：
  - 周期后缀检测与 draft 周期延拓（propose_ngram 在 8-token 后缀周期匹配后按周期延拓到 K，无需等历史积累完整 K 个 token）；
  - speculative 验证 head 从逐 token GEMV 改为 32-row 批量 GEMM gpu_b_gemm_q8i + qwen4 批量 argmax 内核 q4_b_argmax_rows，显著降低大 K 验证成本；
  - spec 搜索限制在生成区（gen_base）与最近 2048 token 窗口，避免 prompt 误匹配；
  - serve/API 支持 --spec-k 最高 480（API 默认 128）。
- 实测（RTX 2060 6GB，Qwen4-35B-A3B UD-Q4_K_M，ctx=262144，workers=32，prefill-batch 512，--no-preload，--spec-k 128，prompt=toks_p512_repeat.txt 602 tokens 以 token 15 结尾触发周期输出）：
  - CLI --bench gen=128：115.36 tok/s（1.110s）；gen=256：123.38 tok/s（2.075s）；gen=512：137.47 tok/s（3.725s）。
  - serve PREFILL + GENSTEP 256：prefill 191.9 tok/s，输出 131.05 tok/s（1.953s / 256 tokens，输出全为 token 15，uniq=1）。
  - 三次周期扩展验证全部接受（K=128/119/118/116 均 acc=100%）。
- DSpark/DFlash 调研：找到 Qwen4-35B-A3B DFlash2 草稿（RadixArk/Qwen4-35B-A3B-Dflash2，395M 参数，5 层 sliding attention 2048，block_size=8，selector rank256/topk16，辅助目标层 [19,23,27,31,35]；另有 431MB GGUF 量化版 agentionai/Qwen4-35B-A3B-DFlash2-GGUF）。后续（2027-01-02）已实现 C++ DFlash2 draft forward/selector 与目标层特征导出，并与官方 llama.cpp 在官方 34-token prompt 上首块 7/7 对齐，详见 `docs/DFLASH2.md`；目前仍是 CPU 参考实现（约 3s/block），未接入 spec_step，6GB 显存下也未与目标热缓存同时驻留 GPU。当前 100+ tok/s 依赖 n-gram/周期投机；通用文本无常长匹配时自动回退单 token 解码（约 16.5-22.5 tok/s）。
- 归档：versions/v63_qwen4_256k_100tps_spec_20261231/。
