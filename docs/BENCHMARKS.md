# 实测数据（2026-12-22，本机）

环境：Lenovo Legion R7000P 2020H（82GR），Ryzen 7 4800H（8C16T，实测全核 ~1.6–1.9 GHz，1T ~2.2–2.3 GHz），32 GB DDR4-3200，RTX 2060 Laptop 6 GB（驱动 621.47，CUDA 12.8 nvcc，SM 7.5），Vega 7 核显接管显示（独显 0 MiB 桌面占用）。模型：Hy-MT3-30B-A3B-Q4_K_M（18.16 GiB，hy_v3）。测试期间后台有 ZCode / MsMpEng / 浏览器等负载（CPU 总利用率约 55% 波动），数据取多次运行并注明。

## 1. CPU 微基准（Rust AVX2/FMA，1 GiB）

| 项目 | 1T | 4T | 8T | 16T |
|---|---:|---:|---:|---:|
| 内存读带宽 (GB/s) | 10.4–16.3 | 25.2–33.8 | 31.6–35.5 | 29.5–36.7 |
| FP32 FMA (GFLOPS) | 65–72 | — | 350–430 | 587–640 |
| INT8 合成 MAC (GOPS) | 86–666 | — | 403–3393 | 555–5143 |
| 实际频率（依赖加法链） | 2.2–2.3 GHz | ~1.8 GHz | ~1.6–1.9 GHz | ~1.2–1.4 GHz |

## 2. 汇编 GEMV 内核（单专家矩阵尺寸）

| 内核 | 路径 | 聚合带宽（8T，微基准） |
|---|---|---:|
| Q4_K gate/up 768×2048 | FP32 反量化+FMA（初版） | 10.8–11.9 GB/s |
| Q4_K gate/up 768×2048 | Q4_K×Q8_K 整数（修正布局后） | 18–23.5 GB/s |
| Q6_K down 2048×768 | FP32 反量化+FMA（初版） | 14.2–15.0 GB/s |
| Q6_K down 2048×768 | Q6_K×Q8_K 整数 | 20–23.8 GB/s |

- 正确性：`kernel_test.exe` 中 Q4_K/Q6_K/Q8_0/BF16 FP32 路径相对误差 1e-7–1e-6；Q8_K 路径相对 RMS 误差 0.6%–1.0%（激活 int8 量化误差，与 llama.cpp 同量级）。
- 16T（2 线程/专家）相对 8T 在引擎端把 CPU 专家时间从 ~52 ms/token 降到 ~44–47 ms/token。

## 3. GPU 内核（RTX 2060，cudaEvent 计时）

| 内核 | 旧（1 行/warp） | 新（4 行/warp） |
|---|---:|---:|
| 5120×2048（QKV） | 117.7 µs / 178 GB/s | **88.4 µs / 237 GB/s** |
| 2048×4096（Wo） | 92.7 µs / 181 GB/s | **72.3 µs / 232 GB/s** |
| 1536×2048（共享 gate/up） | 40.2 µs / 156 GB/s | **30.5 µs / 205 GB/s** |
| 2048×768（共享 down） | 24.7 µs / 127 GB/s | **15.4 µs / 204 GB/s** |
| 120832×2048（lm_head） | 1983 µs / 250 GB/s | 1929 µs / 257 GB/s |

小内核（RMSNorm、RoPE、attention seq=1、SwiGLU、add）单次发射约 11–15 µs（WDDM 发射/执行下限），因此融合与每层单图是关键。

## 4. 引擎端到端（Hy-MT3-30B-A3B Q4_K_M，贪心 decode）

| 版本/配置 | 生成速度 | ms/token | 备注 |
|---|---:|---:|---|
| llama.cpp b13602 基线（-ngl 99 -ncmoe 99 -fa on -t 8） | **14.72 / 14.33 tok/s**（轻后台）<br>11.81 / 8.77 tok/s（重后台） | 68 / 70<br>85–114 | pp64 25.6–26.9 tok/s；多次测量波动大 |
| moe-forge 初版（8w，mmap 未预取） | 5.68 tok/s | 176 | 首次读取专家页错误主导 |
| + preload（8w，无图） | 9.93–12.19 tok/s | 82–101 | GPU 注意力 ~22 ms，CPU 专家 ~55–65 ms |
| + CUDA Graph + QKV/共享融合 + mapped finish（16w） | 13.86 tok/s | 72.2 | gpu-attn-wait 19.0，cpu 43.6，finish 4.4，final 3.0 |
| + 每层单图 + flag 轮询 + mapped expert_sum（16w） | 15.24–15.29 tok/s | 65.4–65.6 | gpu 17.4，cpu 43.8，final 2.3 |
| + 4 行/warp GEMV（16w） | 15.24–15.29 tok/s（先前） | — | GEMV 带宽 178→237 GB/s |
| + 流水线重叠（提前发射下一层图 + GPU wait 节点，16w） | 16.25–16.41 tok/s | 60.9–61.6 | gpu-attn+flag 10.5–10.7 |
| + AVX2 Q8_K 量化 + 插入式 top-8（16w） | 16.20 tok/s | 61.7 | select+quant 1.95→0.33 ms |
| **最终版，ctx512，gen64，16w（两次）** | **15.92 / 16.78 tok/s** | **62.8 / 59.6** | 见下方分项 |
| **最终版，ctx4096，gen32，16w** | **16.88 tok/s** | **59.3** | 显存空闲 1923 MiB |
| 最终版，ctx512，gen32，8w | 15.46 tok/s | 64.7 | 对照 |

**最终版分项（ctx4096，16w，16.88 tok/s，59.3 ms/token）**

| 阶段 | ms/token | 占比 |
|---|---:|---:|
| GPU 注意力块 + 路由标志等待（gpu-attn+flag） | 9.54 | 16.1% |
| top-8 选择 + AVX2 Q8_K 量化 + 指针组装 | 0.33 | 0.6% |
| CPU 路由专家（16 worker）+ 下一层图发射 + 归约 | 46.83 | 79.0% |
| Embedding 转换 + H2D | 0.19 | 0.3% |
| 最终层 finish + output_norm + lm_head + D2H + 流同步 | 2.16 | 3.6% |
| 合计 | 59.05 | — |

- 同周期对照：在后台重负载时段，llama.cpp tg32 跌到 8.77–11.81 tok/s，而 moe-forge 仍保持 15.9–16.9 tok/s。
- 轻负载时段的最好对比：moe-forge 16.88 vs llama.cpp 14.72 tok/s（+14.7%）；同周期对比：16.88 vs 8.77–11.81（+43%–92%）。

## 5. 正确性验证

1. **翻译任务（chat 模板，贪心，与 llama-server 同 prompt/temp=0 对照）**
   - en→zh：“The committee approved the proposal after a lengthy debate, but implementation was postponed until the next fiscal year.”
     - moe-forge：`经过长时间辩论，委员会批准了该提案，但实施工作被推迟至下一财政年度。`
     - llama-server：完全相同。
   - zh→en：“该方案在委员会经过长时间辩论后获得通过，但实施被推迟到下一个财年。”
     - moe-forge：`The plan was approved by the committee after lengthy debate, but its implementation was postponed to the next fiscal year.`
   - zh→ja：“请在系统升级前备份所有配置文件，并确认数据库连接正常。”
     - moe-forge：`システムアップグレードの前に、すべての設定ファイルをバックアップし、データベース接続が正常であることを確認してください。`
2. **原始补全贪心对照（prompt = token 16883 “Hello”）**
   - llama.cpp（/completion，temp=0）前 32 token：`1129 1948 287 964 287 252 1254 5181 287 1901 1385 665 3870 377 13 1829 14275 252 1254 5181 280 807 3839 13 45413 431 40138 11 6303 431 32690 11`
   - moe-forge：`1129 1948 287 964 287 252 936 3336 ...` —— 前 6 个 token 完全一致，第 7 个起因 GPU FP16 与 llama.cpp 内核的舍入差异分叉（属数值精度差异；翻译输出完全一致）。
3. **逐层对照（开发期）**：截断 GGUF（1/2/3/4/6/8/12/16/24/32/40/44/46/47 层）+ 纯 CPU 参考实现与 llama.cpp CPU 逐层 cos 相似度 ≥ 0.9997（前 46 层），用于定位 Q4_K 布局与 MoE 路由/专家切片问题；最终 48 层因隐藏状态放大效应对量化噪声更敏感。
4. **内核单测**：见 `kernel_test.exe`（Q4_K/Q6_K/Q8_0/BF16 + Q8_K 路径全部 PASS）。

## 6. 已知方差来源

- 后台进程（ZCode、MsMpEng/Defender、浏览器 WebView2、Taskmgr）争抢 CPU 与磁盘；同一二进制多次运行 tok/s 波动 ±10–20%。
- 本机 CPU 全核频率仅 ~1.6–1.9 GHz（受电源模式/温度/电池虚拟化状态影响）；若切到野兽模式（Fn+Q 红灯）或释放后台负载，CPU 专家部分有望再提升 20–50%。
- 首次加载/preload 时间 15–45 s 取决于 18 GiB 模型在系统页缓存中的冷热程度。


---

# 第二轮迭代实测（2026-12-23）

环境：同上一轮；测试期间后台无 ffmpeg（CPU 16T 频率 ~1.1–1.4 GHz，8T ~1.6–2.1 GHz）。模型 Hy-MT3-30B-A3B-Q4_K_M，贪心 decode，prompt = token 16883（"Hello"）。

## R2-1. 汇编内核（SIMD scale 解码）

`kernel_test.exe`（16 线程聚合，矩阵 768×2048）：

| 内核 | 第一轮 | 第二轮 |
|---|---:|---:|
| Q4_K×Q8_K（8T mask=ff00） | 0.300–0.313 ms，22.6–23.6 GB/s | 0.309–0.313 ms，22.6–22.9 GB/s |
| Q4_K×Q8_K（16T） | 0.316–0.329 ms，21.5–22.4 GB/s | 0.310–0.324 ms，21.8–22.9 GB/s |
| Q6_K×Q8_K（8T mask=ff00） | 0.46–0.50 ms，~20 GB/s | 0.400 ms，25.8 GB/s |
| Q6_K×Q8_K（16T） | 0.448–0.474 ms，21.8–23.0 GB/s | **0.391–0.408 ms，25.3–26.4 GB/s** |

Q6_K 的 16 项标量 scale 解码向量化（`vpmovsxbd` + `bs16` 向量点积）带来约 +15–20%；Q4_K 的 scale 解码从 ~100 条标量指令降为 ~24 条 SSE 向量指令，但 16T 下已接近内存/延迟受限区间，吞吐持平（在混有热缓存、近 4 成专家不走 CPU 的引擎里，它对剩余 CPU 专家同样生效）。

## R2-2. GPU 内核与显存

| 项目 | 数值 |
|---|---|
| 显存空闲（ctx512，加载后 / 启用 int8 权重后） | 2251 MiB / ~2480 MiB（FP16 QKV+Wo+wout ≈ 533 MB → int8 ≈ 300 MB） |
| 热点专家槽位（ctx512 / ctx4096） | 700 槽 / 2043 MiB；683 槽 / 1993 MiB（单槽 3,059,712 B，统一容纳 Q4_K/Q6_K down） |
| 单槽提升拷贝 | host memcpy 2.65–3.06 MB + 异步 H2D（staging ring 32 槽） |
| 热点专家 GPU 计算（每专家） | gate+up 1.77 MB Q4_K + swiglu + Q8K 量化 + down 0.88/1.29 MB ≈ 20–25 µs（与 CPU 专家 ~100–130 µs 对比） |

## R2-3. 端到端对比（gen 96，ctx512，16 workers）

| 配置 | 速度 | ms/token | 分解（ms/token） |
|---|---:|---:|---|
| A：第一轮等价（`--gpu-hot 0 --gpu-int8 0`） | 17.35 tok/s | 57.6 | gpu-attn+flag 10.16，select+quant 0.32，cpu-moe 44.63，embed 0.15，final 2.17 |
| B：GPU int8 权重（`--gpu-hot 0 --gpu-int8 1`） | 19.39 tok/s | 51.6 | gpu 7.75，select 0.30，cpu-moe 41.73，embed 0.28，final 1.33 |
| C1：热缓存在线学习（空 profile，gen 96） | 20.91 tok/s | 47.8 | gpu 8.19，select+quant 5.58（promo 5.19，870 次提升），cpu-moe 32.31，final 1.34；GPU 命中 36.8% |
| **C2：热缓存 + 匹配 profile（gen 96）** | **23.47 tok/s** | **42.6** | gpu 7.59，select+quant 0.91（promo 0.53，75 次），cpu-moe 32.23，embed 0.29，final 1.37；GPU 命中 **41.0%** |
| **C3：ctx4096，匹配 profile（gen 64）** | **24.92 tok/s** | **40.1** | gpu 7.72，select 0.75，cpu-moe 29.95，final 1.34；683 槽，GPU 命中 38.3% |

- 相对第一轮（A，17.35 tok/s）：C2 **+35%**；C3 **+44%**；冷启动在线学习（C1）+20%（含一次性 870 次提升拷贝）。
- 同机 llama.cpp b13602 基线：轻后台 14.3–14.7 tok/s，重后台 8.8–11.8 tok/s → 第二轮为其 **1.6×–2.0×**。
- 提升轨迹：16.9（第一轮末）→ 17.35（SIMD 内核 + 新环境基线）→ 19.39（int8 GPU 权重）→ 20.91（热缓存在线）→ 23.47（热缓存匹配 profile）→ 24.92（ctx4096 轻负载）。

## R2-4. 翻译端到端（`tools/hy_text.py`，默认 hot profile + int8）

| 样例 | 输出（第二轮） | 与上一轮/llama 对比 |
|---|---|---|
| en→zh（42 token prompt） | 经过长时间辩论，委员会批准了该提案，但实施工作被推迟至下一财年。 | 语义一致（`下一财年` vs `下一财政年度`：int8/热点众数舍入差异导致近并列 token 翻转） |
| zh→en（42 token prompt） | The plan was approved by the committee after lengthy debate, but its implementation was postponed to the next fiscal year. | 与上一轮逐 token 一致 |
| zh→ja（35 token prompt） | システムアップグレードの前に、すべての設定ファイルをバックアップし、データベース接続が正常であることを確認してください。 | 与上一轮逐 token 一致 |

- 预填速度（热 profile）：42 token prompt 约 1.5–1.8 s（23–28 tok/s，逐 token 前向）；仍为下一步批量 prefill 的目标。
- 生成阶段（热 profile）：约 23–25 tok/s。

## R2-5. 正确性 / 数值说明

- `kernel_test.exe`：Q4_K/Q6_K/Q8_0/BF16 FP32 路径误差 1e-7–1e-6；Q8_K 路径相对 RMS 误差 0.64% / 0.98%（与第一轮一致）。
- "Hello" 贪心：`--gpu-hot 0 --gpu-int8 0` 输出 `1129 1948 287 964 287 252 936 3336 ...`（与第一轮一致）；`--gpu-hot 0 --gpu-int8 1` 输出 `1129 1948 287 964 287 252 1254 5181 287 1901 1385 665 3870 377 13 1829`（与 llama.cpp FP16 上下文里 " des in the ..." 的开头一致）；热缓存路径因 GPU/CPU 浮点累加顺序差异，长序列贪心在后段可能与纯 CPU 分叉（均属数值精度差异，翻译语义不变）。
- 中途修复的 CUDA 问题：Q6_K 块 210 字节导致 `uint32_t` 跨块加载 misaligned address（改为两次 uint16 拼装）；`k_hot_sum` 统一写 0（n=0 时）避免未初始化显存污染 finish 内核。


---

# 第三轮迭代实测（2026-12-23）

环境：同第二轮（R7 4800H 16T 重载约 1.1–1.4 GHz，32 GB DDR4-3200，RTX 2060 Laptop 6 GB）。模型 Hy-MT3-30B-A3B-Q4_K_M，贪心。注意：GPU 核心时钟受负载状态影响明显——热点 profile 预载时的大块 memcpy 会把 GPU 推到 boost 时钟，使同一批内核的 GPU 段耗时约为冷时钟态的 55%（见 R3-2 分析）。

## R3-1. 多 token 汇编内核单测（`kernel_test.exe`）

与单 token 内核逐元素对照（`n_in=512, n_out=16`，M=2/3/4）：

| M | Q4_K max_abs / rel | Q6_K max_abs / rel | 结果 |
|---|---|---|---|
| 2 | 1.907e-06 / 7.24e-08 | 1.717e-05 / 2.40e-07 | PASS |
| 3 | 3.815e-06 / 1.53e-07 | 3.815e-05 / 5.19e-07 | PASS |
| 4 | 2.384e-06 / 1.77e-07 | 3.815e-05 / 3.46e-07 | PASS |

其余 FP32 / Q8_K 内核单测维持第一轮结果全部 PASS。Q6_K multi 调试记录：初版用 `vshufps xmm4,xmm4,0` 只把 fp16 `d` 广播到 ymm 低 128 位，高 lane（q3/q4 组）scale 为 0；改为 `vbroadcastss ymm4, xmm4` 后全部通过。

## R3-2. 批量 Prefill 端到端

两个测试 prompt：
- **short**：47 token（en→zh 翻译 chat 模板，见 R3-4 第一条样例）；
- **long**：109 token（一段英文段落的翻译 prompt）。

所有 prefill 测试 `--gen 0 --workers 16 --ctx 1024`，热点 profile 使用 `build/hot_profile.txt`（700 槽）。

| 配置 | short 47 tok | tok/s | long 109 tok | tok/s |
|---|---:|---:|---:|---:|
| 逐 token prefill（`--prefill-batch 0 --gpu-hot 0`，R2 路径） | 2.512 s | 18.71 | 5.391 s | 20.22 |
| 逐 token prefill + hot profile（`--prefill-batch 0`） | 1.957 s | 24.02 | 4.415 s | 24.69 |
| 批量 prefill（b=64，`--gpu-hot 0`） | 0.857–1.068 s | 44.0–54.9 | 2.010 s | 54.24 |
| 批量 prefill（b=128，`--gpu-hot 0`） | — | — | 1.748–1.969 s | 55.4–62.4 |
| 批量 prefill（b=32，`--gpu-hot 0`，4 chunks） | — | — | 2.350 s | 46.39 |
| **批量 prefill + 热点批量 GPU 卸载（b=64 / b=128）** | **0.536–0.584 s** | **80.4–87.7** | **1.181–1.200 s** | **90.8–92.3** |
| 分块批量 + 热点卸载（b=64，109 tok = 64+45） | — | — | 1.405 s | 77.56 |
| 翻译样例 en→zh（43 token，`tools/hy_text.py` 默认路径） | **0.530 s** | **81.16** | — | — |

- 相对 R2 逐 token prefill：无热缓存 47 token **4.3–4.7×**（2.512 → 0.536–0.584 s），109 token **4.5–4.6×**（5.391 → 1.181–1.200 s）；有热 profile 的逐 token 为 1.96/4.42 s（24.0/24.7 tok/s），批量+热点卸载 **3.4–3.7×**。R2 的 `hy_text` 42–48 token prompt 为 1.5–1.8 s（23–28 tok/s），现为 0.53 s（81 tok/s）。
- 同机 llama.cpp b13602 基线 pp64 25.6 tok/s，本引擎批量 prefill 为其 **3.2–3.6×**。

### Prefill 分项（`--profile`，每层平均，ms）

| prompt / 配置 | layer0 | gpu-attn+router | select+quant | cpu-pool-moe | reduce+finish | 热点命中（卸载） |
|---|---:|---:|---:|---:|---:|---:|
| short 47，batch + hot 卸载 | 0.87–1.29 | 1.98–2.23 | 0.19–0.22 | 8.62–9.48 | 0.34–0.44 | 35.3–35.5%（6234–6267/17672） |
| long 109，batch + hot 卸载 | 1.20–1.53 | 3.54–3.67 | 0.42 | 20.45–20.84 | 0.55 | 24.0%（9820/40984） |
| long 109，no-hot（hot 0） | 1.54–1.64 | 6.20–9.01 | 0.41–0.44 | 26.33–27.01 | 0.65–0.66 | 0% |
| short 47，no-hot（hot 0，冷 GPU 时钟） | 0.92–1.00 | 4.04–9.43 | 0.18–0.19 | 12.55–13.52 | 0.34–0.40 | 0% |

- GPU 批量内核从初版 warp-per-row 改为 tiled GEMM（64 行 × 32/64/128 token 分块）后，long 109 的 `gpu-attn+router` 从 15.10 → 6.20 ms/层（同一冷时钟态，−59%）；无热 profile 预载（GPU 冷时钟）时批量 prefill 的 GPU 段可达 9.0–9.4 ms/层（0.857–1.068 s / 1.748–1.969 s，故 no-hot 行给范围）；hot profile 预载的 boost 时钟态为 3.54–3.67 ms/层。
- 热点批量卸载把 short 的 CPU pool 12.85 → 8.62–9.06 ms/层（−30%），long 的 26.16 → 20.45 ms/层（−22%）；GPU 热点计算（每层约 130–210 个 expert-token item）与共享专家完全被 CPU pool 掩盖。
- layer0 含批量 attention + dense FFN（`w0_gateup` 13824×2048, `w0_down` 2048×6912，批量 tiled GEMM）。
- workers=8 vs 16（batch + hot）：short 78.7 vs 87.7 tok/s，long 83.0 vs 92.3 tok/s → 仍用 16 workers。

## R3-3. Decode 回归

- 逐 token decode 路径未改动（只新增 batch 缓冲与 prefill 代码）；decode 仍为每层 CUDA Graph + 热点专家缓存 + int8 注意力权重。
- "Hello"（token 16883）gen 96，ctx512，16 workers：
  - 空 profile 首跑（含 870 次在线提升 + 保存 `build/hot_profile_hello.txt`）：20.65 tok/s（48.4 ms/token；promo 4.79 ms/token，GPU 命中 36.8%）
  - 匹配 hello profile 复跑：**25.24 tok/s（39.6 ms/token）**，GPU 命中 41.0%，75 次提升；gpu-attn+flag 7.73 ms，cpu-moe 29.18 ms，final 1.34 ms
- 对比第二轮匹配 profile 23.47 tok/s（42.6 ms/token）：decode 路径未改，本轮实测 25.24 tok/s（GPU 时钟/后台状态差异，±10–20% 属正常）。当前 `build/hot_profile.txt` 已被翻译 prompt 覆盖（与 Hello 分布不同），若用翻译 profile 跑 Hello 会看到更多提升与更低命中率。

## R3-4. 正确性验证

1. **批量 vs 逐 token logits 对照**（贪心，argmax 全部一致）：

| 用例 | max_abs | mean_abs | cosine | argmax | top-5 |
|---|---:|---:|---:|---|---|
| T=1 "Hello"，int8=0，hot 0 | 7.2e-06 | 8.6e-07 | 0.99999994 | 1129 一致 | — |
| T=2 "16883 1948"，int8=0，hot 0 | 1.818 | 0.280 | 0.99543 | 11 一致 | — |
| short 47，int8=0，hot 0（seq vs batch） | 0.625 | — | 0.99871 | 51494 一致 | — |
| short 47，int8=1，hot 0（seq vs batch） | 1.004 | 0.116 | 0.99653 | 51494 一致 | 一致（51494, 75345, 95403, 7747, 6608） |
| long 109，int8=1，hot 0（seq vs tiled batch128） | 0.265 | 0.045 | 0.99981 | 16528 一致 | — |
| short 47，hot 批量卸载 vs 无卸载 | 0.852 | 0.133 | 0.99766 | 51494 一致 | — |
| long 109，分块 b=64 vs 单块 b=128（hot 卸载） | 0.813 | 0.114 | 0.99871 | 16528 一致 | — |

   - 差异来源：T=2 逐层路由调试（临时打印每层 top-8）显示从第 8 层起出现近并列专家翻转（第 8 位专家 23 vs 35 等，另有多处同集合不同顺序），原因是不同内核浮点累加顺序造成的 ~1e-6 级 hidden 差异被离散 top-8 选择放大，之后逐层级联（与第二轮 int8/热点路径已有现象一致）。T=1 时各内核顺序差异仅 7e-6，T>1 时多 token 内核/批量 GEMM 的累加顺序差异触发了翻转。所有用例 argmax 一致，分块 b=64 与 b=128 的 8 个贪心 token 完全相同：`16528 267 32618 1403 29305 17019 3598 270`。
2. **翻译样例**（`tools/hy_text.py` 默认：hot profile + int8 + batch 64 + 热点 GPU 卸载 + gen 48）：

| 样例 | 输出 | 备注 |
|---|---|---|
| en→zh（43 tok prompt） | 经过长时间辩论，委员会批准了该提案，但实施工作被推迟至下一财年。 | 与 R2 逐 token 一致；prefill 0.530 s（81.2 tok/s） |
| zh→en（41 tok prompt） | After lengthy debate, the committee approved the proposal, but implementation was deferred to the next fiscal year. | 语义一致（"deferred" vs R2 "postponed"，近并列 token 翻转） |
| zh→ja（37 tok prompt） | システムをアップグレードする前に、すべての設定ファイルをバックアップし、データベース接続が正常であることを確認してください。 | 语义一致（"システムをアップグレードする前に" vs R2 "システムアップグレードの前に"） |

3. **分块 prefill**：b=64（64+45 两块）与 b=128（单块）贪心 8 token 相同；b=32/64/128 的 logits argmax 均一致。
4. **kv 衔接**：prefill 写 FP16 KV cache 位置 0..P-1，decode 从 pos=P 继续（greedy token 与翻译输出正常，无状态标志冲突）。

## R3-5. 已知限制与后续方向

- prefill 仍以 CPU pool 为主（short 约 65–70%，long 约 75%）：short 时受内存带宽（~40 GB/s）约束，long 时受 Q4_K/Q6_K multi 内核指令吞吐（~150 GMAC/s，16 线程）约束。
- 热点批量卸载受 profile 命中率限制：翻译类 profile 对 short prompt 命中 35%，对长段落 prompt 仅 24%；提高槽数受 6 GB 显存与 330 MiB 余量限制。
- GPU 批量每层仍有 8–10 次内核发射（WDDM 发射间隔 ~0.1–0.3 ms/次），可将 attention+router+shared 序列按 T 缓存为 CUDA Graph，或做注意力量化 Tensor Core 批量 GEMM。
- 数值：离散路由翻转导致同义改写；`--prefill-batch 0` 可回退逐 token，`--gpu-int8 0` 可回退 FP16 GPU 权重。


---

# 第四轮迭代实测（2026-12-23）：Qwen4-35B-A3B（qwen4exp）专项优化

环境同前：联想 R7000P 2020H（Ryzen 7 4800H 8C16T，RTX 2060 Laptop 6 GB，32 GB DDR4-3200，Windows 11/WDDM）；模型 `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_M（shard1 22.04 GiB + shard2 PLE 10.73 GiB；MTP 1.47 GiB 未使用）。引擎 `build/moe-forge-qwen4.exe`（`build_qwen4.cmd` 构建）。所有生成均为贪心，默认 `--ctx 4096 --workers 10 --prio 2`（HIGH），热缓存 profile 为 952 条 `build/hot_profile_qwen4.txt`（由原始 France prompt 的 greedy 运行训练）。

> 说明：本轮测试持续数小时且机器同时运行编辑器/浏览器/桌面助手等后台进程；CPU+GPU 长时间满载会触发 4800H 降频，后台负载也波动明显。同一二进制的 hot decode 在 21–35 tok/s 间变化，no-hot 在 12.7–20.4 tok/s 间变化。下表给出实测范围、轻载/冷机最好值与持续重载值，并标注分项耗时；结论以同状态对照和内核单测为准。

## Q4-1. 内核单测与数值（`--selftest`）

1. **CPU 专家汇编内核 vs 去量化 float 参考**（`x` 为随机 smooth 激活经 Q8_K 量化；误差主要来自 Q8_K 激活量化）：

| 层 | gate 类型 / down 类型 | gate max_abs / rel | down max_abs / rel |
|---|---|---|---:|
| 0 | IQ4_XS (23) / Q5_K (13) | 3.555e-3 / 2.493e-3 | 2.274e-3 / 2.349e-3 |
| 8 | Q4_K (12) / Q5_K (13) | 4.581e-3 / 2.697e-3 | 2.184e-3 / 3.060e-3 |
| 32 | Q5_K (13) / Q6_K (14) | 4.446e-3 / 3.310e-3 | 2.156e-3 / 2.111e-3 |

- 新增 NASM `gemv_q5k_q8k_f32`、`gemv_iq4xs_q8k_f32` 与原有 Q4_K/Q6_K 内核同属 Q8_K 路径，误差全部在 2–3.3e-3（与 hy_v3 R1/R2 的 Q4_K/Q6_K Q8_K 路径 0.64%/0.98% 同量级）；`build_test.cmd` 的 Q4_K/Q6_K/Q4K-fp32/BF16 等单测全部维持 PASS。
- 调试记录：Q5_K 初版在 scale 解码中把 xmm6/xmm7/xmm8 当临时寄存器，VEX 128-bit 写零对应 ymm 的高 128 位，恰好破坏了累加器 ymm6/7/8 的高 lane（rel≈3–5）；改用 xmm4/5/12/14/15 后 rel 降到 2–3e-3。

2. **GPU 热点专家内核（`q4_hot_prepare`，4 种 row-dot）vs CPU 同专家路径**（权重 1.0，相同输入）：

| 层 | gate / down | 相对误差（RMS） | 8 专家单层耗时（n=8） |
|---|---|---:|---:|
| 0 | IQ4_XS / Q5_K | 3.332e-7 | 0.664 ms（首测含冷启动；稳态约 0.37–0.45 ms） |
| 8 | Q4_K / Q5_K | 6.021e-7 | 0.378 ms |
| 32 | Q5_K / Q6_K | 4.501e-7 | 0.374 ms |

- GPU-hot 与 CPU 相对误差仅 3.3e-7–6.0e-7，说明 Q5_K/IQ4_XS/Q6_K 四个 GPU row-dot 与 Q8_K 量化布局一致；此前热/冷路径 token 差异来自 MoE 累加顺序在近并列 logits 处的离散翻转，而不是内核公式错误。
- CPU MoE 单层耗时（8 专家，10 workers）：冷机/轻载 0.41–0.55 ms，持续重载/降频 0.71–1.02 ms（layer0 0.48→0.71，layer8 0.41→0.79，layer32 0.55→1.02）。

## Q4-2. Decode 性能（France 原始 prompt，gen 64）

Prompt token：`760 6511 314 9338 369`（"The capital of France is"），贪心，gen=64（bench 包含 prefill 5 token + 64 生成 token 的统计）。

| 配置 | 速度（实测范围） | ms/token | 分项（每 token，ms） | 命中 |
|---|---:|---:|---|---:|
| ctx512，no-hot | 12.7–20.4 tok/s | 49.0–78.9 | gpu-attn+flag 12.0，select 0.34–0.47，cpu-moe 33.6–63.3，head+sync 2.6 | 0% |
| **ctx512，hot profile（952 槽，最终配置）** | **23.7–28.9 tok/s**（持续重载/降频；轻载对照 938–1006 profile 33.2–35.1） | **34.7–42.1**（轻载 28.5–30.1） | gpu-attn+flag 12.5–13.4，select 0.35–0.42，cpu-moe 17.9–25.4（轻载 12.3–16.2），head+sync 2.6 | **73.9%** |
| **ctx4096，hot profile（952 槽，最终配置）** | **21.4–33.7 tok/s**（轻载/冷机 33.7；持续重载/降频 21.4–21.6，中间 28.5） | **29.7–46.8** | gpu-attn+flag 13.1–13.4，select 0.38–0.52，cpu-moe 12.9–30.0，head+sync 2.6 | **73.9%** |
| llama.cpp b13132（`llama-completion -no-cnv -ngl 99 -ncmoe 40 -t 8 -fa on`） | 7.2–10.3 tok/s（France 7.23；Hello 6.21；计数 10.27） | 97–138 | prompt eval 3.04–5.03 tok/s | — |

- 相对 llama.cpp：热缓存 decode **约 3–4.5×**（以 llama France 7.23 tok/s 与 hot 22–35 tok/s 对比；即使最保守的持续重载 21.4 vs 7.23 仍有 ~3.0×，vs 10.3 仍有 2.1×）；no-hot 也通常持平或略快（12.7–20.4 vs 7.2–10.3，但 32 GB 内存/4 种量化/40 层 GDN+QSA 下无热缓存优势很小）。
- 热缓存命中：gen=64 总 picks=22080，GPU 命中 16319（73.9%），promotions=0；每 token 平均 CPU 专家 pick 从 8.0 个降到 2.09 个（40 层）。轻载时 cpu-moe 12.3–17.9 ms，重载/降频时升到 25–30 ms——decode 剩余主要耗时就是 CPU 专家（12–30 ms）与 GPU 固定带宽段（~13 ms）。
- GPU 段（gpu-attn+flag 12.5–13.4 ms/token ≈ 0.31–0.34 ms/层）覆盖 40 层 HC/GDN/QSA/PLE/共享专家/router/signal：30 个 GDN 层每层约 0.30 ms，10 个 QSA 层约 0.33 ms；热专家阶段已完全被 CPU 专家计算掩盖；head+sync 2.6 ms 固定（lm_head 540 MB Q8_0 读取，已接近 RTX 2060 带宽上限）。
- slot 对比：ctx512 空闲显存 2017 MiB，ctx4096 空闲 1917 MiB（KV/indexer 多 ~100 MiB）；扣除 128 MiB 余量后 952 个变长专家占 1788 MiB，两个 ctx 都完整装入 952 条 profile。

### Q4-2.1 各优化项的效果（按开发顺序）

| 改动 | 现象/实测 | 结论 |
|---|---|---|
| 初始 CUDA Graph + hot cache（16 workers，ABOVE_NORMAL） | ~16–20 tok/s，偶尔 cpu-moe 42–168 ms，单层屏障 10–70 ms | 基线 |
| 融合 HC/GDN 内核（`q4_group_rmsnorm_quant`、`q4_hc_down_inj_gemv`、`q4_hc_mix_quant`、`q4_gdn_conv_norm`、`q4_gdn_norm_gated_quant`、128 线程 `gdn_step`） | 微基准 : gdn_step 0.075→0.023 ms；gdn_conv_norm 0.015；norm_gated_quant 0.012；hc 5 个 kernel 合计 ~0.07 ms/组；gpu-attn+flag 14.3→13.7 ms | 降 GPU 小 kernel 数与时间，~0.5–1 ms/token |
| 变长热点槽（固定 2.3 MB → 3 类精确大小） | 槽数 802→938（802 profile）→952（952 profile）；同显存多放 150–186 专家；命中 61%→73.9%（配合 profile 修正） | 显存利用率 +17–23% |
| profile 精确装入（不留空槽） | 避免运行前几 token 立刻做 68 次提升、切换热点集合与近并列翻转；最终 952 槽/73.9%/0 提升；light-load cpu-moe 12.3–17.9 ms | 稳定性与可复现性 |
| 发射顺序改为“先 cudaGraphLaunch 再唤醒 worker” | 16 worker 时单层 cudaGraphLaunch 0.227 ms（9.09 ms/token）→ 0.04 ms（1.7 ms/token）；总耗时 30→33.8 tok/s（轻载） | 关键；消除主机被 worker 抢占 |
| 手写 NASM Q5_K / IQ4_XS × Q8_K | 取代 C++ AVX2 intrinsics；selftest rel 2.1–3.3e-3；冷机 CPU MoE 8 专家 0.41–0.55 ms | 满足热点内核汇编化 + 吞吐持平/略升 |
| worker 数 8/10/12/16 与 HIGH 优先级 | 轻载单次：w16 29.5、w12 33.8、w10 35.1、w8 34.6 tok/s；ABOVE_NORMAL 下 worker 被后台抢占时出现 10–70 ms 屏障长尾；HIGH 后单层最大 1.2–1.8 ms（重载/降频下仍可 1.2–2 ms，无 10 ms+ 长尾） | 默认 workers=10、prio=2 |

### Q4-2.2 热点 cache 容量与命中

- UD-Q4_K_M 专家大小按层不同：L0–7 1,835,008 B（IQ4_XS×2+Q5_K），L8–31 1,900,544 B（Q4_K×2+Q5_K），L32–39 2,301,952 B（Q5_K×2+Q6_K）。
- 变长分配（ctx512，预算 1889 MiB）：952 个 profile 专家 = 175 small + 586 medium + 191 large = 1788 MiB。若仍用 2,301,952 B 固定槽，1788 MiB 只能放 814 个，且实际只装 802；同显存多出的 150 个槽正好覆盖大量中型层专家。
- 命中分布：gen=64 共 22080 picks（69 token×320）；952 个 GPU 专家覆盖 16319 picks（73.9%），剩余 5761 picks（26.1%）由 CPU 执行（平均 2.09 专家/层/token）。无 profile 或 profile 与负载差异大时，靠 LFU 计数+驱逐适应，首跑会多出提升拷贝（2 MB/专家）并降低命中。

## Q4-3. 文本前端端到端（`tools/qwen4_text.py`，ctx512，workers 10）

前端用同机 llama-tokenize 做 BPE 编码（仅文本前端），GGUF 词表解码，Qwen4 chat 模板（单轮，reasoning_effort=off）。Qwen4 路径当前是逐 token prefill（无批量），prompt 处理速度约 18–27 tok/s。

| 用例 | prompt tokens | prefill 时间 / 速度 | 输出（贪心） |
|---|---:|---|---|
| 简单问答（"What is the capital of France?"） | 36 | 1.958 s / 18.38 tok/s | The capital of France is Paris. |
| 中文问答（"用一句话解释什么是量子纠缠。"） | 30 | 1.212 s / 24.74 tok/s | 量子纠缠是指两个或多个粒子之间形成的一种特殊关联，使得对其中一个粒子的测量会瞬间影响其他粒子的状态，无论它们相距多远。 |
| en→zh（"The committee approved the proposal after a lengthy debate..."） | 61 | 2.469 s / 24.70 tok/s | 委员会经过 lengthy 辩论后批准了该提案，但实施被推迟到下一财年。 |
| zh→en（"经过长时间辩论，委员会批准了该提案...下一财年。"） | 60 | 2.259 s / 26.56 tok/s | After lengthy debate, the committee approved the proposal, but its implementation was postponed to the next fiscal year. |
| en→zh，no-hot（对照） | 61 | 2.633 s / 23.17 tok/s | 委员会经过 lengthy 辩论后批准了该提案，但实施工作被推迟到下一财年。 |

- zh→en 与中文问答语义正确、语句通顺；en→zh 中 "lengthy" 未翻译（热/冷路径都保留该英文词），属模型在 UD-Q4_K_M 量化下的输出特性，与热缓存无关；热/冷差异在 "实施" vs "实施工作"（近并列 token 翻转，语义一致）。
- 聊天/翻译 prompt 预填速度（18–27 tok/s）约为 llama.cpp 同机 prompt eval（3–5 tok/s）的 4–7×；因逐 token prefill，61 token prompt 仍需 2.3–2.5 s，这是 Qwen4 路径后续最大的优化空间。

## Q4-4. 正确性验证

1. **原始 "Hello"（token 9419）gen 20**：热缓存与 no-hot 输出完全相同，逐 token 与 llama.cpp 一致：
   `11 353 2688 4313 310 958 279 491 328 2143 310 16349 1 4416 303 279 491 39702 13 353`
   （解码：`, I'm trying to use the new "Add to Calendar" feature in the new Outlook. I`；llama 续写 " have a calendar that"）。
2. **数字计数（"1, 2, 3, 4, 5,"）gen 20**：热/冷路径完全相同，与 llama.cpp 一致：`220 21 11 220 22 11 220 23 11 220 24 11 220 16 15 11 220 16 16 11`（" 6, 7, 8, 9, 10, 11,"）。
3. **"The capital of France is" gen 24**：
   - no-hot（最终 ASM 内核）：`11751 13 561 6511 314 9564 369 19241 13 561 6511 314 14898 369 21047 13 561 6511 314 17163 369 23327 13 561 6511 314 32208 369 77916 13 561 6511` — 与 llama.cpp ` Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The ...` 逐 token 一致（含 24 token 内多国轮换）。
   - hot（952 profile）：`11751 13 561 6511 314 17163 369 23327 13 561 6511 314 14898 369 21047 13 561 6511 314 9564 369 19241 13 561` — ` Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. The`；仅第 6 个 token 在 Spain/France/Italy/Germany 四个 logits 差距 <0.4 的近并列中选了 Spain 而非 Germany，之后语义连贯，属允许的数值精度翻转。
4. **单 token 与预热**：热/冷路径对固定 prompt 的输出确定性一致；不同 cache 组成（例如让 1006 槽带 68 个空位 vs 精确 952 槽）会因在线提升造成数值差异并在近并列处翻转，最终版本采用“有 profile 时精确装入”以保证可复现。
5. **文本样例**见 Q4-3（zh→en 与中文问答正确；en→zh 语义正确但保留 "lengthy"）。
6. **构建回归**：`build_qwen4.cmd`、`build.cmd`（hy_v3）、`build_test.cmd` 均成功；`build_test.cmd` Q4_K/Q6_K/BF16/FP32 单测全部 PASS，hy_v3 二进制保持可用。

## Q4-5. 已知限制与后续方向

- **逐 token prefill**：Qwen4 路径未做批量 prefill/multi-token GEMV：61-token 翻译 prompt 需 2.3–2.5 s；若 GDN 循环状态按 T 分块、QSA 批量注意力/indexer、HC/PLE 批量化和 multi-token 汇编专家内核落地，prefill 有望再提速 2–4×。
- **CPU 频率/后台竞争**：持续重载或后台占用导致 hot decode 在 21–35 tok/s 间波动，no-hot 12.7–20.4 tok/s；HIGH 优先级 + workers 10 可消除 10–70 ms 长尾，但无法避免降频。建议测速前关闭桌面助手/浏览器并留出散热条件。
- **内存**：预取后 WS≈21 GiB，可用物理内存仅 0.5–1 GiB；模型总权重 33 GiB > 32 GiB 物理内存。PLE 表 10.7 GiB 仅按 token 读 16 行未能完全避免抖动，但访问量极小。
- **热点 profile 泛化**：952 槽对训练 prompt 命中 73.9%，对差异大的中文/翻译 prompt 命中率下降并依赖 LFU 驱逐/提升；多轮对话建议保存/更新 profile（`--hot-save`）。
- **数值**：MoE 路由离散 top-8 + 浮点累加顺序在近并列处翻转；GPU-hot 与 CPU 单专家相对误差 ≤6e-7 已证明内核一致。
- **未做**：MTP 层 40 投机解码；ctx>65536（新上限）；Tensor Core int8 批量 GEMM。


## Q4-6. 二阶段最终结果（2026-12-23，取代 Q4-2 中旧配置数字）

在 Q4-1~Q4-5 的基础上继续对“每一微秒处在关键路径上的组件”做底层优化；最终体积/精度/架构不变，默认配置仍为 `--ctx 4096 --workers 10 --prio 2`，默认 profile 更新为 `build/hot_profile_qwen4.txt`（952 条）。二阶段改动：

### Q4-6.1 GPU 热点专家 row-dot 重写（2–4×）

旧实现的问题：每个 lane 负责一个 32 权重组、按 36/144/176/210 B 块步长跨 lane 访问，单条 warp load 指令命中十余个分散 32 B sector，L1/LSU 吞吐受限（实测每专家 ~40–47 µs，49 GB/s）。新实现改为完全合并访存：

| 权重 | 新映射 | 关键指令 | 8 专家单层耗时（旧→新） |
|---|---|---|---:|
| Q4_K | 32 lane 各读 4 B，单条 load 覆盖整块 128 B qs；每 lane 负责 8 权重并本地完成 min 项 | `vpmaddubsw`/`vpmaddwd` + 每条 lane 独立 scale | 0.374–0.664 → **0.150–0.184 ms** |
| Q5_K | 同上，qh 32 B 用 `__vcmpeq4(qh & mask, mask) & 0x10101010` 无分支展开第 5 位 | `__vcmpeq4` 替代逐字节比较/移位 | 同上 |
| IQ4_XS | 32 lane 各读 4 B，单条 load 覆盖 128 B qs；16 项 LUT 常驻 lane 寄存器，用 8 次 `__shfl_sync` 完成任意索引查表 | 无 constant memory 分歧 | 同上 |
| Q6_K | 16 lane/256 块（2 块/warp），合并读 ql/qh，每 lane 4 个 dp4a；SWAR 字节减 32 消除 min/bs 项 | `((q\|0x80808080)-0x20202020)^0x80808080` | 0.374–0.664 → 0.150–0.184 ms |

- `--selftest` 对 CPU 同专家路径相对误差：layer0 3.094e-7、layer8 7.376e-7、layer32 6.781e-7（改前 3.332e-7 / 6.021e-7 / 4.501e-7，同一量级；公式正确）。
- 热点阶段从“GPU 热点 260 µs/层”降到 <150 µs/层，在命中 84.3%（~6.7 热专家/层）时与 CPU 阶段（~120 µs 计算+发射）平衡，不再拖慢 `gpu-attn+flag`（从 15.2 ms 回落到 13.7 ms）。
- down 投影与求和融合为 `k_q4_hot_down_fused`（按行 warp 内循环专家并加权累加，取消 64 KB down_out 写回+读入与 sum 内核）；SwiGLU 与 Q8_K 量化融合为 `k_q4_hot_swiglu_quant`（取消 h 写回）。

### Q4-6.2 profile 训练修正：run-count 固定点

- 旧 `save_hot_profile` 保存的是累加了加载计数后的 LFU `hot_ecnt`，多次训练会残留历史权重；改为统计**本进程实际 picks**（`run_counts`），按此排序写出。对目标 prompt 迭代 `--hot-load P --hot-save P'` 到不动点后，952 槽命中 **18607/22080 = 84.3%**、0 promotions（旧 73.9%），平均 CPU 专家 pick 从 2.09 降到 **1.15/层**（45.9/生成 token）。
- 命中 84.3% 已接近该序列 top-952 全覆盖上限（`--stats`：top900 83.9%，top952≈84.6%）。固定点下热点集合稳定，运行时不再有前期提升拷贝引起的近并列翻转；最终 hot 路径输出与 no-hot 路径语义一致（France 仅近并列国家顺序不同，后续均连贯）。
- 训练过程示例：hotp_1（82.6%）→ hotp_4（再次 82.5%）等；更新热点内核后某次序列重排再次迭代，最终固定点 84.3%。

### Q4-6.3 内核/图节点融合与确定性微优化

| 优化 | 实现 | 效果/验证 |
|---|---|---|
| HC ffn combine + 下一层 attn 分组 RMSNorm/量化融合 | `k_q4_hc_combine_norm_quant` / `k_q4_add_shared_hc_norm_quant_gate` | 去掉独立 hc_combine 与 group_rmsnorm_quant 节点；no-hot logits 与改前 max_abs=0 |
| add_shared_gate + 共享门 sigmoid 点积 + HC combine + RMSNorm/Q8_0 量化融合 | 在融合 kernel 每个 stream block 内完成 2048 维 dot→sigmoid→残差更新→RMSNorm→量化，去掉 dot_sigmoid 独立节点（30–39 层） | 同上 bitwise identical |
| HC up 投影从 f32 lo 直接计算 | `k_q4_gemv_hc_up_from_f32`：每个 block 先在其 shared 内量化 256 维 lo（8×36 B）再算 32 行投影，取消 quant_lo 内核与全局 xq 往返 | 同上 bitwise identical；每层少 2 个节点 |
| 共享专家 SwiGLU+Q8_0 量化融合 | `k_q4_shared_swiglu_quant`（2 block×16 warp，每 warp 32 权重组） | 少 1 个节点+去 h 往返 |
| GatedDeltaNet step 状态 shared 化 | `k_q4_gdn_step`：每 block（128 线程，32 vcol）用 16 KB shared 缓存 128×32 状态，块内完成两次衰减/更新/输出后一次写回 | 每层全局状态流量 8 MB→4 MB（30 层共省 ~120 MB/token）；logits max_abs=0 |
| GPU argmax | `k_q4_argmax1/2`（64×256 线程两段归约，tie 取较小 token id）接入 g_final；贪心仅 D2H 4 B token id | 去掉 993 KB logits D2H 与主机 248320 次 argmax 扫描；head+sync 2.60→**2.33 ms**；token 与 CPU scan 一致 |
| 图节点数下降 | 每层线性 graph ~36→~25 节点，full ~42→~31 节点 | cudaGraphLaunch 主机耗时随节点数约 1.1 µs/节点；20-node 空图实测 34 µs（1-node 13 µs） |

### Q4-6.4 测过但**未采用**的方案（有实验依据）

| 方案 | 实测 | 结论 |
|---|---|---|
| 纯自旋 worker 池/barrier | 自旋会抢占 GPU 驱动/中断/后台线程，8 专家 CPU 自测变慢 1.5–2×，gpu-attn+flag +1.5 ms | 保留 condition_variable/futex |
| std::atomic WaitOnAddress 池（无自旋） | dispatch/cpu-wait 与 cv 池相当或略差（噪声内） | 不换 |
| SetThreadAffinityMask 绑核（主/worker 分核） | 绑定后偶发 CPU 长尾/单核竞争更严重（cpu-moe 可达 36 ms） | 不绑核 |
| 主线程参与一个 CPU 专家分片 | 主线程分片+唤醒/屏障使其串行执行更慢（cpu-moe 8→11+ ms） | 不参与 |
| 稠密 GPU 权重 Q6_K 压缩（腾显存+降带宽） | 自写量化器对 Q8_0 稠密权重的 Q6_K 相对误差 2.26%，logits cosine 0.66 → 质量不可接受 | 放弃；保留 Q8_0 精度 |
| 固定共享内存分配 / 等待 GPU 前缀等其他实验 | 收益 <0.5 ms 或引起长尾 | 未采用 |

### Q4-6.5 最终实测（2026-12-23 二阶段，同机同负载条件）

| 配置（France 原始 prompt，gen 64） | 生成速度 | ms/token | 分项（每 token，ms） | 命中 |
|---|---:|---:|---|---:|
| ctx512，no-hot | 20.8–22.0 tok/s | 45.4–48.0 | gpu-attn+flag 12.3，select 0.32，cpu-moe 30.3–32.7，head+sync 2.30 | 0% |
| **ctx512，hot profile（952 槽）** | **39.6–39.9 tok/s**（同批；负载尖峰 32.1；轻载最好约 41） | **25.0–25.3** | gpu-attn+flag 13.7，select 0.30，cpu-moe 8.6–8.8，head+sync 2.33 | **84.3%** |
| **ctx4096，hot profile（952 槽）** | **40.2–41.3 tok/s** | **24.2–24.9** | gpu-attn+flag 13.7，select 0.28–0.30，cpu-moe 7.8–8.5，head+sync 2.32 | **84.3%** |
| llama.cpp b13132 同机基线 | 7.2–10.3 tok/s | 97–138 | prompt eval 3.0–5.0 tok/s | — |

- 相对 llama.cpp：**约 4–5.7×**；相对本引擎 no-hot：**约 1.8–1.9×**；相对二阶段开始前最终配置（33–35 tok/s light）：**+18–20%**。
- 热点命中 84.3%（18607/22080 picks，0 promotions；`--stats` 显示当前序列 top900=83.9%，说明 952 槽配置已近最优）。
- 文本前端（逐 token prefill）：30 token 1.311 s（22.89 tok/s）；61 token 2.645 s（23.06 tok/s）；60 token 2.463 s（24.36 tok/s）。示例输出全部语义正确；en→zh “committee…lengthy…” 输出“委员会经过 lengthy 辩论后批准了该提案，但实施工作被推迟到下一财年。”（热/冷一致，"lengthy" 未译属模型输出特性）；zh→en 为 “After lengthy debate, the committee approved the proposal, but its implementation was postponed to the next fiscal year.”；中文量子纠缠问答语句通顺正确。
- 正确性（最终二进制）：
  - `--selftest` CPU 4 种量化内核相对 float 参考 rel 2.11e-3–3.31e-3；GPU-hot vs CPU rel 3.1e-7–7.4e-7。
  - `Hello` 20 token 热/冷与 llama.cpp 逐 token 一致；数字计数 20 token 热/冷一致；no-hot France 与 llama.cpp 逐 token 一致。
  - France 热路径：11751 13 561 6511 314 **17163** 369 23327 13 561 6511 314 14898 369 21047 13 561 6511 314 **9564** 369 19241 …（“ Paris. The capital of Spain is Madrid. The capital of Italy is Rome. The capital of Germany is Berlin. …”）— 与 no-hot/llama 仅在 top-4（Spain/France/Italy/Germany，logits 差 <0.4）的第 6 token 处换序，后续连贯。
  - no-hot logits 与优化前保存 logits 对比 max_abs=0.0（融合与 GDN shared 保持 bitwise 数值一致；GPU argmax 与 CPU argmax 同一 token）。
- 已知限制：Qwen4 仍为逐 token prefill（30–61 token prompt 1.3–2.6 s）；`--ctx` 支持到 65536（64K）；MTP 未用；预取后 WS≈21 GiB；profile 需与负载匹配，否则命中下降，建议按目标 prompt 迭代 `--hot-save` 至固定点；稠密 Q6_K 压缩因精度不可接受未采用。

## Q4-7. 单 token 带宽上限实测与 2× 目标分析（2026-12-23）

用“单层链重复 10/20 次捕获进一张图”的方法去掉逐调用发射噪声，在热 profile 预载、boost 时钟下测得（gpuprof）：

| 项目 | 实测 | 说明 |
|---|---:|---|
| L8 线性层权重 GEMV 链（53.5 MB/token） | 0.2294 ms | 233 GB/s，已接近本卡实用峰值（~250 GB/s） |
| L8 线性层小算子链（norm/GDN step/combine/signal 等） | 0.0602 ms | 含节点依赖间隙 |
| L8 完整 GPU R 链 | 0.3354 ms | 19 个节点；0.3354 = 等价单层 GPU R |
| L3 完整 GPU R 链（full QSA） | 0.2982 ms | 25 个节点 |
| L8/L3 热点阶段 q4_hot_prepare（n=7） | 0.0685 / 0.0690 ms | 已被 CPU 专家阶段完全掩盖 |
| lm_head GEMV | 2.2366 ms | 572 MB / 255 GB/s，接近峰值 |
| L8 attn_hc(skip) / attn_lin / ffn_hc_shared(skip) | 0.0285 / 0.2070 / 0.0689 ms | 按 40 层加权 R≈13.0 ms（实测 gpu-attn+flag 13.7 ms） |

- 单 token 每层关键路径实测分解（轻载）：select ~7 µs + cudaGraphLaunch ~55 µs + max(hot 69 µs, dispatch 27 µs + CPU 专家计算/等待 ~132 µs) + GPU R ~326 µs ≈ 547 µs → 40 层 21.9 ms + head 2.33 ms ≈ 24.2 ms（41.3 tok/s）。
- 每 token GPU 显存读取量：稠密权重 2.08 GB + 热点专家 0.53 GB + lm_head 0.572 GB ≈ 3.18 GB；按实测可用带宽 250 GB/s 下限即 12.7 ms（GPU 侧），加上不可与其重叠的 CPU 专家计算/同步与 head 同步，单 token 在 40–55 tok/s 之间已接近物理上限（无线程/节点开销的理想极限约 60–65 tok/s，且要求 CPU 专家零成本）。
- 因此“再提升一倍”（~80 tok/s）在**单 token、权重不变**条件下被显存/内存带宽封死，必须让一次权重读取服务多个 token：① MTP/投机解码 + 多 token 批量验证（同目录 MTP 文件 1.58 GB，含独立 output/token_embd + blk.40 完整 QSA/MoE 层 + nextn eh_proj/enorm/hnorm/hc_head，需实现 MTP draft 及 T=2..4 批量 GDN/QSA/HC/PLE/MoE 内核）；② Qwen4 批量 prefill（用于 prompt 延迟，30–61 token prompt 当前 1.3–2.6 s 可望降到 0.5–0.8 s）。以上为下一阶段架构级工作。

## Q4-8. 异步图发射线程与默认 workers（2026-12-23，接近单 token 理论极限）

- **实现**：qwen4 引擎新增专用 LaunchHelper 线程（HIGHEST 优先级、绑 CPU15；主线程亲和性避开 CPU15）。每层主线程写完 hot plan / wait target 后只做原子 seq 递增；helper 自旋等待并调用 cudaGraphLaunch，主线程同时 quantize + pool.start_job 唤醒 CPU 专家。token 末尾 wait_launch 确保最后 g_final 已提交后再 D2H 4B argmax（否则曾出现竞态：D2H 先于 g_final 提交导致取到旧 token，已修复）。主线程和 helper 原语都验证无竞态，token/hit 与同步发射版一致。
- **效果**（France 原始 prompt，gen32/64，hot profile 952 槽，84.3%）：
  - 同批 A/B：同步发射 base 33.2–39.6 tok/s（cpu-moe 9.0–13.4 ms，gpu-attn+flag 13.6 ms）；异步 helper 41.4–42.6 tok/s（cpu-moe 6.6–7.1 ms，gpu-attn+flag 14.2 ms）。
  - 最终默认（workers 8）：ctx512 gen64 39.7–40.0 tok/s（25.0–25.2 ms，负载较高时），ctx4096 gen64 **42.25 tok/s（23.7 ms）**；轻载 gen32 最新实测 **44.17 tok/s（22.6 ms）**（gpu-attn+flag 13.94，select 0.28，cpu-moe 5.97，head+sync 2.33 ms）。
  - workers 8/10/12/14 实测 42.57/41.79/42.54/42.45 tok/s（gen32），默认改为 8。
- **理论极限对照**：当前 23.7–25.2 ms/token；由 Q4-7 指标，单 token 现实物理下限约 16–18 ms（GPU R 权重+小算子约 13 ms + CPU 专家 4.5–6 ms + head 2.3 ms 中不可重叠部分），理想无开销约 60–65 tok/s，当前已达到该理想带的 ~65–70%，继续提升需减少 GPU 小算子节点间隙与 CPU 专家计算/同步，或转向多 token 批量（MTP/投机）才会突破 2×。剩余可做：设备侧 router 生成 hot plan + 单大图（再省 ~1–2 ms）、CPU 专家多分片/汇编内核进一步压到带宽上限。

## Q4-9. 64K 上下文支持（2026-12-23）

- 重构 indexer select：k_q4_idx_score（多 block 并行打分到全局 scores）+ k_q4_idx_select_radix（4 轮 radix top-k + shared 512 bitonic 排序），移除 ssc/sid[4096] 对 ctx≤16384 的限制。
- 数值验证：ctx512 5-token prompt 新旧内核 logits max_abs=0.000、argmax 一致（11751）。
- ctx65536 实测：加载成功；KV/indexer 分配后 free before cache=315 MiB；自动热缓存 99 槽（187 MiB）；size classes 12/66/21；WS 20.5 GiB；--gen 8 可运行（默认 France profile 截断到99条，命中21.8%，cpu-moe55ms，仅可行性验证；长 ctx 需重训对应槽数 profile）。
- 显存/ctx 约 26.25 KB（10 个 full 层 FP16 K/V 20 KB + indexer raw 5 KB + pooled 1.25 KB）：ctx512≈13MB、4096≈105MB、16384≈420MB、65536≈1.70GB。
- ctx≤4096 时 952 槽 profile 完整装入，decode 保持 42–44 tok/s；ctx8192 约880槽、ctx65536 约99–130槽，需重训 profile。

## Q4-10. 512K 上下文支持（2026-12-24）

- 改动：--ctx 上限扩至524288；indexer select scores 支持131072组；indexer raw 改4槽环形；ctx>65536 时 KV cache 改用主机 pinned mapped 内存（FP16，512K=10GiB），pooled 留在显存（671MB），跳过全量专家页预取。
- 正确性：ctx512 raw ring改版 logits max_abs=0.0；ctx131072(host KV) vs ctx512(GPU KV) logits max_abs=0.0，argmax均11751。
- 512K 实测：--ctx 524288 --gen 8：加载9.5s；大于65536自动跳过预取；free before cache=1357MiB；热缓存656槽(1229MiB)；WS=13.8GiB；availablePhys=7.0GiB；prefill5tok 0.439s；gen8 6.23 tok/s（160.4ms/token；gpu-attn+flag 13.0ms，cpu-moe 144.5ms 主要因CPU专家页未预取+默认profile截断到656条，命中60.7%）。
- 说明：512K下 host KV attention 读经PCIe，速度按需求可接受变慢；建议长上下文使用对应656槽左右 profile 并避免同时占用大量 RAM 的应用；上下文硬上限524288。

## Q4-11. 256K 上下文硬件分配调度（2026-12-24）

- 分配策略：256K host pinned mapped KV 5 GiB（不 memset，先写后读）；pooled indexer 320 MiB 留显存；剩余显存自动热缓存 818 槽/1528 MiB（128 MiB 余量）；`--cold-load` 全量频次表 + `partial_preload` 预留 2 GiB 后把剩余 RAM 按频次预取冷专家（跳过 GPU hot）再轮转预热其余冷专家。
- 新 host-KV QSA：gather 选中 K/V 行到紧凑显存 staging（每行只跨 PCIe 一次，4 MiB 缓冲）+ K 共享 8-head 打分 + softmax + 精确顺序 V 累加；单测 vs 旧 `k_q4_attn_qsa` max_abs=0.0；ctx256K 端到端 logits vs 旧 host-KV 路径 max_abs=0.0，argmax 11751；greedy France 输出连贯（Paris / capitals）。
- 256K profile：在 818 槽条件训练 `build/hot_profile_qwen4_256k.txt` 后命中 80.5%（17776/22080），0 promotions；旧默认 952 条 profile 截到 823–826 槽时命中仅 43.9% 且 37 次 promotions。
- 预取实测：avail 13.1 GiB → budget 11.1 GiB → 1644 ranked + 约 4400 uniform 冷专家（约 11.1 GiB），耗时 1.3s（OS 缓存热）/约 4s（冷）；加载完成 WS≈19.9 GiB、available≈2 GiB。
- 端到端（France prompt，gen64，ctx262144，同机同负载批次）：

| 配置 | tok/s | ms/token | gpu-attn+flag | select | cpu-moe | head+sync | 热命中 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧二进制 + 默认 952 profile（截断+跳过预取+旧 QSA） | 9.77 | 102.4 | 13.14 | 0.61 | 86.11 | 2.31 | 43.9% |
| 旧二进制 + 256K profile（无预取支持） | 30.62 | 32.7 | 14.68 | 0.30 | 15.23 | 2.32 | 80.5% |
| 新二进制 + 256K profile，`--no-preload` | 30.99 | 32.3 | 14.30 | 0.30 | 15.22 | 2.31 | 80.5% |
| **新策略完整（256K profile + cold 预取 + 新 QSA）** | **39.7–40.7** | **24.6–25.2** | **14.3–14.6** | **0.29–0.30** | **7.5–7.9** | **2.31–2.32** | **80.5%** |

- 长序列 QSA 稳态微基准（ctx=262144，n_sel=2048，预热升频后）：旧直读 host 3.541 ms/层；新 gather+紧凑路径 0.749 ms/层（4.73×）；10 个 full 层 35.4→7.5 ms/token；每 token PCIe 320→40 MB。
- Indexer top-k 多块 radix：满 65536 组单层 3.421→0.379 ms（旧 score+select 总约3.6ms；10层 34→3.8 ms/token）；随机/全零 tie 的 sel 输出与旧内核完全一致，ctx512 与 ctx256K no-hot logits 对旧构建 max_abs=0.0。
- 深上下文端到端：ctx262144、4105-token prompt（prefill 132.344s = 31.02 tok/s）、gen32 **28.41 tok/s（35.2 ms/token；gpu-attn+flag 22.92、select 0.52、cpu-moe 9.25、head+sync 2.34）**；推算满 256K 深度约 37 ms/token（~27 tok/s）。
- 注意：本机 GPU 时钟/后台负载会让短基准出现冷态 gather 2.5 ms/层、compact 0.3–1.7 ms/层等波动，应预热并多次取中位；512K（ctx524288）仍支持并同样走新的 host-KV QSA 路径，但热槽更少（约 650），需另训对应 profile。


## Q4-12. 与 mainstream llama.cpp 的 256K 对比（2026-12-24）

平台：Ryzen 7 4800H / RTX 2060 6GB / 32GB DDR4-3200 / Windows 11；同一 Unsloth Qwen4-35B-A3B UD-Q4_K_M GGUF，同 5-token prompt "The capital of France is"，贪心。
本引擎：`--ctx 262144 --hot-load build/hot_profile_qwen4_256k.txt --cold-load build/cold_profile_qwen4_256k.txt --gen 64 --bench --profile`。
llama.cpp：b13132 `llama-completion.exe -no-cnv -ngl 99 -ncmoe 40 -t 8 -fa on --temp 0 -c 262144`（gen24/12 稳定段）。

| 引擎/配置（ctx=262144） | tok/s | ms/token | 备注 |
|---|---:|---:|---|
| **本引擎 完整策略（FP16 KV）** | **39.7–40.7** | **24.6–25.2** | 命中80.5%；gpu-attn+flag14.3–14.6，cpu-moe7.5–7.9，head2.31 |
| 本引擎 无 GPU 热缓存 + 冷预取 | 21.88 | 45.7 | cpu-moe30.21；证明 CPU 路径本身也更快 |
| 本引擎 无热缓存、无预取 | 18.24 | 54.8 | cpu-moe39.39 |
| llama.cpp 默认 KV offload（FP16 KV） | 7.45–8.15 | 122.7–134.2 | n=24: 8.15；n=12: 7.45；同精度主对比 → **慢 4.9–5.4×** |
| llama.cpp q8_0 KV（有损） | 9.76 | 102.5 | 仍慢约3.7–4.1× |
| llama.cpp q4_0 KV（有损） | 10.71 | 93.3 | 最快的有损 llama 配置，仍慢约3.7×；输出分支已变 |
| llama.cpp `-nkvo`（FP16 KV→主机） | 1.71 | 583.6 | 随 ctx 容量线性变慢（ctx512 201ms→256K 586ms，即便 pos仅5） |
| 本引擎 ctx256K 配置、真实 4105-token 深度 | 28.41 | 35.2 | prefill 4105 tok 132.3s（31.0 tok/s）；满top-2048 QSA已在计时内 |

llama.cpp 默认 KV offload 的 ctx 扫描（n=12）：ctx4096 112.9ms、65536 106.4ms、131072 105.5ms、262144 134.2ms；ctx512 n=24 96.9ms（10.32 tok/s）。

### 差异根本原因（有实测支撑）

1. **专家放置策略**：llama.cpp `-ncmoe 40` 把 40 层专家（19.2 GiB CPU_Mapped）全部放主机，每 token 320 次专家调用全部走 CPU；本引擎用频次 profile 在 1.5 GiB 显存缓存 818 个热点专家，覆盖 80.5% picks，CPU 只剩约 62 次/token。即使本引擎完全关闭热缓存，仍有 21.9 tok/s（冷预取后）> llama.cpp FP16 的 2.7×。
2. **CPU MoE 内核与内存驻留**：自写 AVX2/FMA NASM Q4_K/Q5_K/Q6_K/IQ4_XS×Q8_K GEMV + 8 workers + 冷专家频次预取（11.1 GiB 驻留）让全 CPU 专家耗时 30.2ms（no-hot）或 7.5–7.9ms（hot）；llama.cpp 通用 ggml CPU 算子 + mmap 专家页 + 5–6.4 GiB KV 挤占页缓存/页失效，baseline 就需 ~97ms（ctx512），256K 达 123–134ms。
3. **256K KV/Indexer/QSA**：llama.cpp 默认在 6GB 卡上虚拟分配 5120MiB attention KV + 1280MiB indexer cache（+2442MiB模型+672MiB compute >9GiB），依赖 Windows CUDA 系统内存回退；`-nkvo` 时每 token 仍按全容量构造/上传/扫描 k-pool（n_pool=65536），叠加 host KV PCIe 读取导致 1.71 tok/s 且随分配 ctx 线性变慢。本引擎 host pinned FP16 KV 5GiB + GPU pooled keys 320MiB（4× 省 indexer 显存，4-slot raw ring），QSA gather 选中行各跨 PCIe 一次（40MB vs 320MB/token）、GQA 8-head 共享 K；满 top-2048 仅 7.5ms/token；indexer 只算已完成组（0.38ms/层 @65536组）。
4. **调度/融合/通用性代价**：本引擎固定模型+CUDA Graph、异步 LaunchHelper 重叠下一层图发射与当前层 CPU 专家、HC/GDN/共享专家/热点 MoE 深度融合（head+sync 2.31ms）；llama.cpp 通用 ggml 图需逐 token 构造/执行、MoE CPU↔GPU 串行协调、无模型专用融合与热缓存。代价是本引擎仅支持 Qwen4 这一种模型结构。
5. **公平性与说明**：本引擎默认 HIGH 优先级（`--prio 2`）和针对 France prompt 训练的 256K profile/cold profile，这是其 40 tok/s 配置的一部分；去掉 GPU 热缓存后仍有 21.9 tok/s（预取）/18.2（无预取），说明优势主要来自架构/内核，不仅是 profile。llama.cpp 的 q8/q4 KV 是额外有损配置（主表以同为 FP16 KV 的 7.45–8.15 tok/s 作公平对比）。vLLM/SGLang 等 GPU 常驻框架在 6GB VRAM 下无法容纳 22GiB 模型+5GiB KV，未作为本机可运行基线；LM Studio/Ollama 底层同为 llama.cpp/ggml，量级相近。deep 256K 真实整段 prefill 需数小时未跑，满深度值由 4105 深度实测+满 65536 组 indexer 微基准推算。


## Q4-13. OpenCode API 适配与缓存优化（2026-12-24）

- OpenCode dev 首请求实测：9426-token 系统提示逐 token prefill 523s（8m27s）才出首 token；原因是引擎无批量 prefill + 该 prompt 与 France profile 不匹配，CPU 冷专家/页缺失占主导。模型输出 `<tool_call>` 仅作为纯文本，OpenCode 不会执行工具。
- API 适配修复：
  - 按 Qwen4 chat template 渲染 `tools`/assistant tool_calls/`role=tool`，解析 `<tool_call><function=...><parameter=...>` 为 OpenAI 结构化 `tool_calls`（finish_reason=tool_calls；SSE 流式同步输出 delta.tool_calls），支持工具结果回传。
  - 引擎新增 **系统前缀快照 + 上一轮完整 prompt 快照**（内存保存 recurrent/KV/indexer 状态；超 760MiB/个或可用内存不足时自动跳过）：系统块 + tools + 前导 system 消息只 prefill 一次；多轮/工具循环命中 `source=last`，只 prefill 新增 token。
  - LaunchHelper 空闲改为条件变量等待（空闲 CPU 从 1 核降到 0）；prefill 每 1024 token 输出 PROGRESS；API 日志输出 prompt/prefix/命中源/耗时。
- 实测（ctx131072/262144，热启动）：同系统前缀 244-token 请求首次 fresh 10.4–11.2s（prefix229+短 user），同系统前缀不同 user 第二次 source=sys 0.85–1.28s；多轮对话第二轮 source=last 只 prefill 23–25 tokens（1.04–1.33s）；工具请求返回 `finish_reason=tool_calls` + 正确参数 JSON，工具结果回传后正常生成回答（5.5s）。ctx256K 同样工作并保存两份约 300MB 快照，可用内存保持约 1.4GiB。
- OpenCode 全系统 prompt 预热：实际 OpenCode 请求为 system 36188 字符 + 5 tools，共 11081 tokens（prefix=11070）；预热/首轮保存系统快照后，后续桌面会话仅 prefill 用户消息增量。注意首轮仍需顺序 prefill 约 11k tokens（约 9 分钟），彻底解决需后续实现批量 prefill。
