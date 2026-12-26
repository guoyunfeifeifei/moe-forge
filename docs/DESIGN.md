# moe-forge 设计说明（Hy-MT3-30B-A3B / hy_v3 与 Qwen4-35B-A3B / qwen4exp 专用 MoE 推理引擎）

## 1. 目标与边界

- **唯一目标模型**：`hy_v3` 架构的 Hy-MT3-30B-A3B（GGUF Q4_K_M，18.16 GiB，48 层：第 0 层 dense FFN，1–47 层 MoE，每层 128 个路由专家取 top-8 + 1 个共享专家）。
- **目标硬件**：Ryzen 7 4800H（8C16T，AVX2/FMA，无 AVX-512/VNNI）+ RTX 2060 Laptop 6 GB（SM 7.5）+ 32 GB DDR4-3200 + Windows 11/WDDM。
- **语言**：热点 CPU GEMV 内核为手写 x86-64 汇编（NASM，AVX2+FMA）；GPU 内核为手写 CUDA C++（nvcc -arch=sm_75）；调度/加载为 C++20。无第三方推理库依赖。

## 2. 模型计算图（单 token decode）

每层（l = 0..47）：
```
h = h + Wo · Attn( RoPE( QK-RMSNorm( Wqkv · RMSNorm(h, attn_norm) ) ) )
x = RMSNorm(h, ffn_norm)
l == 0:  h += W0_down · ( SiLU(W0_gate · x) * (W0_up · x) )      (BF16 dense FFN, 6912)
l >= 1:  router = gate_inp · x ; p = sigmoid(router)
         select top-8 by (p + exp_probs_b) ; w_j = p_j / Σp * 2.826
         h += Σ_j w_j · E_j(x) + SharedExpert(x)
```
- Q/K/V 合并为 `wqkv`（5120×2048，行 0–4095 = Q，4096–4607 = K，4608–5119 = V）；QK-RMSNorm 按 128 维 head、RoPE 为 NeoX 半切、GQA 32:4（Q head h 使用 KV head h/8）。
- 共享专家 gate/up 合并为 `sh_gateup`（1536×2048）。
- 所有 GPU 常驻权重在加载时反量化为 FP16（输出/共享/第 0 层 dense 来自 BF16；Q/O 来自 Q6_K；K/V 来自 Q8_0；router 保持 F32），总计约 2.9 GB；KV cache 为 FP16，ctx=4096 时 48 层共 ~0.4 GB。显存占用：ctx512 空闲 2259 MiB，ctx4096 空闲 1923 MiB（6 GB 卡）。

## 3. 内存与数据布局

| 位置 | 内容 | 大小 |
|---|---|---|
| 显存 | 注意力 QKV/O、共享专家、router、norm、lm_head（FP16/F32） | ~2.9 GB |
| 显存 | KV cache（48 层 × K/V × 4 KV head × ctx × 128 × FP16） | ctx512: 24 MB；ctx4096: 192 MB；ctx8192: 384 MB |
| 主机 mmap（页缓存预取） | 47 层 × 128 专家 × (gate Q4_K 884,736 B + up Q4_K 884,736 B + down Q4_K/Q6_K 884,736/1,290,240 B) | ~15.98 GiB |
| 主机 pinned（mapped） | h_expert_sum[2048]、h_x[2048]、h_router[128]、h_flag、h_wait_target、h_cpu_ready | < 20 KB |

- 专家权重直接从 GGUF mmap 读取；启动时 8 线程每 4 KB 触碰一次做 **preload**（把 16 GiB 专家页带入物理内存，约 1.8–11 s，取决于页缓存冷热），避免 decode 时 NVMe 页错误造成 3–10× 抖动。
- 所有跨 CPU/GPU 动态交换都走 **cudaHostAllocMapped 内存**，避免显式 cudaMemcpy 的 host 阻塞与事件复用竞争；GPU 与主机通过单写者标志通信（本机 WDDM 上实测可靠；同一地址 CPU+GPU 并发 RMW 不可靠，故不使用）。

## 4. CPU 专家内核（x86-64 汇编）

文件：`src/kernels.asm`（NASM，Win64 ABI，AVX2+FMA）。

- `gemv_q4k_q8k_f32`：Q4_K 权重 × Q8_K 激活。每 256 权重超块 144 B：
  - 标量解码 8 个 6-bit scale/min（d/dmin 来自 fp16），并预先乘上激活块 scale d_x；min 项用预计算的 32 元素激活和 `bs32` 做 8 次标量 FMA。
  - 权重解包：每 32 B qs 的低 4 位 = 子块 2g（32 个有序 4-bit 值），高 4 位 = 子块 2g+1；用 `vpand` / `vpsrlw` 直接得到两个 32 字节有序向量，无需交织。
  - 点积：`vpmaddubsw`（无符号 4-bit × 有符号 int8）→ `vpmaddwd`（与 1 相加成 int32）→ `vcvtdq2ps` → 乘以 scale → `vfmadd231ps` 累加到 4 个独立累加器，行末水平求和。
- `gemv_q6k_q8k_f32`：Q6_K 权重 × Q8_K 激活。每 256 权重 210 B：按 128 半块用 `vpand/vpsrlw/vpsllw/vpor` 构造 q1..q4 四组 32 字节（0..63），`vpmaddubsw` 后乘 FP32 缩放向量（低 4 lane = sc[2k]，高 4 lane = sc[2k+1]）；再减去 `32 × Σ(sc·bs16)`。
- 另保留 `gemv_q4k_f32` / `gemv_q6k_f32` / `gemv_q8_0_f32` / `gemv_bf16_f32` 作为 FP32 参考与测试路径（`kernel_test.exe` 对随机块与参考反量化逐元素误差 < 1e-5 相对误差）。
- 正确性注意：Q4_K 的 `qs` 是“每 32 字节一组：低半字节为前 32 个值、高半字节为后 32 个值”，并非每 16 字节内交织；这是本项目调试中发现的与最初假设不同的关键细节（用截断 GGUF 与 llama.cpp 逐层对照定位）。

## 5. CPU 线程调度

- 16 个 worker 线程（`--workers 16`，默认）：8 个路由专家 × 每专家 2 线程，各自负责 gate/up 的 384 行和 down 的 1024 行。
- 每个专家对内部用单调递增的原子计数 + `std::atomic::wait/notify`（Windows WaitOnAddress）做两次 barrier：gate/up 完成 → 各自计算 SiLU×up → h 完成 → 各自对整个 h[768] 做 AVX2 Q8_K 量化 → down GEMV → 乘路由权重写入私有输出缓冲。
- 主线程 `dispatch_async` 后**不等待**，先做下一层图的发射与等待标志设置，再 `wait_done` 归约 8 个专家输出到 mapped `h_expert_sum`。futex 等待不占 CPU，主线程可与 CUDA 提交并行。
- 8 worker 模式（`--workers 8`）：1 线程/专家，无 barrier；实测比 16 worker 慢约 8–10%。

## 6. GPU 内核与融合

文件：`src/gpu.cu`。

- `k_gemv_half`：**4 行/warp**，每 lane 每轮加载 16 B（8 half），x 以 float4 加载一次供 4 行复用；N 为 32 的倍数（本模型所有 N 均满足）。相比 1 行/warp 将 5120×2048 从 178 GB/s 提升到 237 GB/s，2048×4096 从 181 提升到 232 GB/s，2048×768 从 127 提升到 204 GB/s。
- `k_qknorm_rope_kv`：36 个 block（32 Q head + 4 KV head），一个 kernel 完成 Q/K 的 per-head RMSNorm、NeoX RoPE、K/V 写入 FP16 KV cache；V 直接转换写入。替代原来的 4 个 kernel。
- `k_add_rmsnorm`：`hidden += add` 与下一层 RMSNorm 融合（256 线程 block 规约）。
- `k_add_moe_shared_rmsnorm`：读取 mapped 主机内存 `h_expert_sum`，`hidden += moe + shared_out`，可选融合写 `normed = RMSNorm(hidden)·w`；用于层间 finish 与最终层（输出 norm）。
- `k_swiglu_split`：对合并的 gate/up 输出 [1536] 计算 `SiLU(gate)·up`。
- `k_copy_router_signal`：把 router logits[128] 与 ffn_x[2048] 写入 mapped pinned 主机内存，`__threadfence_system` 后把 mapped 标志自增；主机轮询该标志即可在共享专家仍在 GPU 上执行时拿到路由结果。
- `k_wait_ready`：作为下一层图的首节点，在 mapped 内存上自旋（`__nanosleep(64)`）等待 CPU 专家完成标志，使 GPU 无需主机同步即可衔接下一层。

## 7. 每层单 CUDA Graph + 流水线

每层（l≥1）捕获为一张图，节点顺序：

```
[pos_seq H2D] → [wait_ready] → [finish(l-1): add_moe_shared_rmsnorm] → [QKV GEMV] → [qknorm+rope+kv] → [attention] → [Wo GEMV] → [add+rmsnorm(ffn)] → [router GEMV] → [copy_router_signal] → [shared gate/up GEMV] → [swiglu_split] → [shared down GEMV]
```

- l=1 的图没有 wait/finish；l=0 的图包含 attention + dense FFN + `add_rmsnorm(attn_norm1)`；最终图包含 wait(47) + finish(47)+output_norm 融合 + lm_head GEMV + logits D2H。
- 主机每层流程：发射图 l → 轮询 `h_flag`（路由就绪，此时 GPU 正在算共享专家）→ top-8/量化/组装指针（0.33 ms/token 总）→ `dispatch_async` → 设置 `h_wait_target=T` 并**提前发射图 l+1**（其 wait 节点等 CPU）→ 等 worker → 归约写 `h_expert_sum` → 写 `h_cpu_ready=T` → 轮询下一层路由标志。
- 效果：主机图发射延迟被 CPU 专家计算隐藏；共享专家与 CPU 专家完全重叠；每 token 仅 1 次流同步（结尾）；显式 cudaEvent 全部移除。gpu-attn+flag 从 17.4 ms/token 降到 9.5–10.7 ms/token，总时间从 ~65 ms 降到 ~60 ms。

## 8. 文件结构

```
moe-forge/
  build.cmd                  # MSVC + NASM + nvcc 构建
  src/
    common.h                 # block 结构、fp16 软件转换、Q8KAct
    quant_ref.h/.cpp         # 参考反量化、AVX2 Q8_K 量化
    kernels.h / kernels.asm  # x86-64 AVX2/FMA 汇编 GEMV 内核
    gguf.h/.cpp              # GGUF v3 解析 + mmap
    gpu.h / gpu.cu           # CUDA 内核与启动器
    engine.cpp               # 加载、worker 池、图捕获、流水线、CLI
    kernel_test.cpp          # 内核正确性 + 微基准
    ref_check.cpp            # 纯 CPU 参考实现（逐层对照用）
    gpu_bench.cu / gpu_bench2.cu  # GPU 内核微基准
  tools/hy_text.py           # 文本前端（llama-tokenize + GGUF 词表解码 + 聊天模板）
  docs/
    FRAMEWORK_ANALYSIS.md    # 主流框架原理/缺陷分析
    DESIGN.md                # 本文件
    BENCHMARKS.md            # 实测数据
```

## 9. 构建与运行

```
build.cmd                    # 需要 VS2022、NASM、CUDA 12.8（路径见 build.cmd）
build\moe-forge.exe --model <hy_v3.gguf> --tokens "16883" --gen 64 --ctx 512 --workers 16 --bench --profile
python tools\hy_text.py --translate "..." --to Chinese --gen 48
```

## 10. 已知限制与下一步

1. **prefill 慢**：prompt 逐 token 走完整前向（42 token 约 3 s）。下一步：按专家聚合的批量 CPU GEMM（Q4_K/Q6_K × Q8_K 多 token 复用权重）+ GPU 批量注意力。
2. **热点专家 GPU 缓存未实现**：实测 64 token 选择分布 top-160 专家覆盖 20.6%、top-320 覆盖 31.4%；ctx512 空闲 2.2 GB 显存可缓存 ~200 个 FP16 专家。计划配合动态 CPU 分块调度（把剩余专家行均匀分给 16 线程）进一步降 CPU 时间 15–30%。
3. **仅支持 hy_v3**：加载器对几何与量化类型做了硬校验；扩展到 qwen3moe/qwen2moe/olmoe 只需替换模型图与张量映射。
4. **数值差异**：GPU 权重 FP16 导致长序列贪心结果与 llama.cpp 偶有分叉（前 6 个 token 一致；翻译任务输出完全一致），属精度而非逻辑错误。
5. **Windows 专用**：CUDA graph/stream、mapped memory 与 futex 路径基于 Win32；Linux 移植需替换平台层。

---

## 11. 第二轮迭代：GPU 热点专家缓存（hot-expert cache）

### 11.1 动机

第一轮测量显示每 token 约 47 ms 的 CPU 专家时间中，读取的 1.09 GiB 专家权重全部走 DDR4-3200 双通道（实测峰值 ~35 GB/s），而 6 GB 显存加载常驻权重后仍空闲 1.9–2.2 GiB。MoE 路由选择分布高度偏斜：实测 64–96 token 中 top-512 个 (layer, expert) 对覆盖 ~43% 的选择。把这些热点专家常驻 GPU，用 GPU 的空闲带宽做一部分专家计算，可直接减少 CPU 侧必须读取的字节数。

### 11.2 存储与格式

- 每个缓存槽 = 一个 (layer, expert) 对的原始量化字节：`gate (768×2048 Q4_K = 884,736 B) + up (884,736 B) + down (2048×768 Q4_K 884,736 B 或 Q6_K 1,290,240 B)`，槽固定大小 `HOT_SLOT_BYTES = 3,059,712 B`（统一尺寸，直接放 GGUF 原始量化数据，不需要转换，也不需要反量化）。
- 槽池：加载时查询空闲显存 `freeb0`，`auto_slots = (freeb0 − 330 MiB) / HOT_SLOT_BYTES`，默认 `min(700, auto_slots)`（int8 注意力后 RTX 2060 6 GB 约 700 槽 / ~2.0 GiB；ctx4096 时约 640 槽）。`--gpu-hot N` 可手动覆盖（0 关闭）。
- 映射表（CPU）：`hot_slot_of[48×128]`（-1 或槽号）、`hot_ecnt[48×128]`（LFU 计数）、`hot_free` 空闲栈、`hot_victim` 缓存的 LFU 候选。

### 11.3 GPU 内核（CUDA，SM 7.5，`__dp4a`）

- `q4k_row_dot` / `q6k_row_dot`：warp 处理一行，与 CPU 汇编内核使用同一份 Q8_K 激活数据，数学上完全一致。
  - Q4_K（K=2048 → 8 块 × 4 个 32 字节 qs 块 = 32 个 chunk，正好 32 个 lane 各一个）：lane 读 32 字节 qs（8×uint32），`v & 0x0F0F0F0F` 与 `(v>>4)&0x0F` 得低/高半字节（权重 0..15 为正 int8），与激活的 8×int32 做 8 次 `__dp4a`（有符号×有符号，权重无偏置）；6-bit scale/min 用标量公式解码，`d·x_d·(sc0·accLo + sc1·accHi) − dmin·x_d·(mc0·bs32[2g] + mc1·bs32[2g+1])`。
  - Q6_K（K=768 → 3 块 × 8 组 = 24 个 chunk）：lane 读 32 字节 ql + 32 字节 qh，按 q1..q4 规则拼出 0..63 的 6-bit 权重（int8 正数），每 16 字节为一组分别累加 acc0/acc1；scale 取 `sc[h·8+2qg]` 与 `sc[+1]`；-32 偏置用 `bs16` 的 16 元素和一次性扣除（`32·d·x_d·(s0·bs16 + s1·bs16)`）。
  - 对齐注意：Q6_K 块大小 210 不是 4 的倍数，CUDA 上 `uint32_t*` 访问会触发 misaligned address 异常，改为两次 `uint16_t` 加载拼 32 位。
- 每层热点阶段 `gpu_hot_stage` 捕获为独立 CUDA Graph（`g_hot[l]`，固定 grid，按设备端 `HotPlan.n` 提前返回）：
  1. `k_hot_gateup`（grid 96×8×2，8 warps/block，warp 一行）：Q4_K×Q8_K 计算 gate 与 up；
  2. `k_hot_swiglu`（3×8 blocks）；
  3. `k_hot_quantize`（8 blocks × 96 线程，3 warp 各处理 256 元素）：把 h∈R^768 量化为 3 个 Q8KAct（`__float2int_rn` + warp 归约求 amax + `__shfl_xor_sync` 求 bs16/bs32）；
  4. `k_hot_down<Q6K>`（256×8 blocks，warp 一行，K=768）：down 投影并按路由权重写 `down_out[i·2048+row]`；
  5. `k_hot_sum`：把 n 个缓存专家的加权输出累加到 `d_hot_moe[2048]`（n=0 时写 0，确定性无原子竞争）。
- `k_add_moe_shared_rmsnorm` 增加 `moe_gpu` 项：`h = hidden + moe_cpu(mapped) + moe_gpu + shared_out`，可选融合 RMSNorm。CPU 侧 `reduce_into` 只归约 GPU 未缓存的 `n_cpu` 个专家。

### 11.4 在线 LFU 缓存策略

- 每层 select 后，8 个被选专家的 `hot_ecnt` 自增。
- 候选：未缓存且 `ecnt ≥ 3` 的本次选择，按计数降序；每 token 最多 `--promo-budget`（默认 48）次提升。
- 有空闲槽 → 提升；已满 → 取当前 LFU 居民（`hot_victim` 缓存，仅在失效时 O(6144) 重算），仅当 `ecnt_new ≥ 2·ecnt_victim + 8` 时驱逐并替换（滞回避免抖动）。
- 提升拷贝：host `memcpy`（mmap → 32 槽 pinned staging 环形缓冲，约 2.65–3.06 MB）→ `cudaMemcpyAsync(staging → slot, stream)` + `cudaEventRecord`，完全异步；下一层开始时 staging 槽先 `cudaEventSynchronize`。promotion memcpy 在流上排在当前层共享专家之后、`g_hot[l]` 之前，顺序正确。
- 计数持久化：`--hot-load <file>` 启动时按上一次的热度表批量预载（阻塞拷贝，900–1000 ms / 600 个专家），`--hot-save <file>` 结束时写出按计数降序的 `layer expert count` 表。`tools/hy_text.py` 默认使用 `build/hot_profile.txt`，跨进程复用。

### 11.5 流水线（每层）

```
stream: [graph l: ... router → copy_router_signal(flag++) → shared expert]
        → [promotion memcpys (if any)] → [upload HotUpload{l}.plan+xq (pinned, 1 次 memcpyAsync)] → [graph g_hot[l]]
        → [graph l+1: wait_ready(T) → finish(l) → attn(l+1) → ...]
Host  : wait flag l → select → 冷却/提升 → 拆分 GPU/CPU 专家 → dispatch_async(CPU, 全部 16 worker 按余数分配)
        → 上传 HotUpload → launch g_hot[l] → *wait_target=T → launch graph l+1
        → wait CPU done → reduce_into(h_expert_sum) → *cpu_ready=T → wait flag l+1
```

- GPU 共享专家 + 热点专家计算（每层约 50–150 µs）与 CPU 专家计算（每层 300–900 µs）并行；热点阶段通常完全被 CPU 侧掩盖。
- `HotUpload = { HotPlan plan; Q8KAct xq[8]; }` 合并 plan 与激活量化为一次 pinned H2D 上传（约 3.2 KB / 层），减少 WDDM 提交次数。
- WorkerPool 泛化：`n_cpu` 个 CPU 专家把 16 个 worker 按 `parts[e] = 16/n_cpu + (e < 16%n_cpu)` 分配，所有 16 个 worker 始终满载；每个专家内以 futex barrier（`gate_count`/`h_count`）同步 gate/up 与 h 量化的行切分点；`n_cpu=8` 时退化为 8 专家 × 2 线程。

### 11.6 第一轮 → 第二轮 CPU 内核改进

- Q4_K/Q6_K×Q8_K 的 scale/min 解码由标量循环改为 SIMD：Q4_K 用 12 字节 scale 的 dword 位运算 + `pshufd/vpblendd/vpmovzxbd/vcvtdq2ps` 一次生成 8 个 float scale 与 8 个 min，min 项用 `vfmadd231ps` 向量累加（行末水平规约）；Q6_K 用 `vpmovsxbd` 两条 8 字节加载转 float × `d·x_d`，min 项用 bs16 向量点积。每 256 权重块的指令数从 ~180 降到 ~80（Q4_K）/ 210 降到 ~150（Q6_K）。
- 微基准（16 线程聚合）：Q6_K 从 ~16–23 GB/s 提升到 **25.3–26.4 GB/s**；Q4_K 维持 **21.8–22.9 GB/s**。

## 12. 第二轮迭代：GPU int8 权重量化（注意力投影与 lm_head）

- `--gpu-int8 1`（默认）：加载时把 `attn_q/k/v`（合并为 5120×2048）、`attn_output`（2048×4096）、`output`（120832×2048）按每 32 元素一块量化成 `{float d; int8 qs[32]}`（36 B/块，1.125 B/权重），替代 FP16 存储（节省 ~230 MB 显存并让每层 QKV/Wo 权重读取量减半）。
- 新内核：
  - `k_quant_x8`：32 线程/块（每块 32 个 float），warp 归约 amax → d = amax/127 → `__float2int_rn` 截断到 [-127,127]，输出 36 字节块；
  - `k_gemv_q8i`：warp 一行，lane 跨 32 块步进，每块 8 次 `__dp4a`（int8×int8），累加 `d_w·d_x·acc`，warp 归约写回。K=2048 时 64 块（每 lane 2 块），K=4096 时 128 块（每 lane 4 块）。
- 图内顺序：`finish(•)→rmsnorm→d_normed` → `quant_x8(2048)` → `gemv_q8i wqkv` → qknorm/rope/kv → attention → `quant_x8(4096)` → `gemv_q8i wo` …；最终 `quant_x8(2048)` → `gemv_q8i lm_head`。激活量化缓冲 `d_x8`（4608 B）在流内复用。
- 效果：每层 QKV GEMV 88 → ~50 µs、Wo 72 → ~37 µs（加量化 kernel 后净省 ~48 µs/层），lm_head 1.93 → ~1.25 ms；gpu-attn+flag 从 ~10.5 ms 降到 ~6.9 ms，final+sync 从 2.2 ms 降到 ~1.3 ms（每 token 共省 ~4 ms）。`--gpu-int8 0` 可回退 FP16。

## 13. 其他

- 进程优先级：启动即 `ABOVE_NORMAL_PRIORITY_CLASS`，`--prio 2` 为 HIGH，`--prio 0` 为 NORMAL（在后台负载竞争时保持吞吐）。
- stdout 改为无缓冲（`setvbuf`），加载/评测日志即时可见。
- `tools/hy_text.py` 增加 `--no-hot` 与默认 hot profile 路径（`build/hot_profile.txt`）。

## 14. 第三轮迭代：批量 Prefill（多 token 汇编内核 + GPU 批量内核 + 热点专家批量卸载）

### 14.1 目标与总体流程

第二轮结束时 prefill 仍逐 token 走 decode 图：每个 prompt token 都要 47 层串行（GPU 图 + CPU 专家），42–47 token prompt 需 1.5–1.8 s（23–28 tok/s）。第三轮把 prefill 改为批量路径（默认 `--prefill-batch 64`，上限 128；`--prefill-batch 0` 回退逐 token decode 路径）：

- **CPU 专家**：按专家聚合本批 token 的路由结果，最多 4 个 token 共用一次权重读取（多 token 汇编 GEMV）；
- **GPU**：批量 RMSNorm、批量 tiled GEMM（QKV/Wo/共享专家/第 0 层 dense）、批量 QK-Norm+RoPE+KV、批量因果注意力、批量 router、批量 SwiGLU 与融合汇总；
- **热点专家缓存**：prefill 也使用 GPU 热点缓存，命中 pick 按 item 批量卸载到 GPU，在 CPU pool 计算剩余专家时并行执行；
- **分块**：prompt 超过 batch 上限时按块顺序处理，块间通过 KV cache 传递，无需传递 hidden state。

### 14.2 多 token 汇编内核（gemv_q4k_q8k_multi / gemv_q6k_q8k_multi）

- 参数：`rcx=w, rdx=xq_base, r8=y_base, r9=n_in`，第 5/6 参数 `n_out, M` 在栈上；激活 stride `(n_in>>8)*384 B`，输出 stride `n_out*4 B`；M=1 直接尾跳单 token 内核。
- M=2/3/4 分别生成专用主体：每行 4 个 ymm 累加器（各 token 一个）；每个 256 权重块只加载/解包一次权重，Q4_K/Q6_K 的 d 与 scale/min 共用解码一次，随后按 token 分别做 `vpmaddubsw` → `vpmaddwd` → `vcvtdq2ps` → scale 乘加；min 项按各 token 的 `d_x`/`bs16`/`bs32` 累加。
- 单元测试（`kernel_test.exe`）：Q4_K/Q6_K 在 M=2,3,4、`n_in=512, n_out=16` 下与单 token 内核逐元素对照，最大相对误差 3e-7 级，全部 PASS。
- 调试记录：Q6_K multi 初始实现用 `vshufps xmm4,xmm4,0` 广播 fp16 `d`，只填满低 128 位，高 128 位为 0，导致使用高 lane 的 q3/q4 组输出为 0；改成 `vbroadcastss ymm4, xmm4` 后修复。

### 14.3 GPU 批量内核（gpu.cu）

- `k_b_rmsnorm` / `k_b_add_rmsnorm`：grid=T，256 线程/block（8 warp 归约），分别做批量 RMSNorm 与 hidden+=add+可融合 RMSNorm。
- `k_b_gemm_tiled<Q8I, TN>`：批量 GEMM `Y[T,N] = X[T,K] · W[N,K]^T`。
  - block tile：BM=64 输出行 × TN∈{32,64,128} token（按 T 选择，减少短 prompt 浪费）× BK=16 K-chunk；256 线程按 16×16 排列，每线程寄存器 tile = 4 行 × (TN/16) token；
  - 权重（FP16 或 int8-Q8_0 块）每 K-chunk 由 256 线程协作反量化到共享 `sW[64][16]`（总计每权重只从全局读一次）；
  - 激活 X 以 float4 合并加载并转置写入 `sXt[16][TN+1]`（带 padding，降低 bank conflict）；
  - 内层对 kk=0..15 展开：每线程 4 个权重标量 + (TN/16) 个激活标量 → 4×(TN/16) 次 FMA，FMA/load 比高；
  - 初版实现为 warp-per-row + 每 token 重读共享权重，X 反复从 L2 读取；T=109 时每层 QKV+Wo+共享专家总 L2 流量估计 >10 GB，改为 tiled 后 GPU 注意力+路由从 15.1 ms/层降到 6.2 ms/层（同一低 GPU 时钟状态）。
- `k_b_qknorm_rope_kv`：grid(40, T)，block 128；0–31 为 Q head，32–35 为 K head（RMSNorm+NeoX RoPE+写 FP16 K cache），36–39 为 V head（写 V cache），数学与 decode 单 token 内核一致。
- `k_b_attention`：grid(32, T)，block 128，动态共享内存 `q[128]+scores[max_ctx]`；对 token t（pos=pos0+t）计算因果注意力（p≤pos），GQA 8:1；softmax 用 warp 归约 + `red[4]`。
- `k_b_router`：grid T，block 128；每线程负责 gate_inp 一行（2048 维 float4 点积）。
- `k_b_swiglu`：批量行 stride=2n 的 SwiGLU；`k_b_finish`：`hidden += cpu_moe + hot_moe + shared_out`，可选输出下一层 RMSNorm 后的 `normed`。
- 线性层在 `--gpu-int8 1` 下 QKV/Wo 走 `gpu_b_gemm_q8i`（int8 块权重反量化到共享 float 后与 fp32 激活相乘），`--gpu-int8 0` 走 `gpu_b_gemm_half`。

### 14.4 主机调度（prefill_chunk）

- 嵌入 T 个 token → pinned 主机缓冲 → 一次 H2D 到 `d_b_hidden`。
- 第 0 层：批量 attention → `add_rmsnorm`(hidden+=proj, ffn_norm) → batch GEMM `w0_gateup` → `gpu_b_swiglu` → batch GEMM `w0_down` → `add_rmsnorm`(hidden+=proj, layers[1].attn_norm)。
- 每层 l=1..47：
  1. 发射 QKV GEMM → qknorm/rope/kv → attention → Wo GEMM → add_rmsnorm → router；
  2. 异步 D2H 把 `router[T×128]`、`ffn_x[T×2048]` 拷到 pinned；`cudaEventRecord(ev_b)`；随后发射共享专家 batch 内核；
  3. 主机 `cudaEventSynchronize(ev_b)`（拷贝完成时即返回，共享专家仍在 GPU 上运行），逐 token 做 `select_experts` 与统计/热度计数；
  4. 拆分热点/CPU pick：热点 pick 写入 `HotBItem{slot, tok, slot_j, weight}`（按 token 顺序，前缀和 `token_off[T+1]`）；CPU pick 计入专家计数；
  5. AVX2 `quantize_q8k` 量化 T 个 `ffn_x`；构建 CPU 专家任务表（按 token 数降序排序，LPT 均衡），`pool.dispatch_prefill` 启动 CPU worker；
  6. 发射热点批量 GPU 流水线（与 CPU pool 并行）：`k_b_hot_quant`（T 块 × 8 warp 把 ffn_x 量化成 Q8_K）→ `k_hotb_gateup`（grid 96×n_items×2，warp 一行 `q4k_row_dot`）→ `k_hotb_swiglu` → `k_hotb_quantize`（每 item 96 线程×3 warp）→ `k_hotb_down<Q4K/Q6K>`（grid 256×n_items）→ `k_hotb_sum`（grid T，按 token_off 累加各 item 的加权下投影到 `d_hotb_moe[T×2048]`）；item 表与 token_off 由 pinned 小缓冲 H2D；
  7. CPU worker 动态取任务：每个任务是一个 CPU 专家及其 token 列表，每次取 ≤4 个 token，复制其 8 个 Q8K 块到连续本地缓冲，调用 multi 汇编内核（gate/up → AVX2 `exp256` SiLU×up → `quantize_q8k(768)` → down Q4K/Q6K multi），结果乘路由权重写入 `h_b_slots[t][j][2048]`；`cpu_mask[t]` 记录 CPU 槽位；
  8. CPU pool 完成后按 `cpu_mask` 归约 8 槽到 pinned `h_b_sum`，H2D `d_b_sum`，`gpu_b_finish` 融合 `hidden += cpu_moe + hot_moe + shared` 并写下一层 `normed`；最后一层用 `output_norm`，非最终 chunk 不做 lm_head。
- 状态衔接：prefill 使用独立的 batch 缓冲，不触碰 decode 图的 mapped 标志（`h_flag/h_wait_target/h_cpu_ready` 保持 warmup 后的 0），decode 从 `pos=prompt_len` 直接继续；KV cache 布局与 decode 相同（FP16，按 head/pos/128）。
- 内存：batch 缓冲约 171 KiB/token（T=64 ≈ 11 MiB，T=128 ≈ 22 MiB）；热点批量缓冲 T=64 ≈ 8 MiB / T=128 ≈ 15 MiB；主机 `h_b_slots` T×8×2048×4 B（T=64 4 MiB）。

### 14.5 与第二轮对比（详见 BENCHMARKS.md 第三轮）

- 逐 token prefill → 批量 prefill：47-token prompt 2.5 s（19 tok/s）→ 0.86–1.07 s（44–55 tok/s）→ 叠加热点批量卸载 0.54–0.58 s（80–88 tok/s）；109-token prompt 5.39 s（20.2 tok/s）→ 1.75–1.97 s（55–62 tok/s）→ 1.18–1.20 s（91–92 tok/s）。
- 正确性：多 token 内核单测 PASS；批量/逐 token logits 余弦相似度 0.995–0.9998，argmax 与 top-5 一致；差异来自不同浮点累加顺序引发的近并列路由专家翻转（与 int8/热点路径已有现象一致）；3 条翻译样例语义正确，分块 prefill（b=64 vs b=128）8 个贪心 token 完全一致。


---

## 15. 第四轮扩展：Qwen4-35B-A3B（qwen4exp）专用引擎

Hy-MT3（`hy_v3`）路径保持原有 `src/engine.cpp`、`build.cmd`、`build/moe-forge.exe` 不变；Qwen4 使用独立实现 `src/engine_qwen4.cpp` + `src/gpu_qwen4.cu/.h`，由 `build_qwen4.cmd` 构建为 `build/moe-forge-qwen4.exe`。两者共享 `src/kernels.asm`、`src/quant_ref.*`、`src/gguf.*`、`src/common.h` 与 `src/gpu.cu` 中的通用 Q8_0 GEMV/int8 内核。目标仍是“只支持目标架构、手写热点内核、无第三方推理库”。

### 15.1 Qwen4-35B-A3B 架构要点

- 41 层 GGUF（`block_count=41`，`nextn_predict_layers=1`）；本引擎只加载 trunk 0..39，MTP 层 40 忽略。hidden=2048，词表 248320，`eps=1e-6`。
- **Hyper-Connections（HC）**：每条残差流 4 路（`hc=4`，展开维 8192），低秩 256；每层 attention/FFN 前后通过 HC 的低秩投影生成动态混合权重与注入权重。GPU 侧融合为 `q4_group_rmsnorm_quant`（分组 RMSNorm+Q8_K 量化）、`q4_hc_down_inj_gemv`（down+inj 单 kernel 输出 logits 与 SiLU/2 门控）、`q4_gemv_q8i_k256`（K=256 Q8_0 专用 dp4a GEMV）、`q4_hc_mix_quant`（HC 混合+Q8_K 量化）。
- **混合注意力**：30 层 GatedDeltaNet（线性循环，`recurrent_layers`）+ 10 层全注意力 QSA（每第 4 层：3,7,...,39）。GDN 使用 16 key heads、32 value heads、head_dim=128；GGUF 已将 V/z/beta/alpha/ssm_a/dt/conv V/out_proj 按 `vhead % 16` 重排，所以 value head `h` 直接配对 key head `h % 16`。GDN 融合为 `q4_gdn_conv_norm`（深度卷积+SiLU+分组 RMSNorm+scale 融合，一次写 qn/kn/v）、`q4_gdn_step`（128 线程 node 分块，单 kernel 完成 decay/外积更新/输出）与 `q4_gdn_norm_gated_quant`（RMSNorm+SiLU 门控+Q8_K 量化）。
- **QSA 稀疏全注意力**（10 层）：GQA 16 Q / 2 KV，head_dim=256；Q 权重每头 `[q(256), gate(256)]` 交错；前 64 维 partial RoPE（`i` 与 `i+32` 配对，`theta=1e7`）；gate 乘在注意力输出上做二次门控。Indexer 4 heads×128 维：对已完成位置按 4 个一组做 raw-key 均值池化（在组首位置做 RMSNorm 与 RoPE），Q/K 也做 RMSNorm+partial RoPE；分组打分 `sum_h relu(iq_h·pooled_g)/sqrt(128)`；选 `min(n_completed,512)` 个组（并列取小组号），展开每组 4 个 cell 并附加尾部未满组 `[4*n_completed..pos]`；`k_q4_idx_select` 在 GPU shared memory 内完成 bitonic top-k。共享数组按 ctx≤16384 设计，CLI 强制 `--ctx 64..524288`。
- **PLE / Engram**：仅在层 1（`ple.layers=[1]`）。3-gram hash（`ngram_size=3`，每 ngram 8 heads，总 16 heads×128 维，multipliers 来自 GGUF 元数据，`eos_token_id=248044` 不参与）；巨表 `per_layer_token_embd.weight` 在 shard2（128×160003584 IQ4_NL，10.73 GiB），保持 mmap，不复制到显存；每 token 主机端按 3 个 ngram 哈希取 16 行并反量化 IQ4_NL → 2048 维 PLE 向量，H2D 后由 `q4_ple_gate`/`q4_ple_conv_add` 完成 gate、depthwise 卷积（kernel=4，dilation=3）和残差相加。
- **MoE**：256 路由专家 top-8，ffn=512，另有共享专家 ffn=512（gate 为 sigmoid 点积）；router 权重 F32。UD-Q4_K_M 的专家量化类型按层不同：
  - L0–7：gate/up IQ4_XS（23），down Q5_K（13）；
  - L8–31：gate/up Q4_K（12），down Q5_K（13）；
  - L32–39：gate/up Q5_K（13），down Q6_K（14）。
  单专家原始字节：L0–7 `1,835,008 B`，L8–31 `1,900,544 B`，L32–39 `2,301,952 B`。

### 15.2 显存/内存布局

| 位置 | 内容 | 说明 |
|---|---|---|
| 显存 | 每层注意力/共享专家/router/HC 权重 | Q8_0 GGUF 上传时转为 36 B/32 权重的 `{float d; int8 qs[32]}` 块（比 GGUF 34 B 仅多 5.9%，便于对齐与 `__dp4a`）；BF16→F16；F32 直传；含 `lm_head` 248320×2048 Q8_0（约 540 MB） |
| 显存 | KV cache（10 层×2 head×ctx×256×2B×2）+ indexer raw/pooled + GDN state | ctx512 约 10 MB；ctx4096 约 70 MB |
| 显存 | 热点专家缓存（变长槽） | ctx512 空闲 2017 MiB，ctx4096 空闲 1917 MiB；预留 128 MiB 余量，952 个 profile 专家占 1788 MiB |
| 主机 mmap | 全部主干专家原始字节 + PLE IQ4_NL 表 | 加载后 8 线程按 4 KB 页预取专家页（WS≈20–21 GiB）；PLE 表不预取，不进入 WS |

- GPU 权重加载总量约 2.6–2.9 GB；`d_hot_plan` 为 mapped/pinned 的 `HotPlanQ`（`n, gate_type, down_type, gate_bytes, down_bytes, off[8], weight[8]`）。
- CPU 专家计算使用 `Q8KAct`（384 B/块：256 int8 + float d + 16 个 16 元素和 + 8 个 32 元素和），与汇编 Q8_K 内核布局一致。

### 15.3 内核实现

**手写 NASM（`src/kernels.asm`）**：在 hy_v3 的 Q4_K/Q6_K/Q8_0/BF16 内核基础上新增：
- `gemv_q5k_q8k_f32`：Q5_K 176 B/块；`pshufb`+掩码 SIMD 解码 8 组 6-bit scale/min（只用 xmm4/5/12/14/15 临时寄存器，避免破坏累加器高 128 位）；`vpbroadcastb` qh 位 → `vpcmpeqb` 展开为 0x10 加到低/高 nibble，`vpmaddubsw`+`vpmaddwd` 整数点积；4 组权重交替写入 4 个累加器；min 项用 `dmin*mc*bs32` 单独累加后相减。
- `gemv_iq4xs_q8k_f32`：IQ4_XS 136 B/块；`scales_l` 低/高 nibble `vpunpcklbw`+`vpmovzxbd` 展开，`scales_h` 2-bit 域用 `vpsrlvd` 按 `[0,2,4,...,14]` 变移位提取；LUT 用 16 字节常量 + `vpshufb` 查表；有符号乘加用两次 `vpsignb` 转换为 `|w|*(x*sign(w))` 后 `vpmaddubsw`；8 个子块在栈上预计算 8 个 `d*xd*(ls-32)` 浮点 scale。
- 正确性（`--selftest`，相对去量化 float 参考）见 BENCHMARKS 第四轮；`build_test.cmd` 的 Q4_K/Q6_K/kernel_test 全部维持 PASS。

**手写 CUDA（`src/gpu_qwen4.cu`）**：除上述 HC/GDN/QSA/PLE 内核外：
- `q4_signal`：单 block 256 线程把 `d_cur`/`d_router` 写入 mapped pinned 主机内存并递增 `flag`（`__threadfence_system`）。
- `gpu_wait_ready`（复用 `gpu.cu`）：GPU 端在下一层图内自旋等待主机 `h_cpu_ready ≥ target`，将 CPU 专家计算与 GPU 流水严格排序。
- 热点专家内核：`q4_hot_prepare` = `k_q4_hot_quant` → `k_q4_hot_gateup`（`q4k/q5k/q6k/iq4xs` 四类 row-dot，按 `HotPlanQ.off[i]` 字节偏移定位）→ `k_q4_hot_swiglu` → `k_q4_hot_quant_h`（512 维 Q8_K）→ `k_q4_hot_down` → `k_q4_hot_sum`；`q4_add_shared_gate` 把 mapped CPU MoE、GPU 热点 MoE、共享专家按 sigmoid gate 汇总。
- `q4_gemv_q8i_k256`：K=256 专用（8 lane×32 块，每 warp 4 行）用于 HC up 投影。

### 15.4 Decode 流水线与关键调度修正

每 token：`host_embed`（查 token embedding 反量化 2048 float，复制 4 路 HC 初值）→ H2D `d_pos` → 启动 `g_layer0`（第 0 层 attention+HC+FFN-HC/router/shared+signal）→ 对 l=0..39：
1. 自旋等待 `h_flag == exp`（mapped pinned），读取 `h_router[256]` → softmax top-8 权重 + 计数/统计；
2. 按 `HotPlanQ` 拆分 GPU 热点 pick / CPU pick；在线 LFU 提升（有预算时，pinned staging 环形缓冲）；
3. 若下一层是 PLE 层（l+1==1），先做主机端 PLE n-gram 查表/H2D；
4. 写 `h_hot_plan` 与 `h_wait_target = ++wait_seq`，**先 `cudaGraphLaunch(g_layer[l+1])`（或 `g_final`），再 `cpu_experts_start` 唤醒 worker**；
5. `cpu_experts_wait` 汇总 CPU 专家输出，写 `h_cpu_ready = T`。

下一层图（`g_layer[l+1]`）节点顺序：`q4_hot_prepare`（先用当前层 ffn 输入 `d_cur` 在 GPU 算热点专家；plan H2D 拷贝节点在 `enqueue_hot_plan` 中）→ `gpu_wait_ready` → `add_shared_gate` + `hc_combine` → (若 l+1 为 PLE 层) PLE → `enqueue_attn_hc` → attention → `hc_combine` → `enqueue_ffn_hc_router_shared`（RMSNorm/quant/HC/router/signal + 共享专家）。`g_final` 多做一次 combine 后执行 `enqueue_head`（HC 混合 + `lm_head` Q8_0 GEMV）。

关键修正：原顺序“唤醒 worker 后调用 `cudaGraphLaunch`”在 16 worker 满核时主机发射被抢占，实测单层 `cudaGraphLaunch` 可占 0.23 ms（9 ms/token）；改为先发射图（GPU 立即开始热点阶段并自旋等 ready）再唤醒 worker，发射时间降到 ~0.04 ms/层，GPU 热点阶段与 CPU 专家重叠更充分。主机 `cudaGraphLaunch` 的发射开销与 WDDM/后台竞争强相关，必须由 `--prio 2`（HIGH，默认）和合适 worker 数（默认 10；`--workers 8/10/12` 实测 10 最优）抑制。

### 15.5 GPU 热点专家缓存（变长槽）

- 按层专家字节数分 3 个 size class（`HotClass{size,cap,nlayers,base,free_off,victim}`），单块 `d_hot_cache` 连续分配；`HotPlanQ.off[8]` 直接存字节偏移，内核不再乘固定槽长。
- 预算 `budget = min(1100 × 2,301,952 B, free_VRAM − 128 MiB)`（ctx512 为 1889 MiB，ctx4096 为 1789 MiB）。相比固定 2.3 MB 槽，同样 1788 MiB 可放 952 个专家（固定槽 802 个）。
- 提供 profile 时：若 profile 全部条目能放入预算，则**只分配 profile 条目的精确大小**（不额外留空槽），避免运行早期大量提升导致热点集合变化和近并列 token 翻转；否则按 profile 顺序尽量装入。无 profile 时按各 size class 的“每层槽数”均衡分配剩余预算，在线提升填满。
- 在线 LFU：`hot_ecnt[l*256+ex]` 每次 pick 递增；未缓存且计数≥3 的候选按计数降序，优先用本类空闲偏移；无空闲时缓存本类最小计数受害者（`victim_idx`），新专家计数需 `≥ 2*victim+6` 才替换。异步提升用 8 槽 pinned staging 环形缓冲 + `cudaMemcpyAsync`，`cudaEventSynchronize` 只等待 8 次前的旧槽。
- `--hot-load/--hot-save <file>` 格式 `layer expert count`（按计数降序，最多写 `n_slots` 条）；`build/hot_profile_qwen4.txt` 为 952 条示例 profile（原始 France greedy prompt 训练）。

### 15.6 CPU 专家 worker 与内存

- `cfg.workers` 默认 10（`--workers 1..32`）；当 `workers ≥ n_cpu` 时把 `workers/n_cpu`（余数分给前 `n_cpu` 个专家）份分片并行：每片负责 gate/up 的一部分行 → SiLU×up → 写 `h[r0:r1]`；屏障（`std::atomic::wait/notify_all`）后各片重复对完整 512 维 `h` 做 Q8_K 量化（仅 2 块，很快），再各算 down 的一部分输出行并乘路由权重；最后主线程归约到 mapped `h_moe_cpu`。`workers < n_cpu` 时退回整专家轮转。
- 进程默认 HIGH 优先级（`--prio 0|1|2` 对应 NORMAL/ABOVE_NORMAL/HIGH），优先级 ≥2 时 worker 线程设为 THREAD_PRIORITY_HIGHEST；在本机后台进程较多时，normal/above-normal 下 worker 被抢占会使屏障等待拖到 10–70 ms，HIGH 后单层 cpu-moe 最大延迟由 6–70 ms 降到 1–2 ms（仍有后台/温度导致的 20–50% 吞吐波动）。
- `--no-preload` 跳过 8 线程页预取；实测不预取时每 token 触发约 1.8 万次软页错误（生成 64 token 累计 1.17M 次，磁盘读为 0），cpu-moe 约翻倍到 34 ms/token，因此默认预取全部专家页。预取后进程 WS≈21 GiB，系统可用物理内存约 0.5–1 GiB，长时间同时运行浏览器等应用会加剧内存调度/后台竞争，这是本机 32 GB 的硬限制。

### 15.7 文本前端、正确性与限制

- `tools/qwen4_text.py`：BPE 编码调用同机 `llama-tokenize.exe`（仅文本前端外部工具，推理不依赖 llama.cpp）；解码直接读 GGUF `tokenizer.ggml.tokens`（字节级 GPT-2 byte decoder 缓存 `build/qwen4_vocab.json`）；按 GGUF `tokenizer.chat_template` 实现单轮模板：默认 `reasoning_effort=off`，即 system `Reasoning effort is set to off.` + user + `<|im_start|>assistant\n<think></think>`；默认加载 `build/hot_profile_qwen4.txt`，支持 `--translate/--to/--raw/--effort/--no-hot/--bench/--profile/--stats/--hot-save`。
- 正确性：`--selftest` 校验 Q5_K/IQ4_XS 汇编与 Q4_K/Q6_K 内核相对去量化 float 参考误差（Q8_K 激活量化噪声 2–3.3e-3）；`gpu-hot vs cpu` 相对误差 3.3e-7–6.0e-7；贪心生成 Hello/数字计数与 llama.cpp 对照见 BENCHMARKS 第四轮；France 提示词第 6 个 token 在 Spain/France/Italy/Germany 四个 logits 相差 <0.4 的近并列上，热/冷/llama.cpp 各自可能选不同国家，属于允许的数值精度翻转，但后续文本仍连贯（热路径可能走入 “is not London…” 的重复，语义退化仅由一次近并列改写引起）。
- 限制：Qwen4 路径当前是逐 token prefill（无 hy_v3 的批量 prefill/multi-token GEMV），36–61 token 聊天/翻译 prompt 约 20–27 tok/s；热点 profile 与实际 prompt 分布不匹配时靠 LFU 驱逐/提升适应，首跑会慢；`--ctx` 已扩到 65536（indexer select 改为全局 scores + radix top-k）；MTP 层未使用（无投机解码）。


### 15.8 二阶段优化（热点 row-dot 重写、融合、argmax、GDN shared、profile 固定点）

**热点专家 row-dot（`gpu_qwen4.cu`）**：每个 row-dot 仍为“1 warp/行 + warp 归约”，但访存映射重写为完全合并：
- Q4_K（144 B/块）：lane l 读 qs 的 4 字节 `uint32_t`，32 lane 合起来恰好覆盖整块 128 B qs（1 条 load 读满）；低/高 nibble 分别对应组 g=lane/8 的两个 32 权重子块，各 lane 用 `__dp4a` 算 4 权重，同时用 `__dp4a(0x01010101, x)` 得该 4 元素的 x 和用于 min 项；各 lane 独立应用自己的 6-bit scale/min，块末各 lane 把贡献加入自己的 float 累加器，行末一次 warp 归约。
- Q5_K（176 B/块）：同布局读 qs 128 B；qh 32 B 用 4 lane 同地址广播读入，掩码 `maskL=(1<<(2g))*0x01010101`，`__vcmpeq4(qh & mask, mask) & 0x10101010` 一次展开低/高子块的第 5 位（无需分支/逐字节运算）。
- IQ4_XS（136 B/块）：lane l 读 4 字节 qs（覆盖全部 128 B），16 字节 LUT 由 lane0..15 各持一个 int8 值，用 8 次 `__shfl_sync(0xffffffff, lut, nibble)` 完成任意 nibble→LUT 查表（替代 constant memory 分歧索引），再 2 次 `__dp4a`；子块 scale 由 `uint32_t sl4` 移位与 16-bit scales_h 组合。
- Q6_K（210 B/块）：每 16 lane 处理一个 256 块（block0 用 lane0..15，block1 用 lane16..31）；每 lane 负责一个 (half h, subblock sub, k-chunk l0=4c) 单元，读 `ql[h*64+l0]`、`ql[h*64+32+l0]`、`qh[h*32+l0]` 各 32-bit（210 B 奇块只 2 字节对齐，用两次 16-bit 读拼装 `q6k_ld32_even`）；用位移/掩码拼出 4 个 6-bit 权重向量，并用 SWAR 字节减 32（`q6k_sub32_bytes(q)=((q|0x80808080)-0x20202020)^0x80808080`，每字节 0..63 无跨字节借位）直接变成 signed int8，使 `__dp4a` 可直接与 Q8_K 的 x 点积，不再需要 bs16/min 项；每 lane 对该 16 权重组的 scale 做 4 次 float FMA。
- 结果：`--selftest` 8 专家 GPU-hot 单层 0.374–0.664 → 0.150–0.184 ms；相对 CPU 同专家 rel 3.1e-7–7.4e-7。`k_q4_hot_down_fused` 把 down（按行 warp 内循环专家加权累加）与 sum 合并；`k_q4_hot_swiglu_quant` 把 SwiGLU 与 512 维 Q8_K 量化（2×8 warp，每 warp 一 32 元素块）合并，去掉 h 全局写回。

**小内核融合与图节点削减**：
- `k_q4_hc_combine_norm_quant`：每 stream 一块（4 块×256 线程），`res += out*iw[s]` 后立即做该 stream 的分组 RMSNorm 并写 `y`，再按 warp（每 warp 一个 32 权重块）量化为 Q8_0（36 B 块，8 块×36 B/stream），替代旧的独立 combine kernel + 下一层 RMSNorm/量化 kernel。
- `k_q4_add_shared_hc_norm_quant_gate`：用于非 PLE 层与 g_final：同一块内先算 `sg=sigmoid(dot(gate_w, pre_x))`（256 线程×8 元素的同一归约顺序，与旧 dot_sigmoid bitwise 等价），然后 `ffn=moe_cpu+hot_moe+sh_out*sg; res += ffn*iw[s]`，再做 RMSNorm+量化。共享门权重属于**上一层**（`layers[l-1].gate_inp_shexp_dev`），`pre_x` 仍是上一层 ffn 输入 `d_cur`；这样 39 层的独立 dot_sigmoid 节点被删除（仅 layer0 保留以服务 PLE layer1 的旧路径）。
- `k_q4_gemv_hc_up_from_f32`：HC up 投影每个 block 先用 8 个 warp 在 shared 中量化 256 维 `lo` 为 8×36 B（与旧 quant_lo 相同公式），随后按既有 K=256 dp4a 映射算 32 行；取消独立 quant_lo kernel 与 `lo→xq` 全局往返（attn_hc/ffn_hc/head 共 3 处）。
- `k_q4_shared_swiglu_quant`：共享专家 gate/up（1024 行）后，2 block×8 warp 每 warp 处理 32 维 `g,up→SiLU(g)*up`、warp amax、量化为 36 B 块；取消 swiglu、quant_x8、d_sh_h。
- `k_q4_gdn_step`：128 线程 block（4 warp×32 lane）用 16 KB shared `Ssh[128][32]` 缓存本 head 的 32 列状态；整块读入一次→在 shared 内完成衰减/外积/输出→整块写回一次；每层状态全局流量从 8 MB 降到 4 MB（30 层省 120 MB/token）。
- `k_q4_argmax1/2`：g_final 末尾 64 块×256 线程找每块最大值（线程先做 grid-stride 扫描并比较 (val,idx) 并列取小 idx，再 warp/shared 两级归约），第二段单 block 256 线程合并 64 个部分结果写 `d_argmax`。贪心采样仅 D2H 4 B token id；只有 `--dump-logits` 或 temp>0 才回传 993 KB logits。
- 结果：每层图节点数约 36→25（linear）/42→31（full）；cudaGraphLaunch 主机耗时随节点数约 1.1 µs/节点（20 节点空图 34 µs vs 1 节点 13 µs，standalone 实测），节点削减直接降低每层发射开销。

**profile 固定点训练**：`run_counts[40*256]` 在每次 pick 时递增；`save_hot_profile` 改为按 run_counts 排序写出（无运行计数时才退回 hot_ecnt，向后兼容旧文件）。训练流程：`exe --hot-load P --hot-save P'` 生成当前序列的 top-N profile，反复迭代到不动点（当前 France 序列在 952 槽固定点命中 18607/22080=84.3%，0 promotions；`--stats` top900=83.9%，接近覆盖上界）。加载的 profile 计数仍写入 hot_ecnt 作为 LFU 先验，用于在线提升/驱逐阈值。

**验证与否定结论**：
- 所有融合与 GDN shared 改动后用 `--dump-logits` 对改前保存 logits 比较 max_abs=0.0（bitwise 相同）；GPU argmax 与 CPU argmax 对同一 logits 得相同 token（argmax 并列取小 idx）；`--selftest` rel 数值不变。
- 否定实验：① 纯自旋 worker 池/barrier 与自旋 barrier：金属期/噪声下 gpu-attn+flag +1.5 ms、CPU 自测变慢 1.5–2×，说明在 Windows/WDDM + 后台驱动线程环境下让 10 个 worker 忙等会抢走驱动/主机线程执行资源；保留 cv + futex（`atomic::wait/notify_all`）。② atomic WaitOnAddress 池：与 cv 相当，无收益。③ 绑核：worker 固定在 cores1–7、主线程 core0 后偶发调度/竞争更差，放弃。④ 主线程参与 CPU 分片：dispatch 含主线程串行计算且主线程常被唤醒的 worker/后台抢占，总 cpu-moe 反而升到 11+ ms，放弃。⑤ 稠密 GPU Q8_0→Q6_K 压缩：实现并验证了 padded 212 B Q6_K 稠密 GEMV（logits/WARN），但权重相对误差 2.26%、logits cosine 0.66，质量不可接受，已从最终代码移除；因此显存仍只够 952 个变长热点槽。

### 15.9 异步图发射线程（LaunchHelper）

- 背景：实测每层 cudaGraphLaunch 主机耗时约 40–90 µs（与节点数近似线性，~1.1 µs/节点），与 CPU 专家 dispatch 串行位于关键路径。
- 设计：结构体 LaunchHelper 持 std::atomic<uint32_t> seq/ack、cudaGraphExec_t graph 与 cudaStream_t；线程设 THREAD_PRIORITY_HIGHEST 并绑 CPU15。主线程完成 h_hot_plan/h_wait_target 写入与释放 fence 后调用 launch(graph)（仅写指针+seq++）；helper 自旋检测 seq，调用 cudaGraphLaunch 并记录 ack/error。主线程随即进入 cpu_experts_start/wait，因此图提交与 CPU 专家唤醒/计算并行。token 末尾在 D2H argmax 前调用 wait_launch（自旋 ack>=seq），保证 g_final 已进入 stream 后再提交 D2H；否则 D2H 可能先于图提交执行读到旧 argmax（实现中已修此竞态）。error 在 flag 自旋与 wait_launch 中检查。
- 主线程亲和性避开 CPU15（0x7FFF），避免与 helper 抢同一逻辑核；worker 默认改 8（实测比 10/12/14 略优且功耗低）。
- 结果（同批 A/B）：cpu-moe 9.0–13.4 → 6.6–7.1 ms；gpu-attn+flag +0.5–0.7 ms（helper 自旋与提交时序），净约 −1.4 ms/token；最终 ctx4096 gen64 42.25 tok/s（23.7 ms），ctx512 39.7–42.6 tok/s。与 Q4-7 的物理下限分析对照，单 token 当前约达到理想上限（~60–65 tok/s）的 65–70%。

### 15.10 64K 上下文支持（indexer select 重构）

- 旧 k_q4_idx_select 用 shared ssc[4096]/sid[4096]，受 compress_ratio=4 限制 ctx≤16384。
- 新流程：k_q4_idx_score 多 block 每线程一组，按与旧实现相同的 float4 FMA 顺序算 score 写全局 scores；k_q4_idx_select_radix 单 block256 对 IEEE ordered key 做 4 轮 8-bit radix select 找第 kk 大阈值（kk=min(n_completed,512)），收集 >阈值组并用低组号补齐并列，再在 shared 512 项内 bitonic 排序（score 降序、tie 组号升序），展开 4 cell/组+尾部未满组。
- 正确性：ctx512 下新旧内核 logits max_abs=0.0、argmax 一致。
- 显存约 26.25 KB/ctx；ctx65536 比 ctx512 多约1.67GB，实测 free before cache=315MiB，热缓存99槽（187MiB，128MiB余量），WS≈20.5GiB。
- ctx≤4096 仍装 952 槽 profile；长 ctx 需重训对应槽数 profile。

### 15.11 512K 上下文：硬件资源调度

- CLI `--ctx 64..524288`；q4_idx_select 全局 scores 缓冲 524288/4+8 floats（约512KB）；indexer raw 缓存改为每层 4×128×4B 环形槽：k_q4_idx_prep 写 `(pos&3)` 槽，k_q4_idx_pool 在 pos%4==3 时读取 0..3 槽，节省随 ctx 线性增长的 2.62GB@512K。
- KV cache（10 个 full 层 ×K/V ×2 KV heads×256×FP16）：当 max_ctx>65536 时改用 cudaHostAlloc(cudaHostAllocMapped) 主机 pinned 内存（每层 K/V 各 max_ctx*1024 B；256K 共5GiB、512K 共10GiB），通过 cudaHostGetDevicePointer 传给 q4_attn_prep/q4_attn_qsa_host；加载时不再 memset（位置按序先写后读，省去 5–10GiB 首次触碰），build_graphs 也不 cudaMemset 主机 KV。
- pooled indexer keys 仍在显存（512K 约671MB），使每 token 的 indexer 打分保持 GPU 带宽；剩余显存自动分配热专家缓存（512K 实测656槽/1229MiB）。
- 主机内存调度：max_ctx>65536 自动跳过全量专家页预取（20.5GiB），避免 10GiB pinned KV 与权重页争抢 32GB RAM；实测 WS=13.8GiB、availablePhys=7.0GiB。
- 数值验证：ctx512 raw 环形改版 logits max_abs=0；ctx131072(host KV) 与 ctx512(GPU KV) logits max_abs=0、argmax 相同。
- 限制：host KV 读取仍走 PCIe；旧的按头重复读取在满 top-2048 时约 320MB/token，256K 起改为 §15.12 的紧凑 staging 后降到 40MB/token（256K/512K 主机 KV 路径均生效）。超过512K 需要进一步缩减/分层 KV 与 pooled 存储；当前上限524288。

### 15.12 256K 上下文硬件分配调度策略（2026-12-24）

- 目标：在 6 GB VRAM + 32 GB RAM 上把 256K（262144）上下文做成可用的高效配置，同时保持权重与 KV 精度不变、logits 路径与旧 host-KV 逐位一致。
- **显存预算**：主干权重+驱动后，pooled indexer keys 占 320 MiB 留显存；热点专家缓存按 `freeb-128MiB` 自动取 818 槽/1528 MiB（free before cache 1669 MiB）。
- **256K profile 固定点**：818 槽只能装下默认 952 条 profile 的前 818 条；旧 profile 路由序列在 CPU/GPU 专家微小数值差下迅速分叉（命中 43.9%）。用 `--hot-save/--cold-save` 在 ctx256K、818 槽条件下训练并保存 `build/hot_profile_qwen4_256k.txt`（818 条），命中 80.5%、0 promotions；全量频次写入 `build/cold_profile_qwen4_256k.txt`（2462 个出现过的专家）。
- **主机 RAM 预算与冷专家预取**：`partial_preload` 在 `max_ctx>65536` 且 `--preload` 开启时运行：取 `GlobalMemoryStatusEx().ullAvailPhys - 2GiB` 为预算，按 `--cold-load` 文件频次从高到低预取非 GPU-hot 冷专家（ranked），余下预算按 expert 轮转均匀预热未观察冷专家（uniform）。每专家只触碰 4KB 页（8 线程并行）。256K 实测预算约 11.1 GiB：1644 ranked + ~4400 uniform（~11.1 GiB），加载 1.3–4.0s（取决于 OS 文件缓存），WS≈19.9 GiB、available≈2 GiB。
- **Host-KV QSA（q4_attn_qsa_host）**：
  1. `k_q4_qsa_gather<<<64,256>>>`：每个 warp 负责一个选中位置，发出 4 个独立 512B `uint4` 读取（K/V ×2 KV head），写入紧凑显存 staging `dst[kvh][p][256]`（`Q4_QSA_MAX_SEL=2064`，每张量约 2 MiB）。每行只跨 PCIe 一次；相邻 warp 覆盖 4-token 连续的 2KB 组。
  2. `k_q4_qsa_scores<<<dim3(32,2),256>>>`：每块 8 warp=同一 kv-head 的 8 个 query head，16 行一批由 8 warp 协作搬进 shared（每块 chunk 64 行），各 warp 用与旧内核完全相同的 `fmaf` 顺序与 warp shuffle 归约写全局 scores（stride 2060）。
  3. `k_q4_qsa_softmax<<<16,256>>>`：与旧内联 softmax 相同循环/归约顺序，原地归一化。
  4. `k_q4_qsa_vsum<<<64,64>>>`：每 head 4 块、每维一线程，按 p=0..n_sel-1 顺序 8 路批量加载 FP16 后 `fmaf` 累加；保持输出与旧 kernel 逐位一致（单测 max_abs=0.0）。
- **PCIe 流量/性能**：满 top-2048 时每 full 层从旧 32 MB（每行被 8 个 query head 重复读）降到 4 MB（K 2MB + V 2MB，2 KV head 合计），10 层 320→40 MB/token。稳态微基准（ctx=262144，n_sel=2048，GPU 时钟已升频）：旧直读 host `3.541 ms/层`，新路径 `0.749 ms/层`（4.73×，gather≈0.64ms + 打分/softmax/V≈0.11ms），10 层 `35.4→7.5 ms/token`。GPU 时钟冷态时 gather 可慢至 ~2.5ms/层，因此短生成 benchmark 需先预热/多跑几轮。
- **256K 端到端实测**：France prompt gen64，新策略 39.7–40.7 tok/s（24.6–25.2 ms/token；gpu-attn+flag 14.3–14.6、select 0.29–0.30、cpu-moe 7.5–7.9、head+sync 2.31–2.32）；旧默认策略 9.77 tok/s（102.4 ms；cpu-moe 86.1，命中 43.9%）；只换 256K profile 不预取 30.6–31.0 tok/s（cpu-moe 15.2，命中 80.5%）。256K 正确性：host QSA 与旧 kernel 单测 max_abs=0.0；旧 host-KV 路径 ctx256K 端到端 logits 对比 max_abs=0.0、argmax 11751。
- **Indexer top-k 多块 radix 重构**：旧 `k_q4_idx_select_radix` 单 block 65536 组 3.42 ms/层（10 层 34 ms/token，满 256K 时成为新瓶颈）。改为 `q4_idx_select` 在 max_groups>4096 时走 13 个固定节点：4 轮 8-bit radix histogram（`hb` blocks×256，每块 shared hist 刷全局）、scan（顺带清零 hist）、并行收集 >thr、64 块 tie 计数/前缀/按低 index 收集、最后 512 项 bitonic 排序展开；≤4096 组保留旧单块路径以省短 ctx 的节点开销。语义（score 降序、id 升序、并列阈值取最小 index、尾部未满组）与旧实现逐位一致：随机+全零 tie 场景 pos=0..262143 的 sel 数组完全相同；端到端 ctx512 与 ctx256K no-hot logits 对旧构建 max_abs=0.0。满 65536 组总耗时 0.379 ms/层（score 0.19 + select 0.19；9×，select 部分约18×），10 层约 3.8 ms/token。
- **深上下文实测**：ctx262144 下真实填充 4105 token（France 5-token 重复 820 次，prompt eval 132.344s = 31.02 tok/s；gen32 28.41 tok/s = 35.2 ms/token；gpu-attn+flag 22.92、select 0.52、cpu-moe 9.25、head+sync 2.34）。此时 n_sel=2048 已满，QSA 主机 KV 的 7.5 ms/token 已真实计入；满 256K 的 65536 组 indexer 相对 1024 组再增加约 1.8 ms/token，预计满深度约 37 ms/token（~27 tok/s）。
- **与 llama.cpp 对比**：同 GGUF/同 prompt，llama.cpp b13132 `-ngl 99 -ncmoe 40 -t 8 -fa on -c 262144` FP16 KV 7.45–8.15 tok/s（122.7–134.2 ms）；本引擎 39.7–40.7 tok/s（24.6–25.2 ms），4.9–5.4×。llama.cpp 的 40 层专家 19.2 GiB 全部 CPU_Mapped、320 次/token 全走通用 ggml CPU；其 KV+indexer 6.4 GiB 虚拟分配超过 6 GB 显存依赖系统内存回退，`-nkvo` 时因全容量 k-pool 映射/扫描叠加 host KV 读取跌到 1.71 tok/s；q8/q4 有损 KV 仍仅 9.76/10.71 tok/s。本引擎即使关 GPU 热缓存（冷专家预取时 21.88 tok/s）仍快 2.7–2.9×。

