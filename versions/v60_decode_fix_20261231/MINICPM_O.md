# MiniCPM-o 5.5 (openbmb/MiniCPM-o-5_5-gguf) — qwen35moe 适配说明

## 已部署文件
- 4-bit 主权重：`D:\AI\models\MiniCPM-o-5_5-gguf\MiniCPM-o-5_5-Q4_K_M.gguf`（21,166,323,776 bytes，19.71 GiB）
- SHA256 已校验：`20988ab7be8e2236c7d6fd3eed3647bb2ff240d09a8c02a3c0e94f63d194389b`（与 HF LFS oid 一致）
- 下载源：ModelScope 镜像（openbmb/MiniCPM-o-5_5-gguf master，文件大小与 HF 一致）

## 自研推理适配
- 新增引擎：`src/engine_qwen35_batch.cpp` + `build_qwen35_batch.cmd` → `build\moe-forge-qwen35-batch.exe`
- 复用：`src/gpu_qwen4_batch.cu`（新增 q35 RMSNorm/残差/GQA 因果注意力内核、Q6/IQ4/Q4/Q5 CPU MoE、WMMA Q8 GEMM、GDN 状态内核、hot expert cache、流式 CPU 专家 GPU 卸载）、`src/cpu_moe_batch.cpp`、`src/kernels.asm`、`src/quant_ref.cpp`、`src/gguf.cpp`
- 架构实现（qwen35moe，40 层）：
  - 30 层 Gated DeltaNet：`attn_qkv`(8192) + `attn_gate`(4096 z) 合并为 Qwen4 布局的 12288 行 Q8 权重；`ssm_beta`/`ssm_alpha` 合并为 64 行 beta|alpha；conv1d+SiLU+L2 norm 复用 `q4_b_gdn_conv_norm`；`q35_gdn_norm_gated` 使用 **silu(z)**（qwen35 与原 qwen4 的 sigmoid 门不同）；`ssm_out` 输出 2048。
  - 10 层全注意力（每 4 层一次，3/7/.../39）：`attn_q`(8192 = 16 头 × (q 256 + gate 256))、`attn_k/v`(2 KV 头 × 256)、Q/K RMSNorm、NeoX RoPE 仅前 64 维（theta=1e7）、16Q/2KV 标准因果 GQA（scale=1/16）、输出逐元素乘 sigmoid(gate)、`attn_output` 4096→2048。新增 `q4_b_gdn` 外的 `q35_attn_prep`/`q35_attn_dense` 内核，FP16 host-mapped KV（256K ctx 时约 5.4 GiB pinned）。
  - 每层残差后 `post_attention_norm` RMSNorm → MoE：router `ffn_gate_inp`(256 专家 softmax top-8 归一化) + 共享专家 512 + sigmoid 共享门 `ffn_gate_inp_shexp`，输出相加后再残差。无 Qwen4 的 HC/PLE/QSA indexer。
  - dense 权重通过通用 `upload_q8i_any` 反量化后重打包为 GPU Q8_0(36B/32)；token_embd Q4_K 在 CPU 逐 token 反量化；output Q6_K 打包 Q8_0 后用 `gpu_gemv_q8i` + `q4_group_rmsnorm_quant` 计算 logits，贪心/采样与 Qwen4 相同。
  - 预填充复用 batch chunk 路径（hot cache + 20 槽流式卸载 + WMMA）；单 token decode 通过 T=1 的同一层循环实现（无 CUDA Graph）。
- API：`tools/minicpm_o_api.py`（由 qwen4_api.py 改编，UTF-8/BPE tokenizer 读取 GGUF，MiniCPM-o 5.5 聊天模板 `<|im_start|>`/`<|im_end|>`/思考标签按 GGUF 模板，默认 enable_thinking=off；支持 OpenAI `/v1/chat/completions`、流式 SSE、`tools`/`tool_calls`、`role=tool`；MiniCPM 快照缓存未实现，API 每次重新 prefill）。

## 运行
CLI（token ids 文件）：
```
build\moe-forge-qwen35-batch.exe --model D:\AI\models\MiniCPM-o-5_5-gguf\MiniCPM-o-5_5-Q4_K_M.gguf ^
  --tokens-file prompt_ids.txt --gen 64 --ctx 262144 --workers 16 --prefill-batch 512 --no-preload
```
API（256K 默认）：
```
python -X utf8 tools\minicpm_o_api.py --ctx 262144 --port 8092
```
或使用 `start_minicpm_o_api_256k.cmd`。首次加载约 32–36s（dense 权重 CPU 反量化/重打包），之后常驻服务。

## 实测（RTX 2060 6GB + Ryzen 7 4800H, 32GB RAM）
- 加载：33s 左右；GPU dense ~2.2GB + WMMA 工作区 + hot 槽 604 个（1097 MiB，max_slots=500 保守设置）。
- 256K ctx 加载/短 prompt 推理通过；`What is 2+2?` → `4`，`What is the capital of France?` → `Paris`，Python add 函数生成正确。
- 494-token 长 prompt：prefill 5.409s（91.3 tok/s）；输出 `Four`（2+2 提问）正确；hot picks 57.9%。
- 短 ctx decode（--bench gen=16）：5.82 tok/s（172 ms/token，CPU MoE + 逐层同步主导）。
- API 实测：`/v1/chat/completions` 非流式与 SSE 流式均正确（`Paris`/`391`），`tools` 请求能正确返回 `tool_calls`（get_weather(city=Paris)）。
- 多模态（vision/audio/TTS/token2wav）权重未下载、未适配；当前仅文本 LLM 推理。

## 已知限制与后续
- MiniCPM q35 API 未实现 prefix snapshot（save 返回失败，重新 prefill），若需长系统提示缓存可后续补 GDN state + host KV 快照。
- dense attention 读取 host-mapped FP16 KV，长上下文 decode 会受 PCIe 带宽限制；可后续加 GPU int8 KV prefix。
- decode 每 token 40 层逐层 host sync，速度低于 Qwen4 单 token 路径；可后续批处理或 CUDA Graph 优化。
