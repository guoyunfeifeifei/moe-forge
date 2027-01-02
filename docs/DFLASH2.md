# DFlash2 draft model (Qwen4-35B-A3B)

This document records the DFlash2 work added in January 2027. It is not yet part of the speculative decoding loop.

## Files

- `src/dflash2_draft.h/.cpp`: CPU F32 reference draft forward: fc/enc-norm feature injection, 5 draft layers, grouped dynamic causal convolution, causal sliding-window GQA, SwiGLU FFN and final norm.
- `src/dflash_selector.h/.cpp`: selector top-k lattice and greedy walk over Q8_0 `selector_hidden`, `selector_predecessor`, `selector_successor`.
- `tools/dflash2_draft_ref.py`: NumPy reference forward.
- `tools/dflash2_draft_probe.cpp`, `tools/dflash2_selector_probe.cpp`: standalone numeric probes.
- `src/engine_qwen4_batch.cpp`: optional target feature capture (`MOE_DFLASH_FEAT` / `MOE_DFLASH_GGUF`) and `dflash_selftest`.

## Model and convention

- Draft GGUF: `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, 431,124,960 bytes, SHA256 `6c89be6e08a5b8ec42c7a8776cc1691998249f99f46de620512b7b50160ac315`.
- Architecture: 5 causal draft layers, block size 8, 16 Q / 2 KV heads, head dim 128, sliding window 2048, grouped dynamic conv kernel 2 / group size 16, selector rank 256 / top-k 16.
- Target feature layers from GGUF metadata: `dflash.target_layers = [20, 24, 28, 32, 36]`. The engine captures the mean of the 4 hyper-connection streams at the input of those layers.
- Draft block: token 0 is the first token sampled by the target model after the prompt; tokens 1..7 are `<|MASK|>` (id 248077). Selector consumes block positions 1..7 and yields 7 draft tokens.
- Attention in the draft is causal (`is_causal=true` in the official config). The first version of the C++/NumPy reference used non-causal block attention and was corrected.

## Verification

- C++ draft vs NumPy reference hidden (fixed inputs, B=8): max_abs_err 1.463890e-04, mean_abs_err 6.982077e-06.
- C++ selector vs NumPy selector on fixed hidden/logits/anchor: identical 8-token path `[26281, 76684, 148699, 198017, 103947, 112455, 147531, 92612]`.
- Chat template fix: `tools/qwen4_api.py` now appends special token id 248068 for `<think>`; its 34-token prompt matches llama.cpp /apply-template + /tokenize exactly.
- Official-prompt selftest (34 tokens): target output starts `760 1156 6587 264 2716 12654 709 310`; C++ draft with anchor 760 gives `1156 6587 264 2716 12654 709 310`, 7/7 first-block drafts matching llama.cpp b13602 DFlash2 (`draft_n=7, draft_n_accepted=7`).

## Limits

- Draft forward is CPU F32 reference only, about 3.0-3.56 s per block on this laptop; needs a GPU Q8i/CUDA implementation for real decoding.
- Not wired into `spec_step`; no continuous target feature capture / draft KV update in the decode loop yet.
- On 6 GB VRAM the draft weights (~456 MiB repacked Q8i) do not fit alongside the target model's hot-expert cache, and small-batch target verification is ~0.5 s per 9 tokens.
