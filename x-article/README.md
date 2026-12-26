# X Article package: A 35B MoE at 256K on a 6GB Laptop GPU

## Deliverables

- `article.md` - illustrated English article with figure slots.
- `x-article.txt` - plain-text version ready to paste into the X Article editor (5,961 characters, no CJK, no external links).
- `captions.md` - article caption, compact caption, cover and figure alt text.
- `output/cover-5x2.png` - 1600 x 640 (5:2) cover.
- `output/fig1-memory-map.png` - 1600 x 900 memory and quantization map.
- `output/fig2-prefill-ladder.png` - 1600 x 900 prefill and cache iteration chart.
- `output/fig3-decode-speed.png` - 1600 x 900 decode speed comparison chart.
- `figures-src/` - HTML/CSS sources used to render the PNGs.

## Upload order

1. Cover: `output/cover-5x2.png`.
2. After the "Where every byte lives" section: `output/fig1-memory-map.png`.
3. After the "Four bottlenecks, four rewrites" section: `output/fig2-prefill-ladder.png`.
4. Before the "Same machine, same model, same 256K context" table: `output/fig3-decode-speed.png`.

## Measurement notes

- Hardware: Lenovo R7000P 2020H, Ryzen 7 4800H, RTX 2060 6GB Laptop, 32GB DDR4-3200, Windows 11. Model: Qwen4-35B-A3B UD-Q4_K_M GGUF, 248,320 vocabulary, 40 layers (30 GatedDeltaNet, 10 QSA).
- Decode comparison table: greedy, 5-token France prompt, same GGUF, ctx 262,144. All rows use exact FP16 KV unless marked lossy. Engine rows use the 818-slot 256K frequency profile; no-hot rows isolate the kernel path. llama.cpp b13132 commands are documented in `docs/BENCHMARKS.md` (Q4-12).
- Memory map figure shows the measured 818-slot 256K layout (1,528 MiB hot expert cache). The later hybrid batch build reserves a 16K-token GPU KV prefix of about 320 MiB and trades about 176 hot-expert slots (642 slots, 1,199 MiB) for faster common 11K prompts; this is noted in the figure footer.
- Prefill chart: panel 1 is the same 515-token prompt at ctx 4096 (17.2s / 10.3s / 7.57s). Panel 2 is a 10,796-token long prompt at ctx 256K (293s batched v1 to 194s after hybrid GPU KV, batched attention, and adaptive hot cache). The separate 11.6K OpenCode single-token prefill was 553s and uses a different prompt; the figure footnote states this.
- API cache panel: synthetic 489-token chat, ctx 256K; fresh request 8.66s prefill + save; repeated identical prompt source=last, prefilled 0 tokens, 0.02s prefill, cached_tokens=489; new user message under same system prefix source=sys, prefilled 20 tokens in 0.50s, cached_tokens=469.
- Hot-cache adaptive hit 45.6% and 70.9 tok/s prefill are from a diverse 2,060-token text, ctx 4096, batch 128, after fixing per-layer promotion budget starvation.

## Reproduction

The PNGs were rendered from `figures-src/*.html` at fixed viewport sizes with Microsoft Edge headless and device scale factor 1. Output files are in `output/`.

## Pre-delivery checks

- Article plain text length: 5,961 characters; target 5,000 to 6,000.
- English only: no CJK characters in article, captions, HTML sources, or README.
- Images: cover 1600 x 640 (5:2), body figures 1600 x 900.
- Three figures plus cover; labels checked visually for overlap and clipping.
- No external links in the article body.
