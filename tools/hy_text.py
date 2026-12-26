#!/usr/bin/env python3
"""Minimal text front-end for moe-forge (hy_v3 / Hy-MT3): BPE via llama-tokenize, decode via GGUF vocab, chat template formatting."""
import argparse, json, os, re, struct, subprocess, sys

DEFAULT_MODEL = os.environ.get("HY_MODEL") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "Hy-MT3-30B-A3B-Q4_K_M.gguf")
DEFAULT_ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "moe-forge.exe")
DEFAULT_TOK = os.environ.get("LLAMA_TOKENIZE", "llama-tokenize")

def _rs(f):
    n = struct.unpack('<Q', f.read(8))[0]; return f.read(n)
def _skip(f, t):
    sz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    if t in sz: f.seek(sz[t], 1); return
    if t == 8: _rs(f); return
    if t == 9:
        at, n = struct.unpack('<IQ', f.read(12))
        if at == 8:
            for _ in range(n): _rs(f)
        else: f.seek(sz[at]*n, 1)
        return
def load_tokens(model, cache):
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(model):
        return json.load(open(cache, 'r', encoding='utf-8'))
    toks = None
    with open(model, 'rb') as f:
        f.read(4); ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        for _ in range(nkv):
            k = _rs(f).decode(); t = struct.unpack('<I', f.read(4))[0]
            if k == 'tokenizer.ggml.tokens':
                at, n = struct.unpack('<IQ', f.read(12)); assert at == 8
                toks = [_rs(f).decode('utf-8', 'replace') for _ in range(n)]
            else:
                _skip(f, t)
    json.dump(toks, open(cache, 'w', encoding='utf-8'), ensure_ascii=False)
    return toks

def _byte_decoder():
    bs = list(range(ord("!"), ord("~")+1)) + list(range(ord("¡"), ord("¬")+1)) + list(range(ord("®"), ord("ÿ")+1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

def decode(ids, toks):
    rev = _byte_decoder()
    out = []
    for i in ids:
        if i < 0 or i >= len(toks): continue
        s = toks[i]
        if all(ch in rev for ch in s):
            out.append(bytes(rev[ch] for ch in s))
        else:
            out.append(s.encode('utf-8'))
    return b''.join(out).decode('utf-8', 'replace')

def encode(text, model, tok_exe):
    r = subprocess.run([tok_exe, '-m', model, '-p', text, '--ids'], capture_output=True, text=True, encoding='utf-8', errors='replace')
    m = re.search(r'\[[\d,\s]*\]', r.stdout)
    if not m:
        raise RuntimeError('llama-tokenize failed: ' + r.stdout[-500:] + r.stderr[-500:])
    return json.loads(m.group(0))

def chat_prompt(user_text):
    # Hy-MT3 chat template, single user turn, reasoning_effort=no_think, add_generation_prompt=True
    return '<｜hy_begin▁of▁sentence｜><｜hy_User｜>' + user_text + '<｜hy_Assistant｜><think></think>'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--engine', default=DEFAULT_ENGINE)
    ap.add_argument('--tokenize', default=DEFAULT_TOK)
    ap.add_argument('--prompt', default=None, help='raw user prompt (chat formatted)')
    ap.add_argument('--translate', default=None, help='translate this text')
    ap.add_argument('--to', default='Chinese')
    ap.add_argument('--gen', type=int, default=64)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--ctx', type=int, default=1024)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--no-hot', action='store_true')
    ap.add_argument('--prefill-batch', type=int, default=None, help='batched prefill chunk size (0 = sequential)')
    ap.add_argument('--ids-only', action='store_true')
    a = ap.parse_args()
    user = a.prompt
    if a.translate is not None:
        user = f'将以下文本翻译为{a.to}，注意只需要输出翻译后的结果，不要额外解释：\n\n{a.translate}'
    if not user:
        ap.error('need --prompt or --translate')
    prompt = chat_prompt(user)
    ids = encode(prompt, a.model, a.tokenize)
    if a.ids_only:
        print(json.dumps(ids)); return
    cache = os.path.join(os.path.dirname(a.engine), 'hy_vocab.json')
    toks = load_tokens(a.model, cache)
    hot_profile = os.path.join(os.path.dirname(os.path.abspath(a.engine)), 'hot_profile.txt')
    cmd = [a.engine, '--model', a.model, '--tokens', ' '.join(map(str, ids)), '--gen', str(a.gen), '--ctx', str(a.ctx), '--workers', str(a.workers), '--temp', str(a.temp), '--top-p', str(a.top_p), '--top-k', str(a.top_k),
           '--hot-load', hot_profile, '--hot-save', hot_profile]
    if a.bench: cmd.append('--bench')
    if a.profile: cmd.append('--profile')
    if a.prefill_batch is not None: cmd += ['--prefill-batch', str(a.prefill_batch)]
    if a.no_hot: cmd += ['--gpu-hot', '0']
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    sys.stderr.write(r.stderr)
    lines = r.stdout.splitlines()
    for ln in lines:
        if ln.startswith('[load]') or ln.startswith('[prefill]') or ln.startswith('[bench]') or ln.startswith('[profile]') or ln.startswith('[hot]'): print(ln)
    for ln in lines:
        if ln.startswith('[gen]'):
            out_ids = [int(x) for x in ln[6:].split()]
            print('--- tokens:', out_ids)
            print('--- text:', decode(out_ids, toks))
            break
    if not any(ln.startswith('[gen]') for ln in lines):
        print('--- text:', decode([], toks))

if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    main()
