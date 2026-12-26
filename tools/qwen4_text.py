#!/usr/bin/env python3
"""Minimal text front-end for moe-forge-qwen4 (Qwen4-35B-A3B qwen4exp):
BPE tokenization via llama-tokenize, detokenization from GGUF vocab, Qwen4 chat template, default hot profile."""
import argparse, json, os, re, struct, subprocess, sys

DEFAULT_MODEL = os.environ.get("QWEN4_MODEL") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf")
DEFAULT_ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "moe-forge-qwen4.exe")
DEFAULT_TOK = os.environ.get("LLAMA_TOKENIZE", "llama-tokenize")
DEFAULT_PROFILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "hot_profile_qwen4.txt")
DEFAULT_PROFILE_256K = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "hot_profile_qwen4_256k.txt")
DEFAULT_COLD_256K = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "cold_profile_qwen4_256k.txt")


def _rs(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n)


def _skip(f, t):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t in sz:
        f.seek(sz[t], 1)
        return
    if t == 8:
        _rs(f)
        return
    if t == 9:
        at, n = struct.unpack('<IQ', f.read(12))
        if at == 8:
            for _ in range(n):
                _rs(f)
        else:
            f.seek(sz[at] * n, 1)
        return


def load_tokens(model, cache):
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(model):
        return json.load(open(cache, 'r', encoding='utf-8'))
    toks = None
    with open(model, 'rb') as f:
        f.read(4)
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        for _ in range(nkv):
            k = _rs(f).decode()
            t = struct.unpack('<I', f.read(4))[0]
            if k == 'tokenizer.ggml.tokens':
                at, n = struct.unpack('<IQ', f.read(12))
                assert at == 8
                toks = [_rs(f).decode('utf-8', 'replace') for _ in range(n)]
                break
            _skip(f, t)
    json.dump(toks, open(cache, 'w', encoding='utf-8'), ensure_ascii=False)
    return toks


def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def decode(ids, toks):
    rev = _byte_decoder()
    out = []
    for i in ids:
        if i < 0 or i >= len(toks):
            continue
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


def chat_prompt(user_text, effort='off'):
    # Qwen4 Jinja chat template (single user turn, add_generation_prompt=True).
    if effort == 'off':
        tail = '<|im_start|>assistant\n<think></think>'
    else:
        tail = '<|im_start|>assistant\n<think>'
    return ('<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n'
            '<|im_start|>user\n' + user_text + '<|im_end|>\n' + tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--engine', default=DEFAULT_ENGINE)
    ap.add_argument('--tokenize', default=DEFAULT_TOK)
    ap.add_argument('--prompt', default=None, help='raw user prompt (chat formatted unless --raw)')
    ap.add_argument('--raw', action='store_true', help='send --prompt verbatim (no chat template)')
    ap.add_argument('--effort', default='off', choices=['off', 'low', 'high', 'xhigh'], help='Qwen4 reasoning effort (default off)')
    ap.add_argument('--translate', default=None, help='translate this text')
    ap.add_argument('--to', default='Chinese')
    ap.add_argument('--gen', type=int, default=64)
    ap.add_argument('--temp', type=float, default=0.0)
    ap.add_argument('--top-p', type=float, default=1.0)
    ap.add_argument('--top-k', type=int, default=0)
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--hot-load', default=None, help='hot profile to load (default build/hot_profile_qwen4.txt if present)')
    ap.add_argument('--hot-save', default=None, help='save hot profile after run')
    ap.add_argument('--cold-load', default=None, help='cold-expert preload rank file for ctx>64K')
    ap.add_argument('--cold-save', default=None, help='save full observed-expert frequency profile')
    ap.add_argument('--no-hot', action='store_true')
    ap.add_argument('--gpu-hot', type=int, default=None)
    ap.add_argument('--promo-budget', type=int, default=None)
    ap.add_argument('--no-preload', action='store_true')
    ap.add_argument('--bench', action='store_true')
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--stats', action='store_true')
    ap.add_argument('--ids-only', action='store_true')
    a = ap.parse_args()
    user = a.prompt
    if a.translate is not None:
        user = 'Translate the following text to ' + a.to + '. Output only the translation, with no extra explanation.\n\n' + a.translate
    if not user:
        ap.error('need --prompt or --translate')
    prompt = user if a.raw else chat_prompt(user, a.effort)
    ids = encode(prompt, a.model, a.tokenize)
    if a.ids_only:
        print(json.dumps(ids))
        return
    cache = os.path.join(os.path.dirname(os.path.abspath(a.engine)), 'qwen4_vocab.json')
    toks = load_tokens(a.model, cache)
    cmd = [a.engine, '--model', a.model, '--tokens', ' '.join(map(str, ids)), '--gen', str(a.gen), '--ctx', str(a.ctx), '--workers', str(a.workers),
           '--temp', str(a.temp), '--top-p', str(a.top_p), '--top-k', str(a.top_k)]
    hp = a.hot_load
    if hp is None and not a.no_hot:
        if 65536 < a.ctx <= 262144 and os.path.exists(DEFAULT_PROFILE_256K):
            hp = DEFAULT_PROFILE_256K
        elif os.path.exists(DEFAULT_PROFILE):
            hp = DEFAULT_PROFILE
    if hp and not a.no_hot:
        cmd += ['--hot-load', hp]
    cl = a.cold_load
    if cl is None and a.ctx > 65536 and os.path.exists(DEFAULT_COLD_256K):
        cl = DEFAULT_COLD_256K
    if cl and not a.no_preload:
        cmd += ['--cold-load', cl]
    if a.hot_save:
        cmd += ['--hot-save', a.hot_save]
    if a.cold_save:
        cmd += ['--cold-save', a.cold_save]
    if a.no_hot:
        cmd += ['--gpu-hot', '0']
    elif a.gpu_hot is not None:
        cmd += ['--gpu-hot', str(a.gpu_hot)]
    if a.promo_budget is not None:
        cmd += ['--promo-budget', str(a.promo_budget)]
    if a.no_preload:
        cmd += ['--no-preload']
    if a.bench:
        cmd.append('--bench')
    if a.profile:
        cmd.append('--profile')
    if a.stats:
        cmd.append('--stats')
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace')
    sys.stderr.write(r.stderr)
    lines = r.stdout.splitlines()
    for ln in lines:
        if ln.startswith(('[load]', '[preload]', '[prefill]', '[bench', '[profile', '[hot]', '[stats]', '[dump]')):
            print(ln)
    for ln in lines:
        if ln.startswith('[gen]'):
            out_ids = [int(x) for x in ln[6:].split()]
            print('--- tokens:', out_ids)
            text = decode(out_ids, toks)
            print('--- text:', text)
            break


if __name__ == '__main__':
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
    main()
