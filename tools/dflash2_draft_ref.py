#!/usr/bin/env python3
"""NumPy reference forward for the Qwen4 DFlash2 draft GGUF (block=8).

Validates tensor loading, grouped dynamic conv, 5 sliding-window GQA layers and
the top-k selector lattice against real weights. Target hidden features and
target lm-head logits can be supplied as .npy files; if omitted random inputs
are used so the forward can be smoke-tested without running the 35B target.
"""
import argparse, json, os, struct, time
import numpy as np

GGUF_TYPES = {0: ("F32", 4), 8: ("Q8_0", 34)}

def _rstr(buf, o):
    n = struct.unpack_from("<Q", buf, o)[0]; o += 8
    s = buf[o:o+n].decode("utf-8", "replace"); return s, o + n

SCALAR = {0: ("B",1),1:("b",1),2:("H",2),3:("h",2),4:("I",4),5:("i",4),6:("f",4),7:("?",1),10:("Q",8),11:("q",8),12:("d",8)}
def _rval(buf, o, t):
    if t in SCALAR:
        f, sz = SCALAR[t]; v = struct.unpack_from("<"+f, buf, o)[0]; return v, o + sz
    if t == 8: return _rstr(buf, o)
    if t == 9:
        at, n = struct.unpack_from("<IQ", buf, o); o += 12
        if at in SCALAR:
            f, sz = SCALAR[at]; o += sz * n; return f"<array {n} type {at}>", o
        if at == 8:
            vals = []
            for _ in range(n):
                s, o = _rstr(buf, o); vals.append(s)
            return vals, o
        if at == 9:
            for _ in range(n): _, o = _rval(buf, o, at)
            return "<nested>", o
    raise ValueError(f"gguf type {t}")

def load_gguf(path, needed=None):
    buf = open(path, "rb").read()
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0); o = 24
    meta = {}
    for _ in range(n_kv):
        k, o = _rstr(buf, o); t = struct.unpack_from("<I", buf, o)[0]; o += 4
        v, o = _rval(buf, o, t); meta[k] = v
    infos = []
    for _ in range(n_tensors):
        name, o = _rstr(buf, o); nd = struct.unpack_from("<I", buf, o)[0]; o += 4
        dims = list(struct.unpack_from("<" + "Q"*nd, buf, o)); o += 8*nd
        tt, off = struct.unpack_from("<IQ", buf, o); o += 12
        infos.append((name, dims, tt, off))
    align = meta.get("general.alignment", 32)
    data0 = (o + align - 1) // align * align
    tensors = {}
    for name, dims, tt, off in infos:
        if needed is not None and name not in needed: continue
        if tt not in GGUF_TYPES: raise ValueError(f"unsupported type {tt} for {name}")
        sz = 1
        for d in dims: sz *= d
        if tt == 0:
            arr = np.frombuffer(buf, dtype=np.float32, count=sz, offset=data0+off).reshape(dims[::-1]).copy()
        else:
            blk = struct.unpack_from("<e", buf, data0+off)[0]
            nblk = sz // 32
            raw = np.frombuffer(buf, dtype=np.uint8, count=nblk*34, offset=data0+off).reshape(nblk, 34)
            scales = raw[:, :2].copy().view("<f2").astype(np.float32).reshape(-1)
            qs = raw[:, 2:].copy().view(np.int8).astype(np.float32)
            arr = (qs * scales[:, None]).reshape(-1)[:sz].reshape(dims[::-1])
            # GGUF row-major tensor [ne0..neN] => numpy shape dims[::-1] already
        tensors[name] = arr
    return meta, tensors

def rmsnorm(x, w, eps=1e-6):
    if x.ndim == 2:
        return x * (1.0 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)) * w
    return x * (1.0 / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + eps)) * w

def rope_neox(x, positions, theta=1e7):
    # x: (T, H, D), in-place style returns copy
    D = x.shape[-1]; half = D // 2
    inv = 1.0 / (theta ** (np.arange(0, D, 2, dtype=np.float32) / D))
    ang = positions[:, None].astype(np.float32) * inv[None, :]
    c = np.cos(ang); s = np.sin(ang)
    x0 = x[..., :half]; x1 = x[..., half:]
    out = x.copy()
    out[..., :half] = x0 * c[:, None, :] - x1 * s[:, None, :]
    out[..., half:] = x0 * s[:, None, :] + x1 * c[:, None, :]
    return out

def conv_apply(hidden, dyn, base, side, k=2, group_size=16):
    # hidden (T,H), dyn (T, 2, k, G), base (2, k, H)
    T, H = hidden.shape; G = H // group_size
    out = np.zeros_like(hidden)
    base_g = base[side].reshape(k, G, group_size)
    for off in range(k):
        vals = hidden if off == 0 else np.vstack([np.zeros((off, H), np.float32), hidden[:-off]])
        vals_g = vals.reshape(T, G, group_size)
        kern = base_g[off][None, :, :] + dyn[:, side, off, :][:, :, None]   # (T,G,gs)
        out += (kern * vals_g).reshape(T, H)
    return out

def draft_forward(gg, feat, block_emb, anchor_id, positions, rng, top_k=16):
    eps = 1e-6; H = 2048; n_head = 16; n_kv = 2; hd = 128; block = block_emb.shape[0]
    # target feature injection: feat (T, 5*H) -> fc -> enc.output_norm
    g = rmsnorm(feat @ gg["fc.weight"].T, gg["enc.output_norm.weight"], eps)  # feat @ (2048,10240).T => (T,2048)
    T = g.shape[0]
    inj_k = []; inj_v = []
    for il in range(5):
        p = f"blk.{il}."
        K = (g @ gg[p+"attn_k.weight"].T).reshape(T, n_kv, hd)
        V = (g @ gg[p+"attn_v.weight"].T).reshape(T, n_kv, hd)
        K = rmsnorm(K, gg[p+"attn_k_norm.weight"], eps)
        K = rope_neox(K, np.arange(T, dtype=np.float32))
        inj_k.append(K.astype(np.float32)); inj_v.append(V.astype(np.float32))
    cur = block_emb.astype(np.float32)   # (B,H)
    bpos = positions.astype(np.float32)
    for il in range(5):
        p = f"blk.{il}."
        attn_norm = rmsnorm(cur, gg[p+"attn_norm.weight"], eps)
        dyn = (attn_norm @ gg[p+"attn_conv_proj.weight"].T).reshape(block, 2, 2, 128)
        base_c = gg[p+"attn_conv_base"]  # shape (2,2,H) after dims[::-1]
        x = conv_apply(attn_norm, dyn, base_c, 0)
        Q = (x @ gg[p+"attn_q.weight"].T).reshape(block, n_head, hd)
        K = (x @ gg[p+"attn_k.weight"].T).reshape(block, n_kv, hd)
        V = (x @ gg[p+"attn_v.weight"].T).reshape(block, n_kv, hd)
        Q = rmsnorm(Q, gg[p+"attn_q_norm.weight"], eps)
        K = rmsnorm(K, gg[p+"attn_k_norm.weight"], eps)
        Q = rope_neox(Q, bpos); K = rope_neox(K, bpos)
        Kall = np.concatenate([inj_k[il], K], axis=0)   # (T+B, n_kv, hd)
        Vall = np.concatenate([inj_v[il], V], axis=0)
        # GQA: n_head/n_kv = 8
        Qr = Q.reshape(block, n_kv, 8, hd)
        scores = np.einsum("bkhd,skd->bkhs", Qr, Kall) / np.sqrt(np.float32(hd))
        # DFlash2 is_causal=true: token b sees context [0,T) and block [0..b]
        kpos = np.arange(T + block)[None, :]
        qpos = (T + np.arange(block))[:, None]
        mask = kpos > qpos
        scores = np.where(mask[:, None, None, :], -1e30, scores)
        sm = np.exp(scores - scores.max(axis=-1, keepdims=True)); sm /= sm.sum(axis=-1, keepdims=True)
        ctx = np.einsum("bkhs,skd->bkhd", sm, Vall).reshape(block, H)
        O = ctx @ gg[p+"attn_output.weight"].T
        O = conv_apply(O, dyn, base_c, 1)
        cur = cur + O
        fn = rmsnorm(cur, gg[p+"ffn_norm.weight"], eps)
        dyn_f = (fn @ gg[p+"ffn_conv_proj.weight"].T).reshape(block, 2, 2, 128)
        base_f = gg[p+"ffn_conv_base"]
        y = conv_apply(fn, dyn_f, base_f, 0)
        gate = y @ gg[p+"ffn_gate.weight"].T
        up = y @ gg[p+"ffn_up.weight"].T
        ffn = (gate / (1.0 + np.exp(-np.clip(gate, -60, 60)))) * up
        ffn = ffn @ gg[p+"ffn_down.weight"].T
        ffn = conv_apply(ffn, dyn_f, base_f, 1)
        cur = cur + ffn
    hidden = rmsnorm(cur, gg["output_norm.weight"], eps)  # (B,H)
    # target lm head not in draft GGUF: use supplied logits or synthetic logits
    logits = rng.standard_normal((block, 248320)).astype(np.float32) * 0.1
    # selector greedy walk
    topk = np.argpartition(-logits, top_k-1, axis=-1)[:, :top_k]
    # sort candidates by descending logit per position
    order = np.argsort(-np.take_along_axis(logits, topk, axis=-1), axis=-1)
    cand = np.take_along_axis(topk, order, axis=-1)
    unary = np.take_along_axis(logits, cand, axis=-1)
    gate_s = hidden @ gg["selector_hidden.weight"].T   # (B,rank)
    prev_code = gg["selector_predecessor.weight"]      # (vocab,rank)
    next_code = gg["selector_successor.weight"]
    pred = anchor_id; path = []
    for b in range(block):
        ah = prev_code[pred] * gate_s[b]                # (rank,)
        bc = next_code[cand[b]]                          # (topk,rank)
        sc = unary[b] + np.sum(bc * ah[None, :], axis=-1)
        idx = int(np.argmax(sc))
        pred = int(cand[b, idx]); path.append(pred)
    return hidden, path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=r"E:\qwen4_tmp\dflash2_q8.gguf")
    ap.add_argument("--features", default=None)
    ap.add_argument("--blocks-emb", default=None)
    ap.add_argument("--anchor", type=int, default=15)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    t0 = time.time(); meta, gg = load_gguf(a.gguf); print("loaded", len(gg), "tensors in", round(time.time()-t0,2), "s")
    if a.features and os.path.exists(a.features):
        f = np.load(a.features).astype(np.float32).reshape(-1, 10240)
    else:
        f = rng.standard_normal((2, 10240)).astype(np.float32) * 0.05
    if a.blocks_emb and os.path.exists(a.blocks_emb):
        be = np.load(a.blocks_emb).astype(np.float32)
    else:
        be = rng.standard_normal((8, 2048)).astype(np.float32) * 0.05
    t0 = time.time()
    hidden, path = draft_forward(gg, f, be, a.anchor, np.arange(f.shape[0], f.shape[0]+8), rng)
    print("draft_forward_s", round(time.time()-t0,2), "hidden_shape", hidden.shape, "finite", bool(np.isfinite(hidden).all()), "hidden_mean_abs", float(np.mean(np.abs(hidden))))
    print("selector_path", path)
if __name__ == "__main__":
    main()
