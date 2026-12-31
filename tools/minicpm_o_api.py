#!/usr/bin/env python3
"""OpenAI-compatible local API server for MiniCPM-o 5.5 (qwen35moe, self-developed moe-forge C++/CUDA engine).

Inference runs entirely in build/moe-forge-qwen4-batch.exe by default (batched prefill; --serve persistent stdio protocol).
Use --engine build/moe-forge-qwen4.exe to run the preserved single-token version.
This file provides a self-written Qwen4 byte-level BPE tokenizer (reading tokenizer.ggml.* from
the GGUF), chat template, and an OpenAI-compatible /v1/chat/completions + /v1/completions HTTP API.
No llama.cpp / vLLM runtime is used.
"""
import argparse, codecs, hashlib, json, os, re, struct, subprocess, sys, threading, time, unicodedata, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = r"D:\AI\models\MiniCPM-o-5_5-gguf\MiniCPM-o-5_5-Q4_K_M.gguf"
DEFAULT_ENGINE = os.path.join(ROOT, "build", "moe-forge-qwen35-batch.exe")
DEFAULT_HOT_256K = ""
DEFAULT_COLD_256K = ""
DEFAULT_HOT = ""
DEFAULT_TOK_CACHE = os.path.join(ROOT, "build", "minicpm_tokenizer_cache.json")
MODEL_ID = "minicpm-o-5_5-q4_k_m"

_TYPE_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def _rs(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n)

def _skip_value(f, t):
    if t in _TYPE_SIZES:
        f.seek(_TYPE_SIZES[t], 1)
    elif t == 8:
        _rs(f)
    elif t == 9:
        at, n = struct.unpack("<IQ", f.read(12))
        if at == 8:
            for _ in range(n):
                _rs(f)
        else:
            f.seek(_TYPE_SIZES.get(at, 0) * n, 1)
    else:
        raise ValueError("bad gguf type %d" % t)

def _parse_gguf_tokenizer(model_path):
    tokens = merges = token_types = None
    eos = 248046
    with open(model_path, "rb") as f:
        f.read(4)
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        for _ in range(nkv):
            k = _rs(f).decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
                at, n = struct.unpack("<IQ", f.read(12))
                if at == 8:
                    arr = [_rs(f).decode("utf-8", "replace") for _ in range(n)]
                else:
                    fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[at]
                    arr = list(struct.unpack("<" + fmt * n, f.read(_TYPE_SIZES[at] * n)))
                if k == "tokenizer.ggml.tokens": tokens = arr
                elif k == "tokenizer.ggml.merges": merges = arr
                else: token_types = arr
            elif k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.bos_token_id"):
                if t == 4: eos = struct.unpack("<I", f.read(4))[0]
                elif t == 5: eos = struct.unpack("<i", f.read(4))[0]
                else: _skip_value(f, t)
            else:
                _skip_value(f, t)
    if tokens is None or merges is None:
        raise RuntimeError("GGUF tokenizer.ggml.tokens/merges missing")
    return {"tokens": tokens, "merges": merges, "token_types": token_types or [], "eos": eos}

def load_tokenizer_data(model_path, cache_path):
    if cache_path and os.path.exists(cache_path) and os.path.getmtime(cache_path) >= os.path.getmtime(model_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)
    data = _parse_gguf_tokenizer(model_path)
    if cache_path:
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
            os.replace(tmp, cache_path)
        except Exception as e:
            sys.stderr.write("[tokenizer] cache write failed: %s\n" % e)
    return data

class Qwen4Tokenizer:
    def __init__(self, data):
        self.tokens = data["tokens"]
        self.merges = data["merges"]
        self.eos_id = int(data.get("eos", 248046))
        self.vocab = {}
        for i, s in enumerate(self.tokens):
            self.vocab.setdefault(s, i)
        self.ranks = {}
        for r, m in enumerate(self.merges):
            a, b = m.split(" ", 1)
            self.ranks[(a, b)] = r
        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256 + n); n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self.u2b = {chr(c): b for b, c in zip(bs, cs)}
        self._bpe_cache = {}
        self._cat_cache = {}
        self.IM_START = self.vocab.get("<|im_start|>", 248045)
        self.IM_END = self.vocab.get("<|im_end|>", 248046)
        self.THINK_START = self.vocab.get("<think>", 248068)
        self.THINK_END = self.vocab.get("</think>", 248069)
        self.TOOL_CALL_START = self.vocab.get("<tool_call>", 248058)
        self.TOOL_CALL_END = self.vocab.get("</tool_call>", 248059)
        self.EOS = self.eos_id

    def _cat(self, ch):
        c = self._cat_cache.get(ch)
        if c is None:
            c = unicodedata.category(ch)
            self._cat_cache[ch] = c
        return c
    def _is_L(self, ch): return self._cat(ch)[0] == "L"
    def _is_M(self, ch): return self._cat(ch)[0] == "M"
    def _is_N(self, ch): return self._cat(ch)[0] == "N"

    def _pre_split(self, text):
        s = text; n = len(s); i = 0; out = []
        while i < n:
            c = s[i]
            if c == "'" and i + 1 < n:
                c1 = s[i + 1].lower()
                if c1 in ("s", "t", "m", "d"):
                    out.append(s[i:i + 2]); i += 2; continue
                if i + 2 < n and s[i + 1].lower() in ("r", "v") and s[i + 2].lower() == "e":
                    out.append(s[i:i + 3]); i += 3; continue
                if i + 2 < n and c1 == "l" and s[i + 2].lower() == "l":
                    out.append(s[i:i + 3]); i += 3; continue
            if self._is_L(c) or self._is_M(c):
                j = i + 1
                while j < n and (self._is_L(s[j]) or self._is_M(s[j])): j += 1
                out.append(s[i:j]); i = j; continue
            if c not in "\r\n" and not self._is_N(c) and i + 1 < n and (self._is_L(s[i + 1]) or self._is_M(s[i + 1])):
                j = i + 2
                while j < n and (self._is_L(s[j]) or self._is_M(s[j])): j += 1
                out.append(s[i:j]); i = j; continue
            if self._is_N(c):
                out.append(c); i += 1; continue
            j = i
            if c == " " and i + 1 < n:
                c1 = s[i + 1]
                if (not c1.isspace()) and (not self._is_L(c1)) and (not self._is_M(c1)) and (not self._is_N(c1)):
                    j = i + 1
            if j < n and (not s[j].isspace()) and (not self._is_L(s[j])) and (not self._is_M(s[j])) and (not self._is_N(s[j])):
                k = j + 1
                while k < n:
                    ck = s[k]
                    if ck.isspace() or self._is_L(ck) or self._is_M(ck) or self._is_N(ck): break
                    k += 1
                while k < n and s[k] in "\r\n": k += 1
                out.append(s[i:k]); i = k; continue
            if c.isspace():
                w = i + 1
                while w < n and s[w].isspace(): w += 1
                last_nl = -1
                for t in range(i, w):
                    if s[t] in "\r\n": last_nl = t
                if last_nl >= 0:
                    end = last_nl + 1
                elif w == n:
                    end = w
                elif w - i >= 2:
                    end = w - 1
                else:
                    end = w
                out.append(s[i:end]); i = end; continue
            out.append(c); i += 1
        return out

    def _bpe(self, bstr):
        hit = self._bpe_cache.get(bstr)
        if hit is not None:
            return hit
        if bstr in self.vocab:
            r = [self.vocab[bstr]]
            if len(self._bpe_cache) < 200000: self._bpe_cache[bstr] = r
            return r
        word = list(bstr)
        ranks = self.ranks
        while len(word) > 1:
            best_r = None; best_i = -1; best_p = None
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                r = ranks.get(p)
                if r is not None and (best_r is None or r < best_r):
                    best_r = r; best_i = i; best_p = p
            if best_i < 0: break
            new = []; i = 0; L = len(word)
            a, b = best_p
            while i < L:
                if i + 1 < L and word[i] == a and word[i + 1] == b:
                    new.append(a + b); i += 2
                else:
                    new.append(word[i]); i += 1
            word = new
        ids = []
        for w in word:
            tid = self.vocab.get(w)
            if tid is None:
                for ch in w:
                    v = self.vocab.get(ch)
                    if v is not None: ids.append(v)
            else:
                ids.append(tid)
        if len(self._bpe_cache) < 200000: self._bpe_cache[bstr] = ids
        return ids

    def encode_text(self, text):
        ids = []
        for piece in self._pre_split(text):
            bstr = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            ids.extend(self._bpe(bstr))
        return ids

    def token_bytes(self, tid):
        if tid < 0 or tid >= len(self.tokens): return b""
        s = self.tokens[tid]
        try:
            if all(ch in self.u2b for ch in s):
                return bytes(self.u2b[ch] for ch in s)
        except Exception:
            pass
        return s.encode("utf-8")

    def decode(self, ids):
        return b"".join(self.token_bytes(int(i)) for i in ids).decode("utf-8", "replace")

    def chat_prompt(self, messages, effort="off", tools=None):
        """MiniCPM-o 5.5 chat template (text-only; enable_thinking default off)."""
        enable_thinking = effort not in ("off", None, "")
        def render_content(content, is_sys=False):
            if content is None: return ""
            if isinstance(content, str): return content
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, str): parts.append(item)
                    elif isinstance(item, dict):
                        if item.get("type") == "text" or "text" in item:
                            parts.append(str(item.get("text", "")))
                        elif item.get("type") in ("image", "image_url") or "image" in item:
                            parts.append("(<image>./</image>)")
                        elif item.get("type") in ("audio", "input_audio") or "audio" in item:
                            parts.append("<audio>./</audio>")
                return "\n".join(parts)
            return str(content)
        ids = []
        start = 0
        if tools and isinstance(tools, list):
            sys_txt = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
            for tool in tools:
                sys_txt += "\n" + json.dumps(tool, ensure_ascii=False)
            sys_txt += ("\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
                        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
                        "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
                        "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner "
                        "<function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n"
                        "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
                        "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
            if messages and messages[0].get("role") == "system":
                c = render_content(messages[0].get("content"), True).strip()
                if c: sys_txt += "\n\n" + c
                start = 1
            ids += [self.IM_START] + self.encode_text("system\n") + self.encode_text(sys_txt) + [self.IM_END] + self.encode_text("\n")
        elif messages and messages[0].get("role") == "system":
            c = render_content(messages[0].get("content"), True).strip()
            ids += [self.IM_START] + self.encode_text("system\n") + self.encode_text(c) + [self.IM_END] + self.encode_text("\n")
            start = 1
        last_user = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user": last_user = i
        prefix_len = len(ids)
        i = start
        while i < len(messages):
            m = messages[i]
            role = m.get("role")
            content = _content_text(m.get("content"))
            if role == "user":
                ids += [self.IM_START] + self.encode_text("user\n") + self.encode_text(render_content(m.get("content"))) + [self.IM_END] + self.encode_text("\n")
                if i == last_user: prefix_len = len(ids)
            elif role == "assistant":
                reasoning = m.get("reasoning_content") or m.get("reasoning") or ""
                if isinstance(reasoning, str) and reasoning:
                    pass
                elif "</think>" in content:
                    parts = content.split("</think>", 1)
                    reasoning = parts[0].rstrip("\n").split("<think>")[-1].lstrip("\n")
                    content = parts[1].lstrip("\n")
                ids += [self.IM_START] + self.encode_text("assistant\n") + [self.THINK_START] + self.encode_text("\n")
                if reasoning: ids += self.encode_text(reasoning + "\n")
                ids += [self.THINK_END] + self.encode_text("\n\n")
                ids += self.encode_text(content)
                tcs = m.get("tool_calls") or []
                if isinstance(tcs, list):
                    for tc in tcs:
                        fn = tc.get("function") if isinstance(tc, dict) and isinstance(tc.get("function"), dict) else tc
                        name = str(fn.get("name", ""))
                        args = fn.get("arguments", {})
                        if isinstance(args, str):
                            try: args = json.loads(args)
                            except Exception: args = {"input": args} if args else {}
                        if not isinstance(args, dict): args = {"input": args}
                        ids += [self.TOOL_CALL_START] + self.encode_text("\n<function=" + name + ">\n")
                        for k, v in args.items():
                            ids += self.encode_text("<parameter=" + str(k) + ">\n" + (v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)) + "\n</parameter>\n")
                        ids += self.encode_text("</function>\n") + [self.TOOL_CALL_END]
                ids += [self.IM_END] + self.encode_text("\n")
            elif role == "tool":
                ids += [self.IM_START] + self.encode_text("user\n")
                while i < len(messages) and messages[i].get("role") == "tool":
                    c = _content_text(messages[i].get("content"))
                    ids += self.encode_text("<tool_response>\n") + self.encode_text(c) + self.encode_text("\n</tool_response>")
                    i += 1
                ids += [self.IM_END] + self.encode_text("\n")
                continue
            else:
                ids += [self.IM_START] + self.encode_text(str(role or "user") + "\n") + self.encode_text(content) + [self.IM_END] + self.encode_text("\n")
                if i == last_user: prefix_len = len(ids)
            i += 1
        ids += [self.IM_START] + self.encode_text("assistant\n")
        if enable_thinking:
            ids += [self.THINK_START] + self.encode_text("\n")
        else:
            ids += [self.THINK_START] + self.encode_text("\n\n") + [self.THINK_END] + self.encode_text("\n\n")
        return ids, prefix_len

    def chat_tokens(self, messages, effort="off", tools=None):
        return self.chat_prompt(messages, effort, tools)[0]

def _render_tools(tools):
    out = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and "function" in tool:
            obj = tool
        elif "function" in tool:
            obj = {"type": "function", "function": tool["function"]}
        else:
            obj = {"type": "function", "function": tool}
        out += json.dumps(obj, ensure_ascii=False) + "\n"
    out += ("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
            "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
            "{parameter-value}\n</parameter>\n</function>\n</tool_call>")
    return out

def _content_text(content):
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str): parts.append(p)
            elif isinstance(p, dict) and p.get("type") in ("text", "input_text"):
                parts.append(str(p.get("text", "")))
        return "".join(parts)
    return str(content)

class EngineError(Exception): pass

class EngineClient:
    def __init__(self, args):
        self.args = args
        cmd = [args.engine, "--model", args.model, "--serve", "--ctx", str(args.ctx),
               "--workers", str(args.workers), "--prio", str(args.prio)]
        if "batch" in os.path.basename(args.engine).lower():
            pb = getattr(args, "prefill_batch", None)
            cmd += ["--prefill-batch", str(512 if pb is None else pb)]
            if getattr(args, "gpu_kv_prefix", None) is not None:
                cmd += ["--gpu-kv-prefix", str(args.gpu_kv_prefix)]
            if getattr(args, "snapshot_dir", None):
                cmd += ["--snapshot-dir", args.snapshot_dir]
        if args.hot_load:
            cmd += ["--hot-load", args.hot_load]
        if args.cold_load and not args.no_preload:
            cmd += ["--cold-load", args.cold_load]
        if args.no_preload: cmd.append("--no-preload")
        if args.no_hot: cmd.append("--no-hot")
        elif args.gpu_hot is not None: cmd += ["--gpu-hot", str(args.gpu_hot)]
        if args.promo_budget is not None: cmd += ["--promo-budget", str(args.promo_budget)]
        sys.stderr.write("[api] starting engine: " + " ".join(cmd) + "\n"); sys.stderr.flush()
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1)
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError("engine exited before READY (code=%s)" % self.p.poll())
            ln = ln.rstrip("\r\n")
            if ln == "[api] READY":
                break
            if ln:
                sys.stderr.write(ln + "\n")
        sys.stderr.write("[api] engine loaded (ctx=%d)\n" % args.ctx); sys.stderr.flush()

    def close(self):
        try:
            if self.p and self.p.poll() is None:
                self.p.stdin.write("QUIT\n"); self.p.stdin.flush()
                self.p.wait(timeout=10)
        except Exception:
            try: self.p.kill()
            except Exception: pass

    def _send(self, line):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()

    def _read_reply(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise EngineError("engine process exited")
            ln = ln.strip()
            if ln.startswith("PROGRESS "):
                sys.stderr.write("[engine] " + ln + "\n"); sys.stderr.flush(); continue
            return ln

    def reset(self):
        self._send("RESET")
        r = self._read_reply()
        if not r.startswith("OK"):
            raise EngineError(r[4:] if r.startswith("ERR ") else r)

    def load(self, key):
        self._send("LOAD " + key)
        r = self._read_reply()
        if r.startswith("OK "):
            return int(r.split()[1])
        if r.startswith("ERR no_snapshot"):
            return None
        raise EngineError(r[4:] if r.startswith("ERR ") else r)

    def save(self, key):
        self._send("SAVE " + key)
        r = self._read_reply()
        return r.startswith("OK ")

    def prefill(self, ids):
        if not ids: return
        self._send("PREFILL %d %s" % (len(ids), " ".join(str(int(x)) for x in ids)))
        r = self._read_reply()
        if not r.startswith("OK"):
            raise EngineError(r[4:] if r.startswith("ERR ") else r)

    def cancel(self):
        try:
            self._send("CANCEL")
        except Exception:
            pass

    def generate_iter(self, max_tokens, temp, top_p, top_k, seed):
        self._send("GENSTEP %d %.6g %.6g %d %d" % (int(max_tokens), float(temp), float(top_p), int(top_k), int(seed)))
        self.last_generated = 0
        self.last_canceled = ""
        count = 0
        recent = []
        guard_periods = tuple(range(1, 33)) + (48, 64, 96, 128)
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise EngineError("engine process exited")
            ln = ln.strip()
            if ln.startswith("TOK "):
                tid = int(ln[4:])
                count += 1
                recent.append(tid)
                yield tid
                if len(recent) >= 96:
                    tail = recent[-32:]
                    hit = False
                    for p in guard_periods:
                        if len(recent) >= 32 + p and recent[-32 - p:-p] == tail:
                            hit = True; break
                    if hit:
                        self.last_canceled = "repeat"
                        self._send("CANCEL")
                        sys.stderr.write("[api] repeat guard: canceling runaway generation at token %d\n" % count); sys.stderr.flush()
                        while True:
                            l2 = self.p.stdout.readline()
                            if not l2:
                                raise EngineError("engine process exited")
                            l2 = l2.strip()
                            if l2.startswith("DONE "):
                                parts = l2.split()
                                self.last_generated = count
                                return
                            elif l2.startswith("ERR "):
                                raise EngineError(l2[4:])
                            elif l2:
                                sys.stderr.write("[engine] " + l2 + "\n"); sys.stderr.flush()
            elif ln.startswith("DONE "):
                parts = ln.split()
                self.last_generated = int(parts[1]) if len(parts) > 1 else count
                return
            elif ln.startswith("ERR "):
                raise EngineError(ln[4:])
            elif ln:
                sys.stderr.write("[engine] " + ln + "\n"); sys.stderr.flush()

    def generate(self, max_tokens, temp, top_p, top_k, seed):
        return list(self.generate_iter(max_tokens, temp, top_p, top_k, seed))


def _parse_tool_calls(text):
    """Parse Qwen4 <tool_call><function=name><parameter=k>v</parameter></function></tool_call> blocks."""
    calls = []; parts = []; pos = 0; n = len(text)
    while pos < n:
        i = text.find("<tool_call>", pos)
        if i < 0:
            parts.append(text[pos:]); break
        parts.append(text[pos:i])
        j = text.find("</tool_call>", i + 11)
        if j < 0:
            parts.append(text[i:]); break
        block = text[i + 11:j]
        pos = j + 12
        name = ""
        m = re.search(r"<function=([^>\r\n]+)>", block)
        if m:
            name = m.group(1).strip()
        if not name:
            m2 = re.search(r"<function=([A-Za-z0-9_.\-]+)\s*\(", block)
            if m2: name = m2.group(1)
        args = {}
        pmatches = re.findall(r"<parameter=([^>\r\n]+)>(.*?)</parameter>", block, re.S)
        if pmatches:
            for k, raw in pmatches:
                if raw.startswith("\n"): raw = raw[1:]
                if raw.endswith("\n"): raw = raw[:-1]
                try:
                    v = json.loads(raw)
                except Exception:
                    v = raw
                args[k.strip()] = v
        elif name:
            # fallback for malformed <function=name({...})</parameter></function>
            m3 = re.search(r"<function=" + re.escape(name) + r"\s*\((.*)", block, re.S)
            if m3:
                s = m3.group(1)
                a = s.find("{"); b = s.rfind("}")
                if a >= 0 and b > a:
                    frag = s[a:b+1]
                    try: args = json.loads(frag)
                    except Exception:
                        try: args = json.loads(frag.replace("\n", " ").replace("'", '"'))
                        except Exception: args = {"input": s[:a].strip()}
                else:
                    args = {"input": s.strip()}
        if not name:
            parts.append(text[i:j+12]); continue
        cid = "call_" + uuid.uuid4().hex[:24]
        calls.append({"id": cid, "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}})
    content = "".join(parts).strip()
    if calls and not content:
        content = None
    return content, calls

PREFIX_CACHE = {"key": None, "len": 0}
LAST_CACHE = {"key": None, "len": 0, "tokens": []}

def _prefix_key(ids, length):
    h = hashlib.sha256()
    h.update(struct.pack("<I", length))
    if length:
        h.update(struct.pack("<%di" % length, *ids[:length]))
    return h.hexdigest()[:24]

def engine_prepare_locked(prompt_ids, sys_prefix_len):
    """Run prefix-cache lookup / prefill / snapshot save. Caller must hold ENG_LOCK."""
    global PREFIX_CACHE, LAST_CACHE
    t0 = time.time()
    n = len(prompt_ids)
    use_cache = ARGS.ctx > 65536
    sys_key = None
    if use_cache and 64 <= sys_prefix_len <= n:
        sys_key = "sys:" + _prefix_key(prompt_ids, sys_prefix_len)
    full_key = ("full:" + _prefix_key(prompt_ids, n)) if (use_cache and n >= 64) else None
    loaded_len = 0; source = "fresh"; saved_full = False; cached_tokens = 0
    if use_cache and LAST_CACHE.get("key") and LAST_CACHE["len"] <= n and \
       prompt_ids[:LAST_CACHE["len"]] == LAST_CACHE["tokens"]:
        p = ENGINE.load(LAST_CACHE["key"])
        if p is not None and p == LAST_CACHE["len"]:
            loaded_len = p; source = "last"; cached_tokens = p
        else:
            LAST_CACHE = {"key": None, "len": 0, "tokens": []}
    if loaded_len == 0 and use_cache and sys_key:
        if PREFIX_CACHE.get("key") == sys_key and PREFIX_CACHE.get("len") == sys_prefix_len:
            p = ENGINE.load(sys_key)
            if p is not None and p == sys_prefix_len:
                loaded_len = p; source = "sys"; cached_tokens = p
            else:
                PREFIX_CACHE = {"key": None, "len": 0}
    if loaded_len == 0 and use_cache and sys_key and 0 < sys_prefix_len < n:
        # Try an in-memory or on-disk system-prefix snapshot before redoing the big system prefill.
        p = ENGINE.load(sys_key)
        if p is not None and p == sys_prefix_len:
            PREFIX_CACHE = {"key": sys_key, "len": sys_prefix_len}
            loaded_len = p; source = "sys"; cached_tokens = p
    if loaded_len == 0:
        ENGINE.reset()
        if use_cache and sys_key and 0 < sys_prefix_len < n:
            ENGINE.prefill(prompt_ids[:sys_prefix_len])
            if ENGINE.save(sys_key):
                PREFIX_CACHE = {"key": sys_key, "len": sys_prefix_len}
            loaded_len = sys_prefix_len; source = "fresh+sys"
    if loaded_len < n:
        ENGINE.prefill(prompt_ids[loaded_len:])
    if full_key and not (LAST_CACHE.get("key") == full_key and loaded_len == n):
        if ENGINE.save(full_key):
            LAST_CACHE = {"key": full_key, "len": n, "tokens": list(prompt_ids)}
            saved_full = True
    t_pref = time.time() - t0
    return {"loaded_len": loaded_len, "cached_tokens": cached_tokens, "source": source,
            "saved_full": saved_full, "t_pref": t_pref, "prefilled": n - loaded_len, "n": n}

def _clear_caches_on_error():
    global PREFIX_CACHE, LAST_CACHE
    PREFIX_CACHE = {"key": None, "len": 0}
    LAST_CACHE = {"key": None, "len": 0, "tokens": []}

def engine_generate(prompt_ids, sys_prefix_len, max_tokens, temp, top_p, top_k, seed):
    with ENG_LOCK:
        try:
            info = engine_prepare_locked(prompt_ids, sys_prefix_len)
            tg = time.time()
            toks = ENGINE.generate(max_tokens, temp, top_p, top_k, seed)
            generated = getattr(ENGINE, "last_generated", len(toks))
            sys.stderr.write("[api] gen: source=%s cached=%d loaded=%d prefilled=%d save_full=%s prefill=%.2fs generate=%.2fs tokens=%d\n" % (
                info["source"], info["cached_tokens"], info["loaded_len"], info["prefilled"], info["saved_full"],
                info["t_pref"], time.time() - tg, len(toks))); sys.stderr.flush()
            return toks, generated, info["cached_tokens"]
        except EngineError:
            _clear_caches_on_error()
            raise

TOK = None
ENGINE = None
ENG_LOCK = threading.Lock()
ARGS = None

def _sse(handler, obj):
    data = "data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n\n"
    handler.wfile.write(data.encode("utf-8")); handler.wfile.flush()

def _finish_text_stop(text, stops):
    if not stops: return text, False
    best = None
    for s in stops:
        if not s: continue
        i = text.find(s)
        if i >= 0 and (best is None or i < best[0]): best = (i, s)
    if best is None: return text, False
    return text[:best[0]], True

class ApiHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "moe-forge-qwen4-api/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[http] %s - %s\n" % (self.address_string(), fmt % args)); sys.stderr.flush()

    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        try: self.wfile.write(body)
        except Exception: pass

    def _error(self, status, msg, typ="invalid_request_error"):
        self._send_json({"error": {"message": msg, "type": typ, "param": None, "code": None}}, status)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/"):
            self._send_json({"status": "ok", "engine": "moe-forge-qwen4", "ctx": ARGS.ctx, "model": MODEL_ID})
        elif path == "/v1/models":
            self._send_json({"object": "list", "data": [{"id": MODEL_ID, "object": "model", "created": int(time.time()), "owned_by": "moe-forge"}]})
        else:
            self._error(404, "not found: " + path)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._error(400, "invalid JSON: %s" % e); return
        if path == "/v1/chat/completions":
            self._handle_chat(body)
        elif path == "/v1/completions":
            self._handle_completions(body)
        else:
            self._error(404, "not found: " + path)

    def _parse_common(self, body):
        max_tokens = body.get("max_tokens", body.get("max_completion_tokens", 512))
        try: max_tokens = int(max_tokens)
        except Exception: max_tokens = 512
        if max_tokens < 0: max_tokens = 0
        temp = body.get("temperature", 0.0)
        top_p = body.get("top_p", 1.0)
        top_k = body.get("top_k", 0)
        seed = body.get("seed", 1234)
        try: temp = float(temp); top_p = float(top_p); top_k = int(top_k); seed = int(seed)
        except Exception: raise ValueError("bad sampling parameters")
        stops = body.get("stop", [])
        if isinstance(stops, str): stops = [stops]
        elif not isinstance(stops, list): stops = []
        stops = [str(s) for s in stops if s is not None and str(s) != ""]
        return max_tokens, temp, top_p, top_k, seed, stops

    def _handle_chat(self, body):
        try:
            messages = body.get("messages", [])
            if not isinstance(messages, list) or not messages:
                self._error(400, "messages must be a non-empty list"); return
            max_tokens, temp, top_p, top_k, seed, stops = self._parse_common(body)
            tmpl_kwargs = body.get("chat_template_kwargs") or {}
            effort = body.get("reasoning_effort", tmpl_kwargs.get("reasoning_effort"))
            if effort is None: effort = "off"
            if effort not in ("off", "low", "high", "xhigh"):
                self._error(400, "reasoning_effort must be off/low/high/xhigh"); return
            tools = body.get("tools")
            if not isinstance(tools, list): tools = None
            prompt_ids, prefix_len = TOK.chat_prompt(messages, effort, tools)
        except Exception as e:
            self._error(400, "bad request: %s" % e); return
        if len(prompt_ids) >= ARGS.ctx:
            self._error(400, "prompt too long: %d tokens >= ctx %d" % (len(prompt_ids), ARGS.ctx)); return
        stream = bool(body.get("stream", False))
        model = str(body.get("model") or MODEL_ID)
        cid = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())
        n_tools = len(tools) if tools else 0
        mlens = []
        for m in messages[:8]:
            try: mlens.append("%s:%d" % (m.get("role", "?"), len(_content_text(m.get("content")))))
            except Exception: pass
        sys.stderr.write("[api] chat request: prompt_tokens=%d prefix=%d messages=%d(%s) tools=%d max_tokens=%d stream=%s effort=%s\n" % (
            len(prompt_ids), prefix_len, len(messages), ",".join(mlens), n_tools, max_tokens, stream, effort)); sys.stderr.flush()
        if not stream:
            try:
                toks, generated, cached_tokens = engine_generate(prompt_ids, prefix_len, max_tokens, temp, top_p, top_k, seed)
            except EngineError as e:
                self._error(500, "engine error: %s" % e, "server_error"); return
            raw_text = TOK.decode(toks)
            raw_text, hit_stop = _finish_text_stop(raw_text, stops)
            content, tool_calls = _parse_tool_calls(raw_text)
            if tool_calls:
                finish = "tool_calls"
            else:
                finish = "stop" if (hit_stop or generated < max_tokens) else "length"
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(toks), "total_tokens": len(prompt_ids) + len(toks),
                     "prompt_tokens_details": {"cached_tokens": cached_tokens}}
            sys.stderr.write("[api] chat done: tokens=%d finish=%s tool_calls=%d\n" % (len(toks), finish, len(tool_calls))); sys.stderr.flush()
            msg = {"role": "assistant", "content": content}
            if tool_calls: msg["tool_calls"] = tool_calls
            self._send_json({"id": cid, "object": "chat.completion", "created": created, "model": model,
                             "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})
            return

        # ---- true incremental SSE streaming ----
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        def send_delta(delta, finish=None):
            _sse(self, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
        def send_content(txt):
            if txt:
                send_delta({"content": txt})

        toks = []
        raw_bytes = bytearray()
        emitted_len = 0
        tool_started = False
        hit_stop = False
        canceled = None
        content_error = None
        cached_tokens = 0
        t_gen = 0.0
        max_stop_len = max([len(s) for s in stops] + [0])
        holdback = max(10, max_stop_len)
        try:
            send_delta({"role": "assistant"})
            with ENG_LOCK:
                try:
                    info = engine_prepare_locked(prompt_ids, prefix_len)
                    cached_tokens = info["cached_tokens"]
                    tg = time.time()
                    gen = ENGINE.generate_iter(max_tokens, temp, top_p, top_k, seed)
                    try:
                        for tok in gen:
                            toks.append(tok)
                            raw_bytes.extend(TOK.token_bytes(tok))
                            cur_dec = bytes(raw_bytes).decode("utf-8", "ignore")
                            if not tool_started and stops:
                                stop_at = None
                                for s in stops:
                                    if not s: continue
                                    pos = cur_dec.find(s)
                                    if pos >= 0 and (stop_at is None or pos < stop_at):
                                        stop_at = pos
                                if stop_at is not None:
                                    if stop_at > emitted_len:
                                        send_content(cur_dec[emitted_len:stop_at]); emitted_len = stop_at
                                    hit_stop = True
                                    canceled = "stop"
                                    ENGINE.cancel()
                                    try:
                                        for _ in gen: pass
                                    except Exception: pass
                                    break
                            if not tool_started:
                                tp = cur_dec.find("<tool_call>")
                                if tp >= 0:
                                    if tp > emitted_len:
                                        send_content(cur_dec[emitted_len:tp]); emitted_len = tp
                                    tool_started = True
                                else:
                                    # Hold only a tail that could be the start of the tool-call marker (or stop sequence)
                                    mh = 0
                                    for h in range(min(10, len(cur_dec)), 0, -1):
                                        if cur_dec.endswith("<tool_call>"[:h]):
                                            mh = h; break
                                    if stops:
                                        mh = max(mh, holdback - 1)
                                    safe = max(emitted_len, len(cur_dec) - mh)
                                    if safe > emitted_len:
                                        send_content(cur_dec[emitted_len:safe]); emitted_len = safe
                            # runaway repetition guard lives in EngineClient.generate_iter
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                        canceled = "disconnect"
                        ENGINE.cancel()
                        try:
                            for _ in gen: pass
                        except Exception: pass
                        raise
                    generated = len(toks) if canceled else getattr(ENGINE, "last_generated", len(toks))
                    t_gen = time.time() - tg
                    sys.stderr.write("[api] gen: source=%s cached=%d loaded=%d prefilled=%d save_full=%s prefill=%.2fs generate=%.2fs tokens=%d%s\n" % (
                        info["source"], info["cached_tokens"], info["loaded_len"], info["prefilled"], info["saved_full"],
                        info["t_pref"], t_gen, len(toks), (" canceled=" + canceled) if canceled else "")); sys.stderr.flush()
                except EngineError:
                    _clear_caches_on_error()
                    raise
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            sys.stderr.write("[api] client disconnected during stream (canceled=%s tokens=%d)\n" % (canceled, len(toks))); sys.stderr.flush()
            return
        except EngineError as e:
            content_error = e
        if content_error is not None:
            try:
                _sse(self, {"error": {"message": "engine error: %s" % content_error, "type": "server_error"}})
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            except Exception:
                pass
            return

        raw_full = bytes(raw_bytes).decode("utf-8", "replace")
        raw_text = raw_full
        raw_text, hit_stop2 = _finish_text_stop(raw_text, stops)
        hit_stop = hit_stop or hit_stop2
        content, tool_calls = _parse_tool_calls(raw_text)
        if canceled == "repeat":
            finish = "stop"
            tool_calls = []
        elif tool_calls:
            finish = "tool_calls"
        elif hit_stop or canceled:
            finish = "stop"
        else:
            finish = "stop" if len(toks) < max_tokens else "length"
        try:
            if not tool_started and not hit_stop and not canceled:
                # flush text withheld for tool-call detection
                tail = raw_full[emitted_len:]
                if tail:
                    send_content(tail); emitted_len = len(raw_full)
            elif not tool_started and not hit_stop and canceled:
                tail = raw_full[emitted_len:]
                if tail and canceled == "repeat":
                    send_content(tail); emitted_len = len(raw_full)
            if tool_calls:
                for ti, tc in enumerate(tool_calls):
                    _sse(self, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                                "choices": [{"index": 0, "delta": {"tool_calls": [{
                                    "index": ti, "id": tc["id"], "type": "function", "function": tc["function"]
                                }]}, "finish_reason": None}]})
            usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(toks), "total_tokens": len(prompt_ids) + len(toks),
                     "prompt_tokens_details": {"cached_tokens": cached_tokens}}
            send_delta({}, finish)
            if (body.get("stream_options") or {}).get("include_usage"):
                _sse(self, {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                            "choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            sys.stderr.write("[api] chat done: tokens=%d finish=%s tool_calls=%d%s\n" % (
                len(toks), finish, len(tool_calls), (" canceled=" + canceled) if canceled else "")); sys.stderr.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _handle_completions(self, body):
        try:
            prompt = body.get("prompt", "")
            if isinstance(prompt, list): prompt = "".join(map(str, prompt))
            prompt_ids = TOK.encode_text(str(prompt))
            max_tokens, temp, top_p, top_k, seed, stops = self._parse_common(body)
        except Exception as e:
            self._error(400, "bad request: %s" % e); return
        if len(prompt_ids) >= ARGS.ctx:
            self._error(400, "prompt too long: %d tokens >= ctx %d" % (len(prompt_ids), ARGS.ctx)); return
        stream = bool(body.get("stream", False))
        model = str(body.get("model") or MODEL_ID)
        cid = "cmpl-" + uuid.uuid4().hex[:24]; created = int(time.time())
        try:
            toks, generated, cached_tokens = engine_generate(prompt_ids, 0, max_tokens, temp, top_p, top_k, seed)
        except EngineError as e:
            self._error(500, "engine error: %s" % e, "server_error"); return
        text = TOK.decode(toks); text, hit_stop = _finish_text_stop(text, stops)
        finish = "stop" if (hit_stop or generated < max_tokens) else "length"
        usage = {"prompt_tokens": len(prompt_ids), "completion_tokens": len(toks), "total_tokens": len(prompt_ids) + len(toks),
                 "prompt_tokens_details": {"cached_tokens": cached_tokens}}
        if not stream:
            self._send_json({"id": cid, "object": "text_completion", "created": created, "model": model,
                             "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish}],
                             "usage": usage})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache"); self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()
        try:
            _sse(self, {"id": cid, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": None}]})
            _sse(self, {"id": cid, "object": "text_completion", "created": created, "model": model,
                        "choices": [{"text": "", "index": 0, "logprobs": None, "finish_reason": finish}]})
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

def main():
    global TOK, ENGINE, ARGS
    ap = argparse.ArgumentParser(description="OpenAI-compatible local API for MiniCPM-o 5.5 qwen35moe (moe-forge self-developed engine)")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--engine", default=DEFAULT_ENGINE, help="engine exe (default: batched qwen4 batch exe if present, else single-token exe)")
    ap.add_argument("--prefill-batch", type=int, default=None, help="batched prefill chunk size for batch engine (default 512; max 512; 0 = per-token)")
    ap.add_argument("--gpu-kv-prefix", type=int, default=None, help="large-ctx GPU KV prefix tokens for batch engine (default 16384; 0 disables)")
    ap.add_argument("--snapshot-dir", default=None, help="batch engine prefix snapshot disk cache directory (default E:/qwen4_snapshots)")
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--prio", type=int, default=2)
    ap.add_argument("--hot-load", default=None)
    ap.add_argument("--cold-load", default=None)
    ap.add_argument("--no-preload", action="store_true")
    ap.add_argument("--no-hot", action="store_true")
    ap.add_argument("--gpu-hot", type=int, default=None)
    ap.add_argument("--promo-budget", type=int, default=None)
    ap.add_argument("--tokenizer-cache", default=DEFAULT_TOK_CACHE)
    a = ap.parse_args()
    ARGS = a
    sys.stderr.write("[api] loading tokenizer from GGUF...\n"); sys.stderr.flush()
    TOK = Qwen4Tokenizer(load_tokenizer_data(a.model, a.tokenizer_cache))
    ENGINE = EngineClient(a)
    httpd = ThreadingHTTPServer((a.host, a.port), ApiHandler)
    httpd.daemon_threads = True
    sys.stderr.write("[api] OpenAI-compatible API ready: http://%s:%d/v1  (model=%s, ctx=%d)\n" % (a.host, a.port, MODEL_ID, a.ctx))
    sys.stderr.write("[api] endpoints: GET /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions\n"); sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close(); ENGINE.close()

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
