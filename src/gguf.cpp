#include "gguf.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace {
struct Reader {
    const uint8_t* p; const uint8_t* end; bool ok = true;
    template <typename T> T rd() { T v{}; if (p + sizeof(T) > end) { ok = false; return v; } memcpy(&v, p, sizeof(T)); p += sizeof(T); return v; }
    std::string rs() { uint64_t n = rd<uint64_t>(); if (!ok || p + n > end) { ok = false; return {}; } std::string s((const char*)p, (size_t)n); p += n; return s; }
    void skip(uint64_t n) { if (p + n > end) { ok = false; return; } p += n; }
};
}

bool GgufFile::open(const char* path, std::string& err) {
    close();
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) { err = "cannot open model file"; return false; }
    LARGE_INTEGER li; GetFileSizeEx(h, &li); size_ = (uint64_t)li.QuadPart;
    HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!m) { CloseHandle(h); err = "CreateFileMapping failed"; return false; }
    void* v = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (!v) { CloseHandle(m); CloseHandle(h); err = "MapViewOfFile failed"; return false; }
    file_ = h; mapping_ = m; base_ = (const uint8_t*)v;
    Reader r{base_, base_ + size_};
    uint32_t magic = r.rd<uint32_t>();
    if (magic != 0x46554747u) { err = "not a GGUF file"; return false; }
    uint32_t ver = r.rd<uint32_t>();
    uint64_t n_tensors = r.rd<uint64_t>(), n_kv = r.rd<uint64_t>();
    if (ver < 2 || ver > 3) { err = "unsupported GGUF version"; return false; }
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        std::string key = r.rs();
        uint32_t t = r.rd<uint32_t>();
        GgufMeta m; m.type = t;
        switch (t) {
            case 0: m.u = r.rd<uint8_t>(); break;
            case 1: m.i = r.rd<int8_t>(); break;
            case 2: m.u = r.rd<uint16_t>(); break;
            case 3: m.i = r.rd<int16_t>(); break;
            case 4: m.u = r.rd<uint32_t>(); break;
            case 5: m.i = r.rd<int32_t>(); break;
            case 6: m.f = r.rd<float>(); break;
            case 7: m.b = r.rd<uint8_t>() != 0; break;
            case 8: m.str = r.rs(); break;
            case 9: {
                uint32_t at = r.rd<uint32_t>(); uint64_t n = r.rd<uint64_t>();
                if (at == 8) { m.strs.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.strs.push_back(r.rs()); }
                else {
                    m.arr_type = at;
                    if (at == 0 || at == 7) { m.uarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.uarr.push_back(r.rd<uint8_t>()); }
                    else if (at == 1) { m.iarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.iarr.push_back(r.rd<int8_t>()); }
                    else if (at == 2) { m.uarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.uarr.push_back(r.rd<uint16_t>()); }
                    else if (at == 3) { m.iarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.iarr.push_back(r.rd<int16_t>()); }
                    else if (at == 4) { m.uarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.uarr.push_back(r.rd<uint32_t>()); }
                    else if (at == 5) { m.iarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.iarr.push_back(r.rd<int32_t>()); }
                    else if (at == 6) { m.farr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.farr.push_back(r.rd<float>()); }
                    else if (at == 10) { m.uarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.uarr.push_back(r.rd<uint64_t>()); }
                    else if (at == 11) { m.iarr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.iarr.push_back(r.rd<int64_t>()); }
                    else if (at == 12) { m.farr.reserve((size_t)n); for (uint64_t j = 0; j < n && r.ok; ++j) m.farr.push_back(r.rd<double>()); }
                    else { r.ok = false; break; }
                }
                break;
            }
            case 10: m.u = r.rd<uint64_t>(); break;
            case 11: m.i = r.rd<int64_t>(); break;
            case 12: m.f = r.rd<double>(); break;
            default: r.ok = false; break;
        }
        if (!r.ok) { err = "GGUF metadata parse error"; return false; }
        if (key == "general.alignment") alignment_ = (uint32_t)m.u;
        meta_.emplace(std::move(key), std::move(m));
    }
    tensors_.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors && r.ok; ++i) {
        GgufTensor t; t.name = r.rs(); t.ndims = r.rd<uint32_t>();
        if (t.ndims > 4) { r.ok = false; break; }
        t.n_elements = 1;
        for (uint32_t d = 0; d < t.ndims; ++d) { t.dims[d] = r.rd<uint64_t>(); t.n_elements *= t.dims[d]; }
        for (uint32_t d = t.ndims; d < 4; ++d) t.dims[d] = 1;
        t.type = r.rd<uint32_t>(); t.offset = r.rd<uint64_t>();
        int blk = ggml_blck_size(t.type), tsz = ggml_type_size(t.type);
        if (!blk || !tsz || t.n_elements % (uint64_t)blk) { err = "unsupported tensor type for " + t.name; return false; }
        t.n_bytes = t.n_elements / (uint64_t)blk * (uint64_t)tsz;
        tensor_index_[t.name] = (int)tensors_.size();
        tensors_.push_back(std::move(t));
    }
    if (!r.ok) { err = "GGUF tensor info parse error"; return false; }
    uint64_t pos = (uint64_t)(r.p - base_);
    uint64_t align = alignment_ ? alignment_ : 32;
    data_start_ = (pos + align - 1) / align * align;
    if (data_start_ > size_) { err = "bad data offset"; return false; }
    return true;
}

void GgufFile::close() {
    if (base_) { UnmapViewOfFile(base_); base_ = nullptr; }
    if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
    if (file_) { CloseHandle(file_); file_ = nullptr; }
}

const GgufTensor* GgufFile::tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}
int64_t GgufFile::get_i(const std::string& k, int64_t def) const {
    auto it = meta_.find(k); if (it == meta_.end()) return def;
    const auto& m = it->second; if (m.type == 7) return m.b ? 1 : 0; if (m.type == 6 || m.type == 12) return (int64_t)m.f; if (m.type >= 1 && m.type <= 3 || m.type == 5 || m.type == 11) return m.i; return (int64_t)m.u;
}
double GgufFile::get_f(const std::string& k, double def) const {
    auto it = meta_.find(k); if (it == meta_.end()) return def;
    const auto& m = it->second; if (m.type == 6 || m.type == 12) return m.f; if (m.type == 7) return m.b ? 1.0 : 0.0; if (m.type >= 1 && m.type <= 3 || m.type == 5 || m.type == 11) return (double)m.i; return (double)m.u;
}
bool GgufFile::get_b(const std::string& k, bool def) const {
    auto it = meta_.find(k); if (it == meta_.end()) return def; return it->second.b || it->second.u != 0 || it->second.i != 0;
}
std::string GgufFile::get_s(const std::string& k, const std::string& def) const {
    auto it = meta_.find(k); if (it == meta_.end()) return def; return it->second.str;
}
