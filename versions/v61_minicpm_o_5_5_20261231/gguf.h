#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include "quant_ref.h"

struct GgufTensor {
    std::string name;
    uint32_t ndims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t n_elements = 0;
    uint64_t n_bytes = 0;
};

struct GgufMeta {
    uint32_t type = 0;
    uint64_t u = 0;
    int64_t i = 0;
    double f = 0;
    bool b = false;
    std::string str;
    std::vector<std::string> strs;
    std::vector<uint64_t> uarr;
    std::vector<int64_t> iarr;
    std::vector<double> farr;
    uint32_t arr_type = 0;
};

class GgufFile {
public:
    bool open(const char* path, std::string& err);
    void close();
    const uint8_t* base() const { return base_; }
    uint64_t data_start() const { return data_start_; }
    const GgufTensor* tensor(const std::string& name) const;
    const uint8_t* tensor_ptr(const GgufTensor* t) const { return base_ + data_start_ + t->offset; }
    bool has_meta(const std::string& k) const { return meta_.count(k) != 0; }
    int64_t get_i(const std::string& k, int64_t def = 0) const;
    double get_f(const std::string& k, double def = 0) const;
    bool get_b(const std::string& k, bool def = false) const;
    std::string get_s(const std::string& k, const std::string& def = "") const;
    std::unordered_map<std::string, GgufMeta> meta_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, int> tensor_index_;
    uint32_t alignment_ = 32;
private:
    void* file_ = nullptr;
    void* mapping_ = nullptr;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0;
    uint64_t data_start_ = 0;
};
