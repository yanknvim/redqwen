#pragma once

#include "quant.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <variant>

namespace rq {

struct GGUFValue {
    uint32_t type = 0;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<uint64_t> arr_u64;
    std::vector<int64_t>  arr_i64;
    std::vector<double>   arr_f64;
    std::vector<bool>     arr_bool;
    std::vector<std::string> arr_str;
};

struct GGUFTensor {
    std::string name;
    std::vector<uint64_t> dims;
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;
    size_t   nbytes = 0;
    const uint8_t* data = nullptr; // pointer inside mmap'd shard
    int shard_idx = 0;
};

struct GGUFShard {
    int fd = -1;
    void* map = nullptr;
    size_t size = 0;
    size_t data_offset = 0;
    std::string path;
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    // Loads single file or auto-discovers multi-shard files (-00001-of-0000N.gguf)
    bool load(const std::string& path);
    void close();

    const GGUFTensor* find_tensor(const std::string& name) const;
    const GGUFTensor& require_tensor(const std::string& name) const;
    void read_tensor_into(const GGUFTensor& t, void* dst, bool drop_cache = true) const;

    bool has_kv(const std::string& key) const;
    uint64_t get_u64(const std::string& key, uint64_t def = 0) const;
    int64_t  get_i64(const std::string& key, int64_t def = 0) const;
    double   get_f64(const std::string& key, double def = 0.0) const;
    std::string get_str(const std::string& key, const std::string& def = "") const;
    const GGUFValue* get_kv(const std::string& key) const;

    const std::unordered_map<std::string, GGUFTensor>& tensors() const { return tensors_; }
    const std::unordered_map<std::string, GGUFValue>& kv() const { return kv_; }

private:
    bool load_shard(const std::string& path, int shard_idx, bool load_kv);
    std::vector<GGUFShard> shards_;
    std::unordered_map<std::string, GGUFValue> kv_;
    std::unordered_map<std::string, GGUFTensor> tensors_;
};

} // namespace rq
