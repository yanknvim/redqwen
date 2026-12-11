#include "gguf.hpp"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/mman.h>

namespace rq {

namespace {

struct Cursor {
    const uint8_t* p;
    const uint8_t* end;

    template <typename T>
    T read() {
        if (p + sizeof(T) > end) throw std::runtime_error("GGUF unexpected EOF");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        if (p + len > end) throw std::runtime_error("GGUF string EOF");
        std::string s((const char*)p, (size_t)len);
        p += len;
        return s;
    }
};

static GGUFValue read_gguf_value(Cursor& c, uint32_t t, bool keep_val) {
    GGUFValue v;
    v.type = t;
    switch (t) {
        case 0: v.u64 = c.read<uint8_t>();  v.i64 = (int64_t)v.u64; break;
        case 1: v.i64 = c.read<int8_t>();   v.u64 = (uint64_t)v.i64; break;
        case 2: v.u64 = c.read<uint16_t>(); v.i64 = (int64_t)v.u64; break;
        case 3: v.i64 = c.read<int16_t>();  v.u64 = (uint64_t)v.i64; break;
        case 4: v.u64 = c.read<uint32_t>(); v.i64 = (int64_t)v.u64; break;
        case 5: v.i64 = c.read<int32_t>();  v.u64 = (uint64_t)v.i64; break;
        case 6: v.f64 = c.read<float>();    break;
        case 7: v.b   = c.read<uint8_t>() != 0; v.u64 = v.b ? 1 : 0; break;
        case 8: {
            if (keep_val) v.str = c.read_str();
            else { uint64_t len = c.read<uint64_t>(); c.p += len; }
            break;
        }
        case 9: {
            uint32_t et = c.read<uint32_t>();
            uint64_t cnt = c.read<uint64_t>();
            if (et == 8) {
                if (keep_val) v.arr_str.reserve(cnt);
                for (uint64_t i = 0; i < cnt; ++i) {
                    if (keep_val) v.arr_str.push_back(c.read_str());
                    else { uint64_t len = c.read<uint64_t>(); c.p += len; }
                }
            } else {
                if (keep_val) {
                    if (et == 0 || et == 2 || et == 4 || et == 10) v.arr_u64.reserve(cnt);
                    else if (et == 1 || et == 3 || et == 5 || et == 11) v.arr_i64.reserve(cnt);
                    else if (et == 6 || et == 12) v.arr_f64.reserve(cnt);
                    else if (et == 7) v.arr_bool.reserve(cnt);
                }
                for (uint64_t i = 0; i < cnt; ++i) {
                    GGUFValue elem = read_gguf_value(c, et, keep_val);
                    if (keep_val) {
                        if (et == 0 || et == 2 || et == 4 || et == 10) v.arr_u64.push_back(elem.u64);
                        else if (et == 1 || et == 3 || et == 5 || et == 11) v.arr_i64.push_back(elem.i64);
                        else if (et == 6 || et == 12) v.arr_f64.push_back(elem.f64);
                        else if (et == 7) v.arr_bool.push_back(elem.b);
                    }
                }
            }
            break;
        }
        case 10: v.u64 = c.read<uint64_t>(); v.i64 = (int64_t)v.u64; break;
        case 11: v.i64 = c.read<int64_t>();  v.u64 = (uint64_t)v.i64; break;
        case 12: v.f64 = c.read<double>();   break;
        default: throw std::runtime_error("Unknown GGUF KV type: " + std::to_string(t));
    }
    return v;
}

} // namespace

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    for (auto& s : shards_) {
        if (s.map && s.map != MAP_FAILED) {
            munmap(s.map, s.size);
        }
        if (s.fd >= 0) {
            ::close(s.fd);
        }
    }
    shards_.clear();
    kv_.clear();
    tensors_.clear();
}

bool GGUFFile::load_shard(const std::string& path, int shard_idx, bool load_kv) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "GGUF: failed to open %s\n", path.c_str());
        return false;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        return false;
    }
    size_t fsize = (size_t)st.st_size;
    void* map = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        fprintf(stderr, "GGUF: mmap failed for %s\n", path.c_str());
        ::close(fd);
        return false;
    }
    // Shard 0 holds weights read sequentially at startup; Shard 1 holds PLE (random gather)
    madvise(map, fsize, shard_idx == 0 ? MADV_SEQUENTIAL : MADV_RANDOM);

    GGUFShard shard;
    shard.fd = fd;
    shard.map = map;
    shard.size = fsize;
    shard.path = path;

    Cursor c{ (const uint8_t*)map, (const uint8_t*)map + fsize };
    if (std::memcmp(c.p, "GGUF", 4) != 0) {
        fprintf(stderr, "GGUF: invalid magic in %s\n", path.c_str());
        munmap(map, fsize);
        ::close(fd);
        return false;
    }
    c.p += 4;
    uint32_t version   = c.read<uint32_t>();
    uint64_t n_tensors = c.read<uint64_t>();
    uint64_t n_kv      = c.read<uint64_t>();
    (void)version;

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = c.read_str();
        uint32_t vtype  = c.read<uint32_t>();
        bool keep = load_kv || key == "general.alignment";
        GGUFValue val = read_gguf_value(c, vtype, keep);
        if (key == "general.alignment") alignment = val.u64;
        if (load_kv) {
            kv_[std::move(key)] = std::move(val);
        }
    }

    std::vector<GGUFTensor> tlist;
    tlist.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensor t;
        t.name = c.read_str();
        uint32_t ndim = c.read<uint32_t>();
        t.dims.resize(ndim);
        for (uint32_t d = 0; d < ndim; ++d) t.dims[d] = c.read<uint64_t>();
        t.type = static_cast<GGMLType>(c.read<uint32_t>());
        t.offset = c.read<uint64_t>();
        t.shard_idx = shard_idx;
        tlist.push_back(std::move(t));
    }

    size_t header_end = (size_t)(c.p - (const uint8_t*)map);
    size_t data_offset = ((header_end + alignment - 1) / alignment) * alignment;
    shard.data_offset = data_offset;
    shards_.push_back(shard);

    // Compute exact tensor byte sizes
    for (auto& t : tlist) {
        size_t n_rows = 1;
        for (size_t d = 1; d < t.dims.size(); ++d) n_rows *= t.dims[d];
        size_t rb = ggml_row_bytes(t.type, t.dims[0]);
        t.nbytes = rb * n_rows;
        t.data = (const uint8_t*)map + data_offset + t.offset;
        tensors_[t.name] = std::move(t);
    }

    return true;
}

bool GGUFFile::load(const std::string& path) {
    close();
    if (!load_shard(path, 0, true)) return false;

    uint64_t split_count = get_u64("split.count", 1);
    if (split_count > 1) {
        // Expect -00001-of-0000N.gguf naming
        size_t pos = path.rfind("-00001-of-");
        if (pos == std::string::npos) {
            fprintf(stderr, "GGUF: split.count=%lu but path does not contain -00001-of-\n",
                    (unsigned long)split_count);
            return false;
        }
        std::string prefix = path.substr(0, pos);
        std::string suffix = path.substr(pos + 6); // "-of-00002.gguf"
        for (uint64_t s = 2; s <= split_count; ++s) {
            char buf[32];
            snprintf(buf, sizeof(buf), "-%05lu", (unsigned long)s);
            std::string shard_path = prefix + buf + suffix;
            if (!load_shard(shard_path, (int)(s - 1), false)) return false;
        }
    }
    return true;
}

const GGUFTensor* GGUFFile::find_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const GGUFTensor& GGUFFile::require_tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("GGUF missing required tensor: " + name);
    }
    return it->second;
}

void GGUFFile::read_tensor_into(const GGUFTensor& t, void* dst, bool drop_cache) const {
    const auto& sh = shards_[t.shard_idx];
    off_t off = (off_t)(sh.data_offset + t.offset);
    size_t rem = t.nbytes;
    uint8_t* p = (uint8_t*)dst;
    while (rem > 0) {
        ssize_t n = ::pread(sh.fd, p, rem, off);
        if (n <= 0) throw std::runtime_error("GGUF pread failed for " + t.name);
        p += n;
        off += n;
        rem -= (size_t)n;
    }
    if (drop_cache) {
        posix_fadvise(sh.fd, (off_t)(sh.data_offset + t.offset), (off_t)t.nbytes, POSIX_FADV_DONTNEED);
    }
}

bool GGUFFile::has_kv(const std::string& key) const {
    return kv_.find(key) != kv_.end();
}

const GGUFValue* GGUFFile::get_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

uint64_t GGUFFile::get_u64(const std::string& key, uint64_t def) const {
    auto* v = get_kv(key);
    return v ? v->u64 : def;
}

int64_t GGUFFile::get_i64(const std::string& key, int64_t def) const {
    auto* v = get_kv(key);
    return v ? v->i64 : def;
}

double GGUFFile::get_f64(const std::string& key, double def) const {
    auto* v = get_kv(key);
    return v ? v->f64 : def;
}

std::string GGUFFile::get_str(const std::string& key, const std::string& def) const {
    auto* v = get_kv(key);
    return v ? v->str : def;
}

} // namespace rq
