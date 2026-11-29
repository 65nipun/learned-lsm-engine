#include "lsm/wal.hpp"
#include <stdexcept>
#include <vector>

namespace lsm {

namespace {
constexpr uint8_t OP_PUT = 1;
constexpr uint8_t OP_DEL = 2;

// Fast 32-bit FNV-1a checksum to detect torn/corrupted writes after a crash
uint32_t compute_checksum(uint64_t seq, uint8_t op, const std::string& key, const std::string& val) {
    uint32_t hash = 2166136261u;
    auto mix_bytes = [&hash](const void* data, size_t len) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < len; ++i) {
            hash ^= bytes[i];
            hash *= 16777619u;
        }
    };
    mix_bytes(&seq, sizeof(seq));
    mix_bytes(&op, sizeof(op));
    mix_bytes(key.data(), key.size());
    mix_bytes(val.data(), val.size());
    return hash;
}
} // namespace

WAL::WAL(const std::filesystem::path& filepath) : filepath_(filepath) {
    file_.open(filepath_, std::ios::binary | std::ios::app);
    if (!file_.is_open()) {
        throw std::runtime_error("Failed to open WAL file: " + filepath_.string());
    }
}

WAL::~WAL() {
    if (file_.is_open()) {
        file_.flush();
        file_.close();
    }
}

void WAL::append_put(const std::string& key, const std::string& value, uint64_t seq) {
    append_record(OP_PUT, key, value, seq);
}

void WAL::append_remove(const std::string& key, uint64_t seq) {
    append_record(OP_DEL, key, "", seq);
}

void WAL::append_record(uint8_t op_type, const std::string& key, const std::string& value, uint64_t seq) {
    const uint32_t checksum = compute_checksum(seq, op_type, key, value);
    const auto key_len = static_cast<uint32_t>(key.size());
    const auto val_len = static_cast<uint32_t>(value.size());

    file_.write(reinterpret_cast<const char*>(&checksum), sizeof(checksum));
    file_.write(reinterpret_cast<const char*>(&seq), sizeof(seq));
    file_.write(reinterpret_cast<const char*>(&op_type), sizeof(op_type));
    file_.write(reinterpret_cast<const char*>(&key_len), sizeof(key_len));
    file_.write(key.data(), key_len);
    file_.write(reinterpret_cast<const char*>(&val_len), sizeof(val_len));
    if (val_len > 0) {
        file_.write(value.data(), val_len);
    }

    // Flush OS user-space buffer immediately so crash recovery works
    file_.flush();
}

uint64_t WAL::recover(const std::filesystem::path& filepath, MemTable& memtable) {
    if (!std::filesystem::exists(filepath)) {
        return 0;
    }

    std::ifstream in(filepath, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open WAL for recovery: " + filepath.string());
    }

    uint64_t max_seq = 0;

    while (in.peek() != std::ifstream::traits_type::eof()) {
        uint32_t stored_checksum = 0;
        uint64_t seq = 0;
        uint8_t op_type = 0;
        uint32_t key_len = 0;
        uint32_t val_len = 0;

        if (!in.read(reinterpret_cast<char*>(&stored_checksum), sizeof(stored_checksum))) break;
        if (!in.read(reinterpret_cast<char*>(&seq), sizeof(seq))) break;
        if (!in.read(reinterpret_cast<char*>(&op_type), sizeof(op_type))) break;
        if (!in.read(reinterpret_cast<char*>(&key_len), sizeof(key_len))) break;

        std::string key(key_len, '\0');
        if (!in.read(key.data(), key_len)) break;

        if (!in.read(reinterpret_cast<char*>(&val_len), sizeof(val_len))) break;

        std::string value(val_len, '\0');
        if (val_len > 0 && !in.read(value.data(), val_len)) break;

        // Verify record integrity (guards against partial writes during a crash)
        if (compute_checksum(seq, op_type, key, value) != stored_checksum) {
            break;
        }

        if (op_type == OP_PUT) {
            memtable.put(key, value, seq);
        } else if (op_type == OP_DEL) {
            memtable.remove(key, seq);
        }

        if (seq > max_seq) {
            max_seq = seq;
        }
    }

    return max_seq;
}

void WAL::close_and_remove() {
    if (file_.is_open()) {
        file_.close();
    }
    std::error_code ec;
    std::filesystem::remove(filepath_, ec);
}

} // namespace lsm
