#pragma once

#include "lsm/memtable.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lsm {

struct IndexEntry {
    std::string key;
    uint64_t offset;
};

class SSTable {
public:
    static std::shared_ptr<SSTable> build_from_memtable(
        const MemTable& memtable,
        const std::filesystem::path& filepath,
        uint64_t id);

    static std::shared_ptr<SSTable> open(const std::filesystem::path& filepath, uint64_t id);

    std::optional<Entry> get(const std::string& key) const;

    uint64_t id() const noexcept { return id_; }
    const std::filesystem::path& path() const noexcept { return filepath_; }
    const std::string& min_key() const noexcept { return min_key_; }
    const std::string& max_key() const noexcept { return max_key_; }
    uint64_t entry_count() const noexcept { return entry_count_; }
    uint64_t file_size_bytes() const noexcept { return file_size_bytes_; }

private:
    SSTable(std::filesystem::path filepath, uint64_t id)
        : filepath_(std::move(filepath)), id_(id) {}

    std::filesystem::path filepath_;
    uint64_t id_ = 0;
    std::string min_key_;
    std::string max_key_;
    uint64_t entry_count_ = 0;
    uint64_t data_end_offset_ = 0;
    uint64_t file_size_bytes_ = 0;
    std::vector<IndexEntry> sparse_index_;
};

} // namespace lsm
