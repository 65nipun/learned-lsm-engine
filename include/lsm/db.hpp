#pragma once

#include "lsm/memtable.hpp"
#include "lsm/wal.hpp"
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>

namespace lsm {

class DB {
public:
    explicit DB(const std::filesystem::path& db_dir);
    ~DB() = default;

    DB(const DB&) = delete;
    DB& operator=(const DB&) = delete;

    // Core key-value operations
    void put(const std::string& key, const std::string& value);
    void remove(const std::string& key);
    std::optional<std::string> get(const std::string& key) const;

    // Diagnostics
    size_t memtable_bytes() const noexcept { return active_memtable_->approx_size_bytes(); }
    size_t memtable_count() const noexcept { return active_memtable_->count(); }
    uint64_t current_seq() const noexcept { return seq_; }

private:
    std::filesystem::path db_dir_;
    std::unique_ptr<MemTable> active_memtable_;
    std::unique_ptr<WAL> active_wal_;
    uint64_t seq_ = 0;
};

} // namespace lsm
