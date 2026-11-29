#pragma once

#include "lsm/memtable.hpp"
#include "lsm/sstable.hpp"
#include "lsm/wal.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace lsm {

class DB {
public:
    explicit DB(const std::filesystem::path& db_dir,
                size_t memtable_limit_bytes = 4 * 1024 * 1024);
    ~DB() = default;

    DB(const DB&) = delete;
    DB& operator=(const DB&) = delete;

    void put(const std::string& key, const std::string& value);
    void remove(const std::string& key);
    std::optional<std::string> get(const std::string& key) const;

    // Force an immediate flush of the Active MemTable to an L0 SSTable
    void flush();

    // Diagnostics
    size_t memtable_bytes() const noexcept { return active_memtable_->approx_size_bytes(); }
    size_t memtable_count() const noexcept { return active_memtable_->count(); }
    size_t l0_file_count() const noexcept { return l0_sstables_.size(); }
    uint64_t current_seq() const noexcept { return seq_; }

private:
    void load_existing_sstables();
    std::filesystem::path make_sst_path(uint64_t level, uint64_t id) const;

    std::filesystem::path db_dir_;
    std::filesystem::path l0_dir_;
    size_t memtable_limit_bytes_;

    std::unique_ptr<MemTable> active_memtable_;
    std::unique_ptr<WAL> active_wal_;
    std::vector<std::shared_ptr<SSTable>> l0_sstables_; // Oldest at front, newest at back

    uint64_t seq_ = 0;
    uint64_t next_sst_id_ = 1;
};

} // namespace lsm
