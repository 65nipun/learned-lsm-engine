#pragma once

#include "lsm/bandit_scheduler.hpp"
#include "lsm/compaction.hpp"
#include "lsm/memtable.hpp"
#include "lsm/sstable.hpp"
#include "lsm/wal.hpp"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <vector>

namespace lsm {

enum class CompactionPolicy {
    STATIC_FIRST,
    LEARNED_BANDIT
};

class DB {
public:
    static constexpr size_t MAX_LEVELS = 4; // L0, L1, L2, L3

    explicit DB(const std::filesystem::path& db_dir,
                size_t memtable_limit_bytes = 4 * 1024 * 1024,
                size_t l0_compaction_trigger = 4,
                CompactionPolicy policy = CompactionPolicy::LEARNED_BANDIT,
                const std::filesystem::path& learned_weights_path = {});
    ~DB() = default;

    DB(const DB&) = delete;
    DB& operator=(const DB&) = delete;

    void put(const std::string& key, const std::string& value);
    void remove(const std::string& key);
    std::optional<std::string> get(const std::string& key) const;

    void flush();
    void maybe_compact();

    // Thread-safe diagnostics & telemetry
    size_t memtable_bytes() const;
    size_t memtable_count() const;
    size_t level_file_count(size_t level) const;
    std::vector<std::shared_ptr<SSTable>> level_files(size_t level) const;
    uint64_t current_seq() const;
    uint64_t total_compactions() const;
    uint64_t total_compaction_bytes_written() const;
    size_t total_filter_memory_bytes() const;
    uint64_t total_disk_seeks() const;
    uint64_t total_filter_rejects() const;
    double bandit_cumulative_reward() const;

private:
    void flush_unlocked();
    void maybe_compact_unlocked();
    void load_existing_sstables();
    std::filesystem::path make_sst_path(size_t level, uint64_t id) const;
    void compact_l0_to_l1();
    void compact_level_to_next(size_t level);
    bool has_data_below(size_t level) const noexcept;
    size_t level_max_bytes(size_t level) const noexcept;

    std::filesystem::path db_dir_;
    size_t memtable_limit_bytes_;
    size_t l0_compaction_trigger_;
    CompactionPolicy policy_;
    std::filesystem::path learned_weights_path_;

    mutable std::shared_mutex rw_mutex_;
    std::unique_ptr<MemTable> active_memtable_;
    std::unique_ptr<WAL> active_wal_;
    std::array<std::vector<std::shared_ptr<SSTable>>, MAX_LEVELS> levels_;
    LinUCBScheduler bandit_;

    uint64_t seq_ = 0;
    uint64_t next_sst_id_ = 1;
    uint64_t total_compactions_ = 0;
    uint64_t total_compaction_bytes_written_ = 0;
    mutable std::atomic<uint64_t> read_ops_{0};
    uint64_t write_ops_ = 0;
};

} // namespace lsm
