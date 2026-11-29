#pragma once

#include "lsm/bloom_filter.hpp"
#include "lsm/learned_filter.hpp"
#include "lsm/memtable.hpp"
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace lsm {

struct IndexEntry {
    std::string key;
    uint64_t offset;
};

class SSTable {
public:
    class Iterator {
    public:
        Iterator(const std::filesystem::path& filepath, uint64_t data_end_offset);

        bool valid() const noexcept { return valid_; }
        const std::string& key() const noexcept { return current_key_; }
        const Entry& entry() const noexcept { return current_entry_; }
        void next();

    private:
        std::ifstream in_;
        uint64_t data_end_offset_ = 0;
        bool valid_ = false;
        std::string current_key_;
        Entry current_entry_;
    };

    static std::shared_ptr<SSTable> build_from_memtable(
        const MemTable& memtable,
        const std::filesystem::path& filepath,
        uint64_t id,
        size_t bloom_bits_per_key = 10,
        const std::filesystem::path& learned_weights_path = {});

    static std::shared_ptr<SSTable> build_from_sorted_entries(
        const std::vector<std::pair<std::string, Entry>>& sorted_entries,
        const std::filesystem::path& filepath,
        uint64_t id,
        size_t bloom_bits_per_key = 10,
        const std::filesystem::path& learned_weights_path = {});

    static std::shared_ptr<SSTable> open(const std::filesystem::path& filepath, uint64_t id);

    std::optional<Entry> get(const std::string& key) const;
    Iterator new_iterator() const { return Iterator(filepath_, data_end_offset_); }

    uint64_t id() const noexcept { return id_; }
    const std::filesystem::path& path() const noexcept { return filepath_; }
    const std::string& min_key() const noexcept { return min_key_; }
    const std::string& max_key() const noexcept { return max_key_; }
    uint64_t entry_count() const noexcept { return entry_count_; }
    uint64_t tombstone_count() const noexcept { return tombstone_count_; }
    uint64_t file_size_bytes() const noexcept { return file_size_bytes_; }
    size_t filter_memory_bytes() const noexcept {
        return use_learned_filter_ ? learned_filter_.memory_bytes() : bloom_filter_.memory_bytes();
    }
    bool uses_learned_filter() const noexcept { return use_learned_filter_; }

    uint64_t disk_seeks() const noexcept { return disk_seeks_.load(); }
    uint64_t bloom_rejects() const noexcept { return bloom_rejects_.load(); }

private:
    SSTable(std::filesystem::path filepath, uint64_t id)
        : filepath_(std::move(filepath)), id_(id) {}

    std::filesystem::path filepath_;
    uint64_t id_ = 0;
    std::string min_key_;
    std::string max_key_;
    uint64_t entry_count_ = 0;
    uint64_t tombstone_count_ = 0;
    uint64_t data_end_offset_ = 0;
    uint64_t file_size_bytes_ = 0;
    std::vector<IndexEntry> sparse_index_;

    bool use_learned_filter_ = false;
    BloomFilter bloom_filter_;
    LearnedBloomFilter learned_filter_;

    mutable std::atomic<uint64_t> disk_seeks_{0};
    mutable std::atomic<uint64_t> bloom_rejects_{0};
};

} // namespace lsm
