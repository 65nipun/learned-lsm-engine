#pragma once

#include "lsm/sstable.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lsm {

struct CompactionStats {
    uint64_t bytes_read = 0;
    uint64_t bytes_written = 0;
    uint64_t keys_merged = 0;
    uint64_t tombstones_dropped = 0;
    double duration_ms = 0.0;
};

struct MergeResult {
    std::vector<std::shared_ptr<SSTable>> new_sstables;
    CompactionStats stats;
};

class CompactionEngine {
public:
    // Check whether two key intervals [min1, max1] and [min2, max2] overlap
    static bool ranges_overlap(const std::string& min1, const std::string& max1,
                               const std::string& min2, const std::string& max2) noexcept;

    // Return all SSTables in `candidates` that overlap with [min_key, max_key]
    static std::vector<std::shared_ptr<SSTable>> find_overlapping(
        const std::vector<std::shared_ptr<SSTable>>& candidates,
        const std::string& min_key,
        const std::string& max_key);

    // K-way Min-Heap merge of `inputs`, deduplicating by highest seq, optionally purging tombstones,
    // and slicing into non-overlapping SSTables up to `target_file_bytes` each.
    static MergeResult merge_sstables(
        const std::vector<std::shared_ptr<SSTable>>& inputs,
        const std::function<std::pair<uint64_t, std::filesystem::path>()>& next_file_factory,
        size_t target_file_bytes,
        bool drop_tombstones,
        size_t bloom_bits_per_key = 10);
};

} // namespace lsm
