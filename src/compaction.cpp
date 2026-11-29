#include "lsm/compaction.hpp"
#include <chrono>
#include <queue>
#include <utility>

namespace lsm {

namespace {

struct HeapNode {
    std::string key;
    Entry entry;
    size_t iter_idx;
};

// Min-heap comparator: smallest key first; for identical keys, HIGHEST seq first
struct HeapNodeGreater {
    bool operator()(const HeapNode& a, const HeapNode& b) const {
        if (a.key != b.key) {
            return a.key > b.key;
        }
        return a.entry.seq < b.entry.seq;
    }
};

} // namespace

bool CompactionEngine::ranges_overlap(const std::string& min1, const std::string& max1,
                                      const std::string& min2, const std::string& max2) noexcept {
    return !(max1 < min2 || max2 < min1);
}

std::vector<std::shared_ptr<SSTable>> CompactionEngine::find_overlapping(
    const std::vector<std::shared_ptr<SSTable>>& candidates,
    const std::string& min_key,
    const std::string& max_key) {

    std::vector<std::shared_ptr<SSTable>> result;
    for (const auto& sst : candidates) {
        if (ranges_overlap(sst->min_key(), sst->max_key(), min_key, max_key)) {
            result.push_back(sst);
        }
    }
    return result;
}

MergeResult CompactionEngine::merge_sstables(
    const std::vector<std::shared_ptr<SSTable>>& inputs,
    const std::function<std::pair<uint64_t, std::filesystem::path>()>& next_file_factory,
    size_t target_file_bytes,
    bool drop_tombstones,
    size_t bloom_bits_per_key) {

    const auto start_time = std::chrono::steady_clock::now();

    MergeResult result;
    if (inputs.empty()) {
        return result;
    }

    std::vector<SSTable::Iterator> iters;
    iters.reserve(inputs.size());
    for (const auto& sst : inputs) {
        result.stats.bytes_read += sst->file_size_bytes();
        iters.emplace_back(sst->new_iterator());
    }

    std::priority_queue<HeapNode, std::vector<HeapNode>, HeapNodeGreater> min_heap;
    for (size_t i = 0; i < iters.size(); ++i) {
        if (iters[i].valid()) {
            min_heap.push(HeapNode{iters[i].key(), iters[i].entry(), i});
            iters[i].next();
        }
    }

    std::vector<std::pair<std::string, Entry>> current_chunk;
    size_t current_chunk_bytes = 0;
    std::string last_emitted_key;
    bool has_last_key = false;

    auto flush_chunk = [&]() {
        if (current_chunk.empty()) return;
        auto [new_id, new_path] = next_file_factory();
        auto sst = SSTable::build_from_sorted_entries(
            current_chunk, new_path, new_id, bloom_bits_per_key);
        result.stats.bytes_written += sst->file_size_bytes();
        result.new_sstables.push_back(std::move(sst));
        current_chunk.clear();
        current_chunk_bytes = 0;
    };

    while (!min_heap.empty()) {
        HeapNode top = min_heap.top();
        min_heap.pop();

        const size_t idx = top.iter_idx;
        if (iters[idx].valid()) {
            min_heap.push(HeapNode{iters[idx].key(), iters[idx].entry(), idx});
            iters[idx].next();
        }

        // Deduplicate: skip older versions of the same key
        if (has_last_key && top.key == last_emitted_key) {
            continue;
        }
        last_emitted_key = top.key;
        has_last_key = true;
        ++result.stats.keys_merged;

        // Purge tombstone if compacting into the deepest non-empty level
        if (top.entry.is_deleted && drop_tombstones) {
            ++result.stats.tombstones_dropped;
            continue;
        }

        const size_t record_bytes =
            top.key.size() + top.entry.value.size() + sizeof(uint64_t) + sizeof(uint8_t) + 8;

        current_chunk_bytes += record_bytes;
        current_chunk.emplace_back(std::move(top.key), std::move(top.entry));

        if (current_chunk_bytes >= target_file_bytes) {
            flush_chunk();
        }
    }

    flush_chunk();

    const auto end_time = std::chrono::steady_clock::now();
    result.stats.duration_ms =
        std::chrono::duration<double, std::milli>(end_time - start_time).count();

    return result;
}

} // namespace lsm
