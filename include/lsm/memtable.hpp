#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace lsm {

struct Entry {
    std::string value;
    uint64_t seq = 0;
    bool is_deleted = false;
};

class MemTable {
public:
    MemTable() = default;

    // Insert or update a key-value pair
    void put(const std::string& key, const std::string& value, uint64_t seq);

    // Write a tombstone marker for a deleted key
    void remove(const std::string& key, uint64_t seq);

    // Look up a key: returns std::nullopt if key is not in MemTable at all.
    // If key IS in MemTable, returns Entry (check entry.is_deleted for tombstone).
    std::optional<Entry> get(const std::string& key) const;

    // Approximate memory usage in bytes (used to trigger 4 MB flush)
    size_t approx_size_bytes() const noexcept { return size_bytes_; }

    // Number of keys currently stored
    size_t count() const noexcept { return table_.size(); }

    // Direct read-only access for flushing to an SSTable later
    const std::map<std::string, Entry>& entries() const noexcept { return table_; }

    void clear() noexcept;

private:
    std::map<std::string, Entry> table_;
    size_t size_bytes_ = 0;
};

} // namespace lsm
