#include "lsm/memtable.hpp"

namespace lsm {

void MemTable::put(const std::string& key, const std::string& value, uint64_t seq) {
    auto it = table_.find(key);
    if (it != table_.end()) {
        // Key already exists in RAM: adjust byte count for old vs. new value
        size_bytes_ -= it->second.value.size();
        size_bytes_ += value.size();
        it->second = Entry{value, seq, false};
    } else {
        // New key: account for key bytes, value bytes, and metadata overhead
        size_bytes_ += key.size() + value.size() + sizeof(uint64_t) + sizeof(bool);
        table_.emplace(key, Entry{value, seq, false});
    }
}

void MemTable::remove(const std::string& key, uint64_t seq) {
    auto it = table_.find(key);
    if (it != table_.end()) {
        // Overwrite existing value in RAM with an empty tombstone
        size_bytes_ -= it->second.value.size();
        it->second = Entry{"", seq, true};
    } else {
        // Insert fresh tombstone
        size_bytes_ += key.size() + sizeof(uint64_t) + sizeof(bool);
        table_.emplace(key, Entry{"", seq, true});
    }
}

std::optional<Entry> MemTable::get(const std::string& key) const {
    auto it = table_.find(key);
    if (it == table_.end()) {
        return std::nullopt; // Not present in this MemTable
    }
    return it->second;
}

void MemTable::clear() noexcept {
    table_.clear();
    size_bytes_ = 0;
}

} // namespace lsm
