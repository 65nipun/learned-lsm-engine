#include "lsm/db.hpp"

namespace lsm {

DB::DB(const std::filesystem::path& db_dir) : db_dir_(db_dir) {
    std::filesystem::create_directories(db_dir_);

    active_memtable_ = std::make_unique<MemTable>();
    const auto wal_path = db_dir_ / "active.wal";

    // Replay any existing WAL from before a crash/restart
    seq_ = WAL::recover(wal_path, *active_memtable_);

    // Open WAL for appending new writes
    active_wal_ = std::make_unique<WAL>(wal_path);
}

void DB::put(const std::string& key, const std::string& value) {
    ++seq_;
    active_wal_->append_put(key, value, seq_);
    active_memtable_->put(key, value, seq_);
}

void DB::remove(const std::string& key) {
    ++seq_;
    active_wal_->append_remove(key, seq_);
    active_memtable_->remove(key, seq_);
}

std::optional<std::string> DB::get(const std::string& key) const {
    auto entry = active_memtable_->get(key);
    if (entry.has_value()) {
        if (entry->is_deleted) {
            return std::nullopt; // Tombstone found: key is deleted
        }
        return entry->value;
    }
    return std::nullopt;
}

} // namespace lsm
