#include "lsm/db.hpp"
#include <algorithm>
#include <cstdio>
#include <iomanip>
#include <sstream>

namespace lsm {

DB::DB(const std::filesystem::path& db_dir, size_t memtable_limit_bytes)
    : db_dir_(db_dir),
      l0_dir_(db_dir / "L0"),
      memtable_limit_bytes_(memtable_limit_bytes) {

    std::filesystem::create_directories(db_dir_);
    std::filesystem::create_directories(l0_dir_);

    // 1. Reload any existing L0 SSTables from disk
    load_existing_sstables();

    // 2. Recover any unflushed writes from active.wal
    active_memtable_ = std::make_unique<MemTable>();
    const auto wal_path = db_dir_ / "active.wal";
    uint64_t wal_max_seq = WAL::recover(wal_path, *active_memtable_);
    if (wal_max_seq > seq_) {
        seq_ = wal_max_seq;
    }

    // 3. Open WAL for new incoming writes
    active_wal_ = std::make_unique<WAL>(wal_path);
}

void DB::load_existing_sstables() {
    std::vector<std::pair<uint64_t, std::filesystem::path>> found;

    for (const auto& entry : std::filesystem::directory_iterator(l0_dir_)) {
        if (entry.is_regular_file() && entry.path().extension() == ".sst") {
            const std::string stem = entry.path().stem().string();
            uint64_t id = std::stoull(stem);
            found.emplace_back(id, entry.path());
        }
    }

    std::sort(found.begin(), found.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    for (const auto& [id, path] : found) {
        auto sst = SSTable::open(path, id);
        l0_sstables_.push_back(sst);
        if (id >= next_sst_id_) {
            next_sst_id_ = id + 1;
        }
    }
}

std::filesystem::path DB::make_sst_path(uint64_t level, uint64_t id) const {
    std::ostringstream oss;
    oss << std::setw(6) << std::setfill('0') << id << ".sst";
    if (level == 0) {
        return l0_dir_ / oss.str();
    }
    return db_dir_ / ("L" + std::to_string(level)) / oss.str();
}

void DB::put(const std::string& key, const std::string& value) {
    ++seq_;
    active_wal_->append_put(key, value, seq_);
    active_memtable_->put(key, value, seq_);

    if (active_memtable_->approx_size_bytes() >= memtable_limit_bytes_) {
        flush();
    }
}

void DB::remove(const std::string& key) {
    ++seq_;
    active_wal_->append_remove(key, seq_);
    active_memtable_->remove(key, seq_);

    if (active_memtable_->approx_size_bytes() >= memtable_limit_bytes_) {
        flush();
    }
}

void DB::flush() {
    if (active_memtable_->count() == 0) {
        return;
    }

    const uint64_t sst_id = next_sst_id_++;
    const auto sst_path = make_sst_path(0, sst_id);

    // 1. Write sorted MemTable to L0/<id>.sst on disk
    auto sst = SSTable::build_from_memtable(*active_memtable_, sst_path, sst_id);
    l0_sstables_.push_back(sst);

    // 2. Delete old WAL and start a fresh MemTable + WAL
    const auto wal_path = db_dir_ / "active.wal";
    active_wal_->close_and_remove();
    active_memtable_->clear();
    active_wal_ = std::make_unique<WAL>(wal_path);
}

std::optional<std::string> DB::get(const std::string& key) const {
    // 1. Always check Active MemTable in RAM first (newest data)
    auto mem_entry = active_memtable_->get(key);
    if (mem_entry.has_value()) {
        return mem_entry->is_deleted ? std::nullopt : std::optional<std::string>(mem_entry->value);
    }

    // 2. Scan L0 SSTables from newest (back) to oldest (front)
    for (auto it = l0_sstables_.rbegin(); it != l0_sstables_.rend(); ++it) {
        auto sst_entry = (*it)->get(key);
        if (sst_entry.has_value()) {
            return sst_entry->is_deleted ? std::nullopt : std::optional<std::string>(sst_entry->value);
        }
    }

    return std::nullopt;
}

} // namespace lsm
