#include "lsm/db.hpp"
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <unordered_set>

namespace lsm {

DB::DB(const std::filesystem::path& db_dir,
       size_t memtable_limit_bytes,
       size_t l0_compaction_trigger,
       CompactionPolicy policy,
       const std::filesystem::path& learned_weights_path)
    : db_dir_(db_dir),
      memtable_limit_bytes_(memtable_limit_bytes),
      l0_compaction_trigger_(l0_compaction_trigger),
      policy_(policy),
      learned_weights_path_(learned_weights_path) {

    std::filesystem::create_directories(db_dir_);
    for (size_t lvl = 0; lvl < MAX_LEVELS; ++lvl) {
        std::filesystem::create_directories(db_dir_ / ("L" + std::to_string(lvl)));
    }

    load_existing_sstables();

    active_memtable_ = std::make_unique<MemTable>();
    const auto wal_path = db_dir_ / "active.wal";
    uint64_t wal_max_seq = WAL::recover(wal_path, *active_memtable_);
    if (wal_max_seq > seq_) {
        seq_ = wal_max_seq;
    }

    active_wal_ = std::make_unique<WAL>(wal_path);
}

void DB::load_existing_sstables() {
    for (size_t lvl = 0; lvl < MAX_LEVELS; ++lvl) {
        const auto lvl_dir = db_dir_ / ("L" + std::to_string(lvl));
        std::vector<std::pair<uint64_t, std::filesystem::path>> found;

        for (const auto& entry : std::filesystem::directory_iterator(lvl_dir)) {
            if (entry.is_regular_file() && entry.path().extension() == ".sst") {
                uint64_t id = std::stoull(entry.path().stem().string());
                found.emplace_back(id, entry.path());
            }
        }

        std::sort(found.begin(), found.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        for (const auto& [id, path] : found) {
            auto sst = SSTable::open(path, id);
            levels_[lvl].push_back(sst);
            if (id >= next_sst_id_) {
                next_sst_id_ = id + 1;
            }
        }

        if (lvl >= 1) {
            std::sort(levels_[lvl].begin(), levels_[lvl].end(),
                      [](const auto& a, const auto& b) { return a->min_key() < b->min_key(); });
        }
    }
}

std::filesystem::path DB::make_sst_path(size_t level, uint64_t id) const {
    std::ostringstream oss;
    oss << std::setw(6) << std::setfill('0') << id << ".sst";
    return db_dir_ / ("L" + std::to_string(level)) / oss.str();
}

size_t DB::level_max_bytes(size_t level) const noexcept {
    size_t multiplier = 1;
    for (size_t i = 0; i < level; ++i) {
        multiplier *= 4;
    }
    return memtable_limit_bytes_ * multiplier;
}

bool DB::has_data_below(size_t level) const noexcept {
    for (size_t l = level + 1; l < MAX_LEVELS; ++l) {
        if (!levels_[l].empty()) return true;
    }
    return false;
}

void DB::put(const std::string& key, const std::string& value) {
    std::unique_lock lock(rw_mutex_);
    ++seq_;
    ++write_ops_;
    active_wal_->append_put(key, value, seq_);
    active_memtable_->put(key, value, seq_);

    if (active_memtable_->approx_size_bytes() >= memtable_limit_bytes_) {
        flush_unlocked();
    }
}

void DB::remove(const std::string& key) {
    std::unique_lock lock(rw_mutex_);
    ++seq_;
    ++write_ops_;
    active_wal_->append_remove(key, seq_);
    active_memtable_->remove(key, seq_);

    if (active_memtable_->approx_size_bytes() >= memtable_limit_bytes_) {
        flush_unlocked();
    }
}

void DB::flush() {
    std::unique_lock lock(rw_mutex_);
    flush_unlocked();
}

void DB::flush_unlocked() {
    if (active_memtable_->count() == 0) {
        return;
    }

    const uint64_t sst_id = next_sst_id_++;
    const auto sst_path = make_sst_path(0, sst_id);

    auto sst = SSTable::build_from_memtable(
        *active_memtable_, sst_path, sst_id, 10, learned_weights_path_);
    levels_[0].push_back(sst);

    const auto wal_path = db_dir_ / "active.wal";
    active_wal_->close_and_remove();
    active_memtable_->clear();
    active_wal_ = std::make_unique<WAL>(wal_path);

    maybe_compact_unlocked();
}

void DB::maybe_compact() {
    std::unique_lock lock(rw_mutex_);
    maybe_compact_unlocked();
}

void DB::maybe_compact_unlocked() {
    if (levels_[0].size() >= l0_compaction_trigger_) {
        compact_l0_to_l1();
    }

    for (size_t lvl = 1; lvl + 1 < MAX_LEVELS; ++lvl) {
        size_t total_bytes = 0;
        for (const auto& sst : levels_[lvl]) {
            total_bytes += sst->file_size_bytes();
        }
        if (total_bytes > level_max_bytes(lvl)) {
            compact_level_to_next(lvl);
        }
    }
}

void DB::compact_l0_to_l1() {
    if (levels_[0].empty()) return;

    std::string min_k = levels_[0].front()->min_key();
    std::string max_k = levels_[0].front()->max_key();
    for (const auto& sst : levels_[0]) {
        if (sst->min_key() < min_k) min_k = sst->min_key();
        if (sst->max_key() > max_k) max_k = sst->max_key();
    }

    auto overlapping_l1 = CompactionEngine::find_overlapping(levels_[1], min_k, max_k);

    std::vector<std::shared_ptr<SSTable>> inputs = levels_[0];
    inputs.insert(inputs.end(), overlapping_l1.begin(), overlapping_l1.end());

    const bool drop_tombstones = !has_data_below(1);
    auto factory = [this]() -> std::pair<uint64_t, std::filesystem::path> {
        uint64_t id = next_sst_id_++;
        return {id, make_sst_path(1, id)};
    };

    const size_t target_bytes = std::max<size_t>(1024, memtable_limit_bytes_ / 2);
    auto merged = CompactionEngine::merge_sstables(
        inputs, factory, target_bytes, drop_tombstones, 10, learned_weights_path_);

    std::unordered_set<uint64_t> compacted_l1_ids;
    for (const auto& sst : overlapping_l1) {
        compacted_l1_ids.insert(sst->id());
    }

    std::vector<std::shared_ptr<SSTable>> updated_l1;
    for (const auto& sst : levels_[1]) {
        if (!compacted_l1_ids.contains(sst->id())) {
            updated_l1.push_back(sst);
        }
    }
    updated_l1.insert(updated_l1.end(), merged.new_sstables.begin(), merged.new_sstables.end());
    std::sort(updated_l1.begin(), updated_l1.end(),
              [](const auto& a, const auto& b) { return a->min_key() < b->min_key(); });

    for (const auto& sst : inputs) {
        std::error_code ec;
        std::filesystem::remove(sst->path(), ec);
    }

    levels_[0].clear();
    levels_[1] = std::move(updated_l1);
    ++total_compactions_;
    total_compaction_bytes_written_ += merged.stats.bytes_written;
}

void DB::compact_level_to_next(size_t level) {
    if (levels_[level].empty() || level + 1 >= MAX_LEVELS) return;

    const size_t next_lvl = level + 1;
    const uint64_t r_ops = read_ops_.load(std::memory_order_relaxed);

    size_t chosen_idx = 0;
    std::array<double, LinUCBScheduler::DIM> chosen_ctx{};

    if (policy_ == CompactionPolicy::LEARNED_BANDIT) {
        chosen_idx = bandit_.select_candidate(levels_[level], levels_[next_lvl], r_ops, write_ops_);
        chosen_ctx = LinUCBScheduler::extract_context(
            levels_[level][chosen_idx], levels_[next_lvl], r_ops, write_ops_);
    }

    auto candidate = levels_[level][chosen_idx];
    auto overlapping_next = CompactionEngine::find_overlapping(
        levels_[next_lvl], candidate->min_key(), candidate->max_key());

    std::vector<std::shared_ptr<SSTable>> inputs;
    inputs.push_back(candidate);
    inputs.insert(inputs.end(), overlapping_next.begin(), overlapping_next.end());

    const bool drop_tombstones = !has_data_below(next_lvl);
    auto factory = [this, next_lvl]() -> std::pair<uint64_t, std::filesystem::path> {
        uint64_t id = next_sst_id_++;
        return {id, make_sst_path(next_lvl, id)};
    };

    const size_t target_bytes = std::max<size_t>(1024, memtable_limit_bytes_ / 2);
    auto merged = CompactionEngine::merge_sstables(
        inputs, factory, target_bytes, drop_tombstones, 10, learned_weights_path_);

    if (policy_ == CompactionPolicy::LEARNED_BANDIT) {
        bandit_.update(chosen_ctx, merged.stats);
    }

    std::unordered_set<uint64_t> compacted_next_ids;
    for (const auto& sst : overlapping_next) {
        compacted_next_ids.insert(sst->id());
    }

    std::vector<std::shared_ptr<SSTable>> updated_next;
    for (const auto& sst : levels_[next_lvl]) {
        if (!compacted_next_ids.contains(sst->id())) {
            updated_next.push_back(sst);
        }
    }
    updated_next.insert(updated_next.end(), merged.new_sstables.begin(), merged.new_sstables.end());
    std::sort(updated_next.begin(), updated_next.end(),
              [](const auto& a, const auto& b) { return a->min_key() < b->min_key(); });

    for (const auto& sst : inputs) {
        std::error_code ec;
        std::filesystem::remove(sst->path(), ec);
    }

    levels_[level].erase(levels_[level].begin() + static_cast<std::ptrdiff_t>(chosen_idx));
    levels_[next_lvl] = std::move(updated_next);
    ++total_compactions_;
    total_compaction_bytes_written_ += merged.stats.bytes_written;
}

std::optional<std::string> DB::get(const std::string& key) const {
    read_ops_.fetch_add(1, std::memory_order_relaxed);
    std::shared_lock lock(rw_mutex_);

    auto mem_entry = active_memtable_->get(key);
    if (mem_entry.has_value()) {
        return mem_entry->is_deleted ? std::nullopt : std::optional<std::string>(mem_entry->value);
    }

    for (auto it = levels_[0].rbegin(); it != levels_[0].rend(); ++it) {
        auto sst_entry = (*it)->get(key);
        if (sst_entry.has_value()) {
            return sst_entry->is_deleted ? std::nullopt : std::optional<std::string>(sst_entry->value);
        }
    }

    for (size_t lvl = 1; lvl < MAX_LEVELS; ++lvl) {
        const auto& files = levels_[lvl];
        if (files.empty()) continue;

        auto it = std::upper_bound(
            files.begin(),
            files.end(),
            key,
            [](const std::string& target, const std::shared_ptr<SSTable>& sst) {
                return target < sst->min_key();
            });

        if (it != files.begin()) {
            --it;
            auto sst_entry = (*it)->get(key);
            if (sst_entry.has_value()) {
                return sst_entry->is_deleted ? std::nullopt
                                             : std::optional<std::string>(sst_entry->value);
            }
        }
    }

    return std::nullopt;
}

size_t DB::memtable_bytes() const {
    std::shared_lock lock(rw_mutex_);
    return active_memtable_->approx_size_bytes();
}

size_t DB::memtable_count() const {
    std::shared_lock lock(rw_mutex_);
    return active_memtable_->count();
}

size_t DB::level_file_count(size_t level) const {
    std::shared_lock lock(rw_mutex_);
    return level < MAX_LEVELS ? levels_[level].size() : 0;
}

std::vector<std::shared_ptr<SSTable>> DB::level_files(size_t level) const {
    std::shared_lock lock(rw_mutex_);
    return levels_.at(level);
}

uint64_t DB::current_seq() const {
    std::shared_lock lock(rw_mutex_);
    return seq_;
}

uint64_t DB::total_compactions() const {
    std::shared_lock lock(rw_mutex_);
    return total_compactions_;
}

uint64_t DB::total_compaction_bytes_written() const {
    std::shared_lock lock(rw_mutex_);
    return total_compaction_bytes_written_;
}

size_t DB::total_filter_memory_bytes() const {
    std::shared_lock lock(rw_mutex_);
    size_t total = 0;
    bool has_learned = false;
    for (size_t lvl = 0; lvl < MAX_LEVELS; ++lvl) {
        for (const auto& sst : levels_[lvl]) {
            total += sst->filter_memory_bytes();
            if (sst->uses_learned_filter()) has_learned = true;
        }
    }
    if (has_learned && !learned_weights_path_.empty()) {
        if (auto m = SharedMLPModel::load(learned_weights_path_)) {
            total += m->model_bytes();
        }
    }
    return total;
}

uint64_t DB::total_disk_seeks() const {
    std::shared_lock lock(rw_mutex_);
    uint64_t total = 0;
    for (size_t lvl = 0; lvl < MAX_LEVELS; ++lvl) {
        for (const auto& sst : levels_[lvl]) {
            total += sst->disk_seeks();
        }
    }
    return total;
}

uint64_t DB::total_filter_rejects() const {
    std::shared_lock lock(rw_mutex_);
    uint64_t total = 0;
    for (size_t lvl = 0; lvl < MAX_LEVELS; ++lvl) {
        for (const auto& sst : levels_[lvl]) {
            total += sst->bloom_rejects();
        }
    }
    return total;
}

double DB::bandit_cumulative_reward() const {
    std::shared_lock lock(rw_mutex_);
    return bandit_.cumulative_reward();
}

} // namespace lsm
