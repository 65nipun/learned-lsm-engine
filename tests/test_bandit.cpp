#include "lsm/bandit_scheduler.hpp"
#include "lsm/db.hpp"
#include "lsm/memtable.hpp"
#include "lsm/sstable.hpp"
#include <cassert>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
std::string format_key(int i) {
    std::ostringstream oss;
    oss << "user_" << std::setw(6) << std::setfill('0') << i;
    return oss.str();
}
} // namespace

int main() {
    // 1. Unit test LinUCB online learning: verify it learns to prefer high-tombstone / low-overlap files
    {
        std::filesystem::remove("b_cand0.sst");
        std::filesystem::remove("b_cand1.sst");

        lsm::MemTable m0;
        for (int i = 0; i < 100; ++i) {
            m0.put(format_key(i), "live_value_payload_" + std::to_string(i), i + 1);
        }
        auto s0 = lsm::SSTable::build_from_memtable(m0, "b_cand0.sst", 1);

        lsm::MemTable m1;
        for (int i = 200; i < 300; ++i) {
            m1.remove(format_key(i), i + 1); // 100% tombstones -> huge space reclamation reward
        }
        auto s1 = lsm::SSTable::build_from_memtable(m1, "b_cand1.sst", 2);

        lsm::LinUCBScheduler bandit(0.25);
        std::vector<std::shared_ptr<lsm::SSTable>> candidates = {s0, s1};
        std::vector<std::shared_ptr<lsm::SSTable>> empty_next;

        // Train bandit over 15 simulated compaction episodes
        for (int step = 0; step < 15; ++step) {
            size_t pick = bandit.select_candidate(candidates, empty_next, 500, 500);
            auto ctx = lsm::LinUCBScheduler::extract_context(candidates[pick], empty_next, 500, 500);

            lsm::CompactionStats stats;
            stats.bytes_read = candidates[pick]->file_size_bytes();
            stats.keys_merged = 100;
            stats.duration_ms = 0.5;
            if (pick == 1) {
                stats.bytes_written = 0;
                stats.tombstones_dropped = 100;
            } else {
                stats.bytes_written = stats.bytes_read;
                stats.tombstones_dropped = 0;
            }
            bandit.update(ctx, stats);
        }

        // After learning, bandit must decisively choose candidate 1 (the 100% tombstone file)
        assert(bandit.select_candidate(candidates, empty_next, 500, 500) == 1);

        std::filesystem::remove("b_cand0.sst");
        std::filesystem::remove("b_cand1.sst");
    }

    // 2. Full end-to-end DB test using BOTH Learned Bloom Filter + LinUCB Bandit Compaction
    {
        const std::filesystem::path db_dir = "./test_learned_db";
        std::filesystem::remove_all(db_dir);

        lsm::DB db(db_dir, 2 * 1024, 4,
                   lsm::CompactionPolicy::LEARNED_BANDIT,
                   "ml/weights/lbf_weights.bin");

        for (int i = 0; i < 1200; i += 2) {
            db.put(format_key(i), "learned_payload_" + std::to_string(i));
        }
        for (int i = 0; i < 400; i += 4) {
            db.remove(format_key(i));
        }
        db.flush();

        // Verify reads & tombstones across L0-L3
        for (int i = 0; i < 1200; i += 2) {
            auto res = db.get(format_key(i));
            if (i < 400 && i % 4 == 0) {
                assert(!res.has_value());
            } else {
                assert(res.has_value() && *res == "learned_payload_" + std::to_string(i));
            }
        }

        // Query 600 non-existent odd keys -> Learned Bloom Filter should reject almost all without disk seek
        for (int i = 1; i < 1200; i += 2) {
            assert(!db.get(format_key(i)).has_value());
        }

        std::cout << "LinUCB Bandit & Learned DB test passed!\n"
                  << "  Compactions=" << db.total_compactions()
                  << " | Bandit Cumulative Reward=" << db.bandit_cumulative_reward()
                  << " | Filter Rejects=" << db.total_filter_rejects()
                  << " | Filter RAM=" << db.total_filter_memory_bytes() << " bytes\n";

        std::filesystem::remove_all(db_dir);
    }

    return 0;
}
