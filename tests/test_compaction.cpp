#include "lsm/db.hpp"
#include <cassert>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace {
std::string format_key(int i) {
    std::ostringstream oss;
    oss << "k_" << std::setw(5) << std::setfill('0') << i;
    return oss.str();
}

void assert_level_disjoint(const std::vector<std::shared_ptr<lsm::SSTable>>& files) {
    for (size_t i = 1; i < files.size(); ++i) {
        assert(files[i - 1]->max_key() < files[i]->min_key());
    }
}
} // namespace

int main() {
    const std::filesystem::path test_dir = "./test_compaction_db";
    std::filesystem::remove_all(test_dir);

    // Small 2 KB MemTable limit + 4-file L0 trigger -> forces multiple L0->L1->L2 compactions
    {
        lsm::DB db(test_dir, 2 * 1024, 4);

        // Insert 1,200 keys across multiple rounds with heavy overlapping overwrites & deletes
        for (int round = 0; round < 3; ++round) {
            for (int i = 0; i < 400; ++i) {
                db.put(format_key(i), "round_" + std::to_string(round) + "_val_" + std::to_string(i));
            }
        }

        // Delete every 10th key
        for (int i = 0; i < 400; i += 10) {
            db.remove(format_key(i));
        }
        db.flush();

        assert(db.total_compactions() >= 2);
        assert(!db.level_files(1).empty() || !db.level_files(2).empty());

        // Verify strict non-overlapping invariant across L1, L2, L3
        assert_level_disjoint(db.level_files(1));
        assert_level_disjoint(db.level_files(2));
        assert_level_disjoint(db.level_files(3));

        // Verify every single key has the exact final state (round 2 or deleted)
        for (int i = 0; i < 400; ++i) {
            auto res = db.get(format_key(i));
            if (i % 10 == 0) {
                assert(!res.has_value());
            } else {
                assert(res.has_value() && *res == "round_2_val_" + std::to_string(i));
            }
        }

        std::cout << "Compaction test passed! Compactions=" << db.total_compactions()
                  << " | L0=" << db.level_file_count(0)
                  << " L1=" << db.level_file_count(1)
                  << " L2=" << db.level_file_count(2) << "\n";
    }

    // Reopen DB from disk and re-verify all levels and values
    {
        lsm::DB reopened(test_dir, 2 * 1024, 4);
        assert_level_disjoint(reopened.level_files(1));
        assert_level_disjoint(reopened.level_files(2));
        assert(!reopened.get(format_key(20)).has_value());
        assert(reopened.get(format_key(21)) == "round_2_val_21");
    }

    std::filesystem::remove_all(test_dir);
    return 0;
}
