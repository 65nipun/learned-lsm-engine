#include "lsm/db.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>

int main() {
    const std::filesystem::path test_dir = "./test_l0_db_dir";
    std::filesystem::remove_all(test_dir);

    // Use a 4 KB MemTable limit and high L0 trigger (10) so L0 files stay in L0 for this test
    {
        lsm::DB db(test_dir, 4 * 1024, 10);

        for (int i = 0; i < 600; ++i) {
            db.put("key_" + std::to_string(i), "initial_value_" + std::to_string(i));
        }

        db.put("key_10", "overwritten_value_10");
        db.remove("key_20");

        assert(db.level_file_count(0) >= 4);
        assert(db.get("key_10") == "overwritten_value_10");
        assert(!db.get("key_20").has_value());
        assert(db.get("key_599") == "initial_value_599");
    }

    // Reopen DB from disk to verify all L0 SSTables + remaining WAL reload properly
    {
        lsm::DB reopened(test_dir, 4 * 1024, 10);
        assert(reopened.level_file_count(0) >= 4);
        assert(reopened.get("key_10") == "overwritten_value_10");
        assert(!reopened.get("key_20").has_value());
        assert(reopened.get("key_350") == "initial_value_350");

        std::cout << "L0 Flush & Restart test passed! L0 SSTables on disk: "
                  << reopened.level_file_count(0) << "\n";
    }

    std::filesystem::remove_all(test_dir);
    return 0;
}
