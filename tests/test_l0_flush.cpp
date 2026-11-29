#include "lsm/db.hpp"
#include <cassert>
#include <filesystem>
#include <iostream>

int main() {
    const std::filesystem::path test_dir = "./test_l0_db_dir";
    std::filesystem::remove_all(test_dir);

    // Use a small 4 KB MemTable limit to trigger multiple automatic L0 flushes
    {
        lsm::DB db(test_dir, 4 * 1024);

        for (int i = 0; i < 600; ++i) {
            db.put("key_" + std::to_string(i), "initial_value_" + std::to_string(i));
        }

        // Overwrite key_10 in a newer MemTable/SSTable and delete key_20
        db.put("key_10", "overwritten_value_10");
        db.remove("key_20");

        assert(db.l0_file_count() >= 4);
        assert(db.get("key_10") == "overwritten_value_10");
        assert(!db.get("key_20").has_value());
        assert(db.get("key_599") == "initial_value_599");
    }

    // Reopen DB from disk to verify all L0 SSTables + remaining WAL reload properly
    {
        lsm::DB reopened(test_dir, 4 * 1024);
        assert(reopened.l0_file_count() >= 4);
        assert(reopened.get("key_10") == "overwritten_value_10");
        assert(!reopened.get("key_20").has_value());
        assert(reopened.get("key_350") == "initial_value_350");

        std::cout << "L0 Flush & Restart test passed! L0 SSTables on disk: "
                  << reopened.l0_file_count() << "\n";
    }

    std::filesystem::remove_all(test_dir);
    return 0;
}
