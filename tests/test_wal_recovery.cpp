#include "lsm/memtable.hpp"
#include "lsm/wal.hpp"
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>

int main() {
    const std::filesystem::path wal_path = "test_crash.wal";
    std::filesystem::remove(wal_path);

    // 1. Simulate active database writes before a sudden crash
    {
        lsm::WAL wal(wal_path);
        for (int i = 0; i < 1000; ++i) {
            wal.append_put("key_" + std::to_string(i), "val_" + std::to_string(i), i + 1);
        }
        wal.append_put("key_42", "updated_42", 1001);
        wal.append_remove("key_99", 1002);
        // WAL destructor closes file here — simulating power loss before SSTable flush
    }

    // 2. Simulate a torn/corrupted partial write at the very end of the file
    {
        std::ofstream corrupt(wal_path, std::ios::binary | std::ios::app);
        const char garbage[] = "PARTIAL_CRASH_BYTES";
        corrupt.write(garbage, sizeof(garbage));
    }

    // 3. Restart and recover MemTable strictly from the WAL
    lsm::MemTable recovered_mem;
    uint64_t max_seq = lsm::WAL::recover(wal_path, recovered_mem);

    assert(max_seq == 1002);
    assert(recovered_mem.count() == 1000);

    auto v42 = recovered_mem.get("key_42");
    assert(v42.has_value() && !v42->is_deleted && v42->value == "updated_42");

    auto v99 = recovered_mem.get("key_99");
    assert(v99.has_value() && v99->is_deleted);

    auto v500 = recovered_mem.get("key_500");
    assert(v500.has_value() && v500->value == "val_500");

    std::filesystem::remove(wal_path);
    std::cout << "WAL crash recovery test passed! Recovered " << recovered_mem.count()
              << " keys up to seq=" << max_seq << "\n";
    return 0;
}
