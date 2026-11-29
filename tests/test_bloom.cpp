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
    oss << "key_" << std::setw(6) << std::setfill('0') << i;
    return oss.str();
}
} // namespace

int main() {
    const std::filesystem::path sst_path = "test_bloom_001.sst";
    std::filesystem::remove(sst_path);

    // 1. Flush 10,000 even keys into an SSTable with an embedded Bloom Filter
    lsm::MemTable mem;
    for (int i = 0; i < 20000; i += 2) {
        mem.put(format_key(i), "val_" + std::to_string(i), static_cast<uint64_t>(i + 1));
    }
    lsm::SSTable::build_from_memtable(mem, sst_path, 1, 10);

    // 2. Re-open fresh from disk
    auto sst = lsm::SSTable::open(sst_path, 1);

    // 3. Query 10,000 existing even keys -> ZERO false negatives allowed
    for (int i = 0; i < 20000; i += 2) {
        auto res = sst->get(format_key(i));
        assert(res.has_value() && res->value == "val_" + std::to_string(i));
    }

    // 4. Query 10,000 non-existent odd keys inside [min_key, max_key]
    for (int i = 1; i < 19999; i += 2) {
        auto res = sst->get(format_key(i));
        assert(!res.has_value());
    }

    const uint64_t total_seeks = sst->disk_seeks();
    const uint64_t rejects = sst->bloom_rejects();
    // 10,000 positive reads took 10,000 seeks; false positives on 9,999 negative reads should be < 2%
    const uint64_t false_positive_seeks = total_seeks - 10000;
    assert(false_positive_seeks < 200);

    std::filesystem::remove(sst_path);
    std::cout << "Bloom Filter test passed! Filter RAM: " << sst->filter_memory_bytes()
              << " bytes | Missing-key disk seeks avoided: " << rejects
              << "/9999 (False positives: " << false_positive_seeks << ")\n";
    return 0;
}
