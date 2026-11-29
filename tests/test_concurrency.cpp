#include "lsm/db.hpp"
#include <atomic>
#include <cassert>
#include <filesystem>
#include <iostream>
#include <thread>
#include <vector>

int main() {
    const std::filesystem::path test_dir = "./test_concurrent_db";
    std::filesystem::remove_all(test_dir);

    // 4 KB MemTable limit -> triggers rapid flushes & compactions under multi-threaded load
    lsm::DB db(test_dir, 4 * 1024, 4);

    std::atomic<bool> writers_done{false};
    std::atomic<uint64_t> total_reads{0};

    // 2 Writer threads inserting disjoint key ranges simultaneously
    std::vector<std::thread> writers;
    for (int t = 0; t < 2; ++t) {
        writers.emplace_back([&db, t]() {
            for (int i = 0; i < 600; ++i) {
                std::string k = "w" + std::to_string(t) + "_key_" + std::to_string(i);
                std::string v = "val_" + std::to_string(i);
                db.put(k, v);
            }
        });
    }

    // 4 Reader threads continuously reading across MemTable, L0, L1, L2 during compactions
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&db, &writers_done, &total_reads, r]() {
            int i = 0;
            while (!writers_done.load(std::memory_order_acquire)) {
                std::string k = "w" + std::to_string(r % 2) + "_key_" + std::to_string(i % 600);
                auto res = db.get(k);
                if (res.has_value()) {
                    assert(*res == "val_" + std::to_string(i % 600));
                }
                total_reads.fetch_add(1, std::memory_order_relaxed);
                ++i;
            }
        });
    }

    for (auto& w : writers) w.join();
    writers_done.store(true, std::memory_order_release);
    for (auto& r : readers) r.join();

    // Final verification of all 1,200 written keys
    for (int t = 0; t < 2; ++t) {
        for (int i = 0; i < 600; ++i) {
            auto res = db.get("w" + std::to_string(t) + "_key_" + std::to_string(i));
            assert(res.has_value() && *res == "val_" + std::to_string(i));
        }
    }

    std::cout << "Concurrency test passed! Total reads=" << total_reads.load()
              << " | Compactions=" << db.total_compactions()
              << " | Final seq=" << db.current_seq() << "\n";

    std::filesystem::remove_all(test_dir);
    return 0;
}
