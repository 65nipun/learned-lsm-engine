#include "lsm/memtable.hpp"
#include <cassert>
#include <iostream>

int main() {
    lsm::MemTable mem;

    mem.put("user_1", "Nipun", 1);
    mem.put("user_2", "Raj", 2);
    mem.put("user_1", "Nipun_Updated", 3); // Overwrite in RAM
    mem.remove("user_2", 4);               // Tombstone delete

    auto res1 = mem.get("user_1");
    assert(res1.has_value() && !res1->is_deleted && res1->value == "Nipun_Updated");

    auto res2 = mem.get("user_2");
    assert(res2.has_value() && res2->is_deleted);

    auto res3 = mem.get("user_999");
    assert(!res3.has_value());

    std::cout << "MemTable tests passed! Entries: " << mem.count()
              << ", Approx Bytes: " << mem.approx_size_bytes() << "\n";
    return 0;
}
