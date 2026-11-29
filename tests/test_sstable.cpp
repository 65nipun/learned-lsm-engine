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
    const std::filesystem::path sst_path = "test_00001.sst";
    std::filesystem::remove(sst_path);

    lsm::MemTable mem;
    for (int i = 0; i < 10000; ++i) {
        mem.put(format_key(i), "payload_value_" + std::to_string(i), static_cast<uint64_t>(i + 1));
    }
    mem.remove(format_key(500), 10001);

    auto built_sst = lsm::SSTable::build_from_memtable(mem, sst_path, 1);
    assert(built_sst->entry_count() == 10000);

    auto disk_sst = lsm::SSTable::open(sst_path, 1);
    assert(disk_sst->min_key() == "user_000000");
    assert(disk_sst->max_key() == "user_009999");

    auto hit1 = disk_sst->get(format_key(0));
    assert(hit1.has_value() && !hit1->is_deleted && hit1->value == "payload_value_0");

    auto hit2 = disk_sst->get(format_key(7777));
    assert(hit2.has_value() && !hit2->is_deleted && hit2->value == "payload_value_7777");

    auto del_hit = disk_sst->get(format_key(500));
    assert(del_hit.has_value() && del_hit->is_deleted);

    auto miss_inside = disk_sst->get("user_004321_missing");
    assert(!miss_inside.has_value());

    auto miss_outside = disk_sst->get("user_999999");
    assert(!miss_outside.has_value());

    std::filesystem::remove(sst_path);
    std::cout << "SSTable test passed! Flushed & verified 10,000 keys ("
              << disk_sst->file_size_bytes() << " bytes on disk).\n";
    return 0;
}
