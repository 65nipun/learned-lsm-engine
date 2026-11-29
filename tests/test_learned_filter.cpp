#include "lsm/bloom_filter.hpp"
#include "lsm/learned_filter.hpp"
#include <cassert>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <vector>

namespace {
std::string format_key(int i) {
    std::ostringstream oss;
    oss << "user_" << std::setw(6) << std::setfill('0') << i;
    return oss.str();
}
} // namespace

int main() {
    std::vector<std::string> positive_keys;
    positive_keys.reserve(10000);
    for (int i = 0; i < 20000; i += 2) {
        positive_keys.push_back(format_key(i));
    }

    lsm::BloomFilter std_bf(positive_keys.size(), 10);
    for (const auto& k : positive_keys) {
        std_bf.add(k);
    }

    lsm::LearnedBloomFilter lbf;
    bool loaded = lbf.load_model("ml/weights/lbf_weights.bin");
    assert(loaded);
    lbf.build(positive_keys, 0.5f, 8);

    auto serialized = lbf.serialize();
    auto restored_lbf = lsm::LearnedBloomFilter::deserialize(serialized, lsm::SharedMLPModel::load("ml/weights/lbf_weights.bin"));

    for (const auto& k : positive_keys) {
        assert(restored_lbf.might_contain(k));
    }

    size_t lbf_fp = 0;
    size_t std_fp = 0;
    for (int i = 1; i < 20000; i += 2) {
        std::string neg_k = format_key(i);
        if (restored_lbf.might_contain(neg_k)) ++lbf_fp;
        if (std_bf.might_contain(neg_k)) ++std_fp;
    }

    assert(lbf_fp < 300);

    std::cout << "Learned Bloom Filter test passed!\n"
              << "  Standard Bloom RAM : " << std_bf.memory_bytes() << " bytes (FP=" << std_fp << "/10000)\n"
              << "  Learned Bloom RAM  : " << restored_lbf.memory_bytes() << " bytes (FP=" << lbf_fp
              << "/10000, Backup keys=" << restored_lbf.backup_key_count() << ")\n";
    return 0;
}
