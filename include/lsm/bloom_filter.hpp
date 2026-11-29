#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace lsm {

class BloomFilter {
public:
    BloomFilter() = default;
    BloomFilter(size_t expected_keys, size_t bits_per_key = 10);

    // Reconstruct a Bloom Filter from raw serialized bytes read from an SSTable
    static BloomFilter deserialize(const std::vector<uint8_t>& raw_bytes);

    void add(const std::string& key);
    bool might_contain(const std::string& key) const;

    // Serialize into [uint32_t num_hashes][uint32_t num_bits][bitset bytes...]
    std::vector<uint8_t> serialize() const;

    size_t memory_bytes() const noexcept { return bitset_.size(); }
    size_t num_bits() const noexcept { return num_bits_; }
    uint32_t num_hashes() const noexcept { return num_hashes_; }

private:
    std::vector<uint8_t> bitset_;
    size_t num_bits_ = 0;
    uint32_t num_hashes_ = 0;
};

} // namespace lsm
