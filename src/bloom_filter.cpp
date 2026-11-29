#include "lsm/bloom_filter.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace lsm {

namespace {

// 64-bit FNV-1a hash
uint64_t hash64_a(const std::string& key) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

// Secondary 64-bit mixing hash (Kirsch-Mitzenmacher double hashing)
uint64_t hash64_b(const std::string& key) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (unsigned char c : key) {
        h ^= static_cast<uint64_t>(c) + 0x9e3779b9 + (h << 6) + (h >> 2);
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h | 1ULL; // Ensure odd step size
}

} // namespace

BloomFilter::BloomFilter(size_t expected_keys, size_t bits_per_key) {
    const size_t keys = std::max<size_t>(1, expected_keys);
    num_bits_ = std::max<size_t>(64, keys * bits_per_key);
    // Round up to full bytes
    const size_t num_bytes = (num_bits_ + 7) / 8;
    num_bits_ = num_bytes * 8;
    bitset_.assign(num_bytes, 0);

    // Optimal k = (m / n) * ln(2)
    const double optimal_k = static_cast<double>(bits_per_key) * 0.69314718056;
    num_hashes_ = static_cast<uint32_t>(std::clamp(std::round(optimal_k), 1.0, 16.0));
}

void BloomFilter::add(const std::string& key) {
    if (num_bits_ == 0) return;
    const uint64_t h1 = hash64_a(key);
    const uint64_t h2 = hash64_b(key);

    for (uint32_t i = 0; i < num_hashes_; ++i) {
        const size_t bit_idx = static_cast<size_t>((h1 + i * h2) % num_bits_);
        bitset_[bit_idx / 8] |= static_cast<uint8_t>(1u << (bit_idx % 8));
    }
}

bool BloomFilter::might_contain(const std::string& key) const {
    if (num_bits_ == 0) return true;
    const uint64_t h1 = hash64_a(key);
    const uint64_t h2 = hash64_b(key);

    for (uint32_t i = 0; i < num_hashes_; ++i) {
        const size_t bit_idx = static_cast<size_t>((h1 + i * h2) % num_bits_);
        if ((bitset_[bit_idx / 8] & static_cast<uint8_t>(1u << (bit_idx % 8))) == 0) {
            return false; // Definitely not present
        }
    }
    return true; // Probably present
}

std::vector<uint8_t> BloomFilter::serialize() const {
    const auto bits_u32 = static_cast<uint32_t>(num_bits_);
    std::vector<uint8_t> out(sizeof(uint32_t) * 2 + bitset_.size());
    std::memcpy(out.data(), &num_hashes_, sizeof(uint32_t));
    std::memcpy(out.data() + sizeof(uint32_t), &bits_u32, sizeof(uint32_t));
    if (!bitset_.empty()) {
        std::memcpy(out.data() + sizeof(uint32_t) * 2, bitset_.data(), bitset_.size());
    }
    return out;
}

BloomFilter BloomFilter::deserialize(const std::vector<uint8_t>& raw_bytes) {
    if (raw_bytes.size() < sizeof(uint32_t) * 2) {
        throw std::runtime_error("Corrupted BloomFilter buffer");
    }
    BloomFilter bf;
    uint32_t bits_u32 = 0;
    std::memcpy(&bf.num_hashes_, raw_bytes.data(), sizeof(uint32_t));
    std::memcpy(&bits_u32, raw_bytes.data() + sizeof(uint32_t), sizeof(uint32_t));
    bf.num_bits_ = bits_u32;

    const size_t bitset_len = raw_bytes.size() - sizeof(uint32_t) * 2;
    bf.bitset_.assign(raw_bytes.begin() + sizeof(uint32_t) * 2, raw_bytes.end());
    if (bf.bitset_.size() != bitset_len) {
        throw std::runtime_error("BloomFilter size mismatch");
    }
    return bf;
}

} // namespace lsm
