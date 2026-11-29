#pragma once

#include "lsm/bloom_filter.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace lsm {

class LearnedBloomFilter {
public:
    static constexpr size_t FEATURE_DIM = 16;
    static constexpr size_t H1_DIM = 32;
    static constexpr size_t H2_DIM = 16;

    LearnedBloomFilter() = default;

    // Load trained MLP weights from binary file exported by ml/train_lbf.py
    bool load_model(const std::filesystem::path& weights_path);

    // Build filter over `keys`: keys where MLP score < threshold go into `backup_bloom_`
    void build(const std::vector<std::string>& keys,
               float threshold = 0.5f,
               size_t backup_bits_per_key = 8);

    // Returns false -> key is 100% NOT in SSTable (0% false negatives)
    // Returns true  -> key might be in SSTable
    bool might_contain(const std::string& key) const;

    // Run raw MLP inference (returns probability in [0, 1])
    float predict_score(const std::string& key) const;

    // Serialization for embedding inside SSTables
    std::vector<uint8_t> serialize() const;
    static LearnedBloomFilter deserialize(const std::vector<uint8_t>& raw_bytes);

    size_t memory_bytes() const noexcept;
    size_t backup_key_count() const noexcept { return backup_key_count_; }
    bool is_model_loaded() const noexcept { return model_loaded_; }

private:
    static std::array<float, FEATURE_DIM> extract_features(const std::string& key) noexcept;

    bool model_loaded_ = false;
    float threshold_ = 0.5f;
    size_t backup_key_count_ = 0;

    std::vector<float> w1_; // H1_DIM x FEATURE_DIM
    std::vector<float> b1_; // H1_DIM
    std::vector<float> w2_; // H2_DIM x H1_DIM
    std::vector<float> b2_; // H2_DIM
    std::vector<float> w3_; // 1 x H2_DIM
    float b3_ = 0.0f;

    BloomFilter backup_bloom_;
};

} // namespace lsm
