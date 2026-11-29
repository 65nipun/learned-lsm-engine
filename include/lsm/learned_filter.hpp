#pragma once

#include "lsm/bloom_filter.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lsm {

// Shared immutable neural network weights held ONCE in RAM across all SSTables
struct SharedMLPModel {
    static constexpr size_t FEATURE_DIM = 16;
    static constexpr size_t H1_DIM = 32;
    static constexpr size_t H2_DIM = 16;

    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;
    std::vector<float> w3;
    float b3 = 0.0f;

    static std::shared_ptr<const SharedMLPModel> load(const std::filesystem::path& weights_path);
    float predict_score(const std::string& key) const;
    size_t model_bytes() const noexcept {
        return (w1.size() + b1.size() + w2.size() + b2.size() + w3.size() + 1) * sizeof(float);
    }
};

class LearnedBloomFilter {
public:
    LearnedBloomFilter() = default;

    bool load_model(const std::filesystem::path& weights_path);
    void attach_shared_model(std::shared_ptr<const SharedMLPModel> model) noexcept {
        model_ = std::move(model);
    }

    void build(const std::vector<std::string>& keys,
               float threshold = 0.5f,
               size_t backup_bits_per_key = 8);

    bool might_contain(const std::string& key) const;
    float predict_score(const std::string& key) const;

    // Serializes ONLY threshold, backup_key_count, and the tiny backup Bloom Filter
    std::vector<uint8_t> serialize() const;
    static LearnedBloomFilter deserialize(const std::vector<uint8_t>& raw_bytes,
                                          std::shared_ptr<const SharedMLPModel> shared_model = nullptr);

    // Per-SSTable filter memory (backup Bloom Filter only; shared MLP counted once globally)
    size_t memory_bytes() const noexcept { return backup_bloom_.memory_bytes(); }
    size_t shared_model_bytes() const noexcept { return model_ ? model_->model_bytes() : 0; }
    size_t backup_key_count() const noexcept { return backup_key_count_; }
    bool is_model_loaded() const noexcept { return static_cast<bool>(model_); }

private:
    std::shared_ptr<const SharedMLPModel> model_;
    float threshold_ = 0.5f;
    size_t backup_key_count_ = 0;
    BloomFilter backup_bloom_;
};

} // namespace lsm
