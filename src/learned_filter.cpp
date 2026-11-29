#include "lsm/learned_filter.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace lsm {

std::array<float, LearnedBloomFilter::FEATURE_DIM>
LearnedBloomFilter::extract_features(const std::string& key) noexcept {
    std::array<float, FEATURE_DIM> feats{};
    const size_t limit = std::min(key.size(), FEATURE_DIM - 1);
    for (size_t i = 0; i < limit; ++i) {
        feats[i] = static_cast<unsigned char>(key[i]) / 128.0f;
    }
    feats[FEATURE_DIM - 1] = static_cast<float>(std::min<size_t>(key.size(), 64)) / 64.0f;
    return feats;
}

bool LearnedBloomFilter::load_model(const std::filesystem::path& weights_path) {
    std::ifstream in(weights_path, std::ios::binary);
    if (!in.is_open()) {
        model_loaded_ = false;
        return false;
    }

    uint32_t f_dim = 0, h1 = 0, h2 = 0;
    in.read(reinterpret_cast<char*>(&f_dim), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&h1), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&h2), sizeof(uint32_t));

    if (f_dim != FEATURE_DIM || h1 != H1_DIM || h2 != H2_DIM) {
        throw std::runtime_error("LearnedBloomFilter model dimension mismatch");
    }

    w1_.resize(H1_DIM * FEATURE_DIM);
    b1_.resize(H1_DIM);
    w2_.resize(H2_DIM * H1_DIM);
    b2_.resize(H2_DIM);
    w3_.resize(H2_DIM);

    in.read(reinterpret_cast<char*>(w1_.data()), static_cast<std::streamsize>(w1_.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(b1_.data()), static_cast<std::streamsize>(b1_.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(w2_.data()), static_cast<std::streamsize>(w2_.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(b2_.data()), static_cast<std::streamsize>(b2_.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(w3_.data()), static_cast<std::streamsize>(w3_.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(&b3_), sizeof(float));

    model_loaded_ = static_cast<bool>(in);
    return model_loaded_;
}

float LearnedBloomFilter::predict_score(const std::string& key) const {
    if (!model_loaded_) {
        return 0.0f;
    }

    const auto x = extract_features(key);

    // Layer 1: 16 -> 32 + ReLU
    std::array<float, H1_DIM> a1{};
    for (size_t i = 0; i < H1_DIM; ++i) {
        float sum = b1_[i];
        const size_t row = i * FEATURE_DIM;
        for (size_t j = 0; j < FEATURE_DIM; ++j) {
            sum += w1_[row + j] * x[j];
        }
        a1[i] = sum > 0.0f ? sum : 0.0f;
    }

    // Layer 2: 32 -> 16 + ReLU
    std::array<float, H2_DIM> a2{};
    for (size_t i = 0; i < H2_DIM; ++i) {
        float sum = b2_[i];
        const size_t row = i * H1_DIM;
        for (size_t j = 0; j < H1_DIM; ++j) {
            sum += w2_[row + j] * a1[j];
        }
        a2[i] = sum > 0.0f ? sum : 0.0f;
    }

    // Output Layer: 16 -> 1 + Sigmoid
    float logit = b3_;
    for (size_t j = 0; j < H2_DIM; ++j) {
        logit += w3_[j] * a2[j];
    }

    logit = std::clamp(logit, -20.0f, 20.0f);
    return 1.0f / (1.0f + std::exp(-logit));
}

void LearnedBloomFilter::build(const std::vector<std::string>& keys,
                               float threshold,
                               size_t backup_bits_per_key) {
    threshold_ = threshold;
    std::vector<std::string> false_negatives;

    for (const auto& key : keys) {
        if (predict_score(key) < threshold_) {
            false_negatives.push_back(key);
        }
    }

    backup_key_count_ = false_negatives.size();
    if (!false_negatives.empty()) {
        backup_bloom_ = BloomFilter(false_negatives.size(), backup_bits_per_key);
        for (const auto& fn_key : false_negatives) {
            backup_bloom_.add(fn_key);
        }
    } else {
        backup_bloom_ = BloomFilter(1, 8);
    }
}

bool LearnedBloomFilter::might_contain(const std::string& key) const {
    if (model_loaded_ && predict_score(key) >= threshold_) {
        return true;
    }
    return backup_bloom_.might_contain(key);
}

size_t LearnedBloomFilter::memory_bytes() const noexcept {
    size_t model_bytes = 0;
    if (model_loaded_) {
        model_bytes = (w1_.size() + b1_.size() + w2_.size() + b2_.size() + w3_.size() + 1) * sizeof(float);
    }
    return model_bytes + backup_bloom_.memory_bytes();
}

std::vector<uint8_t> LearnedBloomFilter::serialize() const {
    const auto bf_bytes = backup_bloom_.serialize();
    const uint8_t loaded_flag = model_loaded_ ? 1 : 0;
    const auto bf_len = static_cast<uint32_t>(bf_bytes.size());
    const auto backup_cnt = static_cast<uint32_t>(backup_key_count_);

    const size_t weights_floats = model_loaded_
        ? (w1_.size() + b1_.size() + w2_.size() + b2_.size() + w3_.size() + 1)
        : 0;

    std::vector<uint8_t> out(1 + sizeof(float) + sizeof(uint32_t) * 2 +
                             weights_floats * sizeof(float) + bf_bytes.size());

    size_t pos = 0;
    out[pos++] = loaded_flag;
    std::memcpy(out.data() + pos, &threshold_, sizeof(float));
    pos += sizeof(float);
    std::memcpy(out.data() + pos, &backup_cnt, sizeof(uint32_t));
    pos += sizeof(uint32_t);
    std::memcpy(out.data() + pos, &bf_len, sizeof(uint32_t));
    pos += sizeof(uint32_t);

    if (model_loaded_) {
        auto write_vec = [&](const std::vector<float>& v) {
            const size_t bytes = v.size() * sizeof(float);
            std::memcpy(out.data() + pos, v.data(), bytes);
            pos += bytes;
        };
        write_vec(w1_);
        write_vec(b1_);
        write_vec(w2_);
        write_vec(b2_);
        write_vec(w3_);
        std::memcpy(out.data() + pos, &b3_, sizeof(float));
        pos += sizeof(float);
    }

    if (!bf_bytes.empty()) {
        std::memcpy(out.data() + pos, bf_bytes.data(), bf_bytes.size());
    }
    return out;
}

LearnedBloomFilter LearnedBloomFilter::deserialize(const std::vector<uint8_t>& raw_bytes) {
    if (raw_bytes.size() < 1 + sizeof(float) + sizeof(uint32_t) * 2) {
        throw std::runtime_error("Corrupted LearnedBloomFilter buffer");
    }

    LearnedBloomFilter lbf;
    size_t pos = 0;
    lbf.model_loaded_ = (raw_bytes[pos++] != 0);
    std::memcpy(&lbf.threshold_, raw_bytes.data() + pos, sizeof(float));
    pos += sizeof(float);

    uint32_t backup_cnt = 0;
    uint32_t bf_len = 0;
    std::memcpy(&backup_cnt, raw_bytes.data() + pos, sizeof(uint32_t));
    pos += sizeof(uint32_t);
    std::memcpy(&bf_len, raw_bytes.data() + pos, sizeof(uint32_t));
    pos += sizeof(uint32_t);
    lbf.backup_key_count_ = backup_cnt;

    if (lbf.model_loaded_) {
        lbf.w1_.resize(H1_DIM * FEATURE_DIM);
        lbf.b1_.resize(H1_DIM);
        lbf.w2_.resize(H2_DIM * H1_DIM);
        lbf.b2_.resize(H2_DIM);
        lbf.w3_.resize(H2_DIM);

        auto read_vec = [&](std::vector<float>& v) {
            const size_t bytes = v.size() * sizeof(float);
            std::memcpy(v.data(), raw_bytes.data() + pos, bytes);
            pos += bytes;
        };
        read_vec(lbf.w1_);
        read_vec(lbf.b1_);
        read_vec(lbf.w2_);
        read_vec(lbf.b2_);
        read_vec(lbf.w3_);
        std::memcpy(&lbf.b3_, raw_bytes.data() + pos, sizeof(float));
        pos += sizeof(float);
    }

    std::vector<uint8_t> bf_buf(raw_bytes.begin() + static_cast<std::ptrdiff_t>(pos), raw_bytes.end());
    lbf.backup_bloom_ = BloomFilter::deserialize(bf_buf);
    return lbf;
}

} // namespace lsm
