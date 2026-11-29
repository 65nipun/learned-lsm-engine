#include "lsm/learned_filter.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace lsm {

namespace {
std::array<float, SharedMLPModel::FEATURE_DIM> extract_features(const std::string& key) noexcept {
    std::array<float, SharedMLPModel::FEATURE_DIM> feats{};
    const size_t limit = std::min(key.size(), SharedMLPModel::FEATURE_DIM - 1);
    for (size_t i = 0; i < limit; ++i) {
        feats[i] = static_cast<unsigned char>(key[i]) / 128.0f;
    }
    feats[SharedMLPModel::FEATURE_DIM - 1] =
        static_cast<float>(std::min<size_t>(key.size(), 64)) / 64.0f;
    return feats;
}
} // namespace

std::shared_ptr<const SharedMLPModel> SharedMLPModel::load(const std::filesystem::path& weights_path) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, std::shared_ptr<const SharedMLPModel>> cache;

    const std::string key = weights_path.string();
    std::lock_guard lock(cache_mutex);
    if (auto it = cache.find(key); it != cache.end()) {
        return it->second;
    }

    std::ifstream in(weights_path, std::ios::binary);
    if (!in.is_open()) {
        return nullptr;
    }

    uint32_t f_dim = 0, h1 = 0, h2 = 0;
    in.read(reinterpret_cast<char*>(&f_dim), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&h1), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&h2), sizeof(uint32_t));

    if (f_dim != FEATURE_DIM || h1 != H1_DIM || h2 != H2_DIM) {
        throw std::runtime_error("LearnedBloomFilter model dimension mismatch");
    }

    auto m = std::make_shared<SharedMLPModel>();
    m->w1.resize(H1_DIM * FEATURE_DIM);
    m->b1.resize(H1_DIM);
    m->w2.resize(H2_DIM * H1_DIM);
    m->b2.resize(H2_DIM);
    m->w3.resize(H2_DIM);

    in.read(reinterpret_cast<char*>(m->w1.data()), static_cast<std::streamsize>(m->w1.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(m->b1.data()), static_cast<std::streamsize>(m->b1.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(m->w2.data()), static_cast<std::streamsize>(m->w2.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(m->b2.data()), static_cast<std::streamsize>(m->b2.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(m->w3.data()), static_cast<std::streamsize>(m->w3.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(&m->b3), sizeof(float));

    if (!in) {
        return nullptr;
    }

    cache[key] = m;
    return m;
}

float SharedMLPModel::predict_score(const std::string& key) const {
    const auto x = extract_features(key);

    std::array<float, H1_DIM> a1{};
    for (size_t i = 0; i < H1_DIM; ++i) {
        float sum = b1[i];
        const size_t row = i * FEATURE_DIM;
        for (size_t j = 0; j < FEATURE_DIM; ++j) {
            sum += w1[row + j] * x[j];
        }
        a1[i] = sum > 0.0f ? sum : 0.0f;
    }

    std::array<float, H2_DIM> a2{};
    for (size_t i = 0; i < H2_DIM; ++i) {
        float sum = b2[i];
        const size_t row = i * H1_DIM;
        for (size_t j = 0; j < H1_DIM; ++j) {
            sum += w2[row + j] * a1[j];
        }
        a2[i] = sum > 0.0f ? sum : 0.0f;
    }

    float logit = b3;
    for (size_t j = 0; j < H2_DIM; ++j) {
        logit += w3[j] * a2[j];
    }

    logit = std::clamp(logit, -20.0f, 20.0f);
    return 1.0f / (1.0f + std::exp(-logit));
}

bool LearnedBloomFilter::load_model(const std::filesystem::path& weights_path) {
    model_ = SharedMLPModel::load(weights_path);
    return static_cast<bool>(model_);
}

float LearnedBloomFilter::predict_score(const std::string& key) const {
    return model_ ? model_->predict_score(key) : 0.0f;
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
    if (model_ && model_->predict_score(key) >= threshold_) {
        return true;
    }
    return backup_bloom_.might_contain(key);
}

std::vector<uint8_t> LearnedBloomFilter::serialize() const {
    const auto bf_bytes = backup_bloom_.serialize();
    const auto backup_cnt = static_cast<uint32_t>(backup_key_count_);

    std::vector<uint8_t> out(sizeof(float) + sizeof(uint32_t) + bf_bytes.size());
    size_t pos = 0;
    std::memcpy(out.data() + pos, &threshold_, sizeof(float));
    pos += sizeof(float);
    std::memcpy(out.data() + pos, &backup_cnt, sizeof(uint32_t));
    pos += sizeof(uint32_t);
    if (!bf_bytes.empty()) {
        std::memcpy(out.data() + pos, bf_bytes.data(), bf_bytes.size());
    }
    return out;
}

LearnedBloomFilter LearnedBloomFilter::deserialize(
    const std::vector<uint8_t>& raw_bytes,
    std::shared_ptr<const SharedMLPModel> shared_model) {

    if (raw_bytes.size() < sizeof(float) + sizeof(uint32_t)) {
        throw std::runtime_error("Corrupted LearnedBloomFilter buffer");
    }

    LearnedBloomFilter lbf;
    lbf.model_ = std::move(shared_model);
    size_t pos = 0;
    std::memcpy(&lbf.threshold_, raw_bytes.data() + pos, sizeof(float));
    pos += sizeof(float);

    uint32_t backup_cnt = 0;
    std::memcpy(&backup_cnt, raw_bytes.data() + pos, sizeof(uint32_t));
    pos += sizeof(uint32_t);
    lbf.backup_key_count_ = backup_cnt;

    std::vector<uint8_t> bf_buf(raw_bytes.begin() + static_cast<std::ptrdiff_t>(pos), raw_bytes.end());
    lbf.backup_bloom_ = BloomFilter::deserialize(bf_buf);
    return lbf;
}

} // namespace lsm
