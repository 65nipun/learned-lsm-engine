#include "lsm/sstable.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace lsm {

namespace {
constexpr uint64_t SSTABLE_MAGIC = 0x4C534D5353543034ULL; // "LSMSST04" (supports Standard or Learned Filter)
constexpr size_t SPARSE_INTERVAL = 32;
constexpr size_t FOOTER_SIZE = 48; // [index_off][filter_off][entry_cnt][tomb_cnt][filter_type][magic]
constexpr uint64_t FILTER_STANDARD = 0;
constexpr uint64_t FILTER_LEARNED = 1;
} // namespace

SSTable::Iterator::Iterator(const std::filesystem::path& filepath, uint64_t data_end_offset)
    : data_end_offset_(data_end_offset) {
    in_.open(filepath, std::ios::binary);
    if (!in_.is_open()) {
        throw std::runtime_error("Failed to open SSTable iterator: " + filepath.string());
    }
    next();
}

void SSTable::Iterator::next() {
    if (!in_.is_open() || static_cast<uint64_t>(in_.tellg()) >= data_end_offset_) {
        valid_ = false;
        return;
    }

    uint64_t seq = 0;
    uint8_t deleted_flag = 0;
    uint32_t key_len = 0;
    uint32_t val_len = 0;

    if (!in_.read(reinterpret_cast<char*>(&seq), sizeof(seq)) ||
        !in_.read(reinterpret_cast<char*>(&deleted_flag), sizeof(deleted_flag)) ||
        !in_.read(reinterpret_cast<char*>(&key_len), sizeof(key_len))) {
        valid_ = false;
        return;
    }

    current_key_.resize(key_len);
    if (key_len > 0 && !in_.read(current_key_.data(), static_cast<std::streamsize>(key_len))) {
        valid_ = false;
        return;
    }

    if (!in_.read(reinterpret_cast<char*>(&val_len), sizeof(val_len))) {
        valid_ = false;
        return;
    }

    std::string val(val_len, '\0');
    if (val_len > 0 && !in_.read(val.data(), static_cast<std::streamsize>(val_len))) {
        valid_ = false;
        return;
    }

    current_entry_ = Entry{std::move(val), seq, deleted_flag != 0};
    valid_ = true;
}

std::shared_ptr<SSTable> SSTable::build_from_memtable(
    const MemTable& memtable,
    const std::filesystem::path& filepath,
    uint64_t id,
    size_t bloom_bits_per_key,
    const std::filesystem::path& learned_weights_path) {

    std::vector<std::pair<std::string, Entry>> sorted;
    sorted.reserve(memtable.count());
    for (const auto& [k, e] : memtable.entries()) {
        sorted.emplace_back(k, e);
    }
    return build_from_sorted_entries(sorted, filepath, id, bloom_bits_per_key, learned_weights_path);
}

std::shared_ptr<SSTable> SSTable::build_from_sorted_entries(
    const std::vector<std::pair<std::string, Entry>>& sorted_entries,
    const std::filesystem::path& filepath,
    uint64_t id,
    size_t bloom_bits_per_key,
    const std::filesystem::path& learned_weights_path) {

    if (sorted_entries.empty()) {
        throw std::invalid_argument("Cannot build SSTable from empty entries");
    }

    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create SSTable: " + filepath.string());
    }

    auto sst = std::shared_ptr<SSTable>(new SSTable(filepath, id));
    sst->min_key_ = sorted_entries.front().first;
    sst->max_key_ = sorted_entries.back().first;
    sst->entry_count_ = sorted_entries.size();

    if (!learned_weights_path.empty() && sst->learned_filter_.load_model(learned_weights_path)) {
        sst->use_learned_filter_ = true;
    } else {
        sst->use_learned_filter_ = false;
        sst->bloom_filter_ = BloomFilter(sorted_entries.size(), bloom_bits_per_key);
    }

    std::vector<std::string> all_keys;
    if (sst->use_learned_filter_) {
        all_keys.reserve(sorted_entries.size());
    }

    size_t idx = 0;
    for (const auto& [key, entry] : sorted_entries) {
        const auto current_offset = static_cast<uint64_t>(out.tellp());

        if (idx % SPARSE_INTERVAL == 0) {
            sst->sparse_index_.push_back(IndexEntry{key, current_offset});
        }
        if (sst->use_learned_filter_) {
            all_keys.push_back(key);
        } else {
            sst->bloom_filter_.add(key);
        }
        if (entry.is_deleted) {
            ++sst->tombstone_count_;
        }

        const uint8_t deleted_flag = entry.is_deleted ? 1 : 0;
        const auto key_len = static_cast<uint32_t>(key.size());
        const auto val_len = static_cast<uint32_t>(entry.value.size());

        out.write(reinterpret_cast<const char*>(&entry.seq), sizeof(entry.seq));
        out.write(reinterpret_cast<const char*>(&deleted_flag), sizeof(deleted_flag));
        out.write(reinterpret_cast<const char*>(&key_len), sizeof(key_len));
        out.write(key.data(), static_cast<std::streamsize>(key_len));
        out.write(reinterpret_cast<const char*>(&val_len), sizeof(val_len));
        if (val_len > 0) {
            out.write(entry.value.data(), static_cast<std::streamsize>(val_len));
        }
        ++idx;
    }

    if (sst->use_learned_filter_) {
        sst->learned_filter_.build(all_keys, 0.5f, 8);
    }

    // Sparse Index Block
    const auto index_offset = static_cast<uint64_t>(out.tellp());
    sst->data_end_offset_ = index_offset;

    const auto min_len = static_cast<uint32_t>(sst->min_key_.size());
    const auto max_len = static_cast<uint32_t>(sst->max_key_.size());
    out.write(reinterpret_cast<const char*>(&min_len), sizeof(min_len));
    out.write(sst->min_key_.data(), static_cast<std::streamsize>(min_len));
    out.write(reinterpret_cast<const char*>(&max_len), sizeof(max_len));
    out.write(sst->max_key_.data(), static_cast<std::streamsize>(max_len));

    const auto num_index_entries = static_cast<uint32_t>(sst->sparse_index_.size());
    out.write(reinterpret_cast<const char*>(&num_index_entries), sizeof(num_index_entries));
    for (const auto& item : sst->sparse_index_) {
        const auto klen = static_cast<uint32_t>(item.key.size());
        out.write(reinterpret_cast<const char*>(&klen), sizeof(klen));
        out.write(item.key.data(), static_cast<std::streamsize>(klen));
        out.write(reinterpret_cast<const char*>(&item.offset), sizeof(item.offset));
    }

    // Filter Block (Standard or Learned)
    const auto filter_offset = static_cast<uint64_t>(out.tellp());
    const auto filter_bytes = sst->use_learned_filter_
        ? sst->learned_filter_.serialize()
        : sst->bloom_filter_.serialize();
    const auto filter_len = static_cast<uint32_t>(filter_bytes.size());
    out.write(reinterpret_cast<const char*>(&filter_len), sizeof(filter_len));
    out.write(reinterpret_cast<const char*>(filter_bytes.data()),
              static_cast<std::streamsize>(filter_len));

    // 48-byte Footer
    const uint64_t filter_type = sst->use_learned_filter_ ? FILTER_LEARNED : FILTER_STANDARD;
    out.write(reinterpret_cast<const char*>(&index_offset), sizeof(index_offset));
    out.write(reinterpret_cast<const char*>(&filter_offset), sizeof(filter_offset));
    out.write(reinterpret_cast<const char*>(&sst->entry_count_), sizeof(sst->entry_count_));
    out.write(reinterpret_cast<const char*>(&sst->tombstone_count_), sizeof(sst->tombstone_count_));
    out.write(reinterpret_cast<const char*>(&filter_type), sizeof(filter_type));
    out.write(reinterpret_cast<const char*>(&SSTABLE_MAGIC), sizeof(SSTABLE_MAGIC));

    sst->file_size_bytes_ = static_cast<uint64_t>(out.tellp());
    out.flush();
    return sst;
}

std::shared_ptr<SSTable> SSTable::open(const std::filesystem::path& filepath, uint64_t id) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open SSTable: " + filepath.string());
    }

    const auto file_size = static_cast<uint64_t>(in.tellg());
    if (file_size < FOOTER_SIZE) {
        throw std::runtime_error("Corrupted SSTable: " + filepath.string());
    }

    in.seekg(static_cast<std::streamoff>(file_size - FOOTER_SIZE));
    uint64_t index_offset = 0;
    uint64_t filter_offset = 0;
    uint64_t entry_count = 0;
    uint64_t tombstone_count = 0;
    uint64_t filter_type = 0;
    uint64_t magic = 0;

    in.read(reinterpret_cast<char*>(&index_offset), sizeof(index_offset));
    in.read(reinterpret_cast<char*>(&filter_offset), sizeof(filter_offset));
    in.read(reinterpret_cast<char*>(&entry_count), sizeof(entry_count));
    in.read(reinterpret_cast<char*>(&tombstone_count), sizeof(tombstone_count));
    in.read(reinterpret_cast<char*>(&filter_type), sizeof(filter_type));
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));

    if (magic != SSTABLE_MAGIC) {
        throw std::runtime_error("Invalid SSTable magic number: " + filepath.string());
    }

    auto sst = std::shared_ptr<SSTable>(new SSTable(filepath, id));
    sst->file_size_bytes_ = file_size;
    sst->entry_count_ = entry_count;
    sst->tombstone_count_ = tombstone_count;
    sst->data_end_offset_ = index_offset;
    sst->use_learned_filter_ = (filter_type == FILTER_LEARNED);

    in.seekg(static_cast<std::streamoff>(index_offset));

    uint32_t min_len = 0;
    in.read(reinterpret_cast<char*>(&min_len), sizeof(min_len));
    sst->min_key_.resize(min_len);
    in.read(sst->min_key_.data(), static_cast<std::streamsize>(min_len));

    uint32_t max_len = 0;
    in.read(reinterpret_cast<char*>(&max_len), sizeof(max_len));
    sst->max_key_.resize(max_len);
    in.read(sst->max_key_.data(), static_cast<std::streamsize>(max_len));

    uint32_t num_index_entries = 0;
    in.read(reinterpret_cast<char*>(&num_index_entries), sizeof(num_index_entries));
    sst->sparse_index_.reserve(num_index_entries);

    for (uint32_t i = 0; i < num_index_entries; ++i) {
        uint32_t klen = 0;
        in.read(reinterpret_cast<char*>(&klen), sizeof(klen));
        std::string k(klen, '\0');
        in.read(k.data(), static_cast<std::streamsize>(klen));
        uint64_t off = 0;
        in.read(reinterpret_cast<char*>(&off), sizeof(off));
        sst->sparse_index_.push_back(IndexEntry{std::move(k), off});
    }

    in.seekg(static_cast<std::streamoff>(filter_offset));
    uint32_t filter_len = 0;
    in.read(reinterpret_cast<char*>(&filter_len), sizeof(filter_len));
    std::vector<uint8_t> filter_buf(filter_len);
    in.read(reinterpret_cast<char*>(filter_buf.data()), static_cast<std::streamsize>(filter_len));

    if (sst->use_learned_filter_) {
        sst->learned_filter_ = LearnedBloomFilter::deserialize(filter_buf);
    } else {
        sst->bloom_filter_ = BloomFilter::deserialize(filter_buf);
    }

    return sst;
}

std::optional<Entry> SSTable::get(const std::string& key) const {
    if (key < min_key_ || key > max_key_ || sparse_index_.empty()) {
        return std::nullopt;
    }

    const bool maybe_present = use_learned_filter_
        ? learned_filter_.might_contain(key)
        : bloom_filter_.might_contain(key);

    if (!maybe_present) {
        bloom_rejects_.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }

    disk_seeks_.fetch_add(1, std::memory_order_relaxed);

    auto it = std::upper_bound(
        sparse_index_.begin(),
        sparse_index_.end(),
        key,
        [](const std::string& target, const IndexEntry& idx_entry) {
            return target < idx_entry.key;
        });

    if (it != sparse_index_.begin()) {
        --it;
    }

    const uint64_t start_offset = it->offset;
    const uint64_t end_offset = (std::next(it) != sparse_index_.end())
                                    ? std::next(it)->offset
                                    : data_end_offset_;

    std::ifstream in(filepath_, std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Failed to open SSTable for read: " + filepath_.string());
    }

    in.seekg(static_cast<std::streamoff>(start_offset));

    while (static_cast<uint64_t>(in.tellg()) < end_offset) {
        uint64_t seq = 0;
        uint8_t deleted_flag = 0;
        uint32_t key_len = 0;
        uint32_t val_len = 0;

        if (!in_.read(reinterpret_cast<char*>(&seq), sizeof(seq))) break;
        if (!in_.read(reinterpret_cast<char*>(&deleted_flag), sizeof(deleted_flag))) break;
        if (!in_.read(reinterpret_cast<char*>(&key_len), sizeof(key_len))) break;

        std::string curr_key(key_len, '\0');
        if (!in_.read(curr_key.data(), static_cast<std::streamsize>(key_len))) break;

        if (!in_.read(reinterpret_cast<char*>(&val_len), sizeof(val_len))) break;

        if (curr_key == key) {
            std::string val(val_len, '\0');
            if (val_len > 0) {
                in.read(val.data(), static_cast<std::streamsize>(val_len));
            }
            return Entry{std::move(val), seq, deleted_flag != 0};
        }

        if (curr_key > key) {
            return std::nullopt;
        }

        if (val_len > 0) {
            in.seekg(static_cast<std::streamoff>(val_len), std::ios::cur);
        }
    }

    return std::nullopt;
}

} // namespace lsm
