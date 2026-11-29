#include "lsm/sstable.hpp"
#include <algorithm>
#include <fstream>
#include <stdexcept>

namespace lsm {

namespace {
constexpr uint64_t SSTABLE_MAGIC = 0x4C534D5353543032ULL; // "LSMSST02" (with Bloom Filter)
constexpr size_t SPARSE_INTERVAL = 32;
constexpr size_t FOOTER_SIZE = 32; // [index_offset][filter_offset][entry_count][magic]
} // namespace

std::shared_ptr<SSTable> SSTable::build_from_memtable(
    const MemTable& memtable,
    const std::filesystem::path& filepath,
    uint64_t id,
    size_t bloom_bits_per_key) {

    const auto& entries = memtable.entries();
    if (entries.empty()) {
        throw std::invalid_argument("Cannot build SSTable from an empty MemTable");
    }

    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to create SSTable: " + filepath.string());
    }

    auto sst = std::shared_ptr<SSTable>(new SSTable(filepath, id));
    sst->min_key_ = entries.begin()->first;
    sst->max_key_ = entries.rbegin()->first;
    sst->entry_count_ = entries.size();
    sst->bloom_filter_ = BloomFilter(entries.size(), bloom_bits_per_key);

    // 1. Write Data Section & populate Bloom Filter + Sparse Index
    size_t idx = 0;
    for (const auto& [key, entry] : entries) {
        const auto current_offset = static_cast<uint64_t>(out.tellp());

        if (idx % SPARSE_INTERVAL == 0) {
            sst->sparse_index_.push_back(IndexEntry{key, current_offset});
        }
        sst->bloom_filter_.add(key);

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

    // 2. Write Sparse Index Block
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

    // 3. Write Bloom Filter Block
    const auto filter_offset = static_cast<uint64_t>(out.tellp());
    const auto filter_bytes = sst->bloom_filter_.serialize();
    const auto filter_len = static_cast<uint32_t>(filter_bytes.size());
    out.write(reinterpret_cast<const char*>(&filter_len), sizeof(filter_len));
    out.write(reinterpret_cast<const char*>(filter_bytes.data()),
              static_cast<std::streamsize>(filter_len));

    // 4. Write 32-byte Footer at EOF
    out.write(reinterpret_cast<const char*>(&index_offset), sizeof(index_offset));
    out.write(reinterpret_cast<const char*>(&filter_offset), sizeof(filter_offset));
    out.write(reinterpret_cast<const char*>(&sst->entry_count_), sizeof(sst->entry_count_));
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
    uint64_t magic = 0;

    in.read(reinterpret_cast<char*>(&index_offset), sizeof(index_offset));
    in.read(reinterpret_cast<char*>(&filter_offset), sizeof(filter_offset));
    in.read(reinterpret_cast<char*>(&entry_count), sizeof(entry_count));
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));

    if (magic != SSTABLE_MAGIC) {
        throw std::runtime_error("Invalid SSTable magic number: " + filepath.string());
    }

    auto sst = std::shared_ptr<SSTable>(new SSTable(filepath, id));
    sst->file_size_bytes_ = file_size;
    sst->entry_count_ = entry_count;
    sst->data_end_offset_ = index_offset;

    // Load Sparse Index into RAM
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

    // Load Bloom Filter into RAM
    in.seekg(static_cast<std::streamoff>(filter_offset));
    uint32_t filter_len = 0;
    in.read(reinterpret_cast<char*>(&filter_len), sizeof(filter_len));
    std::vector<uint8_t> filter_buf(filter_len);
    in.read(reinterpret_cast<char*>(filter_buf.data()), static_cast<std::streamsize>(filter_len));
    sst->bloom_filter_ = BloomFilter::deserialize(filter_buf);

    return sst;
}

std::optional<Entry> SSTable::get(const std::string& key) const {
    // 1. Fast min/max range reject in RAM
    if (key < min_key_ || key > max_key_ || sparse_index_.empty()) {
        return std::nullopt;
    }

    // 2. Bloom Filter check in RAM — avoids touching disk ~99% of the time on missing keys
    if (!bloom_filter_.might_contain(key)) {
        bloom_rejects_.fetch_add(1, std::memory_order_relaxed);
        return std::nullopt;
    }

    // 3. Binary search Sparse Index in RAM and seek on disk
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

        if (!in.read(reinterpret_cast<char*>(&seq), sizeof(seq))) break;
        if (!in.read(reinterpret_cast<char*>(&deleted_flag), sizeof(deleted_flag))) break;
        if (!in.read(reinterpret_cast<char*>(&key_len), sizeof(key_len))) break;

        std::string curr_key(key_len, '\0');
        if (!in.read(curr_key.data(), static_cast<std::streamsize>(key_len))) break;

        if (!in.read(reinterpret_cast<char*>(&val_len), sizeof(val_len))) break;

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
