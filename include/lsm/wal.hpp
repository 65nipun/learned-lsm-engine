#pragma once

#include "lsm/memtable.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace lsm {

class WAL {
public:
    explicit WAL(const std::filesystem::path& filepath);
    ~WAL();

    // Disable copying since WAL owns an open file stream
    WAL(const WAL&) = delete;
    WAL& operator=(const WAL&) = delete;

    // Append operations to disk immediately
    void append_put(const std::string& key, const std::string& value, uint64_t seq);
    void append_remove(const std::string& key, uint64_t seq);

    // Replay a WAL file from disk into a MemTable after a crash/restart.
    // Returns the highest sequence number recovered.
    static uint64_t recover(const std::filesystem::path& filepath, MemTable& memtable);

    // Close and delete the WAL file once its MemTable safely flushes to an SSTable
    void close_and_remove();

    const std::filesystem::path& path() const noexcept { return filepath_; }

private:
    void append_record(uint8_t op_type, const std::string& key, const std::string& value, uint64_t seq);

    std::filesystem::path filepath_;
    std::ofstream file_;
};

} // namespace lsm
