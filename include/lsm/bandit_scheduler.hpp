#pragma once

#include "lsm/compaction.hpp"
#include "lsm/sstable.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace lsm {

class LinUCBScheduler {
public:
    static constexpr size_t DIM = 5;

    explicit LinUCBScheduler(double alpha = 0.5);

    // Build 5D feature vector for a candidate SSTable given next-level files & read/write counts
    static std::array<double, DIM> extract_context(
        const std::shared_ptr<SSTable>& candidate,
        const std::vector<std::shared_ptr<SSTable>>& next_level_files,
        uint64_t recent_reads,
        uint64_t recent_writes);

    // Select best candidate index using Upper Confidence Bound
    size_t select_candidate(
        const std::vector<std::shared_ptr<SSTable>>& candidates,
        const std::vector<std::shared_ptr<SSTable>>& next_level_files,
        uint64_t recent_reads,
        uint64_t recent_writes) const;

    // Update ridge-regression matrix A and vector b after observing compaction outcome
    void update(const std::array<double, DIM>& context, const CompactionStats& stats);

    // Compute scalar reward from compaction telemetry
    static double compute_reward(const CompactionStats& stats) noexcept;

    uint64_t decisions_made() const noexcept { return decisions_; }
    double cumulative_reward() const noexcept { return cumulative_reward_; }

private:
    static std::array<double, DIM> solve_linear_system(
        std::array<std::array<double, DIM>, DIM> M,
        std::array<double, DIM> rhs);

    double alpha_;
    std::array<std::array<double, DIM>, DIM> A_{};
    std::array<double, DIM> b_{};
    uint64_t decisions_ = 0;
    double cumulative_reward_ = 0.0;
};

} // namespace lsm
