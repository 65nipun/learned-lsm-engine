#include "lsm/bandit_scheduler.hpp"
#include <algorithm>
#include <cmath>

namespace lsm {

LinUCBScheduler::LinUCBScheduler(double alpha) : alpha_(alpha) {
    for (size_t i = 0; i < DIM; ++i) {
        b_[i] = 0.0;
        for (size_t j = 0; j < DIM; ++j) {
            A_[i][j] = (i == j) ? 1.0 : 0.0;
        }
    }
    // Warm-start prior: favor high tombstone density (+1.0) and penalize high overlap (-0.8)
    b_[2] = 1.0;
    b_[3] = -0.8;
}

std::array<double, LinUCBScheduler::DIM> LinUCBScheduler::extract_context(
    const std::shared_ptr<SSTable>& candidate,
    const std::vector<std::shared_ptr<SSTable>>& next_level_files,
    uint64_t recent_reads,
    uint64_t recent_writes) {

    const double size_mb = std::min(5.0, static_cast<double>(candidate->file_size_bytes()) / (1024.0 * 1024.0));
    const double entries = static_cast<double>(std::max<uint64_t>(1, candidate->entry_count()));
    const double tomb_ratio = static_cast<double>(candidate->tombstone_count()) / entries;

    uint64_t overlap_bytes = 0;
    for (const auto& next_sst : next_level_files) {
        if (CompactionEngine::ranges_overlap(
                candidate->min_key(), candidate->max_key(),
                next_sst->min_key(), next_sst->max_key())) {
            overlap_bytes += next_sst->file_size_bytes();
        }
    }
    const double cand_bytes = static_cast<double>(std::max<uint64_t>(1, candidate->file_size_bytes()));
    const double overlap_ratio = std::min(5.0, static_cast<double>(overlap_bytes) / cand_bytes);

    const double total_ops = static_cast<double>(std::max<uint64_t>(1, recent_reads + recent_writes));
    const double read_ratio = static_cast<double>(recent_reads) / total_ops;

    return {1.0, size_mb, tomb_ratio, overlap_ratio, read_ratio};
}

std::array<double, LinUCBScheduler::DIM> LinUCBScheduler::solve_linear_system(
    std::array<std::array<double, DIM>, DIM> M,
    std::array<double, DIM> rhs) {

    for (size_t col = 0; col < DIM; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row < DIM; ++row) {
            if (std::abs(M[row][col]) > std::abs(M[pivot][col])) {
                pivot = row;
            }
        }
        std::swap(M[col], M[pivot]);
        std::swap(rhs[col], rhs[pivot]);

        const double diag = (std::abs(M[col][col]) < 1e-12) ? 1e-12 : M[col][col];
        for (size_t row = col + 1; row < DIM; ++row) {
            const double factor = M[row][col] / diag;
            for (size_t k = col; k < DIM; ++k) {
                M[row][k] -= factor * M[col][k];
            }
            rhs[row] -= factor * rhs[col];
        }
    }

    std::array<double, DIM> x{};
    for (int i = static_cast<int>(DIM) - 1; i >= 0; --i) {
        const auto idx = static_cast<size_t>(i);
        double sum = rhs[idx];
        for (size_t j = idx + 1; j < DIM; ++j) {
            sum -= M[idx][j] * x[j];
        }
        const double diag = (std::abs(M[idx][idx]) < 1e-12) ? 1e-12 : M[idx][idx];
        x[idx] = sum / diag;
    }
    return x;
}

size_t LinUCBScheduler::select_candidate(
    const std::vector<std::shared_ptr<SSTable>>& candidates,
    const std::vector<std::shared_ptr<SSTable>>& next_level_files,
    uint64_t recent_reads,
    uint64_t recent_writes) const {

    if (candidates.size() <= 1) {
        return 0;
    }

    const auto theta = solve_linear_system(A_, b_);

    size_t best_idx = 0;
    double best_ucb = -1e18;

    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto x = extract_context(candidates[i], next_level_files, recent_reads, recent_writes);
        const auto A_inv_x = solve_linear_system(A_, x);

        double mean = 0.0;
        double var = 0.0;
        for (size_t d = 0; d < DIM; ++d) {
            mean += theta[d] * x[d];
            var += x[d] * A_inv_x[d];
        }

        const double ucb = mean + (0.15 * alpha_) * std::sqrt(std::max(0.0, var));
        if (ucb > best_ucb) {
            best_ucb = ucb;
            best_idx = i;
        }
    }

    return best_idx;
}

double LinUCBScheduler::compute_reward(const CompactionStats& stats) noexcept {
    const double read_b = static_cast<double>(std::max<uint64_t>(1, stats.bytes_read));
    const double write_b = static_cast<double>(stats.bytes_written);
    const double keys_m = static_cast<double>(std::max<uint64_t>(1, stats.keys_merged));
    const double tombs_d = static_cast<double>(stats.tombstones_dropped);

    const double space_saved_ratio = (read_b - write_b) / read_b;
    const double write_amp_penalty = 0.4 * (write_b / (16.0 * 1024.0));
    const double tomb_purge_bonus = 0.5 * (tombs_d / keys_m);

    return std::clamp(space_saved_ratio + tomb_purge_bonus - write_amp_penalty, -1.0, 2.0);
}

void LinUCBScheduler::update(const std::array<double, DIM>& context, const CompactionStats& stats) {
    const double reward = compute_reward(stats);
    for (size_t i = 0; i < DIM; ++i) {
        b_[i] += reward * context[i];
        for (size_t j = 0; j < DIM; ++j) {
            A_[i][j] += context[i] * context[j];
        }
    }
    ++decisions_;
    cumulative_reward_ += reward;
}

} // namespace lsm
