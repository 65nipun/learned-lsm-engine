#include "lsm/db.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct BenchMetrics {
    std::string engine_name;
    std::string workload;
    double throughput_ops_sec = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    uint64_t compactions = 0;
    uint64_t compaction_bytes_written = 0;
    size_t filter_ram_bytes = 0;
    uint64_t disk_seeks = 0;
    uint64_t filter_rejects = 0;
};

std::string make_key(int id) {
    std::ostringstream oss;
    oss << "user_" << std::setw(6) << std::setfill('0') << id;
    return oss.str();
}

std::string make_value(int id, int rev = 0) {
    return "payload_record_" + std::to_string(id) + "_rev_" + std::to_string(rev) + "_padding_data_block";
}

double percentile(std::vector<double>& latencies_us, double p) {
    if (latencies_us.empty()) return 0.0;
    std::sort(latencies_us.begin(), latencies_us.end());
    const size_t idx = static_cast<size_t>((p / 100.0) * static_cast<double>(latencies_us.size() - 1));
    return latencies_us[idx];
}

BenchMetrics run_suite(const std::string& engine_name,
                       lsm::CompactionPolicy policy,
                       const std::filesystem::path& weights_path,
                       std::ofstream& csv) {
    const std::filesystem::path db_dir = "./bench_tmp_" + engine_name;
    std::filesystem::remove_all(db_dir);

    // 16 KB MemTable limit + 4-file L0 trigger to exercise multi-level compaction thoroughly
    lsm::DB db(db_dir, 16 * 1024, 4, policy, weights_path);

    constexpr int NUM_KEYS = 4000;      // Even keys: user_000000, user_000002, ...
    constexpr int OPS_PER_WORKLOAD = 4000;
    std::mt19937 rng(42);

    // Phase 1: Bulk Load (4,000 keys)
    {
        std::vector<double> lats;
        lats.reserve(NUM_KEYS);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < NUM_KEYS; ++i) {
            const auto op_start = std::chrono::steady_clock::now();
            db.put(make_key(i * 2), make_value(i * 2, 0));
            const auto op_end = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::micro>(op_end - op_start).count());
        }
        db.flush();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        BenchMetrics m{
            engine_name, "Load-4K",
            NUM_KEYS / sec, percentile(lats, 50.0), percentile(lats, 99.0),
            db.total_compactions(), db.total_compaction_bytes_written(),
            db.total_filter_memory_bytes(), db.total_disk_seeks(), db.total_filter_rejects()
        };
        csv << m.engine_name << "," << m.workload << "," << m.throughput_ops_sec << ","
            << m.p50_us << "," << m.p99_us << "," << m.compactions << ","
            << m.compaction_bytes_written << "," << m.filter_ram_bytes << ","
            << m.disk_seeks << "," << m.filter_rejects << "\n";
    }

    // Phase 2: YCSB-A (50% Read / 50% Update)
    {
        std::uniform_int_distribution<int> key_dist(0, NUM_KEYS - 1);
        std::uniform_int_distribution<int> op_dist(0, 99);
        std::vector<double> lats;
        lats.reserve(OPS_PER_WORKLOAD);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < OPS_PER_WORKLOAD; ++i) {
            const int k = key_dist(rng) * 2;
            const auto op_start = std::chrono::steady_clock::now();
            if (op_dist(rng) < 50) {
                volatile auto res = db.get(make_key(k));
                (void)res;
            } else {
                db.put(make_key(k), make_value(k, i + 1));
            }
            const auto op_end = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::micro>(op_end - op_start).count());
        }
        db.flush();
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        BenchMetrics m{
            engine_name, "YCSB-A (50R/50W)",
            OPS_PER_WORKLOAD / sec, percentile(lats, 50.0), percentile(lats, 99.0),
            db.total_compactions(), db.total_compaction_bytes_written(),
            db.total_filter_memory_bytes(), db.total_disk_seeks(), db.total_filter_rejects()
        };
        csv << m.engine_name << "," << m.workload << "," << m.throughput_ops_sec << ","
            << m.p50_us << "," << m.p99_us << "," << m.compactions << ","
            << m.compaction_bytes_written << "," << m.filter_ram_bytes << ","
            << m.disk_seeks << "," << m.filter_rejects << "\n";
    }

    // Phase 3: YCSB-C (100% Read: 50% existing even keys, 50% missing odd keys)
    BenchMetrics final_read_metrics;
    {
        std::uniform_int_distribution<int> key_dist(0, NUM_KEYS - 1);
        std::vector<double> lats;
        lats.reserve(OPS_PER_WORKLOAD);

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < OPS_PER_WORKLOAD; ++i) {
            const int base = key_dist(rng) * 2;
            const int query_id = (i % 2 == 0) ? base : (base + 1);
            const auto op_start = std::chrono::steady_clock::now();
            volatile auto res = db.get(make_key(query_id));
            (void)res;
            const auto op_end = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::micro>(op_end - op_start).count());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        final_read_metrics = BenchMetrics{
            engine_name, "YCSB-C (100R)",
            OPS_PER_WORKLOAD / sec, percentile(lats, 50.0), percentile(lats, 99.0),
            db.total_compactions(), db.total_compaction_bytes_written(),
            db.total_filter_memory_bytes(), db.total_disk_seeks(), db.total_filter_rejects()
        };
        csv << final_read_metrics.engine_name << "," << final_read_metrics.workload << ","
            << final_read_metrics.throughput_ops_sec << "," << final_read_metrics.p50_us << ","
            << final_read_metrics.p99_us << "," << final_read_metrics.compactions << ","
            << final_read_metrics.compaction_bytes_written << "," << final_read_metrics.filter_ram_bytes << ","
            << final_read_metrics.disk_seeks << "," << final_read_metrics.filter_rejects << "\n";
    }

    // Phase 4: YCSB-D (95% Read / 5% Insert — Skewed Hot Keys)
    {
        std::uniform_int_distribution<int> hot_dist(NUM_KEYS - 400, NUM_KEYS - 1);
        std::uniform_int_distribution<int> op_dist(0, 99);
        std::vector<double> lats;
        lats.reserve(OPS_PER_WORKLOAD);

        int next_insert = NUM_KEYS;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < OPS_PER_WORKLOAD; ++i) {
            const auto op_start = std::chrono::steady_clock::now();
            if (op_dist(rng) < 95) {
                const int k = hot_dist(rng) * 2;
                volatile auto res = db.get(make_key(k));
                (void)res;
            } else {
                db.put(make_key(next_insert * 2), make_value(next_insert * 2, 1));
                ++next_insert;
            }
            const auto op_end = std::chrono::steady_clock::now();
            lats.push_back(std::chrono::duration<double, std::micro>(op_end - op_start).count());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        BenchMetrics m{
            engine_name, "YCSB-D (95R/5W)",
            OPS_PER_WORKLOAD / sec, percentile(lats, 50.0), percentile(lats, 99.0),
            db.total_compactions(), db.total_compaction_bytes_written(),
            db.total_filter_memory_bytes(), db.total_disk_seeks(), db.total_filter_rejects()
        };
        csv << m.engine_name << "," << m.workload << "," << m.throughput_ops_sec << ","
            << m.p50_us << "," << m.p99_us << "," << m.compactions << ","
            << m.compaction_bytes_written << "," << m.filter_ram_bytes << ","
            << m.disk_seeks << "," << m.filter_rejects << "\n";
    }

    std::filesystem::remove_all(db_dir);
    return final_read_metrics;
}

} // namespace

int main() {
    std::ofstream csv("benchmarks/results.csv");
    csv << "engine,workload,throughput_ops_sec,p50_us,p99_us,compactions,compaction_bytes_written,filter_ram_bytes,disk_seeks,filter_rejects\n";

    std::cout << "Running YCSB Benchmark Suite (Baseline LSM vs. Learned LSM)...\n\n";

    const auto baseline = run_suite("Baseline_LSM", lsm::CompactionPolicy::STATIC_FIRST, {}, csv);
    const auto learned  = run_suite("Learned_LSM", lsm::CompactionPolicy::LEARNED_BANDIT, "ml/weights/lbf_weights.bin", csv);
    csv.close();

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "================================================================================\n";
    std::cout << " YCSB-C (100% Point Read) Head-to-Head Summary\n";
    std::cout << "================================================================================\n";
    std::cout << std::left << std::setw(26) << "Metric"
              << std::setw(22) << "Baseline LSM"
              << std::setw(22) << "Learned LSM (AI)" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";
    std::cout << std::left << std::setw(26) << "Throughput (ops/sec)"
              << std::setw(22) << baseline.throughput_ops_sec
              << std::setw(22) << learned.throughput_ops_sec << "\n";
    std::cout << std::left << std::setw(26) << "p50 Latency (us)"
              << std::setw(22) << baseline.p50_us
              << std::setw(22) << learned.p50_us << "\n";
    std::cout << std::left << std::setw(26) << "p99 Latency (us)"
              << std::setw(22) << baseline.p99_us
              << std::setw(22) << learned.p99_us << "\n";
    std::cout << std::left << std::setw(26) << "Filter RAM (bytes)"
              << std::setw(22) << baseline.filter_ram_bytes
              << std::setw(22) << learned.filter_ram_bytes << "\n";
    std::cout << std::left << std::setw(26) << "Filter Rejects (no I/O)"
              << std::setw(22) << baseline.filter_rejects
              << std::setw(22) << learned.filter_rejects << "\n";
    std::cout << std::left << std::setw(26) << "Compaction Bytes Written"
              << std::setw(22) << baseline.compaction_bytes_written
              << std::setw(22) << learned.compaction_bytes_written << "\n";
    std::cout << "================================================================================\n";
    std::cout << "Full multi-workload telemetry saved to benchmarks/results.csv\n";

    return 0;
}
