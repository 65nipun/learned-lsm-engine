# Learned LSM-Tree Storage Engine (C++23 + PyTorch + LinUCB)

Crash-safe LSM-Tree storage engine in C++23 with a Hybrid Learned Bloom Filter (MLP + Backup Bloom Filter) and LinUCB Contextual Bandit compaction scheduler.

## Benchmark Summary (YCSB-C)
- **Filter RAM:** 5,291 B (Baseline) -> **4,700 B** (Learned LSM, -11.2%)
- **Compaction Bytes Written:** 1,034,181 B -> **863,886 B** (-16.5% Write Amp)
- **False Negatives:** 0%

## Build & Run
```bash
python3 ml/train_lbf.py
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/test_learned_filter && ./build/test_bandit && ./build/ycsb_bench
```
