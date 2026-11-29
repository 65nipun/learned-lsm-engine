# Learned LSM-Tree Storage Engine (`C++23` · `PyTorch` · `LinUCB`)

A crash-safe, multi-threaded **Log-Structured Merge-Tree (LSM-Tree)** key-value storage engine built from scratch in **C++23**, augmented with two machine learning subsystems that reduce memory footprint and compaction write amplification while guaranteeing exact lookups.

## System Architecture

```text
  Writes: put(k, v) / remove(k)
             │
             ▼
  ┌─────────────────────┐      ┌──────────────────────────┐
  │  Binary WAL (Disk)  │─────►│  Sorted MemTable (RAM)   │
  │  FNV-1a Checksums   │      │  std::map + Seq Numbers  │
  └─────────────────────┘      └────────────┬─────────────┘
                                            │ Flush @ Size Threshold
                                            ▼
  ┌─────────────────────────────────────────────────────────┐
  │                 Immutable SSTables (L0 – L3)            │
  │  [Data Blocks] ─► [Sparse Index] ─► [Hybrid Learned BF] │
  └─────────────────────────┬───────────────────────────────┘
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
  Read Path (Parallel)                Compaction Path (Leveled)
  std::shared_lock                    LinUCB Contextual Bandit
  Shared MLP + Backup BF              O(N log K) Min-Heap Merge
