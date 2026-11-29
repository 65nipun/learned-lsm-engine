cmake_minimum_required(VERSION 3.24)
project(LearnedLSM VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(lsm_core
    src/wal.cpp
    src/memtable.cpp
    src/sstable.cpp
    src/bloom_filter.cpp
    src/learned_filter.cpp
    src/compaction.cpp
    src/bandit_scheduler.cpp
    src/db.cpp
)

target_include_directories(lsm_core PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_options(lsm_core PRIVATE -Wall -Wextra -Wpedantic)

add_executable(lsm_cli src/main.cpp)
target_link_libraries(lsm_cli PRIVATE lsm_core)

add_executable(ycsb_bench benchmarks/ycsb_bench.cpp)
target_link_libraries(ycsb_bench PRIVATE lsm_core)

add_executable(test_wal_recovery tests/test_wal_recovery.cpp)
target_link_libraries(test_wal_recovery PRIVATE lsm_core)

add_executable(test_sstable tests/test_sstable.cpp)
target_link_libraries(test_sstable PRIVATE lsm_core)

add_executable(test_l0_flush tests/test_l0_flush.cpp)
target_link_libraries(test_l0_flush PRIVATE lsm_core)

add_executable(test_bloom tests/test_bloom.cpp)
target_link_libraries(test_bloom PRIVATE lsm_core)

add_executable(test_compaction tests/test_compaction.cpp)
target_link_libraries(test_compaction PRIVATE lsm_core)

add_executable(test_concurrency tests/test_concurrency.cpp)
target_link_libraries(test_concurrency PRIVATE lsm_core)

add_executable(test_learned_filter tests/test_learned_filter.cpp)
target_link_libraries(test_learned_filter PRIVATE lsm_core)

add_executable(test_bandit tests/test_bandit.cpp)
target_link_libraries(test_bandit PRIVATE lsm_core)
