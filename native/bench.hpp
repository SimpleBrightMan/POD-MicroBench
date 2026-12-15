#pragma once
#include <cstdint>

constexpr uint32_t kMaxWqesPerDoorbell = 64;
// One cache line per scalar semaphore, per-core epoch and incoming half-rank flag.
constexpr uint32_t kControlLine = 128;
constexpr uint32_t kEpochBaseLine = 2;  // Lines 0 and 1 hold arrivals and release.
constexpr uint32_t kInboxBaseLine = kEpochBaseLine + 32;
// The EP64 half-phase and end-of-launch barriers advance independently.
constexpr uint32_t kEndEpochLine = kInboxBaseLine + 32;
constexpr uint32_t kEndInboxLine = kEndEpochLine + 1;
constexpr uint32_t kControlBytes = (kEndInboxLine + 64) * kControlLine;

struct BenchArgs {
    uint64_t window;       // [source (half bytes), receive]
    uint64_t half;
    uint64_t table;        // MTE peer bases, or per-peer/rail/replica Hcomm entities
    uint64_t program;      // core offsets followed by Span records
    uint32_t cores;
    uint32_t rank;
    uint32_t stride;       // bytes reserved per peer for this case
    uint32_t bytes;        // bytes per network write
    uint32_t batch;        // WQEs per doorbell
    uint32_t urma;
    uint32_t slots;
    uint32_t sync;         // 0: local drain; 1: rank; 2: rank and half
    uint32_t halfRanks;
    uint64_t controlPeers;
};

struct Span {
    uint32_t peer, first, count, phase, channel, quotas[3];
};

extern "C" void pod_launch(void* stream, BenchArgs args);
constexpr uint32_t kCheckThreads = 128;
extern "C" void pod_check_async(void* stream, BenchArgs args, uint64_t validWords, uint64_t errors);
extern "C" void pod_probe(void* stream, uint64_t table, uint64_t depths, uint32_t slots);
