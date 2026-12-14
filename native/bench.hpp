#pragma once
#include <cstdint>

constexpr uint32_t kMaxWqesPerDoorbell = 64;

struct BenchArgs {
    uint64_t window;       // [source (half bytes), receive]
    uint64_t half;
    uint64_t table;        // MTE peer bases, or Hcomm entities indexed by peer * 3 + rail
    uint64_t program;      // core offsets followed by Span records
    uint32_t cores;
    uint32_t rank;
    uint32_t stride;       // bytes reserved per peer for this case
    uint32_t bytes;        // bytes per network write
    uint32_t batch;        // WQEs per doorbell
    uint32_t urma;
};

struct Span {
    uint32_t peer, first, count, phase, rail;
};

extern "C" void pod_launch(void* stream, BenchArgs args);
extern "C" void pod_probe(void* stream, uint64_t table, uint64_t depths, uint32_t slots);
