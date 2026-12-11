#include "bench.hpp"
#include "kernel_operator.h"

#if defined(__NPU_DEVICE__)
#include "direct_lane.hpp"
using namespace AscendC;

struct MtePipe {
    static constexpr unsigned slots = 4;
    bool busy[slots] = {};
    unsigned next = 0;

    __aicore__ inline void Wait(unsigned slot)
    {
        if (busy[slot]) {
            WaitFlag<HardEvent::MTE3_MTE2>(slot);
            busy[slot] = false;
        }
    }

    __aicore__ inline void Copy(uint64_t src, uint64_t dst, uint32_t bytes)
    {
        const unsigned slot = next++ % slots;
        Wait(slot);
        LocalTensor<uint8_t> ub(TPosition::VECIN, slot * 12288, bytes);
        GlobalTensor<uint8_t> from, to;
        from.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(src));
        to.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(dst));
        from.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        to.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(ub, from, bytes);
        SetFlag<HardEvent::MTE2_MTE3>(slot);
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        DataCopy(to, ub, bytes);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
        busy[slot] = true;
    }

    __aicore__ inline void Drain()
    {
        for (unsigned slot = 0; slot < slots; ++slot) Wait(slot);
        PipeBarrier<PIPE_ALL>();
    }
};

__aicore__ inline void RunMte(const BenchArgs& a, __gm__ Span* spans, uint32_t size)
{
    auto* bases = reinterpret_cast<__gm__ uint64_t*>(a.table);
    MtePipe pipe;
    uint32_t phase = 0;
    for (uint32_t i = 0; i < size; ++i) {
        uint32_t peer = spans[i].peer, first = spans[i].first, count = spans[i].count;
        if (spans[i].phase != phase) {
            pipe.Drain();
            phase = spans[i].phase;
        }
        uint64_t src = a.window + peer * a.stride + first * a.bytes;
        uint64_t dst = bases[peer] + a.half + a.rank * a.stride + first * a.bytes;
        for (uint32_t j = 0; j < count; ++j)
            pipe.Copy(src + j * a.bytes, dst + j * a.bytes, a.bytes);
    }
    pipe.Drain();
}

__aicore__ inline void RunUrmaPhase(const BenchArgs& a, __gm__ Span* spans, uint32_t size)
{
    // A worker handles one peer on two rails, or up to two single-rail peers.
    DirectUrmaLane lanes[3];
    uint32_t counts[3];
    uint64_t src[3], dst[3];
    uint32_t longest = 0;
    for (uint32_t i = 0; i < size; ++i) {
        uint32_t peer = spans[i].peer, first = spans[i].first;
        lanes[i].Init(a.table, peer * 3 + spans[i].rail);
        counts[i] = spans[i].count;
        src[i] = a.window + peer * a.stride + first * a.bytes;
        dst[i] = a.half + a.rank * a.stride + first * a.bytes;
        longest = counts[i] > longest ? counts[i] : longest;
        if (lanes[i].sqDepth < a.batch + 5 || lanes[i].cqDepth <= (a.batch + 7) / 8) {
            aclshmemi_kernel_abort("POD bench: queue too shallow\n");
            return;
        }
    }
    uint32_t done[3] = {};
    bool pending = longest > 0;
    while (pending) {
        pending = false;
        bool staged[3] = {};
        for (uint32_t i = 0; i < size; ++i) {
            uint32_t left = counts[i] - done[i];
            if (!left) continue;
            uint32_t n = left < a.batch ? left : a.batch;
            lanes[i].EnsureSpace(n, (n + 7) / 8);
            for (uint32_t j = 0; j < n; ++j) {
                uint64_t offset = uint64_t(done[i] + j) * a.bytes;
                bool signal = (j + 1) % 8 == 0 || j + 1 == n;
                lanes[i].WriteWqe(dst[i] + offset, src[i] + offset, a.bytes, signal, signal);
            }
            staged[i] = true;
            done[i] += n;
            pending |= done[i] < counts[i];
        }
        // Ring prepared rails back-to-back; descriptor construction on the next
        // rail should not serialize short transfers on a hybrid EP8 edge.
        for (uint32_t i = 0; i < size; ++i)
            if (staged[i]) lanes[i].Commit();
    }
    for (uint32_t i = 0; i < size; ++i) lanes[i].Drain();
}

__aicore__ inline void RunUrma(const BenchArgs& a, __gm__ Span* spans, uint32_t size)
{
    // Only this AIV's queues participate. A phase's final (ordered, signalled)
    // WQE has completed before any WQE in the next phase can be written.
    for (uint32_t first = 0; first < size;) {
        uint32_t phase = spans[first].phase;
        uint32_t end = first + 1;
        while (end < size && spans[end].phase == phase) ++end;
        RunUrmaPhase(a, spans + first, end - first);
        first = end;
    }
}
#endif

__mix__(1, 2) __global__ __aicore__ void pod_transfer(BenchArgs a)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AIV) {
        if (AscendC::GetSubBlockIdx() != 1) return;
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        auto* offsets = reinterpret_cast<__gm__ uint32_t*>(a.program);
        auto* spans = reinterpret_cast<__gm__ Span*>(offsets + a.cores + 1);
        uint32_t first = offsets[core], n = offsets[core + 1] - first;
        if (a.urma) RunUrma(a, spans + first, n);
        else RunMte(a, spans + first, n);
    }
#endif
}

extern "C" void pod_launch(void* stream, BenchArgs args)
{
    pod_transfer<<<args.cores, nullptr, stream>>>(args);
}

__mix__(1, 2) __global__ __aicore__ void pod_depths(uint64_t table, uint64_t depths, uint32_t slots)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AIV) {
        if (AscendC::GetSubBlockIdx() != 1) return;
        auto* handles = reinterpret_cast<__gm__ uint64_t*>(table);
        auto* out = reinterpret_cast<__gm__ uint32_t*>(depths);
        for (uint32_t i = 0; i < slots; ++i) {
            if (!asc_load_dev(handles + i)) continue;
            DirectUrmaLane lane;
            lane.Init(table, i);
            asc_store_dev(out + 2*i, lane.sqDepth);
            asc_store_dev(out + 2*i + 1, lane.cqDepth);
        }
        asc_sync_data_barrier(DSB_DDR);
    }
#endif
}

extern "C" void pod_probe(void* stream, uint64_t table, uint64_t depths, uint32_t slots)
{
    pod_depths<<<1, nullptr, stream>>>(table, depths, slots);
}
