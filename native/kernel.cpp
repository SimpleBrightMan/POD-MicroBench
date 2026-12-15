#include "bench.hpp"
#include "kernel_operator.h"

#if defined(__NPU_DEVICE__)
#include "direct_lane.hpp"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
using namespace AscendC;

template <unsigned slots>
struct MtePipe {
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
        LocalTensor<uint8_t> ub(TPosition::VECIN, slot * bytes, bytes);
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

template <unsigned slots>
__aicore__ inline void RunMte(const BenchArgs& a, __gm__ Span* spans, uint32_t size)
{
    auto* bases = reinterpret_cast<__gm__ uint64_t*>(a.table);
    MtePipe<slots> pipe;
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
        lanes[i].Init(a.table, spans[i].channel);
        counts[i] = spans[i].count;
        src[i] = a.window + peer * a.stride + first * a.bytes;
        dst[i] = a.half + a.rank * a.stride + first * a.bytes;
        longest = counts[i] > longest ? counts[i] : longest;
        uint32_t maxBatch = a.batch;
        if (a.halfRanks <= 4) {
            maxBatch = 0;
            for (uint32_t k = 0; k < 3; ++k)
                if (spans[i].quotas[k] > maxBatch) maxBatch = spans[i].quotas[k];
        }
        if (!maxBatch || lanes[i].sqDepth < maxBatch + 5 || lanes[i].cqDepth <= (maxBatch + 7) / 8) {
            aclshmemi_kernel_abort("POD bench: queue too shallow\n");
            return;
        }
    }
    uint32_t done[3] = {};
    bool pending = longest > 0;
    uint32_t round = 0;
    while (pending) {
        pending = false;
        bool staged[3] = {};
        for (uint32_t i = 0; i < size; ++i) {
            uint32_t left = counts[i] - done[i];
            if (!left) continue;
            uint32_t limit = a.halfRanks <= 4 ? spans[i].quotas[round] : a.batch;
            uint32_t n = left < limit ? left : limit;
            lanes[i].EnsureSpace(n, (n + 7) / 8);
            uint64_t offset = uint64_t(done[i]) * a.bytes;
            lanes[i].WriteBatch(dst[i] + offset, src[i] + offset, a.bytes, n, n == left);
            staged[i] = true;
            done[i] += n;
            pending |= done[i] < counts[i];
        }
        // Ring prepared rails back-to-back; descriptor construction on the next
        // rail should not serialize short transfers on a hybrid EP8 edge.
        for (uint32_t i = 0; i < size; ++i)
            if (staged[i]) lanes[i].Commit();
        round = round == 2 ? 0 : round + 1;
    }
    for (uint32_t i = 0; i < size; ++i) lanes[i].Drain();
}

__aicore__ inline void Backoff64()
{
    const uint64_t start = GetSystemCycle();
    while (GetSystemCycle() - start < 64U) {}
}

// Each (receiver, sender) pair owns one cache line. No host resets between launches.
__aicore__ inline void ExchangeFlags(const BenchArgs& a, uint32_t first, uint32_t width,
                                     uint32_t inbox, int32_t epoch, uint32_t worker, uint32_t workers)
{
    if (worker >= width - 1) return;
    constexpr uint32_t step = kControlLine / sizeof(int32_t);
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(a.controlPeers);
    auto* local = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peers + a.rank));
    uint32_t mySlot = a.rank - first;
    LocalTensor<int32_t> flag(TPosition::VECCALC, 0, 8);
    for (unsigned i = 0; i < 8; ++i) flag.SetValue(i, epoch);
    SetFlag<HardEvent::S_MTE3>(0);
    WaitFlag<HardEvent::S_MTE3>(0);
    for (uint32_t delta = worker + 1; delta < width; delta += workers) {
        uint32_t peer = first + (mySlot ^ delta);
        GlobalTensor<int32_t> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peers + peer))
                            + (inbox + mySlot) * step);
        dst.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        DataCopy(dst, flag, 8);
    }
    SetFlag<HardEvent::MTE3_S>(0);
    WaitFlag<HardEvent::MTE3_S>(0);
    for (uint32_t delta = worker + 1; delta < width; delta += workers) {
        auto* incoming = local + (inbox + (mySlot ^ delta)) * step;
        while (ReadGmByPassDCache(incoming) < epoch) Backoff64();
    }
}

__aicore__ inline void PhaseBarrier(const BenchArgs& a, uint32_t core)
{
    auto* peers = reinterpret_cast<__gm__ uint64_t*>(a.controlPeers);
    auto* local = reinterpret_cast<__gm__ int32_t*>(asc_load_dev(peers + a.rank));
    constexpr uint32_t step = kControlLine / sizeof(int32_t);
    auto* sequence = local + (kEpochBaseLine + core) * step;
    int32_t epoch = ReadGmByPassDCache(sequence) + 1;
    asc_store_dev(sequence, epoch);
    // All owners (including owners with zero payload) arrive once per launch.
    // Counter starts at one. First EP64 launch releases at 33, then 65, ...
    AtomicAdd(local, int32_t(1));
    while (ReadGmByPassDCache(local) <= epoch * static_cast<int32_t>(a.cores)) Backoff64();
    if (a.sync == 1) return;

    auto* released = local + step;
    if (core == 0) {
        uint32_t first = a.rank / a.halfRanks * a.halfRanks;
        ExchangeFlags(a, first, a.halfRanks, kInboxBaseLine, epoch, 0, 1);
        asc_store_dev(released, epoch);
        asc_sync_data_barrier(DSB_DDR);
    } else {
        while (ReadGmByPassDCache(released) < epoch) Backoff64();
    }
}

__aicore__ inline void RunUrma(const BenchArgs& a, __gm__ Span* spans, uint32_t size, uint32_t core)
{
    // Always drain the owner's first phase. Stronger policies additionally
    // rendezvous here even when the owner's first phase has no payload.
    uint32_t split = 0;
    while (split < size && spans[split].phase == 0) ++split;
    if (split) RunUrmaPhase(a, spans, split);
    if (a.sync) PhaseBarrier(a, core);
    if (split < size) RunUrmaPhase(a, spans + split, size - split);
}

__aicore__ inline void EndBarrier(const BenchArgs& a, uint32_t core, bool owner)
{
    auto* epoch = reinterpret_cast<__gm__ int32_t*>(a.window + 2*a.half + kEndEpochLine*kControlLine);
    if (owner && core == 0) {
        asc_store_dev(epoch, ReadGmByPassDCache(epoch) + 1);
        asc_sync_data_barrier(DSB_DDR);
    }
    // Both subblocks join each local barrier. Only AIV1 sends or polls flags.
    AscendC::SyncAll<true>();
    if (owner) ExchangeFlags(a, 0, 2*a.halfRanks, kEndInboxLine,
                             ReadGmByPassDCache(epoch), core, a.cores);
    AscendC::SyncAll<true>();
}

// Verification-only. Record the first bad word per lane and poison the stripe
// again, so a missed write cannot be hidden by an earlier launch.
__simt_vf__ __launch_bounds__(kCheckThreads) inline void CheckWords(
    __gm__ uint32_t* received, __gm__ uint32_t* valid, __gm__ uint32_t* errors,
    uint32_t rank, uint32_t stride, uint32_t ep, uint32_t core, uint32_t cores)
{
    uint32_t lane = core * kCheckThreads + threadIdx.x;
    uint32_t bad = 0;
    for (uint32_t peer = 0; peer < ep; ++peer) {
        uint32_t limit = valid[peer];
        for (uint32_t i = lane; i < stride; i += cores * kCheckThreads) {
            uint32_t off = peer * stride + i;
            uint32_t expected = i < limit ?
                ((rank * stride + i) * 0x9e3779b1u) ^ ((peer + 1) * 0x85ebca77u) : 0xCDCDCDCDu;
            if (received[off] != expected && !bad) bad = off + 1;
            received[off] = 0xCDCDCDCDu;
        }
    }
    errors[lane] = bad;
    asc_threadfence();
}
#endif

__mix__(1, 2) __global__ __aicore__ void pod_transfer(BenchArgs a)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AIV) {
        bool owner = AscendC::GetSubBlockIdx() == 1;
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        if (owner) {
            auto* offsets = reinterpret_cast<__gm__ uint32_t*>(a.program);
            auto* spans = reinterpret_cast<__gm__ Span*>(offsets + a.cores + 1);
            uint32_t first = offsets[core], n = offsets[core + 1] - first;
            if (a.urma) RunUrma(a, spans + first, n, core);
            else if (a.slots == 6) RunMte<6>(a, spans + first, n);
            else if (a.slots == 4) RunMte<4>(a, spans + first, n);
            else RunMte<2>(a, spans + first, n);
        }
        EndBarrier(a, core, owner);
    }
#endif
}

extern "C" void pod_launch(void* stream, BenchArgs args)
{
    pod_transfer<<<args.cores, nullptr, stream>>>(args);
}

__mix__(1, 2) __global__ __aicore__ void pod_check(BenchArgs a, uint64_t validWords, uint64_t errors)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AIV) {
        bool owner = AscendC::GetSubBlockIdx() == 1;
        uint32_t core = AscendC::GetBlockIdx() / AscendC::GetTaskRation();
        if (owner) {
            asc_vf_call<CheckWords>(dim3(kCheckThreads),
                reinterpret_cast<__gm__ uint32_t*>(a.window + a.half),
                reinterpret_cast<__gm__ uint32_t*>(validWords), reinterpret_cast<__gm__ uint32_t*>(errors),
                a.rank, a.stride / 4, 2*a.halfRanks, core, a.cores);
            PipeBarrier<PIPE_ALL>();
        }
        EndBarrier(a, core, owner);
    }
#endif
}

extern "C" void pod_check_async(void* stream, BenchArgs args, uint64_t validWords, uint64_t errors)
{
    pod_check<<<args.cores, nullptr, stream>>>(args, validWords, errors);
}

__mix__(1, 2) __global__ __aicore__ void pod_depths(uint64_t table, uint64_t depths, uint32_t slots)
{
#if defined(__NPU_DEVICE__)
    AscendC::InitSocState();
    if constexpr (g_coreType == AIV) {
        if (AscendC::GetSubBlockIdx() != 1) return;
        auto* handles = reinterpret_cast<__gm__ uint64_t*>(table);
        auto* out = reinterpret_cast<__gm__ uint64_t*>(depths);
        for (uint32_t i = 0; i < slots; ++i) {
            if (!asc_load_dev(handles + i)) continue;
            DirectUrmaLane lane;
            lane.Init(table, i);
            asc_store_dev(out + 4*i, uint64_t(lane.sqDepth));
            asc_store_dev(out + 4*i + 1, uint64_t(lane.cqDepth));
            asc_store_dev(out + 4*i + 2, lane.sqVa);
            asc_store_dev(out + 4*i + 3, lane.cqVa);
        }
        asc_sync_data_barrier(DSB_DDR);
    }
#endif
}

extern "C" void pod_probe(void* stream, uint64_t table, uint64_t depths, uint32_t slots)
{
    pod_depths<<<1, nullptr, stream>>>(table, depths, slots);
}
