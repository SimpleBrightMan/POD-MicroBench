// Copyright (c) 2026, Lu Lu
// Modified by SimpleBrightMan 2026
// DirectUrmaLane from lueelu/DeepEP f5cb965. See LICENSE.
#pragma once
#include "bench.hpp"
#include "shmem.h"
#include <c_api/asc_simd.h>
#include <hcomm/hcomm.h>

struct DirectUrmaLane {
    static constexpr uint32_t kWqeBytes = 64U;
    // DW0: tokenEn=1 (bit 28), rmtJettyType=1 (bit 29); DW1: opcode=WRITE(3) at w0[47:40].
    static constexpr uint64_t kWriteHeaderBase = 0x0000030030000000ULL;
    // SQE flag byte at w0[23:16]: odr=flag[2:0], fence=flag[3] (bit 19), se=flag[4] (bit 20), cqe=flag[5] (bit 21).
    static constexpr uint64_t kFlagOdrRo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_RO) << 16;
    static constexpr uint64_t kFlagOdrSo = static_cast<uint64_t>(ACLSHMEMX_UDMA_ODR_SO) << 16;
    static constexpr uint64_t kFlagFence = 1ULL << 19;
    static constexpr uint64_t kFlagCqe = 1ULL << 21;

    uint64_t sqVa = 0;
    uint64_t sqDoorbell = 0;
    uint64_t cqVa = 0;
    uint64_t cqDoorbell = 0;
    __gm__ uint32_t* sqHeadPtr = nullptr;
    __gm__ uint32_t* sqTailPtr = nullptr;
    __gm__ uint32_t* cqHeadPtr = nullptr;
    __gm__ uint32_t* cqTailPtr = nullptr;
    uint32_t sqDepth = 0;
    uint32_t cqDepth = 0;
    uint32_t cqeBytes = 0;
    uint32_t head = 0;
    uint32_t startHead = 0;
    uint32_t completions = 0;
    uint32_t completed = 0;
    uint32_t sinceCqe = 0;

    uint64_t tpToken = 0;
    uint64_t eid0 = 0;
    uint64_t eid1 = 0;
    uint64_t tokenValue = 0;
    uint64_t remoteBase = 0;

    __aicore__ inline void Init(uint64_t tableAddr, uint32_t peer)
    {
        auto* table = reinterpret_cast<__gm__ uint64_t*>(tableAddr);
        auto* ch = reinterpret_cast<__gm__ AscendC::ChannelEntity*>(asc_load_dev(table + peer));
        const auto sq = ch->sqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfs;
        const auto cq = ch->cqContextAddr[AscendC::HCOMM_URMA_DEFAULT_QP_IDX].contextInfo.ubJfc;
        const auto remote = ch->remoteBufferAddr[0].bufferInfo.rma;

        sqVa = sq.sqVa;
        sqDoorbell = sq.dbVa;
        cqVa = cq.scqVa;
        cqDoorbell = cq.dbVa;
        sqHeadPtr = &ch->sqHead;
        sqTailPtr = &ch->sqTail;
        cqHeadPtr = &ch->cqHead;
        cqTailPtr = &ch->cqTail;
        sqDepth = sq.sqDepth;
        cqDepth = cq.cqDepth;
        cqeBytes = cq.cqeSize;

        head = asc_load_dev(sqHeadPtr);
        startHead = asc_load_dev(sqTailPtr);
        completions = asc_load_dev(cqHeadPtr);
        completed = asc_load_dev(cqTailPtr);
        sinceCqe = 0U;

        tpToken = static_cast<uint64_t>(sq.tpID & 0xFFFFFFU) | (1ULL << 24) |
                  (static_cast<uint64_t>(remote.protectionInfo.memInfo.ub.tokenId & 0xFFFFFU) << 32);
        tokenValue = remote.protectionInfo.memInfo.ub.tokenValue;
        remoteBase = remote.addr;
        eid0 = 0ULL;
        eid1 = 0ULL;
        for (uint32_t b = 0U; b < 8U; ++b) {
            eid0 |= static_cast<uint64_t>(sq.remoteEID[b]) << (8U * b);
            eid1 |= static_cast<uint64_t>(sq.remoteEID[b + 8U]) << (8U * b);
        }
    }

    __aicore__ inline bool PollOne()
    {
        if (completed == completions) return false;
        auto* cqe =
            reinterpret_cast<__gm__ uint32_t*>(cqVa + static_cast<uint64_t>(completed & (cqDepth - 1U)) * cqeBytes);
        const uint32_t hdr = asc_load_dev(cqe);
        const uint32_t expectedOwner = (completed & cqDepth) == 0U ? 1U : 0U;
        if (((hdr >> 2) & 1U) != expectedOwner) return false;
        if ((hdr >> 16) != 0U) {
            aclshmemi_kernel_abort("DirectUrma CQE error: hdr=0x%x completed=%u completions=%u\n", hdr, completed,
                                   completions);
            return false;
        }
        // CQE entry_idx (DW1[15:0]) is the 16-bit monotonic next-WQE-BB index.
        const uint32_t entryIdx = asc_load_dev(cqe + 1) & 0xFFFFU;
        uint32_t compHead = (startHead & ~0xFFFFU) | entryIdx;
        if (compHead < startHead) {
            compHead += 0x10000U;
        }
        ++completed;
        startHead = compHead;
        asc_store_dev(cqTailPtr, completed);
        asc_store_dev(sqTailPtr, compHead);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(cqDoorbell), completed & 0x00ffffffu);
        return true;
    }

    __aicore__ inline void EnsureSpace(uint32_t needWqes, uint32_t needCqes)
    {
        while ((head - startHead) + needWqes + 4U >= sqDepth || (completions - completed) + needCqes >= cqDepth) {
            PollOne();
        }
    }

    __aicore__ inline uint64_t NextWriteHeader(bool ordered, bool cqe)
    {
        const uint32_t slotIdx = head & (sqDepth - 1U);
        const uint64_t owner = static_cast<uint64_t>((head & sqDepth) == 0U) << 31;
        uint64_t w0 = kWriteHeaderBase | (ordered ? kFlagOdrSo : kFlagOdrRo) | owner | slotIdx;
        if (cqe) {
            w0 |= kFlagCqe;
            ++completions;
            sinceCqe = 0U;
        } else {
            ++sinceCqe;
        }
        ++head;
        return w0;
    }

    __aicore__ inline void PublishSqBatch(AscendC::LocalTensor<uint64_t> entries, uint32_t slot, uint32_t n)
    {
        using namespace AscendC;
        GlobalTensor<uint64_t> sq;
        sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(sqVa));
        sq.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        constexpr uint32_t words = kWqeBytes / sizeof(uint64_t);
        uint32_t first = sqDepth - slot < n ? sqDepth - slot : n;
        SetFlag<HardEvent::S_MTE3>(0);
        WaitFlag<HardEvent::S_MTE3>(0);
        DataCopy(sq[slot * words], entries, first * words);
        if (first < n) DataCopy(sq, entries[first * words], (n - first) * words);
        // The SQ bytes must be visible before a scalar doorbell or reuse of UB.
        SetFlag<HardEvent::MTE3_S>(0);
        WaitFlag<HardEvent::MTE3_S>(0);
    }

    __aicore__ inline void WriteBatch(uint64_t dstOffset, uint64_t srcAddr, uint32_t bytes, uint32_t n, bool finalBatch)
    {
        constexpr uint32_t words = kWqeBytes / sizeof(uint64_t);
        AscendC::LocalTensor<uint64_t> ub(AscendC::TPosition::VECCALC, 0, kMaxWqesPerDoorbell * words);
        const uint32_t startSlot = head & (sqDepth - 1U);
        for (uint32_t j = 0; j < n; ++j) {
            const bool signal = (j + 1) % 8 == 0 || j + 1 == n;
            const uint32_t pos = j * words;
            const uint64_t offset = uint64_t(j) * bytes;
            ub.SetValue(pos, NextWriteHeader(finalBatch && j + 1 == n, signal));
            ub.SetValue(pos + 1, tpToken);
            ub.SetValue(pos + 2, eid0);
            ub.SetValue(pos + 3, eid1);
            ub.SetValue(pos + 4, tokenValue);
            ub.SetValue(pos + 5, remoteBase + dstOffset + offset);
            ub.SetValue(pos + 6, uint64_t(bytes));
            ub.SetValue(pos + 7, srcAddr + offset);
        }
        PublishSqBatch(ub, startSlot, n);
    }

    __aicore__ inline void Commit()
    {
        asc_store_dev(sqHeadPtr, head);
        asc_store_dev(cqHeadPtr, completions);
        asc_sync_data_barrier(DSB_DDR);
        asc_store_dev(reinterpret_cast<__gm__ uint32_t*>(sqDoorbell), head);
        PollOne();
    }

    __aicore__ inline void Drain()
    {
        while (completed != completions) {
            PollOne();
        }
    }
};
