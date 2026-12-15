// Hcomm bootstrap and SQ/CQ conventions follow lueelu/DeepEP (see LICENSE).
#include "bench.hpp"
#include <acl/acl.h>
#include <hccl/hccl_types.h>
#include <hcomm/hcomm_channel.h>
#include <hcomm/hcomm_res.h>
#include "shmem.h"
#include "tiling/platform/platform_ascendc.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace py = pybind11;

static void check(int rc, const char* op)
{
    if (rc) throw std::runtime_error(std::string(op) + " rc=" + std::to_string(rc));
}

struct Bootstrap {
    EndpointDesc desc{};
    uint32_t port{};
};

class Endpoint {
    EndpointHandle endpoint_{};
    HcommMemHandle memory_{};
    Bootstrap local_{};
    std::vector<ChannelHandle> channels_;
    std::deque<std::string> names_;

public:
    Endpoint() = default;
    Endpoint(const Endpoint&) = delete;
    ~Endpoint()
    {
        if (!channels_.empty()) HcommChannelDestroy(channels_.data(), channels_.size());
        if (memory_) HcommMemUnreg(endpoint_, memory_);
        if (endpoint_) HcommEndpointDestroy(endpoint_);
    }

    void open(const std::string& eid, uintptr_t window, size_t bytes)
    {
        if (endpoint_ || eid.size() != COMM_ADDR_EID_LEN) throw std::invalid_argument("invalid endpoint");
        int device;
        uint32_t n = 0;
        check(aclrtGetDevice(&device), "aclrtGetDevice");
        check(HcommEndpointGetDescNum(device, &n), "HcommEndpointGetDescNum");
        if (!n) throw std::runtime_error("device has no endpoints");
        std::vector<EndpointDesc> descs(n);
        EndpointDescInit(descs.data(), n);
        check(HcommEndpointGetDescs(device, &n, descs.data()), "HcommEndpointGetDescs");
        auto it = std::find_if(descs.begin(), descs.begin() + n, [&](const auto& d) {
            return d.protocol == COMM_PROTOCOL_UBC_CTP && d.commAddr.type == COMM_ADDR_TYPE_EID &&
                   !std::memcmp(d.commAddr.eid, eid.data(), eid.size());
        });
        if (it == descs.begin() + n) throw std::runtime_error("no UBC_CTP descriptor for selected EID");
        local_.desc = *it;
        check(HcommEndpointCreate(&local_.desc, &endpoint_), "HcommEndpointCreate");
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = reinterpret_cast<void*>(window);
        region.size = bytes;
        check(HcommMemReg(endpoint_, "pod_window", &region, &memory_), "HcommMemReg");
        check(HcommEndpointGetListenPort(endpoint_, &local_.port), "HcommEndpointGetListenPort");
    }

    py::bytes advertise() const
    {
        return py::bytes(reinterpret_cast<const char*>(&local_), sizeof(local_));
    }

    uint64_t connect(int rank, int peer, const std::string& rail, const std::string& wire)
    {
        if (wire.size() != sizeof(Bootstrap)) throw std::runtime_error("incompatible peer bootstrap ABI");
        Bootstrap remote{};
        std::memcpy(&remote, wire.data(), sizeof(remote));
        names_.push_back("pod/" + std::to_string(std::min(rank, peer)) + "-" +
                         std::to_string(std::max(rank, peer)) + "/" + rail);
        HcommChannelDesc d{};
        check(HcommChannelDescInit(&d, 1), "HcommChannelDescInit");
        d.remoteEndpoint = remote.desc;
        d.port = rank < peer ? local_.port : remote.port;
        d.role = rank < peer ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
        d.notifyNum = 3;
        d.memHandles = &memory_;
        d.memHandleNum = 1;
        d.channelName = names_.back().c_str();
        ChannelHandle ch{};
        check(HcommChannelCreate(endpoint_, COMM_ENGINE_AIV, &d, 1, &ch), "HcommChannelCreate");
        channels_.push_back(ch);
        return ch;
    }

    void ready(int timeout)
    {
        auto until = std::chrono::steady_clock::now() + std::chrono::seconds(timeout);
        std::vector<int32_t> status(channels_.size(), 1);
        while (!channels_.empty()) {
            auto rc = HcommChannelGetStatus(channels_.data(), channels_.size(), status.data());
            if (rc != HCCL_E_AGAIN) {
                check(rc, "HcommChannelGetStatus");
                if (std::all_of(status.begin(), status.end(), [](auto s) { return s == 0; })) return;
                for (size_t i = 0; i < status.size(); ++i)
                    if (status[i] == 2 || status[i] == 3)
                        throw std::runtime_error("channel " + names_[i] + " status=" + std::to_string(status[i]));
            }
            if (std::chrono::steady_clock::now() >= until) throw std::runtime_error("Hcomm channel setup timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
    }
};

// Distinguish source rank and word offset, including adjacent rows/peers.
static uint32_t pattern(uint32_t rank, size_t word)
{
    return (uint32_t(word) * 0x9e3779b1u) ^ ((rank + 1) * 0x85ebca77u);
}

static constexpr size_t tileWords = 256 * 1024;

static void fill(uintptr_t base, size_t bytes, unsigned rank)
{
    std::vector<uint32_t> tile(tileWords);
    for (size_t i = 0; i < bytes / 4; i += tileWords) {
        size_t n = std::min(tileWords, bytes / 4 - i);
        for (size_t j = 0; j < n; ++j) tile[j] = pattern(rank, i + j);
        check(aclrtMemcpy(reinterpret_cast<void*>(base + 4*i), n*4, tile.data(), n*4, ACL_MEMCPY_HOST_TO_DEVICE),
              "initialize source");
    }
}

static void enqueue(uintptr_t stream, uint64_t base, uint64_t half, uint64_t table, uint64_t program,
                    unsigned cores, unsigned rank, unsigned stride, unsigned bytes, unsigned batch, bool urma,
                    unsigned slots, unsigned sync, unsigned halfRanks, uintptr_t controlPeers)
{
    if (urma && (batch == 0 || batch > kMaxWqesPerDoorbell)) throw std::invalid_argument("invalid WQE batch size");
    if (!urma && slots != 2 && slots != 4 && slots != 6) throw std::invalid_argument("invalid MTE ring depth");
    if (!controlPeers || !cores || !halfRanks || halfRanks > 32 || rank >= 2*halfRanks ||
        (sync && (!urma || batch != 16 || sync > 2 || cores > 32 || halfRanks != 32)))
        throw std::invalid_argument("invalid synchronization geometry");
    BenchArgs args{base, half, table, program, cores, rank, stride, bytes, batch, urma,
                   slots, sync, halfRanks, controlPeers};
    pod_launch(reinterpret_cast<aclrtStream>(stream), args);
}

PYBIND11_MODULE(_pod, m)
{
    m.attr("peer_round_abi") = 2;
    m.attr("supports_urma_group32") = true;
    m.attr("control_bytes") = kControlBytes;
    m.def("ub_bytes", []() {
        uint64_t bytes = 0;
        platform_ascendc::PlatformAscendCManager::GetInstance()->GetCoreMemSize(platform_ascendc::CoreMemType::UB, bytes);
        return bytes;
    });
    m.def("init_control", [](uintptr_t addr) {
        uint32_t one = 1;
        check(aclrtMemset(reinterpret_cast<void*>(addr), kControlBytes, 0, kControlBytes), "clear barrier state");
        check(aclrtMemcpy(reinterpret_cast<void*>(addr), sizeof(one), &one, sizeof(one),
                          ACL_MEMCPY_HOST_TO_DEVICE), "initialize biased arrival count");
    });
    // Called only after the entire sweep has finished and the profiler has stopped.
    m.def("check_barrier", [](uintptr_t addr, unsigned rank, unsigned ep, int launches) {
        if (ep > 64 || rank >= ep) throw std::invalid_argument("invalid barrier width");
        int32_t lines[kControlBytes / sizeof(int32_t)];
        check(aclrtMemcpy(lines, sizeof(lines), reinterpret_cast<void*>(addr), sizeof(lines),
                          ACL_MEMCPY_DEVICE_TO_HOST), "read completed barrier");
        for (unsigned peer = 0; peer < ep; ++peer) {
            unsigned line = peer == rank ? kEndEpochLine : kEndInboxLine + peer;
            if (lines[line * (kControlLine / sizeof(int32_t))] != launches)
                throw std::runtime_error("wrong end epoch from rank " + std::to_string(peer));
        }
    });
    m.attr("urma_sq_policy") = "ub-batch-tail-so";
    m.def("aic_count", []() {
        auto* p = platform_ascendc::PlatformAscendCManager::GetInstance();
        if (!p || p->GetCoreNumAiv() < 2 * p->GetCoreNumAic())
            throw std::runtime_error("requires Ascend950 mix(1,2)");
        return p->GetCoreNumAic();
    });
    m.def("peer_base", [](uintptr_t addr, int peer) {
        auto p = aclshmem_ptr(reinterpret_cast<void*>(addr), peer);
        if (!p) throw std::runtime_error("no MTE mapping to rank " + std::to_string(peer));
        return reinterpret_cast<uintptr_t>(p);
    });
    m.def("fill", &fill);
    m.def("probe", [](uintptr_t stream, uint64_t table, uint64_t depths, unsigned slots) {
        pod_probe(reinterpret_cast<void*>(stream), table, depths, slots);
        check(aclrtSynchronizeStream(reinterpret_cast<void*>(stream)), "read queue depths");
    });
    m.attr("check_threads") = kCheckThreads;
    m.def("check_async", [](uintptr_t stream, uint64_t base, uint64_t half, uint32_t rank,
                            uint32_t ep, uint32_t cores, uint32_t stride, uint64_t peers,
                            uint64_t validWords, uint64_t errors) {
        BenchArgs a{};
        a.window = base;
        a.half = half;
        a.rank = rank;
        a.halfRanks = ep / 2;
        a.cores = cores;
        a.stride = stride;
        a.controlPeers = peers;
        pod_check_async(reinterpret_cast<void*>(stream), a, validWords, errors);
    });
    m.def("poison", [](uintptr_t dst, size_t bytes) {
        check(aclrtMemset(reinterpret_cast<void*>(dst), bytes, 0xCD, bytes), "poison receive slots");
    });
    py::class_<Endpoint>(m, "Endpoint").def(py::init<>()).def("open", &Endpoint::open)
        .def("advertise", &Endpoint::advertise).def("connect", &Endpoint::connect).def("ready", &Endpoint::ready);
    m.def("enqueue", &enqueue);
}
