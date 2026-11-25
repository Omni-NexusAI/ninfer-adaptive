// Adaptive KV (kv_stream.h): a full-attention visit's history in host memory behind a device ring
// against the same history resident on the device.
//
// Two visits' planes are written position by position, as prompt chunks, decode rows and
// verification rows write them, into a KvStream's ring (and from there to the host) and into
// planes that hold every position. Then, at several depths, decode, verification and prompt-chunk
// attention over both must give the same bits: the split's keys, the tiles, the order in which the
// parts merge and the codes they read are the same whichever memory holds them. The history also
// goes back to earlier positions (a checkpoint, a rewind) and on from there with other rows.

#include "core/device.h"
#include "core/device_buffer.h"
#include "models/inkling2/kernels.h"
#include "models/inkling2/kv_planes.h"
#include "models/inkling2/kv_stream.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace k  = ninfer::models::inkling2::kernels;
namespace mi = ninfer::models::inkling2;
using bf16   = __nv_bfloat16;

constexpr int kHeads = 24, kKv = 8, kD = 128, kRel = 16, kExtent = 1024, kVisits = 2, kSplit = 2048;

int failures = 0;

void check(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
    }
}
void report(bool ok, const std::string& what) {
    std::cout << (ok ? "OK   " : "FAIL ") << what << std::endl;
    failures += ok ? 0 : 1;
}
template <typename T>
DeviceBuffer upload(const std::vector<T>& values) {
    DeviceBuffer buffer(std::max<std::size_t>(values.size() * sizeof(T), 16));
    if (!values.empty()) { buffer.copy_from_host(values.data(), values.size() * sizeof(T)); }
    return buffer;
}
template <typename T>
T* as(DeviceBuffer& buffer) { return static_cast<T*>(buffer.p); }

std::vector<float> normal(std::size_t n, float sigma, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, sigma);
    std::vector<float> v(n);
    for (auto& x : v) { x = d(rng); }
    return v;
}

// The planes of one visit: `slots` rows a head, position p in slot p % slots.
struct Planes {
    std::array<DeviceBuffer, 4> data;
    int slots = 0;
    mi::KvFormat format;
    Planes(const mi::KvFormat& f, int n) : slots(n), format(f) {
        const std::array<int, 4> row = rows();
        for (int i = 0; i < 4; ++i) {
            data[i] = DeviceBuffer(std::size_t(kKv) * n * row[i]);
            data[i].fill(0);
        }
    }
    [[nodiscard]] std::array<int, 4> rows() const {
        return {mi::kv_code_bytes(format.key.coding), mi::kv_scale_bytes(format.key.coding),
                mi::kv_code_bytes(format.value.coding), mi::kv_scale_bytes(format.value.coding)};
    }
    mi::KvPlaneView view(bool value) {
        const auto row = rows();
        const int at   = value ? 2 : 0;
        mi::KvPlaneView v;
        v.codes      = static_cast<std::uint8_t*>(data[at].p);
        v.scales     = static_cast<std::uint8_t*>(data[at + 1].p);
        v.code_row   = row[at];
        v.scale_row  = row[at + 1];
        v.code_head  = std::int64_t(slots) * row[at];
        v.scale_head = std::int64_t(slots) * row[at + 1];
        v.code_seq   = v.code_head * kKv;
        v.scale_seq  = v.scale_head * kKv;
        v.coding     = value ? format.value.coding : format.key.coding;
        return v;
    }
};

struct Harness {
    DeviceContext device;
    mi::KvFormat format;
    int capacity, slots;
    std::vector<Planes> whole, ring;
    mi::KvStream stream;
    std::mt19937 rng{4242};
    DeviceBuffer noise_k, noise_v; // [kKv][rows][kD] halves a call's rows are drawn from
    static constexpr int kNoise = 4096;

    Harness(KvCacheStorage storage, int resident, int cap, std::uint64_t staging)
        : device(0), format(mi::kv_format(storage)), capacity(cap),
          slots(mi::KvStream::ring_slots(std::uint32_t(resident), cap)),
          stream(device, format, kKv, kVisits, slots, cap, kExtent + 64, staging) {
        for (int v = 0; v < kVisits; ++v) {
            whole.emplace_back(format, cap);
            ring.emplace_back(format, slots);
            mi::KvStreamPlanes p;
            for (int i = 0; i < 4; ++i) { p.ring[i] = static_cast<std::uint8_t*>(ring.back().data[i].p); }
            stream.bind(v, p);
        }
        std::vector<__half> a(std::size_t(kKv) * kNoise * kD), b(a.size());
        std::normal_distribution<float> n(0.0f, 1.0f);
        for (auto& x : a) { x = __float2half(1.5f * n(rng)); }
        for (auto& x : b) { x = __float2half(n(rng)); }
        noise_k = upload(a);
        noise_v = upload(b);
    }

    // Writes rows [first, first + t) of every visit, fresh values drawn for `salt`.
    void write(int first, int t, int salt) {
        std::vector<std::int32_t> pos(t);
        for (int i = 0; i < t; ++i) { pos[i] = first + i; }
        DeviceBuffer dpos = upload(pos);
        k::Rows rows;
        rows.positions = as<std::int32_t>(dpos);
        rows.tokens    = t;
        rows.chunk     = true;
        rows.first     = first;
        for (int v = 0; v < kVisits; ++v) {
            const int shift = int((std::int64_t(first) * 7 + v * 131 + salt * 977) % (kNoise - t + 1));
            for (const bool value : {false, true}) {
                for (Planes* p : {&whole[v], &ring[v]}) {
                    k::KvStoreArgs s;
                    s.rows            = rows;
                    s.src             = as<__half>(value ? noise_v : noise_k) + std::int64_t(shift) * kD;
                    s.src_head_stride = std::int64_t(kNoise) * kD;
                    s.rows_count      = t;
                    s.heads           = kKv;
                    s.dst             = p->view(value);
                    s.ring            = p == &ring[v] ? slots : 0;
                    k::kv_store(s, nullptr);
                }
            }
        }
        check(cudaDeviceSynchronize(), "kv_store");
    }

    // Runs a pass of `t` rows at `first` (chunk or decode/verification rows): writes them, then
    // compares every visit's attention. Returns the cold blocks.
    bool expect_same = true;
    int pass(const std::string& name, int first, int t, bool chunk, int salt, bool compare) {
        const int cold = stream.prepare(std::uint32_t(first), std::uint32_t(first + t), nullptr);
        write(first, t, salt);
        std::vector<std::int32_t> pos(t);
        for (int i = 0; i < t; ++i) { pos[i] = first + i; }
        DeviceBuffer dpos = upload(pos);
        const auto q     = normal(std::size_t(t) * kHeads * kD, 0.6f, rng);
        const auto r     = normal(std::size_t(t) * kHeads * kRel, 1.0f, rng);
        const auto table = normal(std::size_t(kExtent) * kRel, 1.0f, rng);
        const auto gate  = normal(std::size_t(t) * kHeads * kD, 1.0f, rng);
        const auto sinks = normal(std::size_t(t) * kHeads, 2.0f, rng);
        DeviceBuffer dq = upload(q), dr = upload(r), dt = upload(table), dg = upload(gate), ds = upload(sinks);
        const int splits = std::max(2, (capacity + kSplit - 1) / kSplit);
        DeviceBuffer partial(k::attention_workspace_floats(t, kHeads, chunk ? 1 : splits) * 4);
        DeviceBuffer far(k::attention_workspace_floats(t, kHeads, 1) * 4);
        DeviceBuffer lanes(std::size_t(t) * kHeads * 16);
        bool same = true;
        std::size_t different = 0;
        double energy         = 0;
        for (int v = 0; v < kVisits; ++v) {
            k::AttentionArgs a;
            a.rows.positions = as<std::int32_t>(dpos);
            a.rows.tokens    = t;
            a.rows.chunk     = chunk;
            a.rows.first     = chunk ? first : 0;
            a.q              = as<float>(dq);
            a.r              = as<float>(dr);
            a.sinks          = as<float>(ds);
            a.sink_stride    = kHeads;
            a.table          = as<float>(dt);
            a.extent         = kExtent;
            a.query_heads    = kHeads;
            a.kv_heads       = kKv;
            a.scale          = 1.0f / std::sqrt(float(kD));
            a.splits         = chunk ? 1 : splits;
            a.split_size     = chunk ? 0 : kSplit;
            a.partial        = as<float>(partial);
            a.gate           = as<float>(dg);
            a.gate_stride    = kHeads * kD;
            a.far            = chunk && first > kExtent ? as<float>(far) : nullptr;
            if (!chunk && t > 1) {
                a.row_group  = std::min(t, 4);
                a.row_groups = (t + a.row_group - 1) / a.row_group;
            }
            DeviceBuffer out_whole(std::size_t(t) * kHeads * kD * 2), out_part(out_whole.bytes);
            if (compare) {
                k::AttentionArgs w = a;
                w.k_plane = whole[v].view(false);
                w.v_plane = whole[v].view(true);
                w.out     = as<bf16>(out_whole);
                k::attention(w, nullptr);
            }
            k::AttentionArgs s = a;
            s.k_plane = ring[v].view(false);
            s.v_plane = ring[v].view(true);
            s.ring    = slots;
            s.paged   = true;
            s.out     = as<bf16>(out_part);
            if (cold > 0) {
                if (chunk) { s.far_lanes = as<float>(lanes); }
                for (int b = 0; b < cold; ++b) {
                    k::AttentionArgs part = s;
                    stream.acquire(v, b, part.k_plane, part.v_plane, nullptr);
                    part.ring = 0;
                    if (chunk) {
                        part.near_field = false;
                        part.far_first  = b * mi::KvStream::kBlock;
                        part.far_stop   = part.far_first + mi::KvStream::kBlock;
                        part.far_last   = false;
                    } else {
                        part.combine     = false;
                        part.split_first = b * (mi::KvStream::kBlock / kSplit);
                        part.split_count = mi::KvStream::kBlock / kSplit;
                    }
                    k::attention(part, nullptr);
                    stream.release(v, b, nullptr);
                }
                if (chunk) {
                    s.far_first = cold * mi::KvStream::kBlock;
                } else {
                    s.split_first = cold * (mi::KvStream::kBlock / kSplit);
                    s.split_count = (first + t + kSplit - 1) / kSplit - s.split_first;
                }
            }
            k::attention(s, nullptr);
            check(cudaDeviceSynchronize(), "attention");
            if (compare) {
                std::vector<std::uint16_t> x(std::size_t(t) * kHeads * kD), y(x.size());
                out_whole.copy_to_host(x.data(), out_whole.bytes);
                out_part.copy_to_host(y.data(), out_part.bytes);
                for (std::size_t i = 0; i < x.size(); ++i) {
                    different += x[i] != y[i] ? 1 : 0;
                    bf16 value;
                    std::memcpy(&value, &y[i], 2);
                    energy += std::abs(double(__bfloat162float(value)));
                }
                same = same && std::memcmp(x.data(), y.data(), out_whole.bytes) == 0;
            }
        }
        if (compare) {
            report(same == expect_same && energy > 0.0 && std::isfinite(energy), name + " at " + std::to_string(first) + ", " + std::to_string(t) + " rows, " +
                             std::to_string(cold) + " cold blocks" +
                             (same ? "" : " (" + std::to_string(different) + " values differ)"));
        }
        return cold;
    }

    int grow(int from, int to, int salt) {
        for (int at = from; at < to;) {
            const int t = std::min(to - at, 2048);
            pass("chunk", at, t, true, salt, false);
            at += t;
        }
        return to;
    }
};

void run(const char* name, KvCacheStorage storage, std::uint64_t staging) {
    Harness h(storage, 12288, 60000, staging);
    std::cout << name << ": ring " << h.slots << " positions" << std::endl;
    int at = h.grow(0, 2000, 0);
    h.pass(std::string(name) + " decode, resident", at, 1, false, 0, true);
    at = h.grow(at, 13000, 0);
    h.pass(std::string(name) + " chunk, first cold block", at, 70, true, 0, true);
    h.pass(std::string(name) + " decode", at, 1, false, 1, true);
    at = h.grow(at, 37011, 0);
    h.pass(std::string(name) + " chunk", at, 1500, true, 0, true);
    at += 1500;
    h.pass(std::string(name) + " decode", at, 1, false, 0, true);
    h.pass(std::string(name) + " verification", at, 4, false, 1, true);
    h.pass(std::string(name) + " verification", at, 2, false, 2, true);
    h.pass(std::string(name) + " decode after rejected rows", at + 1, 1, false, 3, true);
    // Back to positions the ring no longer holds, and on with other rows.
    h.pass(std::string(name) + " decode after a checkpoint far back", 20005, 1, false, 4, true);
    h.pass(std::string(name) + " chunk after it", 20006, 900, true, 5, true);
    at = h.grow(20906, 30000, 6);
    h.pass(std::string(name) + " decode on the new history", at, 1, false, 7, true);
    h.pass(std::string(name) + " decode at a block's start", 24576, 1, false, 8, true);
    h.pass(std::string(name) + " chunk just past a block's start", 8193, 600, true, 9, true);
    at = h.grow(8793, 58000, 10);
    h.pass(std::string(name) + " decode deep", at, 1, false, 11, true);
    h.pass(std::string(name) + " chunk deep", at, 2000, true, 12, true);
    // A host block that does not hold what was written must show in the outputs.
    {
        std::uint8_t* row = h.stream.host_row(0, 0, 3, 5000);
        for (int i = 0; i < 64 * mi::kv_code_bytes(h.format.key.coding); ++i) { row[i] ^= 0x33; }
        h.expect_same = false;
        h.pass(std::string(name) + " decode over a damaged host block (must differ)", at, 1, false, 12, true);
        h.pass(std::string(name) + " chunk over a damaged host block (must differ)", at, 400, true, 12, true);
        h.expect_same = true;
    }
    h.pass(std::string(name) + " new history", 0, 900, true, 13, true);
    h.pass(std::string(name) + " decode on it", 900, 1, false, 14, true);
    const auto s = h.stream.stats();
    report(s.streamed_bytes > 0 && s.flushed_bytes > 0 && s.reloaded_bytes > 0,
           std::string(name) + " moved bytes: streamed " + std::to_string(s.streamed_bytes >> 20) +
               " MiB, flushed " + std::to_string(s.flushed_bytes >> 20) + " MiB, reloaded " +
               std::to_string(s.reloaded_bytes >> 20) + " MiB, host " + std::to_string(s.host_bytes >> 20) +
               " MiB");
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "no CUDA device; skipped\n";
        return 77;
    }
    try {
        run("rk8v4", KvCacheStorage::RotatedInt8KeyInt4ValueGroup64, 0);
        run("int8, 2 staging slots", KvCacheStorage::Int8Group64, 1);
        run("rk4v4", KvCacheStorage::RotatedLloyd4KeyInt4Value, 32u << 20);
    } catch (const std::exception& e) {
        std::cout << "FAIL " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "inkling2 kv stream: OK\n" : "inkling2 kv stream: FAILED\n");
    return failures == 0 ? 0 : 1;
}
