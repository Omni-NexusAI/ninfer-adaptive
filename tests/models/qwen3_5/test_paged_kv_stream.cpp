// Byte-identity and edge-case tests for qwen3_5 PagedKvStream (host-backed paged KV behind a
// single-layer device staging buffer) against a resident DeviceKVPagePool.

#include "core/arena.h"
#include "core/device.h"
#include "core/device_buffer.h"
#include "core/host_kv_arena.h"
#include "core/host_memory.h"
#include "core/kv_stream/pinned_plane_pool.h"
#include "core/layout.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "cuda_availability.h"
#include "models/qwen3_5/execution/paged_kv_stream.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "ninfer/ops/softmax_attention.h"
#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ninfer;
namespace eq = ninfer::models::qwen3_5::execution;
namespace qm = ninfer::models::qwen3_5;
namespace nt = ninfer::test;

constexpr std::int32_t kHeadDim   = 256;
constexpr std::int32_t kQueryHeads = 24;
constexpr std::int32_t kKvHeads    = 4;
const float kAttnScale             = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
const ops::AttentionHeadGeometry kGeom{kHeadDim, kQueryHeads, kKvHeads};

int g_failures = 0;

void report(bool ok, const std::string& label) {
    if (!ok) {
        std::cout << "FAIL " << label << std::endl;
        ++g_failures;
    } else {
        std::cout << "OK   " << label << std::endl;
    }
}

template <class Fn>
bool throws_std(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) { return true; }
}

template <class Exc, class Fn>
bool throws_exact(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const Exc&) { return true; }
}

const char* storage_name(KvCacheStorage storage) {
    switch (storage) {
    case KvCacheStorage::Int8Group64:
        return "int8";
    case KvCacheStorage::RotatedInt8KeyInt4ValueGroup64:
        return "rk8v4";
    case KvCacheStorage::RotatedLloyd4KeyInt4Value:
        return "rk4v4";
    default:
        return "other";
    }
}

struct KvPoolRig {
    DeviceContext& device;
    bool host_backed = false;
    std::uint32_t layers = 0;
    std::uint32_t logical_pages = 0;
    std::uint32_t physical_pages = 0;
    KvCacheStorage storage = KvCacheStorage::Int8Group64;

    DeviceArena arena;
    std::optional<kv_stream::PinnedPlanePool> host_pool;
    std::unique_ptr<qm::DecoderState> decoder;
    KVExecutionRowLease row;
    DeviceBuffer row_index_buf;
    DeviceKVPageReservation reservation;
    std::vector<DeviceKVPageLease> leases;
    std::unique_ptr<eq::PagedKvStream> kv_stream;

    KvPoolRig(DeviceContext& dev, KvCacheStorage st, std::uint32_t nlayers, std::uint32_t cap_tokens,
              std::uint32_t phys_pages, bool host)
        : device(dev), host_backed(host), layers(nlayers),
          logical_pages(1U + (cap_tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize)),
          physical_pages(phys_pages), storage(st), row_index_buf(sizeof(std::int32_t)),
          arena([&] {
              LayoutBuilder b;
              LayoutBuilder* bp[] = {&b};
              (void)qm::plan_decoder_state(
                  bp, qm::DecoderStateSpec{.full_attention_layers     = nlayers,
                                           .mtp_layers                = 1,
                                           .capacity                  = cap_tokens,
                                           .kv_heads                  = kKvHeads,
                                           .attention_head_dim        = kHeadDim,
                                           .kv_storage                = st,
                                           .enable_mtp                = false,
                                           .kv_table_rows             = 1,
                                           .text_physical_page_groups = phys_pages,
                                           .host_backed_kv            = host});
              return b.finish(256, "test kv rig arena");
          }()) {
        LayoutBuilder b;
        LayoutBuilder* bp[] = {&b};
        qm::DecoderStateLayout layout = qm::plan_decoder_state(
            bp, qm::DecoderStateSpec{.full_attention_layers     = nlayers,
                                     .mtp_layers                = 1,
                                     .capacity                  = cap_tokens,
                                     .kv_heads                  = kKvHeads,
                                     .attention_head_dim        = kHeadDim,
                                     .kv_storage                = st,
                                     .enable_mtp                = false,
                                     .kv_table_rows             = 1,
                                     .text_physical_page_groups = phys_pages,
                                     .host_backed_kv            = host});
        const std::size_t arena_bytes = b.finish(256, "test kv rig bind");
        const DeviceSpan backing      = arena.alloc_bytes(arena_bytes, 256);
        std::vector<DeviceSpan> backings{backing};

        if (host) {
            const std::vector<int> verify_ids{dev.rank(0).device};
            host_pool.emplace(qm::host_plane_requests(layout.text_kv),
                              kv_stream::kDefaultMaxPinnedChunkBytes, verify_ids);
            decoder = std::make_unique<qm::DecoderState>(backings, layout, host_pool->plane_spans(),
                                                         std::span<const DeviceSpan>{});
            kv_stream = std::make_unique<eq::PagedKvStream>(dev.rank(0).device, st, kHeadDim,
                                                            kKvHeads, logical_pages);
        } else {
            decoder = std::make_unique<qm::DecoderState>(backings, layout);
        }

        row                        = decoder->text_kv.execution_tables().acquire(0);
        const std::int32_t row_idx = row.row_index();
        row_index_buf.copy_from_host(&row_idx, sizeof(row_idx));
        reservation = *decoder->text_kv.page_pool().reserve(phys_pages);
        leases.reserve(phys_pages);
        decoder->text_kv.page_pool().materialize(reservation, phys_pages, leases);
        std::vector<DeviceKVPageHandle> all_handles;
        all_handles.reserve(leases.size());
        for (const DeviceKVPageLease& lease : leases) { all_handles.push_back(lease.handle()); }
        decoder->text_kv.page_pool().zero_pages(all_handles, RankStreams::compute(dev));
        nt::cuda_synchronize(dev.stream);
    }

    void publish_handles(std::span<const DeviceKVPageHandle> handles) {
        decoder->text_kv.execution_tables().publish(row.handle(), 0, handles,
                                                    RankStreams::compute(device));
        nt::cuda_synchronize(device.stream);
    }

    [[nodiscard]] Tensor table_row() const {
        return Tensor(row_index_buf.p, DType::I32, {1});
    }

    [[nodiscard]] std::span<const std::int32_t> shadow_row() const {
        return decoder->text_kv.execution_tables().shadow_row(row.row_index());
    }

    [[nodiscard]] PagedKVBatchLayerView layer_view(std::uint32_t layer) const {
        return decoder->text_kv.batch_layer_view(layer, 0);
    }
};

struct RandomInputs {
    std::mt19937 rng;

    explicit RandomInputs(std::uint32_t seed) : rng(seed) {}

    DeviceBuffer make_bf16(std::size_t elements, float sigma = 0.75F) {
        std::normal_distribution<float> dist(0.0F, sigma);
        std::vector<float> host(elements);
        for (float& x : host) { x = dist(rng); }
        nt::round_to_bf16(host);
        return nt::to_device_bf16(host);
    }

    DeviceBuffer make_positions(std::int32_t first_pos, std::int32_t width) {
        std::vector<std::int32_t> pos(static_cast<std::size_t>(width));
        std::iota(pos.begin(), pos.end(), first_pos);
        return nt::to_device_i32(pos);
    }
};

bool device_bytes_equal(const DeviceBuffer& a, const DeviceBuffer& b, std::size_t bytes) {
    std::vector<std::uint8_t> ha(bytes), hb(bytes);
    a.copy_to_host(ha.data(), bytes);
    b.copy_to_host(hb.data(), bytes);
    return std::memcmp(ha.data(), hb.data(), bytes) == 0;
}

std::vector<std::uint8_t> copy_page_bytes(const DeviceKVPagePool& pool, std::size_t plane_idx,
                                          std::int32_t physical_page) {
    const Tensor& plane        = pool.plane(plane_idx);
    const std::size_t page_b   = static_cast<std::size_t>(plane.nb[3]);
    std::vector<std::uint8_t> out(page_b);
    const auto* src = static_cast<const std::uint8_t*>(plane.data) +
                      static_cast<std::size_t>(physical_page) * page_b;
    nt::cuda_check(cudaMemcpy(out.data(), src, page_b, cudaMemcpyDefault), "copy_page_bytes");
    return out;
}

bool pages_equal(const KvPoolRig& res, const KvPoolRig& str, std::uint32_t page_count) {
    const auto res_shadow = res.shadow_row();
    const auto str_shadow = str.shadow_row();
    const DeviceKVPagePool& rp = res.decoder->text_kv.page_pool();
    const DeviceKVPagePool& sp = str.decoder->text_kv.page_pool();
    if (rp.plane_count() != sp.plane_count()) { return false; }
    for (std::uint32_t lp = 0; lp < page_count; ++lp) {
        for (std::size_t p = 0; p < rp.plane_count(); ++p) {
            const auto ra = copy_page_bytes(rp, p, res_shadow[lp]);
            const auto sa = copy_page_bytes(sp, p, str_shadow[lp]);
            if (ra != sa) { return false; }
        }
    }
    return true;
}

bool run_and_compare_step(DeviceContext& device, KvPoolRig& res, KvPoolRig& str,
                          std::uint32_t layer, std::int32_t first_pos, std::int32_t width,
                          RandomInputs& inputs, WorkspaceArena& work, bool append_only = false) {
    const std::size_t q_elems = static_cast<std::size_t>(kHeadDim) * kQueryHeads * width;
    const std::size_t k_elems = static_cast<std::size_t>(kHeadDim) * kKvHeads * width;
    DeviceBuffer dq = inputs.make_bf16(q_elems);
    DeviceBuffer dk = inputs.make_bf16(k_elems);
    DeviceBuffer dv = inputs.make_bf16(k_elems);
    DeviceBuffer dp = inputs.make_positions(first_pos, width);
    DeviceBuffer do_res(q_elems * 2);
    DeviceBuffer do_str(q_elems * 2);
    do_res.fill(0);
    do_str.fill(0);

    Tensor q(dq.p, DType::BF16, {kHeadDim, kQueryHeads, width});
    Tensor k(dk.p, DType::BF16, {kHeadDim, kKvHeads, width});
    Tensor v(dv.p, DType::BF16, {kHeadDim, kKvHeads, width});
    Tensor pos(dp.p, DType::I32, {width});
    Tensor out_res(do_res.p, DType::BF16, {kHeadDim, kQueryHeads, width});
    Tensor out_str(do_str.p, DType::BF16, {kHeadDim, kQueryHeads, width});

    const auto visible = static_cast<std::uint32_t>(first_pos + width);
    const ops::CausalAttentionExecutionEnvelope envelope{visible, visible};
    const PagedKVBatchLayerView rv = res.layer_view(layer);
    const PagedKVBatchLayerView sv = str.layer_view(layer);

    const int route =
        ops::causal_softmax_attention_route_family(kGeom, sv.storage, envelope, 1, width);
    if (append_only && route == 2) {
        {
            auto scope = work.scope();
            ops::causal_softmax_attention_append(k, v, pos, Tensor{}, res.table_row(), kGeom, rv,
                                                 envelope, work, device.stream);
        }
        str.kv_stream->sync_writebacks(device.stream);
        {
            auto scope = work.scope();
            ops::causal_softmax_attention_append(k, v, pos, Tensor{}, str.table_row(), kGeom, sv,
                                                 envelope, work, device.stream);
        }
        str.kv_stream->record_append_only_call();
        nt::cuda_synchronize(device.stream);
        return true;
    }

    {
        auto scope = work.scope();
        ops::causal_softmax_attention(q, k, v, pos, Tensor{}, res.table_row(), kGeom, kAttnScale,
                                      rv, envelope, work, out_res, device.stream);
    }
    if (route == 0) {
        auto scope = work.scope();
        str.kv_stream->sync_writebacks(device.stream);
        ops::causal_softmax_attention(q, k, v, pos, Tensor{}, str.table_row(), kGeom, kAttnScale,
                                      sv, envelope, work, out_str, device.stream);
        str.kv_stream->record_direct_call();
    } else {
        auto scope            = work.scope();
        const auto shadow     = str.shadow_row();
        const auto first_u32  = static_cast<std::uint32_t>(first_pos);
        const auto width_u32  = static_cast<std::uint32_t>(width);
        str.kv_stream->stage_prefix(layer, sv, shadow, first_u32, width_u32, device.stream, true);
        str.kv_stream->wait_staged(device.stream);
        ops::causal_softmax_attention(q, k, v, pos, Tensor{}, str.kv_stream->zero_table_row(),
                                      kGeom, kAttnScale, str.kv_stream->staging_view(), envelope,
                                      work, out_str, device.stream);
        str.kv_stream->write_back(sv, shadow, first_u32, width_u32, device.stream);
        str.kv_stream->sync_writebacks(device.stream);
    }
    nt::cuda_synchronize(device.stream);
    return device_bytes_equal(do_res, do_str, q_elems * 2);
}

void test_formats_and_widths(DeviceContext& device) {
    for (const KvCacheStorage storage : {KvCacheStorage::Int8Group64,
                                         KvCacheStorage::RotatedInt8KeyInt4ValueGroup64,
                                         KvCacheStorage::RotatedLloyd4KeyInt4Value}) {
        const std::string tag = storage_name(storage);
        constexpr std::uint32_t kCap = 6400;
        constexpr std::uint32_t kPages = 100;
        KvPoolRig res(device, storage, 1, kCap, kPages, false);
        KvPoolRig str(device, storage, 1, kCap, kPages, true);

        std::vector<DeviceKVPageHandle> r_handles(kPages), s_handles(kPages);
        for (std::uint32_t i = 0; i < kPages; ++i) {
            r_handles[i] = res.leases[i].handle();
            s_handles[i] = str.leases[i].handle();
        }
        std::vector<std::uint32_t> perm(kPages);
        std::iota(perm.begin(), perm.end(), 0U);
        std::shuffle(perm.begin(), perm.end(), std::mt19937(777));
        std::vector<DeviceKVPageHandle> r_shuf(kPages), s_shuf(kPages);
        for (std::uint32_t i = 0; i < kPages; ++i) {
            r_shuf[i] = r_handles[perm[i]];
            s_shuf[i] = s_handles[perm[i]];
        }
        res.publish_handles(r_shuf);
        str.publish_handles(s_shuf);

        const std::size_t work_bytes = std::max<std::size_t>(
            ops::causal_softmax_attention_workspace_capacity_bytes(
                kGeom, storage, {kCap, kCap}, 1, 1, 2048),
            64ULL << 10);
        DeviceArena work_arena(work_bytes + 4096);
        WorkspaceArena work(work_arena.alloc_bytes(work_bytes + 4096, 256));
        RandomInputs inputs(1000U + static_cast<std::uint32_t>(storage));

        // Walk aligned and unaligned starts across widths 1, 4, 12, 17, 64, 128, 2048 and page/
        // boundary depths 1, 63, 64, 65, 100, 4095, 4096.
        const std::pair<std::int32_t, bool> steps[] = {
            {1, false},    // 0 -> 1 (depth 1, aligned 0, W=1)
            {12, false},   // 1 -> 13 (unaligned 1, W=12)
            {17, false},   // 13 -> 30 (W=17)
            {7, false},    // 30 -> 37
            {26, false},   // 37 -> 63 (unaligned 37; reaches depth 63)
            {1, false},    // 63 -> 64 (reaches depth 64)
            {1, false},    // 64 -> 65 (aligned 64; reaches depth 65)
            {35, false},   // 65 -> 100
            {128, false},  // 100 -> 228 (unaligned 100, W=128)
            {3867, true},  // 228 -> 4095 (append-only route 2; reaches 4095)
            {1, false},    // 4095 -> 4096 (reaches 4096)
            {64, false},   // 4096 -> 4160 (aligned 4096, W=64)
            {2048, false}, // 4160 -> 6208 (W=2048)
            {4, false},    // 6208 -> 6212 (W=4)
            {1, false},    // 6212 -> 6213 (W=1 after staged!)
        };
        std::int32_t pos = 0;
        bool all_ok      = true;
        for (const auto [w, app_only] : steps) {
            if (!run_and_compare_step(device, res, str, 0, pos, w, inputs, work, app_only)) {
                std::cout << "  mismatch at format=" << tag << " pos=" << pos << " w=" << w
                          << " append_only=" << app_only << std::endl;
                all_ok = false;
                break;
            }
            pos += w;
        }
        report(all_ok, tag + " byte identity across aligned/unaligned starts, widths, routes");
        report(pages_equal(res, str, kPages), tag + " appended host vs resident page bytes match");
        report(str.kv_stream->stats().direct_calls > 0 && str.kv_stream->stats().staged_calls > 0 &&
                   str.kv_stream->stats().append_only_calls > 0,
               tag + " exercised direct, staged, and append-only calls");
    }
}

void test_deep_prefix_70000(DeviceContext& device) {
    constexpr std::uint32_t kCap   = 70400;
    constexpr std::uint32_t kPages = kCap / kPagedKVPageSize;
    constexpr KvCacheStorage storage = KvCacheStorage::RotatedLloyd4KeyInt4Value;

    KvPoolRig res(device, storage, 1, kCap, kPages, false);
    KvPoolRig str(device, storage, 1, kCap, kPages, true);

    std::vector<std::uint32_t> perm(kPages);
    std::iota(perm.begin(), perm.end(), 0U);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(9001));
    std::vector<DeviceKVPageHandle> r_shuf(kPages), s_shuf(kPages);
    for (std::uint32_t i = 0; i < kPages; ++i) {
        r_shuf[i] = res.leases[perm[i]].handle();
        s_shuf[i] = str.leases[perm[i]].handle();
    }
    res.publish_handles(r_shuf);
    str.publish_handles(s_shuf);

    const std::size_t work_bytes = std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(kGeom, storage, {kCap, kCap}, 1, 1,
                                                               4096),
        64ULL << 10);
    DeviceArena work_arena(work_bytes + 4096);
    WorkspaceArena work(work_arena.alloc_bytes(work_bytes + 4096, 256));
    RandomInputs inputs(70000U);

    bool ok = true;
    for (std::int32_t pos = 0; pos < 70000;) {
        const std::int32_t chunk = std::min<std::int32_t>(4096, 70000 - pos);
        const bool append_only   = pos + chunk <= 69632;
        if (!run_and_compare_step(device, res, str, 0, pos, chunk, inputs, work, append_only)) {
            ok = false;
            break;
        }
        pos += chunk;
    }
    if (ok) {
        ok &= run_and_compare_step(device, res, str, 0, 70000, 1, inputs, work, false);
        ok &= run_and_compare_step(device, res, str, 0, 70001, 4, inputs, work, false);
        ok &= run_and_compare_step(device, res, str, 0, 70005, 128, inputs, work, false);
    }
    report(ok, "rk4v4 depth 70,000 shuffled table (append-only, decode W=1, verify W=4, staged W=128)");
}

void test_truncate_reappend_and_prefetch(DeviceContext& device) {
    constexpr KvCacheStorage storage = KvCacheStorage::RotatedInt8KeyInt4ValueGroup64;
    constexpr std::uint32_t kCap     = 512;
    constexpr std::uint32_t kLogical = 8;
    constexpr std::uint32_t kPhys    = 10;

    KvPoolRig res(device, storage, 2, kCap, kPhys, false);
    KvPoolRig str(device, storage, 2, kCap, kPhys, true);

    std::vector<DeviceKVPageHandle> r_map(kLogical), s_map(kLogical);
    const std::uint32_t order[kLogical] = {5, 2, 7, 1, 9, 0, 3, 6};
    for (std::uint32_t i = 0; i < kLogical; ++i) {
        r_map[i] = res.leases[order[i]].handle();
        s_map[i] = str.leases[order[i]].handle();
    }
    res.publish_handles(r_map);
    str.publish_handles(s_map);

    const std::size_t work_bytes = std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(kGeom, storage, {kCap, kCap}, 1, 1,
                                                               128),
        64ULL << 10);
    DeviceArena work_arena(work_bytes + 4096);
    WorkspaceArena work(work_arena.alloc_bytes(work_bytes + 4096, 256));
    RandomInputs inputs(202612U);

    // 1) Two-layer prefetch interleave over [0, 128) prefix + W=64 prompt chunk on both layers.
    bool interleave_ok = true;
    const auto shadow  = str.shadow_row();
    const auto sv0     = str.layer_view(0);
    const auto sv1     = str.layer_view(1);
    const auto rv0     = res.layer_view(0);
    const auto rv1     = res.layer_view(1);

    // Seed [0, 128) for both layers identically.
    interleave_ok &= run_and_compare_step(device, res, str, 0, 0, 128, inputs, work, false);
    interleave_ok &= run_and_compare_step(device, res, str, 1, 0, 128, inputs, work, false);

    // Asymmetric stats check: reset baseline stats difference around a fresh 2-layer staged pass.
    const auto before = str.kv_stream->stats();
    auto run_wide_pair = [&](std::int32_t pos, std::int32_t w, bool allow_prefetch_hit) {
        const std::size_t q_elems = static_cast<std::size_t>(kHeadDim) * kQueryHeads * w;
        const std::size_t k_elems = static_cast<std::size_t>(kHeadDim) * kKvHeads * w;
        DeviceBuffer dq0 = inputs.make_bf16(q_elems), dk0 = inputs.make_bf16(k_elems),
                     dv0 = inputs.make_bf16(k_elems);
        DeviceBuffer dq1 = inputs.make_bf16(q_elems), dk1 = inputs.make_bf16(k_elems),
                     dv1 = inputs.make_bf16(k_elems);
        DeviceBuffer dp  = inputs.make_positions(pos, w);
        DeviceBuffer dr0(q_elems * 2), ds0(q_elems * 2), dr1(q_elems * 2), ds1(q_elems * 2);
        const auto vis = static_cast<std::uint32_t>(pos + w);
        const ops::CausalAttentionExecutionEnvelope env{vis, vis};
        Tensor q0(dq0.p, DType::BF16, {kHeadDim, kQueryHeads, w}),
            k0(dk0.p, DType::BF16, {kHeadDim, kKvHeads, w}),
            v0(dv0.p, DType::BF16, {kHeadDim, kKvHeads, w}),
            or0(dr0.p, DType::BF16, {kHeadDim, kQueryHeads, w}),
            os0(ds0.p, DType::BF16, {kHeadDim, kQueryHeads, w});
        Tensor q1(dq1.p, DType::BF16, {kHeadDim, kQueryHeads, w}),
            k1(dk1.p, DType::BF16, {kHeadDim, kKvHeads, w}),
            v1(dv1.p, DType::BF16, {kHeadDim, kKvHeads, w}),
            or1(dr1.p, DType::BF16, {kHeadDim, kQueryHeads, w}),
            os1(ds1.p, DType::BF16, {kHeadDim, kQueryHeads, w});
        Tensor p(dp.p, DType::I32, {w});

        // Resident layers 0 and 1.
        {
            auto sc = work.scope();
            ops::causal_softmax_attention(q0, k0, v0, p, Tensor{}, res.table_row(), kGeom,
                                          kAttnScale, rv0, env, work, or0, device.stream);
        }
        {
            auto sc = work.scope();
            ops::causal_softmax_attention(q1, k1, v1, p, Tensor{}, res.table_row(), kGeom,
                                          kAttnScale, rv1, env, work, or1, device.stream);
        }

        // Streamed layer 0 -> writeback -> prefetch layer 1 (fence_compute=false) -> layer 1.
        str.kv_stream->stage_prefix(0, sv0, shadow, static_cast<std::uint32_t>(pos),
                                    static_cast<std::uint32_t>(w), device.stream, true);
        str.kv_stream->wait_staged(device.stream);
        {
            auto sc = work.scope();
            ops::causal_softmax_attention(q0, k0, v0, p, Tensor{}, str.kv_stream->zero_table_row(),
                                          kGeom, kAttnScale, str.kv_stream->staging_view(), env,
                                          work, os0, device.stream);
        }
        str.kv_stream->write_back(sv0, shadow, static_cast<std::uint32_t>(pos),
                                  static_cast<std::uint32_t>(w), device.stream);
        if (allow_prefetch_hit) {
            str.kv_stream->stage_prefix(1, sv1, shadow, static_cast<std::uint32_t>(pos),
                                        static_cast<std::uint32_t>(w), device.stream, false);
        }
        str.kv_stream->stage_prefix(1, sv1, shadow, static_cast<std::uint32_t>(pos),
                                    static_cast<std::uint32_t>(w), device.stream, true);
        str.kv_stream->wait_staged(device.stream);
        {
            auto sc = work.scope();
            ops::causal_softmax_attention(q1, k1, v1, p, Tensor{}, str.kv_stream->zero_table_row(),
                                          kGeom, kAttnScale, str.kv_stream->staging_view(), env,
                                          work, os1, device.stream);
        }
        str.kv_stream->write_back(sv1, shadow, static_cast<std::uint32_t>(pos),
                                  static_cast<std::uint32_t>(w), device.stream);
        str.kv_stream->sync_writebacks(device.stream);
        nt::cuda_synchronize(device.stream);
        return device_bytes_equal(dr0, ds0, q_elems * 2) &&
               device_bytes_equal(dr1, ds1, q_elems * 2);
    };

    interleave_ok &= run_wide_pair(128, 64, true);
    const auto after              = str.kv_stream->stats();
    const std::size_t one_page_b =
        static_cast<std::size_t>(sv0.k_pages.nb[3] + sv0.v_pages.nb[3] +
                                 sv0.k_scale_pages.nb[3] + sv0.v_scale_pages.nb[3]);
    // 2 prefix pages staged for layer 0 + 2 prefix pages prefetched for layer 1 = 4 pages total;
    // the second stage_prefix(1) is a prefetch_hit (0 bytes copied).
    report(interleave_ok, "two-layer prefetch interleave byte-identical (no cross-layer leak)");
    report((after.prefetch_hits - before.prefetch_hits) == 1 &&
               (after.staged_bytes - before.staged_bytes) == 4 * one_page_b,
           "prefetch_hits == 1 and exact asymmetric rk8v4 staged_bytes");

    // 2) Truncate & re-append recycling the SAME physical page id (order[1] == 2) without changing
    // the page table, after a speculative prefetch of layer 1, ensuring no stale prefetch survives.
    str.kv_stream->stage_prefix(1, sv1, shadow, 128, 64, device.stream, false);
    // Simulate rewrite/re-append at [64, 128) via direct call: sync_writebacks invalidates prefetch.
    bool recycle_ok = true;
    recycle_ok &= run_and_compare_step(device, res, str, 0, 64, 64, inputs, work, false);
    recycle_ok &= run_and_compare_step(device, res, str, 1, 64, 64, inputs, work, false);

    // 3) Swap logical page 1 to physical page 8 WHILE layer 1 is speculatively prefetched at
    // pos=128 (2 prefix pages), without calling sync_writebacks in between: shadow_row mismatch
    // must prevent a stale prefetch hit and produce byte-identical output to Resident.
    str.kv_stream->stage_prefix(1, sv1, shadow, 128, 64, device.stream, false);
    const std::uint64_t hits_before_swap = str.kv_stream->stats().prefetch_hits;
    r_map[1] = res.leases[8].handle();
    s_map[1] = str.leases[8].handle();
    res.publish_handles(r_map);
    str.publish_handles(s_map);
    str.kv_stream->stage_prefix(1, sv1, shadow, 128, 64, device.stream, true);
    str.kv_stream->wait_staged(device.stream);
    recycle_ok &= (str.kv_stream->stats().prefetch_hits == hits_before_swap);
    str.kv_stream->sync_writebacks(device.stream);
    recycle_ok &= run_and_compare_step(device, res, str, 1, 64, 128, inputs, work, false);
    report(recycle_ok, "truncate + re-append with recycled page (no stale prefetch)");
}

void test_negative_control_and_guards(DeviceContext& device) {
    constexpr KvCacheStorage storage = KvCacheStorage::Int8Group64;
    constexpr std::uint32_t kCap     = 256;
    constexpr std::uint32_t kPages   = 4;
    KvPoolRig res(device, storage, 1, kCap, kPages, false);
    KvPoolRig str(device, storage, 1, kCap, kPages, true);
    std::vector<DeviceKVPageHandle> rh(kPages), sh(kPages);
    for (std::uint32_t i = 0; i < kPages; ++i) {
        rh[i] = res.leases[i].handle();
        sh[i] = str.leases[i].handle();
    }
    res.publish_handles(rh);
    str.publish_handles(sh);

    const std::size_t work_bytes = std::max<std::size_t>(
        ops::causal_softmax_attention_workspace_capacity_bytes(kGeom, storage, {kCap, kCap}, 1, 1,
                                                               128),
        64ULL << 10);
    DeviceArena work_arena(work_bytes + 4096);
    WorkspaceArena work(work_arena.alloc_bytes(work_bytes + 4096, 256));
    RandomInputs inputs(555U);

    bool base_ok = run_and_compare_step(device, res, str, 0, 0, 64, inputs, work, false);
    base_ok &= run_and_compare_step(device, res, str, 0, 64, 1, inputs, work, false);

    // Flip 1 byte in host plane 1 (V pages) of physical page 0 cleanly after sync_writebacks.
    str.kv_stream->sync_writebacks(device.stream);
    nt::cuda_synchronize(device.stream);
    auto* v_host = static_cast<std::uint8_t*>(str.host_pool->plane_span(1).data);
    v_host[37] ^= 0x7FU;

    // Both narrow (route 0) and wide (staged) reads must now differ from resident.
    bool narrow_differs = !run_and_compare_step(device, res, str, 0, 65, 1, inputs, work, false);
    bool staged_differs = !run_and_compare_step(device, res, str, 0, 66, 64, inputs, work, false);
    report(base_ok && narrow_differs && staged_differs,
           "negative control: flipped host byte changes both direct and staged outputs");

    // PagedKvStream guards.
    const auto sv     = str.layer_view(0);
    const auto shadow = str.shadow_row();
    const std::int32_t neg_pages[] = {-1, 0};
    const std::int32_t oob_pages[] = {0, 999};
    const bool g_geom =
        throws_exact<std::invalid_argument>([&] {
            (void)eq::paged_kv_stream_staging_bytes(storage, 128, kKvHeads, 4);
        }) &&
        throws_exact<std::invalid_argument>([&] {
            (void)eq::paged_kv_stream_staging_bytes(storage, kHeadDim, 0, 4);
        }) &&
        throws_exact<std::invalid_argument>([&] {
            (void)eq::paged_kv_stream_staging_bytes(storage, kHeadDim, kKvHeads, 0);
        });
    const bool g_overflow = throws_exact<std::invalid_argument>([&] {
        str.kv_stream->stage_prefix(0, sv, shadow, std::numeric_limits<std::uint32_t>::max() - 1U,
                                    4, device.stream);
    });
    const bool g_neg = throws_exact<std::invalid_argument>([&] {
        str.kv_stream->stage_prefix(0, sv, neg_pages, 64, 1, device.stream);
    });
    const bool g_oob = throws_exact<std::invalid_argument>([&] {
        str.kv_stream->stage_prefix(0, sv, oob_pages, 128, 1, device.stream);
    });
    const bool g_short_shadow = throws_exact<std::invalid_argument>([&] {
        str.kv_stream->stage_prefix(0, sv, shadow.subspan(0, 1), 128, 1, device.stream);
    });
    report(g_geom && g_overflow && g_neg && g_oob && g_short_shadow,
           "PagedKvStream guards (bad geom, uint32 overflow, negative/OOB page, short shadow)");
}

void test_pinned_pool_and_page_pool_guards(DeviceContext& device) {
    // PinnedPlanePool edge cases.
    const std::array<kv_stream::PinnedPlaneRequest, 1> zero_req{{{0, 256}}};
    kv_stream::PinnedPlanePool empty_pool(std::span<const kv_stream::PinnedPlaneRequest>{});
    kv_stream::PinnedPlanePool zero_pool(zero_req);
    const std::array<kv_stream::PinnedPlaneRequest, 4> split_reqs{{
        {1ULL << 20, 256},
        {1ULL << 20, 256},
        {1ULL << 20, 256},
        {3ULL << 20, 256}, // larger than 2 MiB max_chunk_bytes -> own chunk
    }};
    kv_stream::PinnedPlanePool split_pool(split_reqs, 2ULL << 20);
    const std::array<kv_stream::PinnedPlaneRequest, 1> bad_align{{{4096, 300}}};
    const bool pool_ok = empty_pool.chunk_count() == 0 && empty_pool.plane_count() == 0 &&
                         zero_pool.chunk_count() == 0 && zero_pool.plane_count() == 1 &&
                         zero_pool.plane_span(0).data == nullptr &&
                         zero_pool.plane_span(0).bytes == 0 &&
                         split_pool.chunk_count() == 3 && split_pool.plane_count() == 4 &&
                         throws_exact<std::out_of_range>([&] { (void)zero_pool.plane_span(1); }) &&
                         throws_exact<std::invalid_argument>(
                             [&] { kv_stream::PinnedPlanePool bad(bad_align); }) &&
                         throws_exact<std::invalid_argument>(
                             [&] { kv_stream::PinnedPlanePool bad(zero_req, 0); });
    report(pool_ok, "PinnedPlanePool edges (empty, 0-byte, chunk split, bad align, OOB)");

    // DeviceKVPagePool host-backed ops + 6 logic_error guards + plane_host_backed out_of_range.
    constexpr std::uint32_t kCap   = 256;
    constexpr std::uint32_t kPages = 4;
    KvPoolRig host_rig(device, KvCacheStorage::Int8Group64, 1, kCap, kPages, true);
    DeviceKVPagePool& hp = host_rig.decoder->text_kv.page_pool();
    const bool flags_ok  = hp.has_host_backed_planes() && hp.plane_host_backed(0) &&
                          hp.free_extents().empty() &&
                          throws_exact<std::out_of_range>([&] {
                              (void)hp.plane_host_backed(hp.plane_count());
                          });
    const bool six_guards =
        throws_exact<std::logic_error>([&] { (void)hp.plane_page_range(0, 0, 1); }) &&
        throws_exact<std::logic_error>([&] { hp.lend_pages(0, 1); }) &&
        throws_exact<std::logic_error>([&] { hp.return_pages(0, 1); }) &&
        throws_exact<std::logic_error>([&] { hp.loan_pages(0, 1); }) &&
        throws_exact<std::logic_error>([&] { hp.recall_pages(0, 1); });

    // 6th logic_error guard: zero_pages on host-backed pool during CUDA stream capture.
    bool capture_guard_ok = false;
    {
        const DeviceKVPageHandle one[] = {host_rig.leases[0].handle()};
        nt::cuda_check(cudaStreamBeginCapture(device.stream, cudaStreamCaptureModeThreadLocal),
                       "begin capture");
        capture_guard_ok = throws_exact<std::logic_error>(
            [&] { hp.zero_pages(one, RankStreams::compute(device)); });
        cudaGraph_t captured = nullptr;
        (void)cudaStreamEndCapture(device.stream, &captured);
        if (captured != nullptr) { (void)cudaGraphDestroy(captured); }
    }

    // Host ops: copy_page, copy_to_host / copy_from_host, zero_pages.
    const HostKVPageLayout hlayout = plan_host_kv_page_layout(hp.geometry());
    std::vector<std::byte> host_buf(hlayout.page_stride * 2, std::byte{0x5A});
    const DeviceKVPageHandle dst0[] = {host_rig.leases[0].handle()};
    const DeviceKVPageHandle dst1[] = {host_rig.leases[1].handle()};
    hp.copy_from_host(host_buf.data(), hlayout, dst0, RankStreams::compute(device));
    nt::cuda_synchronize(device.stream);
    hp.copy_page(host_rig.leases[0].handle(), host_rig.leases[1].handle(),
                 RankStreams::compute(device));
    nt::cuda_synchronize(device.stream);
    std::vector<std::byte> roundtrip(hlayout.page_stride, std::byte{0});
    hp.copy_to_host(dst1, roundtrip.data(), hlayout, RankStreams::compute(device));
    nt::cuda_synchronize(device.stream);
    const bool copy_ok = [&] {
        for (const HostKVPlaneLayout& plane : hlayout.planes) {
            const std::byte* base = roundtrip.data() + plane.offset;
            if (!std::all_of(base, base + plane.page_payload_bytes,
                             [](std::byte b) { return b == std::byte{0x5A}; })) {
                return false;
            }
        }
        return true;
    }();
    hp.zero_pages(dst1, RankStreams::compute(device));
    hp.copy_to_host(dst1, roundtrip.data(), hlayout, RankStreams::compute(device));
    nt::cuda_synchronize(device.stream);
    const bool zero_ok = [&] {
        for (const HostKVPlaneLayout& plane : hlayout.planes) {
            const std::byte* base = roundtrip.data() + plane.offset;
            if (!std::all_of(base, base + plane.page_payload_bytes,
                             [](std::byte b) { return b == std::byte{0}; })) {
                return false;
            }
        }
        return true;
    }();

    report(flags_ok && six_guards && capture_guard_ok && copy_ok && zero_ok,
           "DeviceKVPagePool host ops, 6 logic_error guards, and plane_host_backed OOB");
}

} // namespace

int main() {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        if (nt::cuda_unavailable(err)) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(err) << "\n";
        return 1;
    }
    if (count == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }

    DeviceContext device(0);
    test_formats_and_widths(device);
    test_deep_prefix_70000(device);
    test_truncate_reappend_and_prefetch(device);
    test_negative_control_and_guards(device);
    test_pinned_pool_and_page_pool_guards(device);

    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << " qwen3_5 paged kv stream tests ("
              << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
}
