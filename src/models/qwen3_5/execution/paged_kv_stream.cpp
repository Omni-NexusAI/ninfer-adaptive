#include "models/qwen3_5/execution/paged_kv_stream.h"

#include "core/device.h"
#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/kv_stream/pinned_plane_pool.h"
#include "core/layout.h"
#include "ops/kv_cache/d256_profile.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ninfer::models::qwen3_5::execution {
namespace {

// The staging layout of one layer's planes plus the identity table and the zero row. Shared by
// paged_kv_stream_staging_bytes and the constructor so the byte count and the bindings cannot drift.
struct StagingLayout {
    TensorRegion k_pages;
    TensorRegion v_pages;
    TensorRegion k_scale_pages;
    TensorRegion v_scale_pages;
    TensorRegion identity_table;
    TensorRegion zero_row;
    std::size_t  total_bytes = 0;
};

StagingLayout plan_staging_layout(const ops::D256KVCacheProfile& profile, bool scaled,
                                  std::int32_t kv_heads, std::uint32_t logical_pages) {
    LayoutBuilder builder;
    auto add_plane = [&](TensorRegion& out, DType dtype, std::int32_t leading_extent,
                         const char* label) {
        out = builder.add_tensor(dtype,
                                 {leading_extent, static_cast<std::int32_t>(kPagedKVPageSize),
                                  kv_heads, static_cast<std::int32_t>(logical_pages)},
                                 256, label);
    };
    StagingLayout out;
    add_plane(out.k_pages, profile.key_code_dtype, profile.key_leading_extent, "stream k pages");
    add_plane(out.v_pages, profile.value_code_dtype, profile.value_leading_extent,
              "stream v pages");
    if (scaled) {
        add_plane(out.k_scale_pages, profile.key_scale_dtype, profile.scale_leading_extent,
                  "stream k scales");
        add_plane(out.v_scale_pages, profile.value_scale_dtype, profile.value_scale_leading_extent,
                  "stream v scales");
    }
    out.identity_table =
        builder.add_tensor(DType::I32, {static_cast<std::int32_t>(logical_pages), 1}, 256,
                           "stream identity table");
    out.zero_row    = builder.add_tensor(DType::I32, {1}, 256, "stream zero row");
    out.total_bytes = builder.finish(256, "paged KV stream staging");
    return out;
}

bool plane_strides_match(const Tensor& host, const Tensor& stage) noexcept {
    return host.data != nullptr && host.nb[1] == stage.nb[1] && host.nb[2] == stage.nb[2] &&
           host.nb[3] == stage.nb[3] && host.ne[2] == stage.ne[2];
}

std::int32_t min_host_plane_pages(const PagedKVBatchLayerView& host_view, bool scaled) noexcept {
    std::int32_t pages = std::min(host_view.k_pages.ne[3], host_view.v_pages.ne[3]);
    if (scaled) {
        pages = std::min(pages, host_view.k_scale_pages.ne[3]);
        pages = std::min(pages, host_view.v_scale_pages.ne[3]);
    }
    return pages;
}

} // namespace

std::size_t paged_kv_stream_staging_bytes(KvCacheStorage storage, std::int32_t head_dim,
                                          std::int32_t kv_heads,
                                          std::uint32_t logical_page_capacity) {
    if (head_dim != ops::kD256KVCacheHeadDim || kv_heads <= 0 || logical_page_capacity == 0 ||
        logical_page_capacity >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Paged KV stream staging geometry is invalid");
    }
    const ops::D256KVCacheProfile profile = ops::d256_kv_cache_profile(storage);
    const bool scaled                     = profile.scale_leading_extent != 0;
    return plan_staging_layout(profile, scaled, kv_heads, logical_page_capacity).total_bytes;
}

PagedKvStream::PagedKvStream(int device_id, KvCacheStorage storage, std::int32_t head_dim,
                             std::int32_t kv_heads, std::uint32_t logical_page_capacity)
    : device_id_(device_id), storage_(storage), head_dim_(head_dim), kv_heads_(kv_heads),
      logical_pages_(logical_page_capacity) {
    if (head_dim != ops::kD256KVCacheHeadDim || kv_heads <= 0 || logical_page_capacity == 0 ||
        logical_page_capacity >
            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Paged KV stream staging geometry is invalid");
    }
    const ops::D256KVCacheProfile profile = ops::d256_kv_cache_profile(storage);
    scaled_                               = profile.scale_leading_extent != 0;

    try {
        DeviceBinding bind(device_id_);
        const StagingLayout plan = plan_staging_layout(profile, scaled_, kv_heads, logical_pages_);
        staging_bytes_           = plan.total_bytes;
        CUDA_CHECK(cudaMalloc(&backing_, staging_bytes_));
        const DeviceSpan backing{backing_, staging_bytes_};
        k_pages_        = plan.k_pages.bind(backing);
        v_pages_        = plan.v_pages.bind(backing);
        k_scale_pages_  = scaled_ ? plan.k_scale_pages.bind(backing) : Tensor{};
        v_scale_pages_  = scaled_ ? plan.v_scale_pages.bind(backing) : Tensor{};
        identity_table_ = plan.identity_table.bind(backing);
        zero_row_       = plan.zero_row.bind(backing);

        std::vector<std::int32_t> identity(logical_pages_);
        for (std::uint32_t page = 0; page < logical_pages_; ++page) {
            identity[page] = static_cast<std::int32_t>(page);
        }
        CUDA_CHECK(copy_and_wait(identity_table_.data, identity.data(), identity_table_.bytes(),
                                 cudaMemcpyHostToDevice));
        const std::int32_t zero = 0;
        CUDA_CHECK(
            copy_and_wait(zero_row_.data, &zero, zero_row_.bytes(), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&stage_ready_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&attn_done_, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&writeback_done_, cudaEventDisableTiming));
    } catch (...) {
        release();
        throw;
    }
}

PagedKvStream::~PagedKvStream() noexcept { release(); }

void PagedKvStream::release() noexcept {
    if (device_id_ >= 0) {
        try {
            DeviceBinding bind(device_id_);
            if (copy_stream_ != nullptr) { (void)wait_for_stream(copy_stream_); }
            if (stage_ready_ != nullptr) { cudaEventDestroy(stage_ready_); }
            if (attn_done_ != nullptr) { cudaEventDestroy(attn_done_); }
            if (writeback_done_ != nullptr) { cudaEventDestroy(writeback_done_); }
            if (copy_stream_ != nullptr) { cudaStreamDestroy(copy_stream_); }
            (void)free_device_memory(backing_);
        } catch (...) {
            // Release runs from the destructor and the failed constructor: never throw.
        }
        stage_ready_     = nullptr;
        attn_done_       = nullptr;
        writeback_done_  = nullptr;
        last_copy_event_ = nullptr;
        copy_stream_     = nullptr;
        backing_         = nullptr;
        prefetch_.valid  = false;
    }
}

void PagedKvStream::validate_host_view(const PagedKVBatchLayerView& host_view) const {
    if (host_view.storage != storage_ || host_view.head_dim != head_dim_ ||
        host_view.num_kv_heads != kv_heads_ || host_view.page_stride != 1 ||
        host_view.page_residue != 0) {
        throw std::invalid_argument("Paged KV stream host view geometry does not match");
    }
    if (!plane_strides_match(host_view.k_pages, k_pages_) ||
        !plane_strides_match(host_view.v_pages, v_pages_)) {
        throw std::invalid_argument("Paged KV stream host view plane strides do not match");
    }
    if (scaled_) {
        if (!plane_strides_match(host_view.k_scale_pages, k_scale_pages_) ||
            !plane_strides_match(host_view.v_scale_pages, v_scale_pages_)) {
            throw std::invalid_argument("Paged KV stream host view scale planes do not match");
        }
    } else if (host_view.k_scale_pages.data != nullptr || host_view.v_scale_pages.data != nullptr) {
        throw std::invalid_argument("Paged KV stream host view scale planes do not match");
    }
}

void PagedKvStream::fence_producer(cudaStream_t producer) {
    DeviceBinding bind(device_id_);
    prefetch_.valid = false;
    CUDA_CHECK(cudaEventRecord(attn_done_, producer));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, attn_done_, 0));
}

void PagedKvStream::stage_prefix(std::uint32_t layer, const PagedKVBatchLayerView& host_view,
                                 std::span<const std::int32_t> shadow_row, std::uint32_t first_pos,
                                 std::uint32_t tokens, cudaStream_t compute, bool fence_compute) {
    DeviceBinding bind(device_id_);
    validate_host_view(host_view);
    if (static_cast<std::uint64_t>(first_pos) + tokens >
        static_cast<std::uint64_t>(logical_pages_) * kPagedKVPageSize) {
        throw std::invalid_argument("Paged KV stream stage prefix is past logical capacity");
    }
    const std::uint32_t prefix_pages =
        first_pos == 0 ? 0U : 1U + (first_pos - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
    if (prefix_pages > shadow_row.size()) {
        throw std::invalid_argument("Paged KV stream stage prefix is past the shadow row");
    }
    if (prefetch_.valid && prefetch_.layer == layer && prefetch_.prefix_pages == prefix_pages &&
        prefetch_.k_pages_data == host_view.k_pages.data &&
        prefetch_.v_pages_data == host_view.v_pages.data &&
        prefetched_pages_.size() == prefix_pages &&
        std::equal(prefetched_pages_.begin(), prefetched_pages_.end(), shadow_row.begin())) {
        ++stats_.prefetch_hits;
        prefetch_.valid = false;
        return;
    }
    prefetch_.valid = false;

    if (prefix_pages > 0) {
        kv_stream::coalesce_page_runs(shadow_row, 0, prefix_pages, runs_);
        const std::int32_t host_pages = min_host_plane_pages(host_view, scaled_);
        if (host_pages < 0) {
            throw std::invalid_argument("Paged KV stream host plane page count is negative");
        }
        for (const kv_stream::PageRun& run : runs_) {
            if (run.physical_begin < 0 ||
                static_cast<std::uint64_t>(run.physical_begin) + run.count >
                    static_cast<std::uint64_t>(host_pages)) {
                throw std::invalid_argument(
                    "Paged KV stream table names a page past the host plane");
            }
        }
    }

    if (fence_compute) {
        CUDA_CHECK(cudaEventRecord(attn_done_, compute));
        CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, attn_done_, 0));
    }

    if (prefix_pages > 0) {
        const auto enqueue = [&](const Tensor& host, const Tensor& stage) {
            const auto* host_base        = static_cast<const std::uint8_t*>(host.data);
            auto* stage_base             = static_cast<std::uint8_t*>(stage.data);
            const std::size_t page_bytes = static_cast<std::size_t>(stage.nb[3]);
            for (const kv_stream::PageRun& run : runs_) {
                const std::size_t bytes = static_cast<std::size_t>(run.count) * page_bytes;
                CUDA_CHECK(cudaMemcpyAsync(
                    stage_base + static_cast<std::size_t>(run.logical_begin) * page_bytes,
                    host_base + static_cast<std::size_t>(run.physical_begin) * page_bytes, bytes,
                    cudaMemcpyHostToDevice, copy_stream_));
                stats_.staged_bytes += bytes;
            }
        };
        enqueue(host_view.k_pages, k_pages_);
        enqueue(host_view.v_pages, v_pages_);
        if (scaled_) {
            enqueue(host_view.k_scale_pages, k_scale_pages_);
            enqueue(host_view.v_scale_pages, v_scale_pages_);
        }
        std::uint64_t staged_pages = 0;
        for (const kv_stream::PageRun& run : runs_) { staged_pages += run.count; }
        stats_.staged_pages += staged_pages;
    }

    CUDA_CHECK(cudaEventRecord(stage_ready_, copy_stream_));
    last_copy_event_ = stage_ready_;
    if (!fence_compute) {
        prefetched_pages_.assign(shadow_row.begin(), shadow_row.begin() + prefix_pages);
        prefetch_ = PrefetchKey{layer, prefix_pages, host_view.k_pages.data, host_view.v_pages.data,
                                true};
    }
}

void PagedKvStream::wait_staged(cudaStream_t compute) {
    DeviceBinding bind(device_id_);
    CUDA_CHECK(cudaStreamWaitEvent(compute, stage_ready_, 0));
    if (last_copy_event_ == stage_ready_) { last_copy_event_ = nullptr; }
    ++stats_.staged_calls;
}

PagedKVBatchLayerView PagedKvStream::staging_view() const noexcept {
    return PagedKVBatchLayerView{
        .k_pages       = k_pages_,
        .v_pages       = v_pages_,
        .k_scale_pages = k_scale_pages_,
        .v_scale_pages = v_scale_pages_,
        .block_tables  = identity_table_,
        .head_dim      = head_dim_,
        .num_kv_heads  = kv_heads_,
        .storage       = storage_,
        .page_stride   = 1,
        .page_residue  = 0,
    };
}

void PagedKvStream::write_back(const PagedKVBatchLayerView& host_view,
                               std::span<const std::int32_t> shadow_row, std::uint32_t first_pos,
                               std::uint32_t tokens, cudaStream_t compute) {
    DeviceBinding bind(device_id_);
    prefetch_.valid = false;
    validate_host_view(host_view);
    const std::uint64_t end_pos64 = static_cast<std::uint64_t>(first_pos) + tokens;
    if (end_pos64 > static_cast<std::uint64_t>(logical_pages_) * kPagedKVPageSize) {
        throw std::invalid_argument("Paged KV stream write-back is past logical capacity");
    }
    if (tokens == 0) { return; }

    const std::uint32_t end_pos     = static_cast<std::uint32_t>(end_pos64);
    const std::uint32_t page_tokens = static_cast<std::uint32_t>(kPagedKVPageSize);
    const std::uint32_t first_page  = first_pos / page_tokens;
    const std::uint32_t last_page   = (end_pos - 1U) / page_tokens;
    if (last_page >= shadow_row.size()) {
        throw std::invalid_argument("Paged KV stream write-back is past the shadow row");
    }
    const std::int32_t host_pages = min_host_plane_pages(host_view, scaled_);
    if (host_pages < 0) {
        throw std::invalid_argument("Paged KV stream host plane page count is negative");
    }
    for (std::uint32_t lp = first_page; lp <= last_page; ++lp) {
        const std::int32_t pp = shadow_row[lp];
        if (pp < 0 || pp >= host_pages) {
            throw std::invalid_argument("Paged KV stream table names a page past the host plane");
        }
    }

    CUDA_CHECK(cudaEventRecord(attn_done_, compute));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, attn_done_, 0));

    std::uint32_t cur = first_pos;

    const auto copy_back_partial = [&](std::uint32_t logical_page, std::uint32_t token_offset,
                                       std::uint32_t count) {
        const std::int32_t pp = shadow_row[logical_page];
        const auto copy_plane = [&](const Tensor& host, const Tensor& stage) {
            auto* host_base               = static_cast<std::uint8_t*>(host.data);
            const auto* stage_base        = static_cast<const std::uint8_t*>(stage.data);
            const std::size_t token_bytes = static_cast<std::size_t>(stage.nb[1]);
            const std::size_t head_stride = static_cast<std::size_t>(stage.nb[2]);
            const std::size_t page_bytes  = static_cast<std::size_t>(stage.nb[3]);
            const std::size_t width_bytes = static_cast<std::size_t>(count) * token_bytes;
            const std::size_t heads       = static_cast<std::size_t>(stage.ne[2]);
            CUDA_CHECK(cudaMemcpy2DAsync(
                host_base + static_cast<std::size_t>(pp) * page_bytes +
                    static_cast<std::size_t>(token_offset) * token_bytes,
                head_stride,
                stage_base + static_cast<std::size_t>(logical_page) * page_bytes +
                    static_cast<std::size_t>(token_offset) * token_bytes,
                head_stride, width_bytes, heads, cudaMemcpyDeviceToHost, copy_stream_));
            stats_.writeback_bytes += static_cast<std::uint64_t>(width_bytes) * heads;
        };
        copy_plane(host_view.k_pages, k_pages_);
        copy_plane(host_view.v_pages, v_pages_);
        if (scaled_) {
            copy_plane(host_view.k_scale_pages, k_scale_pages_);
            copy_plane(host_view.v_scale_pages, v_scale_pages_);
        }
    };

    // 1. Head partial page.
    if (cur % page_tokens != 0) {
        const std::uint32_t logical_page = cur / page_tokens;
        const std::uint32_t token_offset = cur % page_tokens;
        const std::uint32_t count        = std::min(end_pos - cur, page_tokens - token_offset);
        copy_back_partial(logical_page, token_offset, count);
        cur += count;
    }
    // 2. Full pages, coalesced into runs.
    const std::uint32_t full_begin = cur / page_tokens;
    const std::uint32_t full_end   = end_pos / page_tokens;
    if (full_begin < full_end) {
        kv_stream::coalesce_page_runs(shadow_row, full_begin, full_end, runs_);
        const auto copy_plane = [&](const Tensor& host, const Tensor& stage) {
            auto* host_base              = static_cast<std::uint8_t*>(host.data);
            const auto* stage_base       = static_cast<const std::uint8_t*>(stage.data);
            const std::size_t page_bytes = static_cast<std::size_t>(stage.nb[3]);
            for (const kv_stream::PageRun& run : runs_) {
                const std::size_t bytes = static_cast<std::size_t>(run.count) * page_bytes;
                CUDA_CHECK(cudaMemcpyAsync(
                    host_base + static_cast<std::size_t>(run.physical_begin) * page_bytes,
                    stage_base + static_cast<std::size_t>(run.logical_begin) * page_bytes, bytes,
                    cudaMemcpyDeviceToHost, copy_stream_));
                stats_.writeback_bytes += bytes;
            }
        };
        copy_plane(host_view.k_pages, k_pages_);
        copy_plane(host_view.v_pages, v_pages_);
        if (scaled_) {
            copy_plane(host_view.k_scale_pages, k_scale_pages_);
            copy_plane(host_view.v_scale_pages, v_scale_pages_);
        }
        cur = full_end * page_tokens;
    }
    // 3. Tail partial page.
    if (cur < end_pos) {
        copy_back_partial(cur / page_tokens, 0, end_pos - cur);
    }

    CUDA_CHECK(cudaEventRecord(writeback_done_, copy_stream_));
    last_copy_event_ = writeback_done_;
    stats_.writeback_tokens += tokens;
}

void PagedKvStream::sync_writebacks(cudaStream_t compute) {
    prefetch_.valid = false;
    if (last_copy_event_ != nullptr) {
        DeviceBinding bind(device_id_);
        CUDA_CHECK(cudaStreamWaitEvent(compute, last_copy_event_, 0));
        last_copy_event_ = nullptr;
    }
}

void PagedKvStream::record_direct_call() noexcept {
    prefetch_.valid = false;
    ++stats_.direct_calls;
}

void PagedKvStream::record_append_only_call() noexcept {
    prefetch_.valid = false;
    ++stats_.append_only_calls;
}

} // namespace ninfer::models::qwen3_5::execution