#pragma once

// Per-rank staging buffer of the host-backed (streamed) paged KV cache: the KV planes live in
// pinned host memory (--kv-stream), and a wide (prompt) attention call stages the prefix it reads
// into this small device buffer before the attention kernel runs. The Program never learns about
// streaming: narrow route-0 and route-2 calls read the host planes directly, while this class
// stages, fences, and writes back the wide (prompt) calls' tokens. Results stay byte-identical
// to the resident cache.

#include "core/kv_stream/pinned_plane_pool.h"
#include "core/paged_kv_storage.h"
#include "core/paged_kv_view.h"
#include "core/tensor.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::qwen3_5::execution {

// Bytes the staging buffer of one rank needs: planes of `logical_page_capacity` pages of one
// layer (K, V, and their scales when the storage scales), plus an identity page table and a zero
// row. Throws std::invalid_argument on a bad geometry.
[[nodiscard]] std::size_t paged_kv_stream_staging_bytes(KvCacheStorage storage,
                                                        std::int32_t head_dim,
                                                        std::int32_t kv_heads,
                                                        std::uint32_t logical_page_capacity);

// Lifetime counters of one rank's stream, for the status line.
struct PagedKvStreamStats {
    std::uint64_t staged_calls      = 0;
    std::uint64_t direct_calls      = 0;
    std::uint64_t append_only_calls = 0;
    std::uint64_t prefetch_hits     = 0;
    std::uint64_t staged_pages      = 0;
    std::uint64_t staged_bytes      = 0;
    std::uint64_t writeback_bytes   = 0;
    std::uint64_t writeback_tokens  = 0;
};

// One rank's staging buffer. Non-copyable, non-movable. All methods bind `device_id_` themselves.
class PagedKvStream {
public:
    PagedKvStream(int device_id, KvCacheStorage storage, std::int32_t head_dim,
                  std::int32_t kv_heads, std::uint32_t logical_page_capacity);
    ~PagedKvStream() noexcept;

    PagedKvStream(const PagedKvStream&)            = delete;
    PagedKvStream& operator=(const PagedKvStream&) = delete;
    PagedKvStream(PagedKvStream&&)                 = delete;
    PagedKvStream& operator=(PagedKvStream&&)      = delete;

    // Orders the producer stream's work before subsequent staging copies and invalidates prefetch.
    void fence_producer(cudaStream_t producer);
    // Copies pages [0, prefix_pages) of layer `layer`'s host planes into the staging buffer on the
    // copy stream. `shadow_row[logical_page]` is that page's physical page id. With
    // `fence_compute` true, waits for `compute`'s prior work first; with it false, relies on the
    // copy stream already being ordered behind the previous layer's write-back (a prefetch) and
    // records the prefetch key.
    void stage_prefix(std::uint32_t layer, const PagedKVBatchLayerView& host_view,
                      std::span<const std::int32_t> shadow_row, std::uint32_t first_pos,
                      std::uint32_t tokens, cudaStream_t compute, bool fence_compute = true);
    // Makes `compute` wait for the staged prefix.
    void wait_staged(cudaStream_t compute);
    // The batched view of the staging planes (identity table; whole pages, stride 1).
    [[nodiscard]] PagedKVBatchLayerView staging_view() const noexcept;
    // A zero-filled one-entry table row for kernels that need a table on the staging view.
    [[nodiscard]] const Tensor& zero_table_row() const noexcept { return zero_row_; }
    // Copies the tokens [first_pos, first_pos + tokens) written into staging back to the host
    // planes, on the copy stream; the caller joins with sync_writebacks before the host planes are
    // read elsewhere.
    void write_back(const PagedKVBatchLayerView& host_view, std::span<const std::int32_t> shadow_row,
                    std::uint32_t first_pos, std::uint32_t tokens, cudaStream_t compute);
    // Makes `compute` wait for the latest outstanding copy-stream event (write-back or prefetch).
    void sync_writebacks(cudaStream_t compute);

    // Records a call that read (or appended to) the host planes directly; invalidates any prefetch.
    void record_direct_call() noexcept;
    void record_append_only_call() noexcept;

    [[nodiscard]] const PagedKvStreamStats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::size_t staging_bytes() const noexcept { return staging_bytes_; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }

private:
    void release() noexcept;
    // Checks a host view against this stream's geometry; throws std::invalid_argument.
    void validate_host_view(const PagedKVBatchLayerView& host_view) const;

    int            device_id_     = -1;
    KvCacheStorage storage_       = KvCacheStorage::BFloat16;
    std::int32_t   head_dim_      = 0;
    std::int32_t   kv_heads_      = 0;
    std::uint32_t  logical_pages_ = 0;
    bool           scaled_        = false;

    std::size_t staging_bytes_ = 0;
    void*       backing_       = nullptr;

    Tensor k_pages_;
    Tensor v_pages_;
    Tensor k_scale_pages_;
    Tensor v_scale_pages_;
    Tensor identity_table_;
    Tensor zero_row_;

    cudaStream_t copy_stream_     = nullptr;
    cudaEvent_t  stage_ready_     = nullptr;
    cudaEvent_t  attn_done_       = nullptr;
    cudaEvent_t  writeback_done_  = nullptr;
    // Non-owning alias to the most recent event recorded on `copy_stream_` (`stage_ready_` or
    // `writeback_done_`), cleared once `compute` has waited on it.
    cudaEvent_t  last_copy_event_ = nullptr;

    // The next layer's prefetch, keyed by layer, prefix length, host plane pointers, and the
    // copied prefix's physical page ids (`prefetched_pages_`).
    struct PrefetchKey {
        std::uint32_t layer        = 0;
        std::uint32_t prefix_pages = 0;
        const void*   k_pages_data = nullptr;
        const void*   v_pages_data = nullptr;
        bool          valid        = false;
    };
    PrefetchKey prefetch_;

    PagedKvStreamStats              stats_;
    std::vector<kv_stream::PageRun> runs_;
    std::vector<std::int32_t>       prefetched_pages_;
};

} // namespace ninfer::models::qwen3_5::execution