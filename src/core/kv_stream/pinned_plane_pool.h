#pragma once

// Pinned-host planes for streaming KV: one pool owns every host plane a paged KV pool lends its
// pages from, allocated as a few large cudaHostAlloc chunks and carved into per-plane spans.
//
// Why a pool of chunks and not one allocation per plane: E1 measured 2,191 ms for the first 200 MiB
// pin on a cold device and 56 ms once the driver's host allocator is warm, so many small pins pay
// the cold-start penalty repeatedly while a few large ones pay it once. Greedy sequential packing
// keeps consecutive planes inside one chunk whenever they fit, which also keeps each chunk's
// UVA-verified device address usable for plain cudaMemcpy without pitch.
//
// The chunks are pinned with cudaHostAllocPortable | cudaHostAllocMapped (the E1 winner: 6,200 MiB
// pinned on both devices with 0 UVA mismatches, where VirtualAlloc + cudaHostRegister mismatched
// 62 addresses). Portable makes the memory count as pinned in every device's context, so a copy
// out of these planes is a fast copy from any rank without stream capture gymnastics.

#include "core/arena.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::kv_stream {

// The largest single cudaHostAlloc call a pool makes by default: comfortably under the largest
// single-plane request a realistic page pool has (rk4v4 K plane at 200K depth is ~50 MiB), large
// enough to amortise the cold-pin cost measured in E1.
inline constexpr std::size_t kDefaultMaxPinnedChunkBytes = 230ULL << 20;

// One plane to pin: its byte size and the alignment its first byte must honour. A request of 0
// bytes is legal and yields an empty span (a plane some layer does not use).
struct PinnedPlaneRequest {
    std::size_t bytes     = 0;
    std::size_t alignment = 256;
};

// Owns pinned-host chunks and the per-plane spans carved from them. Non-copyable; movable.
class PinnedPlanePool {
public:
    // Packs `planes` into chunks of at most `max_chunk_bytes` (a plane larger than a chunk gets a
    // single-plane chunk of its own), pins each chunk with cudaHostAlloc(Portable | Mapped),
    // zeroes it, and records one DeviceSpan per plane. When `verify_device_ids` is non-empty each
    // chunk's UVA device address is checked equal to its host address on each of those devices;
    // otherwise only the current device is checked.
    //
    // Throws std::invalid_argument on a bad alignment, std::runtime_error when the host memory
    // pre-check fails, when a pin fails, or on a UVA mismatch. A failed constructor frees every
    // chunk it allocated before throwing; cudaHostAlloc is never retried (WDDM pin poisoning).
    explicit PinnedPlanePool(std::span<const PinnedPlaneRequest> planes,
                    std::size_t max_chunk_bytes = kDefaultMaxPinnedChunkBytes,
                    std::span<const int> verify_device_ids = {});
    ~PinnedPlanePool();

    PinnedPlanePool(const PinnedPlanePool&)            = delete;
    PinnedPlanePool& operator=(const PinnedPlanePool&) = delete;
    PinnedPlanePool(PinnedPlanePool&& other) noexcept;
    PinnedPlanePool& operator=(PinnedPlanePool&& other) noexcept;

    [[nodiscard]] std::size_t plane_count() const noexcept { return planes_.size(); }
    // Bounds-checked; a 0-byte plane yields DeviceSpan{nullptr, 0}.
    [[nodiscard]] DeviceSpan plane_span(std::size_t index) const;
    [[nodiscard]] std::span<const DeviceSpan> plane_spans() const noexcept { return planes_; }
    [[nodiscard]] std::size_t chunk_count() const noexcept { return chunks_.size(); }
    // Total bytes across the packed planes, including alignment padding between them.
    [[nodiscard]] std::size_t total_bytes() const noexcept { return total_bytes_; }

private:
    struct Chunk {
        void*       ptr  = nullptr;
        std::size_t bytes = 0;
    };

    void free_chunks() noexcept;

    std::vector<Chunk> chunks_;
    std::vector<DeviceSpan> planes_;
    std::size_t total_bytes_ = 0;
};

// One maximal stretch of logically consecutive pages whose physical page ids are consecutive:
// table[logical_begin + i] == physical_begin + i for i in [0, count). Copying a run is one
// cudaMemcpy of count * page_stride bytes instead of one call per page.
struct PageRun {
    std::uint32_t logical_begin  = 0;
    std::int32_t physical_begin = 0;
    std::uint32_t count         = 0;
};

// Fills `out` (clearing it first) with the runs covering table[logical_begin, logical_end).
// A run breaks wherever the next table entry is not previous + 1. Negative physical ids and a
// malformed range throw std::invalid_argument. Reusable across calls: `out` is only cleared.
void coalesce_page_runs(std::span<const std::int32_t> table, std::uint32_t logical_begin,
                        std::uint32_t logical_end, std::vector<PageRun>& out);

} // namespace ninfer::kv_stream