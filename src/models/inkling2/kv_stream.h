#pragma once

// Adaptive KV: the history of Inkling 2's full-attention visits in pinned host memory, behind a
// device ring of each visit's newest positions.
//
// A full visit's quantized planes are a device ring of `slots` positions (position p in slot
// p % slots). The history divides into blocks of kBlock positions; once a block's last position is
// committed it is copied to the host (flush), where its bytes are laid out as a staging slot holds
// them: K codes, K scales, V codes, V scales, each [heads][kBlock] rows. A pass that needs positions
// the ring no longer holds reads them from the host: a full visit's cold blocks, oldest first, go
// through a ring of device staging slots that a copy stream fills ahead of the attention, across the
// visits of the pass (prefetch). The attention runs a block's part of its keys from its staging slot
// and merges the parts (kernels.h), so every key counts whatever memory holds it and nothing is
// approximated or dropped.
//
// Nothing is streamed while the context fits in the ring. One sequence.

#include "core/device.h"
#include "core/device_buffer.h"
#include "core/pinned_memory.h"
#include "models/inkling2/kv_format.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace ninfer::models::inkling2 {

struct KvStreamOptions {
    std::uint32_t resident = 0; // positions each full visit's device ring holds; 0: Adaptive KV is off
    std::uint64_t staging_bytes = 0; // the staging slots; 0: 16 of them
    std::uint32_t draft_window  = 0; // positions the drafter's full layers see (0: every one)
};

// A visit's four planes: base pointers of the device ring and the rows' bytes.
struct KvStreamPlanes {
    std::array<std::uint8_t*, 4> ring{}; // K codes, K scales, V codes, V scales
};

struct KvStreamStats {
    std::uint64_t streamed_bytes = 0, flushed_bytes = 0, reloaded_bytes = 0, host_bytes = 0;
    std::uint64_t cold_passes = 0, passes = 0;
};

class KvStream {
public:
    static constexpr int kBlock = 4096;

    // Positions the ring of a full visit holds for `resident` asked (a multiple of kBlock, at least
    // kMinimumSlots, at most the capacity's blocks).
    static constexpr int kMinimumSlots = 3 * kBlock;
    static int ring_slots(std::uint32_t resident, int capacity);

    KvStream(const DeviceContext& device, const KvFormat& format, int kv_heads, int visits,
             int slots, int capacity, int near_extent, std::uint64_t staging_bytes);
    ~KvStream();
    KvStream(const KvStream&)            = delete;
    KvStream& operator=(const KvStream&) = delete;

    void bind(int visit, const KvStreamPlanes& planes) { planes_.at(std::size_t(visit)) = planes; }

    // Starts a pass that runs rows [position, end): flushes the committed blocks, brings back what
    // the pass needs from the ring, and starts the pass's copies. Returns its cold blocks: each full
    // visit's keys [0, blocks * kBlock) come through acquire().
    int prepare(std::uint32_t position, std::uint32_t end, cudaStream_t stream);
    [[nodiscard]] int cold_blocks() const noexcept { return cold_; }

    // Cold block `block` of full visit `visit`, in staging memory once `stream` runs on; its views
    // address a position as the ring's do with ring 0. release() after the last launch that reads it.
    void acquire(int visit, int block, KvPlaneView& k, KvPlaneView& v, cudaStream_t stream);
    void release(int visit, int block, cudaStream_t stream);

    [[nodiscard]] int slots() const noexcept { return slots_; }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept { return staging_.bytes; }
    [[nodiscard]] const KvStreamStats& stats() const noexcept { return stats_; }

    // A sequence image's rows of plane `plane` (0..3) of `visit` and head `head`, positions
    // [begin, end) inside one block: a host address when the host holds them, else null (the ring
    // does, at ring_row()). sync() first.
    [[nodiscard]] std::uint8_t* host_row(int visit, int plane, int head, std::uint32_t position);
    [[nodiscard]] std::uint8_t* ring_row(int visit, int plane, int head, std::uint32_t position) const;
    [[nodiscard]] std::uint32_t flushed_end() const noexcept { return std::uint32_t(flushed_) * kBlock; }
    [[nodiscard]] std::size_t row_bytes(int plane) const { return row_[std::size_t(plane)]; }
    // After an image's rows [0, position) went to the host blocks: the ring's part of them.
    void adopt(std::uint32_t position, cudaStream_t stream);
    void reserve(std::uint32_t position); // host blocks for rows [0, position)

private:
    void flush(std::uint32_t position, cudaStream_t stream);
    void load(std::uint32_t begin, std::uint32_t end, cudaStream_t stream);
    void copy_blocks(std::uint32_t begin, std::uint32_t end, bool to_host, cudaStream_t stream);
    void stage(std::size_t item);
    std::uint8_t* host_block(int block, int visit);

    const DeviceContext& device_;
    KvFormat format_;
    int heads_ = 0, visits_ = 0, slots_ = 0, capacity_ = 0, near_ = 0;
    std::array<std::size_t, 4> row_{}, offset_{}; // a row's bytes; a plane's offset in a block
    std::size_t block_bytes_ = 0;
    std::vector<KvStreamPlanes> planes_;
    std::vector<std::unique_ptr<PinnedHostBuffer>> host_; // a block of every visit each
    DeviceBuffer staging_;
    cudaStream_t copies_ = nullptr;
    struct Slot {
        cudaEvent_t ready = nullptr, done = nullptr;
    };
    std::vector<Slot> staging_slots_;
    cudaEvent_t flushed_event_ = nullptr;
    bool flush_pending_        = false;

    int flushed_ = 0;           // blocks the host holds of the current history
    std::uint32_t ring_hi_ = 0; // the ring holds [ring_hi_ - slots, ...)
    int cold_ = 0;
    std::size_t staged_ = 0, items_ = 0;
    KvStreamStats stats_;
};

} // namespace ninfer::models::inkling2
