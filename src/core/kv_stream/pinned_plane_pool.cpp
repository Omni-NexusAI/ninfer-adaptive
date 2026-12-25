#include "core/kv_stream/pinned_plane_pool.h"

#include "core/device.h"
#include "core/device_launch.h"
#include "core/device_wait.h"
#include "core/host_memory.h"

#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer::kv_stream {
namespace {

constexpr std::size_t kMinAlignment = 256;

[[noreturn]] void throw_pin_failed(std::size_t chunk_bytes, cudaError_t err, cudaError_t pending) {
    // Same reasoning as arena.cu's PinnedHostBuffer: report the size and the free VRAM, because on
    // Windows/WDDM a pin is charged against the card and `cudaErrorMemoryAllocation` reads as a
    // VRAM shortfall when it is often a pinned-RAM one (and the reverse also happens).
    std::size_t free_device = 0, total_device = 0;
    const cudaError_t info = cudaMemGetInfo(&free_device, &total_device);
    std::string prefix     = "cudaHostAlloc failed to pin " +
                             std::to_string((chunk_bytes + (1ULL << 20) - 1) >> 20) +
                             " MiB of host memory for the KV plane pool";
    if (info == cudaSuccess) {
        prefix += " (device has " + std::to_string(free_device >> 20) + " MiB of " +
                  std::to_string(total_device >> 20) +
                  " MiB free; on Windows a pinned host allocation is mapped into the GPU address "
                  "space and competes with it)";
    } else {
        prefix += " (system RAM, pinned)";
    }
    if (pending != cudaSuccess) {
        prefix += ", after an unretrieved earlier error (";
        prefix += cudaGetErrorName(pending);
        prefix += ")";
    }
    throw std::runtime_error(prefix + ": " + cudaGetErrorString(err));
}

} // namespace

PinnedPlanePool::PinnedPlanePool(std::span<const PinnedPlaneRequest> planes,
                                 std::size_t max_chunk_bytes,
                                 std::span<const int> verify_device_ids) {
    if (max_chunk_bytes == 0) { throw std::invalid_argument("pinned chunk size must be nonzero"); }
    if (planes.empty()) { return; }
    planes_.reserve(planes.size());

    // Every plane's chunk and in-chunk offset from one walk of the greedy packing rules: pack
    // consecutive planes into chunks of at most max_chunk_bytes; a plane whose aligned bytes fill
    // or exceed a chunk opens a single-plane chunk of its own. Offsets are recorded here so the
    // span binding below needs no second walk.
    struct PlannedPlane {
        std::size_t chunk  = 0;
        std::size_t offset = 0;
    };
    std::vector<PlannedPlane> placement(planes.size());
    std::vector<std::size_t> chunk_bytes;
    std::size_t cursor = 0;

    for (std::size_t i = 0; i < planes.size(); ++i) {
        const PinnedPlaneRequest& req = planes[i];
        std::size_t align = req.alignment < kMinAlignment ? kMinAlignment : req.alignment;
        if (align & (align - 1)) {
            throw std::invalid_argument("pinned plane alignment must be a power of two");
        }
        if (req.bytes != 0 && req.bytes > std::numeric_limits<std::size_t>::max() - align) {
            throw std::overflow_error("pinned plane size overflows its aligned extent");
        }
        const std::size_t aligned_bytes =
            req.bytes == 0 ? 0 : (req.bytes + (align - 1)) & ~(align - 1);
        // A 0-byte plane consumes no chunk at all: keep it out of every placement walk so neither
        // cudaHostGetDevicePointer(nullptr) nor a chunk of 0 bytes is ever produced.
        if (req.bytes == 0) {
            planes_.push_back(DeviceSpan{nullptr, 0});
            continue;
        }
        planes_.push_back(DeviceSpan{nullptr, req.bytes});

        // The extent the plane would occupy if it joined an open chunk: its alignment-padded
        // offset plus the aligned bytes. Every comparison below subtracts first, so a huge cursor
        // near SIZE_MAX overflows nothing.
        bool fits = false;
        std::size_t offset = 0;
        if (!chunk_bytes.empty() && aligned_bytes <= max_chunk_bytes && cursor <= max_chunk_bytes) {
            const std::size_t max_offset = max_chunk_bytes - aligned_bytes;
            if (cursor <= max_offset) {
                const std::size_t mask = align - 1;
                if (cursor <= std::numeric_limits<std::size_t>::max() - mask) {
                    offset = (cursor + mask) & ~mask;
                    fits = (offset <= max_offset);
                }
            }
        }
        if (!fits) {
            chunk_bytes.push_back(aligned_bytes);
            placement[i] = PlannedPlane{chunk_bytes.size() - 1, 0};
            cursor = aligned_bytes;
            continue;
        }
        placement[i] = PlannedPlane{chunk_bytes.size() - 1, offset};
        cursor = offset + aligned_bytes;
        chunk_bytes.back() = cursor;
    }

    // Total pinned bytes are the chunks' sizes, padding included. Most chunks are bounded by
    // max_chunk_bytes, but a plane larger than max_chunk_bytes opened its own oversized chunk,
    // so check the sum for overflow.
    for (const std::size_t bytes : chunk_bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - total_bytes_) {
            throw std::overflow_error("pinned plane pool total size overflows size_t");
        }
        total_bytes_ += bytes;
    }
    if (chunk_bytes.empty()) { return; }

    // Refuse early when the host plainly cannot supply the bytes, before a single pin risks the
    // WDDM segment's state.
    if (const auto available = available_host_memory_bytes();
        available.has_value() && *available < total_bytes_) {
        throw std::runtime_error("KV plane pool needs " + std::to_string(total_bytes_ >> 20) +
                                 " MiB of pinned host memory but the system reports " +
                                 std::to_string(*available >> 20) + " MiB available");
    }

    // Pin each chunk. Clear any pending error first so a failure below cannot wear an earlier
    // call's error; report it if pins succeed anyway. Never retry: a failed cudaHostAlloc leaves
    // the WDDM host allocator poisoned for the process.
    const cudaError_t pending = cudaGetLastError();
    for (std::size_t c = 0; c < chunk_bytes.size(); ++c) {
        Chunk owned{};
        owned.bytes = chunk_bytes[c];
        const cudaError_t err = owned.bytes == 0
                                    ? cudaSuccess
                                    : cudaHostAlloc(&owned.ptr, owned.bytes,
                                                    cudaHostAllocPortable | cudaHostAllocMapped);
        if (err != cudaSuccess) {
            chunks_.push_back(owned);
            free_chunks();
            throw_pin_failed(owned.bytes, err, pending);
        }
        chunks_.push_back(owned);
    }
    if (pending != cudaSuccess) {
        std::fprintf(stderr,
                     "ninfer: KV plane pool pinned %zu bytes successfully, but cleared an "
                     "unretrieved earlier CUDA error: %s: %s\n",
                     total_bytes_, cudaGetErrorName(pending), cudaGetErrorString(pending));
    }

    // UVA verification: the chunk's device address must equal its host address, so a copy issued
    // with either address works from every verified device. Each device is bound while it checks.
    auto verify_chunk = [&](std::size_t c, int device) {
        const Chunk& chunk = chunks_[c];
        DeviceBinding binding(device);
        void* dev_ptr = nullptr;
        const cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, chunk.ptr, 0);
        if (err != cudaSuccess) {
            free_chunks();
            throw std::runtime_error("cudaHostGetDevicePointer failed for KV plane chunk " +
                                     std::to_string(c) + " on device " + std::to_string(device) +
                                     ": " + cudaGetErrorString(err));
        }
        if (dev_ptr != chunk.ptr) {
            free_chunks();
            throw std::runtime_error(
                "KV plane pool chunk " + std::to_string(c) + " is not UVA-equal on device " +
                std::to_string(device) + " (host " +
                std::to_string(reinterpret_cast<std::uintptr_t>(chunk.ptr)) + ", device " +
                std::to_string(reinterpret_cast<std::uintptr_t>(dev_ptr)) + ")");
        }
    };
    try {
        for (std::size_t c = 0; c < chunks_.size(); ++c) {
            if (verify_device_ids.empty()) {
                // cudaGetDevice cannot fail in practice, but its error must not escape before the
                // chunks are freed: check explicitly.
                int current = 0;
                const cudaError_t device_err = cudaGetDevice(&current);
                if (device_err != cudaSuccess) {
                    free_chunks();
                    throw std::runtime_error(
                        std::string("cudaGetDevice failed while verifying KV plane chunks: ") +
                        cudaGetErrorString(device_err));
                }
                verify_chunk(c, current);
            } else {
                for (const int device : verify_device_ids) { verify_chunk(c, device); }
            }
        }
    } catch (...) {
        free_chunks();
        throw;
    }

    // Zero every chunk -- also commits the mapped pages cleanly before first use -- and bind the
    // recorded placements into the plane spans.
    for (const Chunk& chunk : chunks_) { std::memset(chunk.ptr, 0, chunk.bytes); }
    for (std::size_t i = 0; i < planes_.size(); ++i) {
        if (planes_[i].bytes == 0) { continue; }
        planes_[i].data =
            static_cast<std::uint8_t*>(chunks_[placement[i].chunk].ptr) + placement[i].offset;
    }
}

PinnedPlanePool::~PinnedPlanePool() { free_chunks(); }

PinnedPlanePool::PinnedPlanePool(PinnedPlanePool&& other) noexcept
    : chunks_(std::move(other.chunks_)), planes_(std::move(other.planes_)),
      total_bytes_(other.total_bytes_) {
    other.total_bytes_ = 0;
}

PinnedPlanePool& PinnedPlanePool::operator=(PinnedPlanePool&& other) noexcept {
    if (this != &other) {
        free_chunks();
        chunks_        = std::move(other.chunks_);
        planes_        = std::move(other.planes_);
        total_bytes_   = other.total_bytes_;
        other.total_bytes_ = 0;
    }
    return *this;
}

void PinnedPlanePool::free_chunks() noexcept {
    for (Chunk& chunk : chunks_) {
        if (chunk.ptr != nullptr) {
            const cudaError_t err = ninfer::free_host_memory(chunk.ptr);
            if (err != cudaSuccess) {
                // Destructors never throw; a leaked pin is worth a line on stderr.
                std::fprintf(stderr,
                             "ninfer: KV plane pool failed to free %zu MiB of pinned host memory: %s\n",
                             chunk.bytes >> 20, cudaGetErrorString(err));
            }
            chunk.ptr = nullptr;
        }
    }
    chunks_.clear();
}

DeviceSpan PinnedPlanePool::plane_span(std::size_t index) const {
    if (index >= planes_.size()) { throw std::out_of_range("pinned plane index out of range"); }
    return planes_[index];
}

void coalesce_page_runs(std::span<const std::int32_t> table, std::uint32_t logical_begin,
                        std::uint32_t logical_end, std::vector<PageRun>& out) {
    out.clear();
    if (logical_begin > logical_end || logical_end > table.size()) {
        throw std::invalid_argument("page-run range is malformed");
    }
    std::uint32_t i = logical_begin;
    while (i < logical_end) {
        const std::int32_t physical = table[i];
        if (physical < 0) { throw std::invalid_argument("page table holds a negative page id"); }
        std::uint32_t count = 1;
        while (i + count < logical_end &&
               static_cast<std::int64_t>(table[i + count]) ==
                   static_cast<std::int64_t>(physical) + count) {
            ++count;
        }
        out.push_back(PageRun{i, physical, count});
        i += count;
    }
}

} // namespace ninfer::kv_stream