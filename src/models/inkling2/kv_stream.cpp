#include "models/inkling2/kv_stream.h"

#include "core/device_wait.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninfer::models::inkling2 {
namespace {

std::array<std::size_t, 4> plane_rows(const KvFormat& f) {
    return {std::size_t(kv_code_bytes(f.key.coding)), std::size_t(kv_scale_bytes(f.key.coding)),
            std::size_t(kv_code_bytes(f.value.coding)), std::size_t(kv_scale_bytes(f.value.coding))};
}

constexpr std::size_t kAlign = 256;
std::size_t round_up(std::size_t v, std::size_t to) { return (v + to - 1) / to * to; }

} // namespace

int KvStream::ring_slots(std::uint32_t resident, int capacity) {
    const int whole  = int(round_up(std::size_t(capacity), kBlock));
    const int wanted = int(std::min<std::size_t>(round_up(resident, kBlock), std::size_t(whole)));
    return std::clamp(wanted, std::min(kMinimumSlots, whole), whole);
}

KvStream::KvStream(const DeviceContext& device, const KvFormat& format, int kv_heads, int visits,
                   int slots, int capacity, int near_extent, std::uint64_t staging_bytes)
    : device_(device), format_(format), heads_(kv_heads), visits_(visits), slots_(slots),
      capacity_(capacity), near_(near_extent), row_(plane_rows(format)) {
    if (!format.staged()) {
        throw std::invalid_argument("Adaptive KV streams a quantized cache of --kv-dtype int8, rk8v4 "
                                    "or rk4v4");
    }
    for (std::size_t i = 0; i < 4; ++i) {
        offset_[i] = block_bytes_;
        block_bytes_ += round_up(row_[i] * std::size_t(heads_) * kBlock, kAlign);
    }
    planes_.resize(std::size_t(visits_));
    host_.resize((std::size_t(capacity_) + kBlock - 1) / kBlock);
    std::size_t count = staging_bytes != 0 ? std::size_t(staging_bytes / block_bytes_) : 16;
    count             = std::clamp<std::size_t>(count, 2, 64);
    staging_          = DeviceBuffer(count * block_bytes_);
    staging_slots_.resize(count);
    CUDA_CHECK(cudaStreamCreateWithFlags(&copies_, cudaStreamNonBlocking));
    for (Slot& s : staging_slots_) {
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventCreateWithFlags(&flushed_event_, cudaEventDisableTiming));
}

KvStream::~KvStream() {
    if (copies_ != nullptr) {
        ninfer::wait_for_stream(copies_);
        cudaStreamDestroy(copies_);
    }
    for (Slot& s : staging_slots_) {
        if (s.ready != nullptr) { cudaEventDestroy(s.ready); }
        if (s.done != nullptr) { cudaEventDestroy(s.done); }
    }
    if (flushed_event_ != nullptr) { cudaEventDestroy(flushed_event_); }
}

std::uint8_t* KvStream::host_block(int block, int visit) {
    auto& buffer = host_.at(std::size_t(block));
    if (!buffer) {
        buffer = std::make_unique<PinnedHostBuffer>(block_bytes_ * std::size_t(visits_));
        stats_.host_bytes += buffer->size();
    }
    return static_cast<std::uint8_t*>(buffer->data()) + std::size_t(visit) * block_bytes_;
}

std::uint8_t* KvStream::ring_row(int visit, int plane, int head, std::uint32_t position) const {
    const std::size_t row = row_[std::size_t(plane)];
    return planes_[std::size_t(visit)].ring[std::size_t(plane)] +
           (std::size_t(head) * std::size_t(slots_) + position % std::uint32_t(slots_)) * row;
}

std::uint8_t* KvStream::host_row(int visit, int plane, int head, std::uint32_t position) {
    const std::size_t row = row_[std::size_t(plane)];
    return host_block(int(position / kBlock), visit) + offset_[std::size_t(plane)] +
           (std::size_t(head) * kBlock + position % kBlock) * row;
}

// Copies positions [begin, end) between the ring and the host blocks, whole planes of every visit.
// A block's positions are consecutive slots of the ring (kBlock divides its slots).
void KvStream::copy_blocks(std::uint32_t begin, std::uint32_t end, bool to_host,
                           cudaStream_t stream) {
    for (std::uint32_t at = begin; at < end;) {
        const std::uint32_t stop = std::min(end, (at / kBlock + 1) * kBlock);
        for (int v = 0; v < visits_; ++v) {
            for (int p = 0; p < 4; ++p) {
                const std::size_t row = row_[std::size_t(p)];
                std::uint8_t* host    = host_row(v, p, 0, at);
                std::uint8_t* ring    = ring_row(v, p, 0, at);
                const std::size_t host_pitch = kBlock * row, ring_pitch = std::size_t(slots_) * row;
                const std::size_t width = (stop - at) * row;
                CUDA_CHECK(to_host
                               ? cudaMemcpy2DAsync(host, host_pitch, ring, ring_pitch, width,
                                                   std::size_t(heads_), cudaMemcpyDeviceToHost, stream)
                               : cudaMemcpy2DAsync(ring, ring_pitch, host, host_pitch, width,
                                                   std::size_t(heads_), cudaMemcpyHostToDevice,
                                                   stream));
                (to_host ? stats_.flushed_bytes : stats_.reloaded_bytes) += width * std::size_t(heads_);
            }
        }
        at = stop;
    }
}

void KvStream::flush(std::uint32_t position, cudaStream_t stream) {
    const int committed = int(position / kBlock);
    flushed_            = std::min(flushed_, committed);
    if (flushed_ == committed) { return; }
    copy_blocks(std::uint32_t(flushed_) * kBlock, std::uint32_t(committed) * kBlock, true, stream);
    flushed_ = committed;
    CUDA_CHECK(cudaEventRecord(flushed_event_, stream));
    flush_pending_ = true;
}

void KvStream::reserve(std::uint32_t position) {
    for (std::uint32_t at = 0; at < position; at += kBlock) { (void)host_block(int(at / kBlock), 0); }
}

void KvStream::adopt(std::uint32_t position, cudaStream_t stream) {
    flushed_            = int(position / kBlock);
    const std::uint32_t need = position > std::uint32_t(near_) ? position - std::uint32_t(near_) : 0;
    const std::uint32_t from = need / kBlock * kBlock;
    copy_blocks(from, position, false, stream);
    ring_hi_ = std::max(position, from + std::uint32_t(slots_));
    if (from == 0) { ring_hi_ = position; }
}

int KvStream::prepare(std::uint32_t position, std::uint32_t end, cudaStream_t stream) {
    if (position == 0) {
        ring_hi_ = 0;
        flushed_ = 0;
    }
    // A ring kept from a longer history may no longer hold the rows before an earlier position: the
    // keys a pass reads from it, the last `near_` ones, come back from the host.
    const auto ring_from = [&] {
        return ring_hi_ > std::uint32_t(slots_) ? ring_hi_ - std::uint32_t(slots_) : 0u;
    };
    const auto cold_of = [&](std::uint32_t from) { return int((from + kBlock - 1) / kBlock); };
    const std::uint32_t need = position > std::uint32_t(near_) ? position - std::uint32_t(near_) : 0;
    {
        const std::uint32_t hi   = std::max(ring_hi_, end);
        const std::uint32_t from = hi > std::uint32_t(slots_) ? hi - std::uint32_t(slots_) : 0u;
        if (std::uint32_t(cold_of(from)) * kBlock > need) {
            const std::uint32_t begin = need / kBlock * kBlock;
            const std::uint32_t held  = std::min(position, std::max(ring_from(), begin));
            if (begin < held) {
                CUDA_CHECK(ninfer::wait_for_stream(stream)); // the host rows a flush still writes
                copy_blocks(begin, held, false, stream);
            }
            ring_hi_ = begin + std::uint32_t(slots_);
        }
    }
    flush(position, stream);
    if (end > ring_hi_) { ring_hi_ = end; }
    if (position == 0 && end <= std::uint32_t(slots_)) { ring_hi_ = end; }
    cold_ = cold_of(ring_from());
    if (cold_ > flushed_) { throw std::logic_error("Adaptive KV: cold blocks the host does not hold"); }
    ++stats_.passes;
    items_  = std::size_t(cold_) * std::size_t(visits_);
    staged_ = 0;
    if (cold_ > 0) {
        ++stats_.cold_passes;
        if (flush_pending_) {
            CUDA_CHECK(cudaStreamWaitEvent(copies_, flushed_event_, 0));
            flush_pending_ = false;
        }
        while (staged_ < std::min(items_, staging_slots_.size())) { stage(staged_++); }
    }
    return cold_;
}

void KvStream::stage(std::size_t item) {
    const std::size_t s = item % staging_slots_.size();
    const int visit     = int(item / std::size_t(cold_));
    const int block     = int(item % std::size_t(cold_));
    Slot& slot          = staging_slots_[s];
    CUDA_CHECK(cudaStreamWaitEvent(copies_, slot.done, 0));
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(staging_.p) + s * block_bytes_,
                               host_block(block, visit), block_bytes_, cudaMemcpyHostToDevice,
                               copies_));
    CUDA_CHECK(cudaEventRecord(slot.ready, copies_));
    stats_.streamed_bytes += block_bytes_;
}

void KvStream::acquire(int visit, int block, KvPlaneView& k, KvPlaneView& v, cudaStream_t stream) {
    const std::size_t item = std::size_t(visit) * std::size_t(cold_) + std::size_t(block);
    if (item >= staged_ || item + staging_slots_.size() < staged_) {
        throw std::logic_error("Adaptive KV: a block out of order");
    }
    const std::size_t s = item % staging_slots_.size();
    CUDA_CHECK(cudaStreamWaitEvent(stream, staging_slots_[s].ready, 0));
    auto* base = static_cast<std::uint8_t*>(staging_.p) + s * block_bytes_;
    const auto view = [&](KvPlaneView& out, int plane, KvCoding coding) {
        out           = {};
        out.coding    = coding;
        out.code_row  = std::int64_t(row_[std::size_t(plane)]);
        out.scale_row = std::int64_t(row_[std::size_t(plane) + 1]);
        out.code_head = out.code_row * kBlock;
        out.scale_head = out.scale_row * kBlock;
        const std::int64_t first = std::int64_t(block) * kBlock;
        out.codes  = base + offset_[std::size_t(plane)] - first * out.code_row;
        out.scales = base + offset_[std::size_t(plane) + 1] - first * out.scale_row;
    };
    view(k, 0, format_.key.coding);
    view(v, 2, format_.value.coding);
}

void KvStream::release(int visit, int block, cudaStream_t stream) {
    const std::size_t item = std::size_t(visit) * std::size_t(cold_) + std::size_t(block);
    CUDA_CHECK(cudaEventRecord(staging_slots_[item % staging_slots_.size()].done, stream));
    if (staged_ < items_ && staged_ == item + staging_slots_.size()) { stage(staged_++); }
}

} // namespace ninfer::models::inkling2
