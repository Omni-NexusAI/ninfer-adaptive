#pragma once

// --kv-resident, which ninfer, ninfer-serve and ninfer-perplexity share: how much of each
// Qwen3.8-Flash-Next sparse-attention layer's KV stays in device memory.

#include <charconv>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace ninfer::product {

// The help lines, in the 32-column layout of ninfer's and ninfer-serve's help.
inline constexpr const char* kKvResidentHelp =
    "  --kv-resident N|all|auto      Qwen4/Flash-Next: positions of each sparse-\n"
    "                                attention layer's KV a sequence keeps on the GPU;\n"
    "                                a longer context keeps that KV in pinned RAM and\n"
    "                                the GPU the blocks it reads, freeing memory for\n"
    "                                experts (auto: 32768 with host or disk experts,\n"
    "                                all with TP or sealed KV, auto-fit for device\n"
    "                                experts). Inkling 2: positions of\n"
    "                                each full-attention visit on the GPU, the older\n"
    "                                history in pinned RAM (Adaptive KV; auto and all:\n"
    "                                off)\n"
    "  --kv-staging-mib N            Adaptive KV: GPU memory the history passes through\n"
    "  --draft-window N              Inkling 2: positions the DSpark drafter's full layer\n"
    "                                sees (0: all)\n"
    "  --cold-experts N              Inkling 2 with --tensor-parallel: each layer's first\n"
    "                                N experts in pinned RAM, read in place\n"
    "  --kv-stream                   Qwen3.5: full-attention KV lives in pinned RAM with\n"
    "                                a small GPU staging buffer (needs --kv-capacity)\n"
    "  --no-kv-stream                Qwen3.5: keep full-attention KV in device arenas\n"
    "  --kv-home-device N            Qwen3.5 --kv-stream: CUDA device id that runs all\n"
    "                                full-attention KV reads/writes via remote hops\n";

// Applies `option` when it is --kv-resident, taking its argument from `value()`; false leaves it
// to the caller.
template <class Value>
bool parse_kv_resident_option(std::string_view option, std::optional<std::uint32_t>& out,
                              Value&& value) {
    if (option != "--kv-resident") { return false; }
    const std::string text(value());
    if (text == "all") {
        out = 0;
    } else if (text == "auto") {
        out.reset();
    } else {
        std::uint32_t positions = 0;
        const auto [end, error] =
            std::from_chars(text.data(), text.data() + text.size(), positions);
        if (error != std::errc{} || end != text.data() + text.size() || positions == 0) {
            throw std::invalid_argument("--kv-resident takes a positive position count, all or "
                                        "auto");
        }
        out = positions;
    }
    return true;
}

// Applies `option` when it is --kv-stream, --no-kv-stream or --kv-home-device.
template <class Options, class Value>
bool parse_kv_stream_option(std::string_view option, Options& out, Value&& value) {
    if (option != "--kv-stream" && option != "--no-kv-stream" && option != "--kv-home-device") {
        return false;
    }
    if (option == "--kv-stream") {
        out.kv_stream = true;
        return true;
    }
    if (option == "--no-kv-stream") {
        out.kv_stream = false;
        return true;
    }
    const std::string text(value());
    std::uint32_t device = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), device);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("--kv-home-device takes a whole device number");
    }
    out.kv_home_device = device;
    return true;
}

// Applies `option` when it is --kv-staging-mib, --draft-window or --cold-experts.
template <class Options, class Value>
bool parse_adaptive_kv_option(std::string_view option, Options& out, Value&& value) {
    if (option != "--kv-staging-mib" && option != "--draft-window" && option != "--cold-experts") {
        return false;
    }
    const std::string text(value());
    std::uint32_t number = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string(option) + " takes a whole number");
    }
    if (option == "--kv-staging-mib") {
        out.kv_staging_bytes = std::uint64_t(number) << 20;
    } else if (option == "--draft-window") {
        out.draft_window = number;
    } else {
        out.cold_experts = number;
    }
    return true;
}

} // namespace ninfer::product
