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
    "  --kv-resident N|all|auto      Qwen3.8-Flash-Next: positions of each sparse-\n"
    "                                attention layer's KV a sequence keeps on the GPU;\n"
    "                                a longer context keeps that KV in pinned RAM and\n"
    "                                the GPU the blocks it reads, freeing memory for\n"
    "                                experts (auto: 32768 with host or disk experts,\n"
    "                                all with device experts). Inkling 2: positions of\n"
    "                                each full-attention visit on the GPU, the older\n"
    "                                history in pinned RAM (Adaptive KV; auto and all:\n"
    "                                off)\n"
    "  --kv-staging-mib N            Adaptive KV: GPU memory the history passes through\n"
    "  --draft-window N              Inkling 2: positions the DSpark drafter's full layer\n"
    "                                sees (0: all)\n"
    "  --cold-experts N              Inkling 2 with --tensor-parallel: each layer's first\n"
    "                                N experts in pinned RAM, read in place\n";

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
