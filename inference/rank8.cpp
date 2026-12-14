#include <cstddef>
#include <cstdint>
#include <limits>

namespace {
constexpr int group_size = 256;
constexpr int bin_count = 8;
}

// The table stores byte offsets into the tensor's original LAY8 payloads.
extern "C" int index_bf16(const uint8_t* payload, int size, int weights,
                          uint32_t base, uint32_t* offsets) {
    if (weights <= 0 || weights > (1 << 19) || size < 8 ||
        static_cast<uint64_t>(base) + size > std::numeric_limits<uint32_t>::max()) {
        return 0;
    }
    const int code_bytes = (3 * weights + 7) / 8;
    if (size < 7 + code_bytes) return 0;

    uint32_t counts[bin_count] = {};
    const uint8_t* codes = payload + 7;
    const int groups = (weights + group_size - 1) / group_size;
    for (int group = 0; group < groups; ++group) {
        for (int bin = 0; bin < bin_count; ++bin) {
            offsets[group * bin_count + bin] = counts[bin];
        }
        const int remaining = weights - group * group_size;
        const int length = remaining < group_size ? remaining : group_size;
        for (int i = 0; i < length; i += 8) {
            const int byte = (group * group_size + i) * 3 / 8;
            uint32_t packed = codes[byte];
            if (byte + 1 < code_bytes) packed |= static_cast<uint32_t>(codes[byte + 1]) << 8;
            if (byte + 2 < code_bytes) packed |= static_cast<uint32_t>(codes[byte + 2]) << 16;
            const int lanes = length - i < 8 ? length - i : 8;
            for (int lane = 0; lane < lanes; ++lane) {
                ++counts[packed & 7];
                packed >>= 3;
            }
        }
    }

    uint32_t starts[bin_count];
    uint32_t end = 7 + code_bytes;
    for (int bin = 0; bin < bin_count; ++bin) {
        starts[bin] = base + end;
        end += counts[bin] * (bin == 7 ? 2 : 1);
    }
    if (end != static_cast<uint32_t>(size)) return 0;

    for (int group = 0; group < groups; ++group) {
        for (int bin = 0; bin < bin_count; ++bin) {
            auto& offset = offsets[group * bin_count + bin];
            offset = starts[bin] + offset * (bin == 7 ? 2 : 1);
        }
    }
    return 1;
}
