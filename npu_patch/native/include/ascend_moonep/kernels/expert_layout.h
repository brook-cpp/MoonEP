#pragma once

#include <cstdint>

namespace ascend_moonep {

__aicore__ inline int32_t ExpertBegin(int32_t rank, int32_t experts, int32_t ranks)
{
    const int32_t base = experts / ranks;
    const int32_t remainder = experts % ranks;
    return rank * base + (rank < remainder ? rank : remainder);
}

__aicore__ inline int32_t ExpertCount(int32_t rank, int32_t experts, int32_t ranks)
{
    return experts / ranks + (rank < experts % ranks ? 1 : 0);
}

__aicore__ inline int32_t ExpertOwner(int32_t expert, int32_t experts, int32_t ranks)
{
    const int32_t base = experts / ranks;
    const int32_t remainder = experts % ranks;
    if (remainder == 0) {
        return expert / base;
    }
    const int32_t split = (base + 1) * remainder;
    if (expert < split) {
        return expert / (base + 1);
    }
    return base == 0 ? expert : remainder + (expert - split) / base;
}

}  // namespace ascend_moonep
