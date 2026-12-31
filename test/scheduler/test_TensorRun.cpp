// The tensor runs' helpers (src/scheduler/TensorRun.h), white-box: the checked byte count of a
// packed tensor (bytes_of), which sizes every chunk's buffers and anira's own tensors (#341).

#include <anira/abi/enums.h>
#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "scheduler/TensorRun.h"

using anira::tensor_run::bytes_of;

// The product of the extents and the element size; a negative or zero extent counts 0; nothing
// where the product, or an extent alone, does not fit in size_t.
TEST(TensorRun, BytesOfCountsOrAnswersNothingPastTheAddressSpace) {
    EXPECT_EQ(bytes_of(std::array<int64_t, 2>{4, 1024}, ANIRA_DTYPE_F32), size_t{4} * 1024 * 4);
    EXPECT_EQ(bytes_of(std::array<int64_t, 0>{}, ANIRA_DTYPE_I64), size_t{8}) << "rank 0: one";
    EXPECT_EQ(bytes_of(std::array<int64_t, 2>{4, 0}, ANIRA_DTYPE_F32), size_t{0});
    EXPECT_EQ(bytes_of(std::array<int64_t, 2>{-1, 4}, ANIRA_DTYPE_F32), size_t{0});
    // A product past size_t: an extent of half its range, four bytes each.
    const auto half = static_cast<int64_t>(SIZE_MAX / 2 > INT64_MAX ? INT64_MAX : SIZE_MAX / 2);
    EXPECT_EQ(bytes_of(std::array<int64_t, 1>{half}, ANIRA_DTYPE_F32), std::nullopt);
    EXPECT_EQ(bytes_of(std::array<int64_t, 2>{1024, int64_t{1} << 52}, ANIRA_DTYPE_F32),
              std::nullopt);
    if constexpr (SIZE_MAX < static_cast<uint64_t>(INT64_MAX)) {
        // A 32-bit size_t: an extent past it is nothing, never its truncated low bits.
        EXPECT_EQ(bytes_of(std::array<int64_t, 1>{(int64_t{1} << 32) + 1024}, ANIRA_DTYPE_U8),
                  std::nullopt);
    }
}

// A chunk's buffers start on the alignment: the round-up of a byte count, nothing where it passes
// size_t (the chunk's sums refuse it).
TEST(TensorRun, PaddedRoundsUpToTheAlignmentAndAnswersNothingPastSizeT) {
    EXPECT_EQ(anira::tensor_run::padded(0, 64), std::optional<size_t>(0));
    EXPECT_EQ(anira::tensor_run::padded(1, 64), std::optional<size_t>(64));
    EXPECT_EQ(anira::tensor_run::padded(64, 64), std::optional<size_t>(64));
    EXPECT_EQ(anira::tensor_run::padded(65, 64), std::optional<size_t>(128));
    EXPECT_EQ(anira::tensor_run::padded(7, 1), std::optional<size_t>(7));
    EXPECT_EQ(anira::tensor_run::padded(SIZE_MAX - 63, 64), std::optional<size_t>(SIZE_MAX - 63));
    EXPECT_EQ(anira::tensor_run::padded(SIZE_MAX - 62, 64), std::nullopt);
    EXPECT_EQ(anira::tensor_run::padded(SIZE_MAX, 64), std::nullopt);
}

// A window rounded up to its quantum's grid: the next multiple at or above it, 0 below 0, and
// nothing where that multiple passes int64 (no addition past it).
TEST(TensorRun, NextMultipleRoundsAWindowUpToItsGridAndAnswersNothingPastInt64) {
    EXPECT_EQ(anira::tensor_run::next_multiple(0, 8), std::optional<int64_t>(0));
    EXPECT_EQ(anira::tensor_run::next_multiple(-3, 8), std::optional<int64_t>(0));
    EXPECT_EQ(anira::tensor_run::next_multiple(1, 8), std::optional<int64_t>(8));
    EXPECT_EQ(anira::tensor_run::next_multiple(8, 8), std::optional<int64_t>(8));
    EXPECT_EQ(anira::tensor_run::next_multiple(9, 8), std::optional<int64_t>(16));
    EXPECT_EQ(anira::tensor_run::next_multiple(7, 1), std::optional<int64_t>(7));
    const int64_t last = INT64_MAX / 8 * 8;
    EXPECT_EQ(anira::tensor_run::next_multiple(last, 8), std::optional<int64_t>(last));
    EXPECT_EQ(anira::tensor_run::next_multiple(last + 1, 8), std::nullopt);
    EXPECT_EQ(anira::tensor_run::next_multiple(int64_t{3} << 61, int64_t{1} << 62), std::nullopt);
}
