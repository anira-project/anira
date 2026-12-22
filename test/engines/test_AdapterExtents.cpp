// The engine extents of a call (#323): engine::call_extents, which every adapter reads a call's
// extents through, checked on its own, a layout's inserted axis included.

#include <anira/abi/enums.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>

#include "engines/Adapter.h"
#include "gtest/gtest.h"

namespace {

using anira::engine::TensorInfo;

constexpr int64_t k_min = 37;
constexpr int64_t k_max = 4096;

// call_extents: a call of the template's element count gets the template's extents; one of
// another count gets the template's with its Time extent where the slot's axis takes it; anything
// else fits nothing. The call's own shape is the spec's (here [1, T], a layout inserting the
// engine's unit axis), never read for more than its element count.
TEST(AdapterExtents, CallExtentsReadTheCallsTimeExtent) {
    TensorInfo slot;
    slot.m_dims = {1, 1, k_max};
    slot.m_num_elements = k_max;
    slot.m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = k_min};
    std::array<int64_t, ANIRA_MAX_RANK> dims{};
    const auto call_of = [](int64_t extent) {
        const std::array<int64_t, 2> shape{1, extent};
        anira_tensor tensor{};
        anira_tensor_init_host(&tensor, nullptr, ANIRA_DTYPE_F32, 2, shape.data());
        return tensor;
    };
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), dims), static_cast<size_t>(k_max));
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, k_max}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(500), dims), 500U);
    EXPECT_EQ((std::array<int64_t, 3>{dims[0], dims[1], dims[2]}),
              (std::array<int64_t, 3>{1, 1, 500}));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min), dims), static_cast<size_t>(k_min));
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_min - 1), dims), 0U)
        << "below the smallest";
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max + 1), dims), 0U)
        << "above the template";
    EXPECT_TRUE(anira::engine::time_varies(slot));

    // Two channels: a count the other extents do not divide fits nothing.
    TensorInfo stereo = slot;
    stereo.m_dims = {1, 2, k_max};
    stereo.m_num_elements = 2 * k_max;
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(501), dims), 0U);
    EXPECT_EQ(anira::engine::call_extents(stereo, call_of(1000), dims), 1000U);
    EXPECT_EQ(dims[2], 500);

    // No Time axis, or one that never varies: the template's count alone.
    TensorInfo fixed = slot;
    fixed.m_time.reset();
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);
    EXPECT_FALSE(anira::engine::time_varies(fixed));
    fixed.m_time = TensorInfo::TimeAxis{.m_index = 2, .m_min = k_max};
    EXPECT_FALSE(anira::engine::time_varies(fixed));
    EXPECT_EQ(anira::engine::call_extents(fixed, call_of(500), dims), 0U);

    // Storage too short for the template's rank: nothing written, nothing fits.
    std::array<int64_t, 2> short_dims{};
    EXPECT_EQ(anira::engine::call_extents(slot, call_of(k_max), short_dims), 0U);
}

}  // namespace
