#ifndef ANIRA_TEST_ABI_OFFLINE_ORACLE_H
#define ANIRA_TEST_ABI_OFFLINE_ORACLE_H

/*
 * The offline oracle, the M3 exit (#347): an Async job with a head trim of -1 on every output and
 * the tail flush on renders a whole stretch of a stream, and its Streamed outputs equal a twin's,
 * never literals: the Hard path's non-real-time output (a worker handler whose calls wait for
 * every inference, ANIRA_WAIT_FOREVER) advanced by that handler's reported latency per output,
 * sample for sample (test_OfflineOracle.cpp), and the 2.x shim's set_non_realtime output aligned
 * the same way for the 2.x configurations that have a twin: the gain model, an overlap model, two
 * inputs and two outputs with declared latencies (test_Compat.cpp). The reference is a worker
 * handler, never an inline one: an inference thread runs in the default floating-point mode, an
 * inline inference in the host thread's (#306), so only worker against Async compares bit for bit.
 *
 * A case's jobs vary their input (a seed per job), and the stale check flags a job whose output
 * equals the previous job's over the extent both have: an output anira did not write, or wrote
 * from another job.
 *
 * Header-only, over handler_support.h.
 */

#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "handler_support.h"

namespace anira_test::offline {

/// One slot of a model as the oracle drives it. A Streamed slot's job tensor has the extents
/// m_shape with its Time axis (the one entry -1) at the job's extent by the slot's ratio
/// (m_num / m_den against the anchor, 1/1 for the anchor), rounded up; its Hard block is
/// [channels, block * ratio]. A Static slot's tensor has m_shape; a State slot is the empty
/// tensor on every entry.
struct Slot {
    anira_role m_role = ANIRA_ROLE_STREAMED;
    anira_dtype m_dtype = ANIRA_DTYPE_F32;
    std::vector<int64_t> m_shape;
    int64_t m_num = 1;
    int64_t m_den = 1;

    /// The extents but the Time axis, multiplied: a Streamed slot's channels.
    int64_t channels() const {
        int64_t count = 1;
        for (const int64_t extent : m_shape) {
            if (extent > 0) { count *= extent; }
        }
        return count;
    }
    /// The Time extent of `anchor` anchor elements: by the ratio, rounded up.
    int64_t extent_of(int64_t anchor) const { return ((anchor * m_num) + m_den - 1) / m_den; }
    /// The job tensor's extents at a Time extent of `extent`.
    std::vector<int64_t> job_extents(int64_t extent) const {
        std::vector<int64_t> extents = m_shape;
        for (int64_t& value : extents) {
            if (value < 0) { value = extent; }
        }
        return extents;
    }
};

struct Layout {
    std::vector<Slot> m_inputs;
    std::vector<Slot> m_outputs;
};

/// One Streamed slot's stream: [channels, length] channel-major, packed, in the slot's dtype
/// (the packed layout of a job tensor whose Time axis is its last).
struct Stream {
    anira_dtype m_dtype = ANIRA_DTYPE_F32;
    int64_t m_channels = 1;
    int64_t m_length = 0;
    std::vector<std::byte> m_bytes;

    Stream() = default;
    Stream(anira_dtype dtype, int64_t channels, int64_t length)
        : m_dtype(dtype)
        , m_channels(channels)
        , m_length(length)
        , m_bytes(static_cast<size_t>(channels * length) * dtype_bytes(dtype)) {}

    std::byte* at(int64_t channel, int64_t t) {
        return m_bytes.data() +
               (static_cast<size_t>((channel * m_length) + t) * dtype_bytes(m_dtype));
    }
    const std::byte* at(int64_t channel, int64_t t) const {
        return m_bytes.data() +
               (static_cast<size_t>((channel * m_length) + t) * dtype_bytes(m_dtype));
    }
};

/// The input stream of a job: distinct values per channel and element, varied by `seed` (each
/// job of a case has its own). float32: a bounded sequence of period 2001 (longer than any shift
/// the comparison could hide); the typed dtypes: small integers in [-8, 8], exact under a gain of 2
/// in each.
inline Stream input_stream(const Slot& slot, int64_t length, uint32_t seed) {
    Stream stream(slot.m_dtype, slot.channels(), length);
    for (int64_t c = 0; c < stream.m_channels; ++c) {
        for (int64_t t = 0; t < length; ++t) {
            const auto n =
                static_cast<uint64_t>(t + (c * 7919) + (static_cast<int64_t>(seed) * 104729));
            const float value =
                slot.m_dtype == ANIRA_DTYPE_F32
                    ? (static_cast<float>((n * 2654435761U) % 2001U) - 1000.0F) / 1024.0F
                    : static_cast<float>(static_cast<int>(((n * 31U) + seed) % 17U) - 8);
            store_value(stream.at(c, t), slot.m_dtype, value);
        }
    }
    return stream;
}

/// A Static input's value: the bytes of a tensor of its slot's shape and dtype.
using Statics = std::vector<std::vector<std::byte>>;

/// The bundled gain models' slots (gain.model.json, typed_gain_*.model.json): a Streamed
/// [batch 1, channel 1, time] input and a Static [1] gain in, a Streamed output and a Static [1]
/// peak out, in `dtype`.
inline Layout gain_layout(anira_dtype dtype = ANIRA_DTYPE_F32) {
    const Slot streamed{.m_role = ANIRA_ROLE_STREAMED, .m_dtype = dtype, .m_shape = {1, 1, -1}};
    const Slot scalar{.m_role = ANIRA_ROLE_STATIC, .m_dtype = dtype, .m_shape = {1}};
    return Layout{.m_inputs = {streamed, scalar}, .m_outputs = {streamed, scalar}};
}

/// The gain models' Static inputs: no value for the stream, `gain` for the gain slot.
inline Statics gain_statics(anira_dtype dtype, float gain) {
    Statics statics(2);
    statics[1].resize(dtype_bytes(dtype));
    store_value(statics[1].data(), dtype, gain);
    return statics;
}

/// The lengths a case renders, in anchor elements: a multiple of the hop, one off it (odd, so a
/// ratio of 1/2 rounds up), and one shorter than a hop.
inline std::vector<int64_t> oracle_lengths(int64_t hop) {
    return {3 * hop, (3 * hop) + ((hop / 3) | 1), (hop / 2) + 1};
}

/// The Hard reference: runs `inputs` (one Stream per Streamed input, the others ignored) through
/// a prepared Hard handler from a fresh stream (anira_handler_reset), in calls of `block` anchor
/// elements that wait for every inference (ANIRA_WAIT_FOREVER), zeros past the stretch, until
/// every Streamed output holds the job's extent plus its reported latency. One Stream per
/// Streamed output (the others empty), and each output's latency in `latencies`.
inline std::vector<Stream> hard_render(anira_handler* handler,
                                       const Layout& layout,
                                       const std::vector<Stream>& inputs,
                                       const Statics& statics,
                                       int64_t anchor_length,
                                       int64_t block,
                                       std::vector<size_t>& latencies) {
    anira_handler_reset(handler);
    const size_t num_in = layout.m_inputs.size();
    const size_t num_out = layout.m_outputs.size();
    latencies.assign(num_out, 0);
    int64_t blocks = 0;
    for (size_t o = 0; o < num_out; ++o) {
        const Slot& slot = layout.m_outputs[o];
        if (slot.m_role != ANIRA_ROLE_STREAMED) { continue; }
        latencies[o] = anira_handler_get_latency(handler, static_cast<uint32_t>(o));
        const int64_t needed = slot.extent_of(anchor_length) + static_cast<int64_t>(latencies[o]);
        const int64_t per_block = slot.extent_of(block);
        blocks = std::max(blocks, (needed + per_block - 1) / per_block);
    }
    std::vector<Stream> outputs(num_out);
    for (size_t o = 0; o < num_out; ++o) {
        const Slot& slot = layout.m_outputs[o];
        if (slot.m_role == ANIRA_ROLE_STREAMED) {
            outputs[o] = Stream(slot.m_dtype, slot.channels(), blocks * slot.extent_of(block));
        }
    }
    std::vector<Stream> in_blocks(num_in);
    std::vector<Stream> out_blocks(num_out);
    Statics static_copies = statics;
    std::vector<anira_tensor> in_tensors(num_in);
    std::vector<anira_tensor> out_tensors(num_out);
    for (int64_t k = 0; k < blocks; ++k) {
        for (size_t i = 0; i < num_in; ++i) {
            const Slot& slot = layout.m_inputs[i];
            if (slot.m_role == ANIRA_ROLE_STATIC) {
                in_tensors[i] = host_tensor(static_copies[i].data(), slot.m_dtype, slot.m_shape);
                continue;
            }
            if (slot.m_role != ANIRA_ROLE_STREAMED) {
                in_tensors[i] = empty_tensor();
                continue;
            }
            const int64_t per_block = slot.extent_of(block);
            in_blocks[i] = Stream(slot.m_dtype, slot.channels(), per_block);
            const Stream& source = inputs[i];
            for (int64_t c = 0; c < slot.channels(); ++c) {
                for (int64_t t = 0; t < per_block && (k * per_block) + t < source.m_length; ++t) {
                    std::memcpy(in_blocks[i].at(c, t),
                                source.at(c, (k * per_block) + t),
                                dtype_bytes(slot.m_dtype));
                }
            }
            const std::vector<int64_t> extents{slot.channels(), per_block};
            in_tensors[i] = host_tensor(in_blocks[i].m_bytes.data(), slot.m_dtype, extents);
        }
        for (size_t o = 0; o < num_out; ++o) {
            const Slot& slot = layout.m_outputs[o];
            if (slot.m_role != ANIRA_ROLE_STREAMED) {
                out_tensors[o] = empty_tensor();
                continue;
            }
            const int64_t per_block = slot.extent_of(block);
            out_blocks[o] = Stream(slot.m_dtype, slot.channels(), per_block);
            std::fill(out_blocks[o].m_bytes.begin(), out_blocks[o].m_bytes.end(), std::byte{0x5a});
            const std::vector<int64_t> extents{slot.channels(), per_block};
            out_tensors[o] = host_tensor(out_blocks[o].m_bytes.data(), slot.m_dtype, extents);
        }
        const anira_status status = anira_handler_process_multi_wait(handler,
                                                                     in_tensors.data(),
                                                                     static_cast<uint32_t>(num_in),
                                                                     out_tensors.data(),
                                                                     static_cast<uint32_t>(num_out),
                                                                     nullptr,
                                                                     ANIRA_WAIT_FOREVER);
        EXPECT_EQ(status, ANIRA_OK) << "Hard block " << k;
        if (status != ANIRA_OK) { return outputs; }
        for (size_t o = 0; o < num_out; ++o) {
            const Slot& slot = layout.m_outputs[o];
            if (slot.m_role != ANIRA_ROLE_STREAMED) { continue; }
            const int64_t per_block = slot.extent_of(block);
            for (int64_t c = 0; c < slot.channels(); ++c) {
                std::memcpy(outputs[o].at(c, k * per_block),
                            out_blocks[o].at(c, 0),
                            static_cast<size_t>(per_block) * dtype_bytes(slot.m_dtype));
            }
        }
    }
    EXPECT_EQ(anira_handler_rt_error(handler), ANIRA_OK) << "the Hard twin missed a block";
    return outputs;
}

/// The Async render: one job of `inputs` (head trim -1 on every output, the tail flush on),
/// waited for and closed; one Stream per Streamed output (the others empty).
inline std::vector<Stream> async_render(anira_handler* handler,
                                        const Layout& layout,
                                        const std::vector<Stream>& inputs,
                                        const Statics& statics,
                                        int64_t anchor_length) {
    const size_t num_in = layout.m_inputs.size();
    const size_t num_out = layout.m_outputs.size();
    std::vector<Stream> in_copies = inputs;
    Statics static_copies = statics;
    std::vector<anira_tensor> in_tensors(num_in);
    for (size_t i = 0; i < num_in; ++i) {
        const Slot& slot = layout.m_inputs[i];
        if (slot.m_role == ANIRA_ROLE_STATIC) {
            in_tensors[i] = host_tensor(static_copies[i].data(), slot.m_dtype, slot.m_shape);
        } else if (slot.m_role == ANIRA_ROLE_STREAMED) {
            in_tensors[i] = host_tensor(in_copies[i].m_bytes.data(),
                                        slot.m_dtype,
                                        slot.job_extents(in_copies[i].m_length));
        } else {
            in_tensors[i] = empty_tensor();
        }
    }
    std::vector<Stream> outputs(num_out);
    std::vector<anira_tensor> out_tensors(num_out);
    for (size_t o = 0; o < num_out; ++o) {
        const Slot& slot = layout.m_outputs[o];
        if (slot.m_role != ANIRA_ROLE_STREAMED) {
            out_tensors[o] = empty_tensor();
            continue;
        }
        const int64_t extent = slot.extent_of(anchor_length);
        outputs[o] = Stream(slot.m_dtype, slot.channels(), extent);
        std::fill(outputs[o].m_bytes.begin(), outputs[o].m_bytes.end(), std::byte{0x5a});
        out_tensors[o] =
            host_tensor(outputs[o].m_bytes.data(), slot.m_dtype, slot.job_extents(extent));
    }
    anira_job_options* options = nullptr;
    EXPECT_EQ(anira_job_options_create(&options, nullptr), ANIRA_OK);
    const std::vector<int64_t> trims(num_out, -1);
    EXPECT_EQ(
        anira_job_options_set_head_trim(options, static_cast<uint32_t>(num_out), trims.data()),
        ANIRA_OK);
    EXPECT_EQ(anira_job_options_set_tail_flush(options, 1U), ANIRA_OK);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    const anira_status submitted = anira_handler_submit(handler,
                                                        in_tensors.data(),
                                                        static_cast<uint32_t>(num_in),
                                                        out_tensors.data(),
                                                        static_cast<uint32_t>(num_out),
                                                        options,
                                                        -1.0,
                                                        nullptr,
                                                        &ticket);
    anira_job_options_destroy(options);
    EXPECT_EQ(submitted, ANIRA_OK) << "the Async job of " << anchor_length << " elements";
    if (submitted != ANIRA_OK) { return outputs; }
    EXPECT_EQ(anira_handler_ticket_wait(handler, ticket, 60000.0), ANIRA_TICKET_DONE);
    EXPECT_EQ(anira_handler_ticket_close(handler, ticket), ANIRA_OK);
    return outputs;
}

/// The oracle's comparison: every element of the Async output equals the reference's `latency`
/// elements later, bit for bit, per channel. The first mismatch is reported, with float32
/// elements' values (the others' as their dtype loads them).
inline void expect_advanced(const Stream& async,
                            const Stream& reference,
                            size_t latency,
                            const char* what) {
    ASSERT_EQ(async.m_channels, reference.m_channels) << what;
    ASSERT_LE(async.m_length + static_cast<int64_t>(latency), reference.m_length) << what;
    const size_t size = dtype_bytes(async.m_dtype);
    for (int64_t c = 0; c < async.m_channels; ++c) {
        for (int64_t t = 0; t < async.m_length; ++t) {
            const int64_t at = t + static_cast<int64_t>(latency);
            if (std::memcmp(async.at(c, t), reference.at(c, at), size) != 0) {
                ADD_FAILURE() << what << ": channel " << c << " sample " << t << " of "
                              << async.m_length << ": Async "
                              << load_value(async.at(c, t), async.m_dtype)
                              << ", the reference (latency " << latency << ") "
                              << load_value(reference.at(c, at), reference.m_dtype);
                return;
            }
        }
    }
}

/// The stale check: a job's Streamed outputs against the previous job's over the extent both
/// have (the shorter one's), per channel. A case's jobs vary their input, so an output equal to
/// the previous one is one anira did not write, or wrote from another job. Silence (that extent
/// all zeros: the model's output past the input, which every job shares) is not stale; a
/// destination anira did not write would hold the render's fill, never zeros.
class StaleCheck {
public:
    void check(const std::vector<Stream>& outputs, const char* what) {
        if (m_previous.size() == outputs.size()) {
            for (size_t o = 0; o < outputs.size(); ++o) {
                const Stream& now = outputs[o];
                const Stream& before = m_previous[o];
                if (now.m_bytes.empty() || before.m_bytes.empty() ||
                    now.m_channels != before.m_channels) {
                    continue;
                }
                const auto common = static_cast<size_t>(std::min(now.m_length, before.m_length)) *
                                    dtype_bytes(now.m_dtype);
                bool same = common > 0;
                bool silent = true;
                for (int64_t c = 0; c < now.m_channels && same; ++c) {
                    same = std::memcmp(now.at(c, 0), before.at(c, 0), common) == 0;
                    silent = silent && std::all_of(now.at(c, 0),
                                                   now.at(c, 0) + common,
                                                   [](std::byte b) { return b == std::byte{0}; });
                }
                EXPECT_FALSE(same && !silent)
                    << what << ": output " << o
                    << " equals the previous job's, though its input differs: a stale output";
            }
        }
        m_previous = outputs;
    }

private:
    std::vector<Stream> m_previous;
};

}  // namespace anira_test::offline

#endif  // ANIRA_TEST_ABI_OFFLINE_ORACLE_H
