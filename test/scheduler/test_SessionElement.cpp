#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include "capi/context.h"  // IWYU pragma: keep (the complete anira_context of m_config)
#include "capi/handler.h"
#include "capi/port.h"
#include "capi/validate.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "engines/DescriptorAdapter.h"
#include "scheduler/Actor.h"
#include "scheduler/ChunkMark.h"
#include "scheduler/ChunkStorage.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/Core.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/JobTable.h"
#include "scheduler/RunList.h"
#include "scheduler/RunLists.h"
#include "scheduler/SessionElement.h"
#include "utils/StatusError.h"

#if defined(ANIRA_WITH_ASAN) || defined(ANIRA_WITH_LSAN)
#include <sanitizer/lsan_interface.h>
#endif

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../abi/handler_support.h"
#include "../support/log_record_collector.h"
#include "../support/session_cases.h"
#include "gtest/gtest.h"

using namespace anira;
using anira_test::by_pickup;
using anira_test::k_default_wait;
using anira_test::SizingHostBlocks;
using anira_test::SizingResult;
using anira_test::SizingSession;
using anira_test::SizingSlot;

// The sizing of a session at prepare, read off a C handler's session (test/support/
// session_cases.h): the latency per output, the struct pool and the ring sizes, for the
// host blocks and models below, and the ring dtypes; then the one-sided models. Three cases
// drive a SessionElement of their own, unregistered: clear() and prepare() on a thread that may
// hang, and the reference rule of the 2.x HostConfig.

namespace {
struct SessionElementTestParams {
    SizingHostBlocks m_host_blocks;
    std::vector<SizingSlot> m_inputs;
    std::vector<SizingSlot> m_outputs;
    double m_budget_ms = 0.0;
    double m_driver_ratio = 0.0;
    std::vector<unsigned int> m_expected_latency;
    size_t m_expected_num_structs = 0;
    std::vector<size_t> m_expected_send_buffer_sizes;
    std::vector<size_t> m_expected_receive_buffer_sizes;
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const std::vector<T>& vec) {
    os << "[ ";
    for (const auto& item : vec) { os << item << " "; }
    os << "]";
    return os;
}

std::ostream& operator<<(std::ostream& stream, const SessionElementTestParams& params) {
    stream << "{ block = " << params.m_host_blocks.m_block
           << ", host_rate = " << params.m_host_blocks.m_host_rate
           << ", smaller = " << params.m_host_blocks.m_allow_smaller
           << ", budget = " << params.m_budget_ms << " ms, driver ratio = " << params.m_driver_ratio
           << ", expected latency = " << params.m_expected_latency
           << ", expected num_structs = " << params.m_expected_num_structs
           << ", expected send buffer sizes = " << params.m_expected_send_buffer_sizes
           << ", expected receive buffer sizes = " << params.m_expected_receive_buffer_sizes
           << " }";
    return stream;
}

class SessionElementTest : public ::testing::TestWithParam<SessionElementTestParams> {};

/// A case prepared and sized; a failed prepare fails the test.
SizingResult prepare_and_measure(const anira::ModelConfig& model,
                                 const SizingHostBlocks& blocks,
                                 double budget_ms = 10.0,
                                 double driver_ratio = 0.0) {
    const SizingSession session(
        model,
        anira_test::sizing_contract(blocks, model, budget_ms, driver_ratio));
    EXPECT_EQ(session.prepared(), ANIRA_OK) << session.message();
    return session.measure();
}
}  // namespace

TEST_P(SessionElementTest, LatencyStructAndRingbuffers) {
    const SessionElementTestParams& params = GetParam();
    const SizingResult result =
        prepare_and_measure(anira_test::sizing_model(params.m_inputs,
                                                     params.m_outputs,
                                                     2,
                                                     params.m_host_blocks.m_anchor),
                            params.m_host_blocks,
                            params.m_budget_ms,
                            params.m_driver_ratio);
    ASSERT_EQ(result.m_latency.size(), params.m_expected_latency.size());
    for (size_t i = 0; i < params.m_expected_latency.size(); ++i) {
        ASSERT_EQ(result.m_latency[i], params.m_expected_latency[i])
            << "Latency mismatch at index " << i;
    }
    ASSERT_EQ(result.m_num_structs, params.m_expected_num_structs) << "Number of structs mismatch";
    for (size_t i = 0; i < params.m_expected_send_buffer_sizes.size(); ++i) {
        ASSERT_EQ(result.m_send[i], params.m_expected_send_buffer_sizes[i])
            << "Send buffer size mismatch at index " << i;
    }
    for (size_t i = 0; i < params.m_expected_receive_buffer_sizes.size(); ++i) {
        ASSERT_EQ(result.m_receive[i], params.m_expected_receive_buffer_sizes[i])
            << "Receive buffer size mismatch at index " << i;
    }
}

namespace {
// The processor of the ring dtype case: it fills the two ring-moving phases (with the default
// bodies), so the validator lets a ring hold another dtype than its float32 spec. No inference
// runs.
anira_status ANIRA_CALL default_pre_process(const anira_processor_ctx* ctx,
                                            void* /*prepared*/,
                                            void* /*user_data*/) noexcept {
    return anira_processor_default_pre_process(ctx);
}

anira_status ANIRA_CALL default_post_process(const anira_processor_ctx* ctx,
                                             void* /*prepared*/,
                                             void* /*user_data*/) noexcept {
    return anira_processor_default_post_process(ctx);
}

anira_processor_desc ring_moving_processor() {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    // What the default bodies are: real-time.
    processor.realtime_phases =
        ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS);
    processor.pre_process = default_pre_process;
    processor.post_process = default_post_process;
    return processor;
}

/// The mono 512 pass-through with the rings of `in` and `out` in the dtypes given, prepared
/// with the ring-moving processor; the status of the prepare in `status`.
struct RingDtypeSession {
    RingDtypeSession(anira_dtype in, anira_dtype out) {
        anira::ContractHandle contract = anira_test::explicit_contract(512,
                                                                       anira_test::k_rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       0.0,
                                                                       /*budget_ms=*/5.0);
        contract.hard_ring_dtype("in", in).hard_ring_dtype("out", out);
        m_status = m_handler.prepare(contract);
    }

    anira::SessionElement& session() const { return *anira_test::session_of(m_handler.m_handler); }

    anira_test::Context m_context{2};
    std::vector<anira_processor_desc> m_processors{ring_moving_processor()};
    anira_test::Handler m_handler{m_context, anira_test::mono_stream_model(512), {}, m_processors};
    anira_status m_status = ANIRA_ERROR_INTERNAL;
};
}  // namespace

// The rings store the element type of their slot's ring dtype: a slot named int16 gets an int16
// ring of the same element count as the float run (the sizes are element counts), a slot not
// named stays float32, the latency priming is zeros of the ring's own type, and a dtype the
// rings cannot store is refused like an unresolvable reference stream.
TEST(SessionElementRingDtypes, ASlotsRingHoldsItsRingDtype) {
    const RingDtypeSession floats(ANIRA_DTYPE_F32, ANIRA_DTYPE_F32);
    ASSERT_EQ(floats.m_status, ANIRA_OK) << floats.m_handler.m_err.message;
    ASSERT_EQ(floats.session().hard_stream().send_ring(0).dtype(), ANIRA_DTYPE_F32);
    ASSERT_EQ(floats.session().hard_stream().receive_ring(0).dtype(), ANIRA_DTYPE_F32);

    const RingDtypeSession int16_in(ANIRA_DTYPE_I16, ANIRA_DTYPE_F32);
    ASSERT_EQ(int16_in.m_status, ANIRA_OK) << int16_in.m_handler.m_err.message;
    EXPECT_EQ(int16_in.session().hard_stream().send_ring(0).dtype(), ANIRA_DTYPE_I16);
    EXPECT_EQ(int16_in.session().hard_stream().receive_ring(0).dtype(), ANIRA_DTYPE_F32)
        << "not named: float32";
    EXPECT_EQ(int16_in.session().hard_stream().m_send_buffer_size,
              floats.session().hard_stream().m_send_buffer_size);
    EXPECT_EQ(int16_in.session().hard_stream().m_receive_buffer_size,
              floats.session().hard_stream().m_receive_buffer_size);
    EXPECT_EQ(int16_in.session().hard_stream().send_ring(0).capacity(),
              floats.session().hard_stream().send_ring(0).capacity());
    EXPECT_EQ(int16_in.session().hard_stream().send_ring(0).num_channels(),
              floats.session().hard_stream().send_ring(0).num_channels());

    const RingDtypeSession int16_out(ANIRA_DTYPE_F32, ANIRA_DTYPE_I16);
    ASSERT_EQ(int16_out.m_status, ANIRA_OK) << int16_out.m_handler.m_err.message;
    EXPECT_EQ(int16_out.session().hard_stream().receive_ring(0).dtype(), ANIRA_DTYPE_I16);
    EXPECT_EQ(int16_out.session().hard_stream().receive_ring(0).capacity(),
              floats.session().hard_stream().receive_ring(0).capacity());
    EXPECT_EQ(int16_out.session().hard_stream().receive_ring(0).available(0),
              floats.session().hard_stream().receive_ring(0).available(0))
        << "the latency priming is the same element count, typed";
    int16_t primed = 7;
    ASSERT_EQ(
        int16_out.session().hard_stream().receive_ring(0).pop_block(0, &primed, ANIRA_DTYPE_I16, 1),
        1U);
    EXPECT_EQ(primed, 0);

    const RingDtypeSession lanes(ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 32, 4), ANIRA_DTYPE_F32);
    EXPECT_EQ(lanes.m_status, ANIRA_ERROR_CONFIG) << lanes.m_handler.m_err.message;
}

namespace {
/// A slot's buffer as an address.
uintptr_t address_of(const anira_tensor& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.handle.host.ptr);
}
}  // namespace

// A chunk stores every slot in its spec's dtype: the descriptor names the spec's dtype, the
// buffer holds the elements of that dtype, every buffer starts on a 64-byte boundary, and an
// all-float32 chunk keeps the sizes and the offsets it always had (elements * 4, each padded to
// 64), so a float32 model's chunks are byte for byte what they were.
TEST(SessionElementChunk, ASlotHoldsItsSpecsDtype) {
    using capi::DerivedSpec;
    const std::vector<DerivedSpec> inputs{
        DerivedSpec{.m_dims = {1, 1, 512}, .m_dtype = ANIRA_DTYPE_I16},
        DerivedSpec{.m_dims = {1}, .m_dtype = ANIRA_DTYPE_F32},
        DerivedSpec{.m_dims = {1, 3}, .m_dtype = ANIRA_DTYPE_I8},
    };
    const std::vector<DerivedSpec> outputs{
        DerivedSpec{.m_dims = {1, 1, 512}, .m_dtype = ANIRA_DTYPE_F16},
        DerivedSpec{.m_dims = {1}, .m_dtype = ANIRA_DTYPE_I64},
    };
    const SessionElement::ThreadSafeStruct chunk(inputs, outputs, {}, {}, host_chunk_storage(), 64);
    ASSERT_EQ(chunk.m_input_tensors.size(), 3U);
    ASSERT_EQ(chunk.m_output_tensors.size(), 2U);
    const std::array<anira_dtype, 3> in_dtypes{ANIRA_DTYPE_I16, ANIRA_DTYPE_F32, ANIRA_DTYPE_I8};
    const std::array<anira_dtype, 2> out_dtypes{ANIRA_DTYPE_F16, ANIRA_DTYPE_I64};
    for (size_t slot = 0; slot < in_dtypes.size(); ++slot) {
        EXPECT_EQ(chunk.m_input_tensors[slot].dtype, in_dtypes[slot]) << "input " << slot;
        EXPECT_EQ(address_of(chunk.m_input_tensors[slot]) % 64, 0U) << "input " << slot;
    }
    for (size_t slot = 0; slot < out_dtypes.size(); ++slot) {
        EXPECT_EQ(chunk.m_output_tensors[slot].dtype, out_dtypes[slot]) << "output " << slot;
        EXPECT_EQ(address_of(chunk.m_output_tensors[slot]) % 64, 0U) << "output " << slot;
    }
    EXPECT_EQ(anira_tensor_num_elements(&chunk.m_input_tensors[0]), 512U);
    // 512 int16 elements are 1024 bytes; a float32 slot would have taken 2048.
    EXPECT_EQ(address_of(chunk.m_input_tensors[1]) - address_of(chunk.m_input_tensors[0]), 1024U);
    // One float32 element padded to 64 bytes.
    EXPECT_EQ(address_of(chunk.m_input_tensors[2]) - address_of(chunk.m_input_tensors[1]), 64U);
    // 3 int8 elements padded to 64, then the first output: 512 float16 elements, 1024 bytes.
    EXPECT_EQ(address_of(chunk.m_output_tensors[0]) - address_of(chunk.m_input_tensors[2]), 64U);
    EXPECT_EQ(address_of(chunk.m_output_tensors[1]) - address_of(chunk.m_output_tensors[0]), 1024U);
    auto* last = static_cast<int64_t*>(chunk.m_output_tensors[1].handle.host.ptr);
    EXPECT_EQ(*last, 0) << "the buffers start at zeros";

    const std::vector<DerivedSpec> floats{
        DerivedSpec{.m_dims = {1, 1, 512}},
        DerivedSpec{.m_dims = {1}},
    };
    const SessionElement::ThreadSafeStruct float_chunk(floats,
                                                       floats,
                                                       {},
                                                       {},
                                                       host_chunk_storage(),
                                                       64);
    EXPECT_EQ(float_chunk.m_input_tensors[0].dtype, ANIRA_DTYPE_F32);
    EXPECT_EQ(
        address_of(float_chunk.m_input_tensors[1]) - address_of(float_chunk.m_input_tensors[0]),
        2048U);
    EXPECT_EQ(
        address_of(float_chunk.m_output_tensors[0]) - address_of(float_chunk.m_input_tensors[1]),
        64U);

    // An engine that binds memory on a coarser grain asks for a larger alignment (a page): every
    // buffer then starts on that boundary and is padded to it, and the block comes from the
    // storage on it.
    const SessionElement::ThreadSafeStruct paged(floats,
                                                 floats,
                                                 {},
                                                 {},
                                                 host_chunk_storage(),
                                                 4096);
    EXPECT_EQ(paged.alignment(), 4096U);
    for (const anira_tensor& tensor : paged.m_input_tensors) {
        EXPECT_EQ(address_of(tensor) % 4096, 0U);
    }
    for (const anira_tensor& tensor : paged.m_output_tensors) {
        EXPECT_EQ(address_of(tensor) % 4096, 0U);
    }
    EXPECT_EQ(address_of(paged.m_input_tensors[1]) - address_of(paged.m_input_tensors[0]), 4096U);
    EXPECT_EQ(paged.m_input_tensors[0].domain, ANIRA_DOMAIN_HOST) << "the host storage's domain";
}

namespace {
std::string build_test_name(const testing::TestParamInfo<SessionElementTest::ParamType>& info) {
    return "case_" + std::to_string(info.index);
}

// A one-tensor-per-side model of `elements` samples in and out, mono, every sample a hop.
std::vector<SizingSlot> mono(int64_t elements) {
    return {SizingSlot{.m_elements = elements}};
}

SessionElementTestParams row(SizingHostBlocks blocks,
                             std::vector<SizingSlot> inputs,
                             std::vector<SizingSlot> outputs,
                             double budget_ms,
                             double driver_ratio,
                             std::vector<unsigned int> latency,
                             size_t num_structs,
                             std::vector<size_t> send,
                             std::vector<size_t> receive) {
    return SessionElementTestParams{.m_host_blocks = blocks,
                                    .m_inputs = std::move(inputs),
                                    .m_outputs = std::move(outputs),
                                    .m_budget_ms = budget_ms,
                                    .m_driver_ratio = driver_ratio,
                                    .m_expected_latency = std::move(latency),
                                    .m_expected_num_structs = num_structs,
                                    .m_expected_send_buffer_sizes = std::move(send),
                                    .m_expected_receive_buffer_sizes = std::move(receive)};
}

/// Host blocks anchored on input `index`.
SizingHostBlocks anchored(double block, double host_rate, bool smaller, size_t index) {
    return SizingHostBlocks{
        .m_block = block,
        .m_host_rate = host_rate,
        .m_allow_smaller = smaller,
        .m_anchor = anira_test::SizingAnchor{.m_is_input = true, .m_index = index}};
}
}  // namespace

// The sessions run on the inference threads: each is sized for an idle thread's pickup under the
// context's default strategy (k_default_wait: BLOCKING natively, 0.1 ms on every platform; under
// SPIN_BACKOFF 0.5 ms on Windows), once per call, which moves the latencies whose budget lies
// within it below an edge a block later (of the smaller blocks, where the contract allows them).
// Where the two margins size a case apart, the row states both (by_pickup: the 0.1 ms figure,
// then Windows' under SPIN_BACKOFF).
INSTANTIATE_TEST_SUITE_P(
    LatencyStructAndRingbuffers,
    SessionElementTest,
    ::testing::Values(
        // Basic test cases similar to InferenceManager tests
        row({2048, 48000}, mono(2048), mono(2048), 40.0, 0.0, {2048}, 4, {2048}, {10240}),
        // collected inside the blocking wait: one slot in flight
        row({2048, 48000}, mono(2048), mono(2048), 17.0, 0.5, {0}, 2, {2048}, {4096}),
        // send buffer: one block plus hop - 1. The ranges (true) report the latency over a
        // sequence of their blocks (#330): a burst host's period of 2048 that completes a hop in
        // its first sample holds it whole, 2047 + 2048, and the inference beyond (every block held
        // from call to call: 3976, 3016, 4095 and 4095)
        row({2048, 48000, true},
            mono(2048),
            mono(2048),
            20.0,
            0.5,
            {by_pickup(k_default_wait, 5059U, 5078U)},
            6,
            {4095},
            {by_pickup<size_t>(k_default_wait, 17347, 17366)}),
        row({2048, 48000, true},
            mono(2048),
            mono(2048),
            10.0,
            0.5,
            {by_pickup(k_default_wait, 4579U, 4598U)},
            6,
            {4095},
            {by_pickup<size_t>(k_default_wait, 16867, 16886)}),
        row({2048, 48000, true},
            mono(2048),
            mono(2048),
            19.0,
            0.0,
            {by_pickup(k_default_wait, 5011U, 5030U)},
            6,
            {4095},
            {by_pickup<size_t>(k_default_wait, 17299, 17318)}),
        row({1, 48000.0 / 2048, true},
            mono(1),
            mono(2048),
            20.0,
            0.0,
            {by_pickup(k_default_wait, 5059U, 5078U)},
            6,
            {1},
            {by_pickup<size_t>(k_default_wait, 17347, 17366)}),
        row({1, 48000.0 / 2048}, mono(1), mono(2048), 50.0, 0.0, {4096}, 6, {1}, {16384}),
        // Over a sequence of blocks (#330; every block held from call to call: 6143, 6 structs)
        row({1, 48000.0 / 2048, true},
            mono(1),
            mono(2048),
            51.0,
            0.0,
            {by_pickup(k_default_wait, 6547U, 6566U)},
            8,
            {1},
            {by_pickup<size_t>(k_default_wait, 22931, 22950)}),
        row({256, 48000.0},
            mono(2048),
            {{.m_elements = 4, .m_channels = 4}},
            40.0,
            0.0,
            {1},
            4,
            {2048},
            {5}),
        row({1. / 256., 48000. / 2048., true},
            {{.m_elements = 4, .m_channels = 4}},
            mono(2048),
            40.0,
            0.0,
            // Over a sequence of blocks (#330; every block held from call to call: 3975)
            {by_pickup(k_default_wait, 3979U, 3998U)},
            2,
            {1},
            {by_pickup<size_t>(k_default_wait, 8075, 8094)}),
        row({1., 48000. / 2048.},
            {{.m_elements = 16, .m_channels = 16}},
            {{.m_elements = 2048}, {.m_elements = 512, .m_channels = 2}},
            40.0,
            0.0,
            {2048, 256},
            4,
            {1},
            {10240, 1280}),
        row(anchored(256., 48000. / 8, true, 1),
            {{.m_elements = 16, .m_channels = 16}, {.m_elements = 512, .m_channels = 2}},
            {{.m_elements = 2048}, {.m_elements = 384, .m_channels = 3}},
            5.0,
            0.0,
            // Over a sequence of blocks (#330; every block held from call to call: 4096 and 256,
            // 4 structs)
            by_pickup<std::vector<unsigned int>>(k_default_wait, {4352, 272}, {4368, 273}),
            6,
            {1, 511},
            by_pickup<std::vector<size_t>>(k_default_wait, {16640, 1040}, {16656, 1041})),
        row(anchored(600., 48000. / 8, false, 1),
            {{.m_elements = 16, .m_channels = 16}, {.m_elements = 512, .m_channels = 2}},
            {{.m_elements = 2048}, {.m_elements = 384, .m_channels = 3}},
            50.0,
            0.0,
            // 117/32 hops, coherent for the hops 2048 and 128 (whole hops made it 8192, 512):
            // the work of two inferences is one block, so the second, the pickup later, is done a
            // block later than without it (106/32 hops)
            {7488, 468},
            12,
            {3, 848},
            {32064, 2004}),
        // Non-power-of-two buffer size tests
        row({100, 48000, true},
            mono(2048),
            mono(2048),
            13.0,
            0.0,
            // Over a sequence of blocks (#330; every block held from call to call: 2759)
            {by_pickup(k_default_wait, 2775U, 2794U)},
            2,
            {2147},
            {by_pickup<size_t>(k_default_wait, 6871, 6890)}),
        row({300, 44100}, mono(1024), mono(1024), 40.0, 0.0, {2820}, 6, {1320}, {8964}),
        row({2.5, 48000. / 2048., true},
            {{.m_elements = 8, .m_channels = 8}},
            mono(1024),
            12.0,
            0.0,
            // Over a sequence of blocks (#330; every block held from call to call: 3583, 10
            // structs)
            {by_pickup(k_default_wait, 3873U, 3882U)},
            12,
            {3},
            {by_pickup<size_t>(k_default_wait, 16161, 16170)}),
        row({2.5, 48000. / 1024., true},
            {{.m_elements = 8, .m_channels = 8}},
            mono(1024),
            4.0,
            0.5,
            // A burst of 2.5 frames that completes a frame in its first sample holds the period
            // whole and the inference beyond it, 3779/1024 frames (#330); every block held from
            // call to call needs 1416, the largest block's inference inside its wait
            {by_pickup(k_default_wait, 3779U, 3798U)},
            12,
            {3},
            {by_pickup<size_t>(k_default_wait, 16067, 16086)}),
        // A window of 10000 samples moving 2048 per inference.
        row({2048, 48000, true},
            {{.m_elements = 10000, .m_hop = 2048}},
            mono(2048),
            21.0,
            0.0,
            // Over a sequence of blocks (#330; every block held from call to call: 4095)
            {by_pickup(k_default_wait, 5107U, 5126U)},
            6,
            {12047},
            {by_pickup<size_t>(k_default_wait, 17395, 17414)}),
        // Edge cases with very small buffer sizes. 30 ms of inference per 11.6 ms hop on
        // two processors exceeds the pool's capacity (LatencyCalculator::is_feasible);
        // the values size one host block on an idle pool.
        row({1, 44100, true},
            mono(512),
            mono(512),
            30.0,
            0.0,
            {by_pickup(k_default_wait, 1839U, 1857U)},
            6,
            {512},
            {by_pickup<size_t>(k_default_wait, 4911, 4929)}),
        // Test with large buffer sizes
        row({4096, 96000}, mono(1024), mono(1024), 20.0, 0.0, {4096}, 16, {4096}, {20480}),
        // Test with very short inference times
        // Over a sequence of blocks (#330): 255 + 512 and the inference with the pickup (every
        // block held from call to call: 767, 8 structs)
        row({512, 48000, true},
            mono(256),
            mono(256),
            1.0,
            0.0,
            {by_pickup(k_default_wait, 819U, 838U)},
            10,
            {767},
            {by_pickup<size_t>(k_default_wait, 3379, 3398)}),
        // Test with very long inference times: 100 ms per 5.3 ms hop on two processors is
        // far beyond the pool's capacity; sized for one host block on an idle pool.
        row({512, 48000}, mono(256), mono(256), 100.0, 0.0, {5120}, 44, {512}, {16384})),
    build_test_name);

namespace {
// The two fixtures below outlive their tests on purpose (a detached thread may still be
// inside the code under test). Tell LeakSanitizer so, or it fails the binary at exit
// over a leak the tests intend.
template <typename T>
T* leak_intentionally(T* p) {
#if defined(ANIRA_WITH_ASAN) || defined(ANIRA_WITH_LSAN)
    __lsan_ignore_object(p);
#endif
    return p;
}
}  // namespace

// =============================================================================
// Regression: clear() must never block on a done-semaphore
// =============================================================================

namespace {
// Everything the detached worker thread touches lives here, heap-allocated: if clear()
// deadlocks (the bug under test), the thread stays blocked inside it forever and must not
// reference destroyed objects while the remaining tests run, so a failing test leaks the
// fixture (process teardown reclaims it); a passing one destroys it. A C handler over a
// 2048-sample stream with a driver ratio, whose waits sleep on the chunks' semaphores.
struct ClearDeadlockFixture {
    anira_test::SizingSession m_handler{
        anira_test::sizing_model({{.m_elements = 2048}}, {{.m_elements = 2048}}, 2),
        anira_test::sizing_contract(
            anira_test::sizing_host_blocks(2048, 48000),
            anira_test::sizing_model({{.m_elements = 2048}}, {{.m_elements = 2048}}, 2),
            40.0,
            0.5)};
    std::atomic<bool> m_cleared{false};
};
}  // namespace

TEST(SessionElementClearTest, ClearWithBlockingRatioDoesNotFreeze) {
    auto fixture = std::make_unique<ClearDeadlockFixture>();
    ASSERT_EQ(fixture->m_handler.prepared(), ANIRA_OK) << fixture->m_handler.message();
    SessionElement* const session = anira_test::session_of(fixture->m_handler.handler()).get();
    ASSERT_NE(session, nullptr);

    // Mixed signal state: one struct carries a completion and a count a withdrawn waiter left
    // on its semaphore, the others neither. clear() reads and clears the completion words
    // alone and never touches a semaphore — a blind acquire() on a count-0 semaphore blocks
    // forever, since the callers' quiesce_session() guarantees no inference thread will
    // signal this session again.
    CompletionWord& word = session->m_struct_pool[0]->m_completion;
    word.complete();
    word.semaphore().release();
    std::vector<uint32_t> waits_before;
    waits_before.reserve(session->m_struct_pool.size());
    for (const auto& chunk : session->m_struct_pool) {
        waits_before.push_back(chunk->m_completion.semaphore().waits());
    }

    ClearDeadlockFixture* const raw = fixture.get();
    std::thread([raw, session] {
        session->clear();
        raw->m_cleared.store(true, std::memory_order_release);
    }).detach();

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fixture->m_cleared.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    if (!fixture->m_cleared.load(std::memory_order_acquire)) {
        leak_intentionally(fixture.release());  // the thread may still be inside clear()
        FAIL() << "SessionElement::clear() deadlocked draining the done-semaphores "
                  "(blind acquire on a semaphore with count 0).";
    }
    // The free struct's word is clear, and no semaphore was called: the leftover count stays,
    // a spurious wake for the struct's next waiter.
    EXPECT_FALSE(word.done());
    for (size_t i = 0; i < session->m_struct_pool.size(); ++i) {
        EXPECT_EQ(session->m_struct_pool[i]->m_completion.semaphore().waits(), waits_before[i])
            << "struct " << i;
    }
}

// =============================================================================
// One-sided streaming regression tests (redo of the reverted PR #101, see #110)
//
// A generator has no streamable input (its inputs are all control parameters);
// an analyser has no streamable output (its results leave as non-streamable
// values). Both were broken at prepare() time: the generator hung / divided by
// zero on the reference input's size, the analyser segfaulted in
// sync_latencies() on an empty adjusted-latency vector. The reference stream is
// now first-class (an input or an output), so both prepare() correctly.
//
// Expected values are derived by comparison with an equivalent two-sided model
// prepared by the same code -- never hard-coded numbers -- so they are immune to
// float vs double rounding.
// =============================================================================

namespace {
// Generator: 4 control parameters in, a 2048-sample audio stream out.
anira::ModelConfig generator_model() {
    return anira_test::sizing_model({{.m_elements = 4, .m_hop = 0}}, {{.m_elements = 2048}}, 2);
}

// The generator's two-sided twin: a 2048-sample stream in and out. Same reference
// size (2048), so the driving-side inference count and the output side match.
anira::ModelConfig generator_twin_model(
    const std::optional<anira_test::SizingAnchor>& anchor = std::nullopt) {
    return anira_test::sizing_model({{.m_elements = 2048}}, {{.m_elements = 2048}}, 2, anchor);
}

// Analyser: a 2048-sample audio stream in plus one control parameter in, one
// non-streamable scalar out.
anira::ModelConfig analyser_model() {
    return anira_test::sizing_model({{.m_elements = 2048}, {.m_elements = 1, .m_hop = 0}},
                                    {{.m_elements = 1, .m_hop = 0}},
                                    2);
}

// The analyser's two-sided twin: identical input side, a 2048-sample streamable
// output instead of the scalar.
anira::ModelConfig analyser_twin_model() {
    return anira_test::sizing_model({{.m_elements = 2048}, {.m_elements = 1, .m_hop = 0}},
                                    {{.m_elements = 2048}},
                                    2);
}

SizingHostBlocks host_blocks(double block, double host_rate, bool smaller) {
    return SizingHostBlocks{.m_block = block, .m_host_rate = host_rate, .m_allow_smaller = smaller};
}

class OneSidedStreamingPrepareTest : public ::testing::TestWithParam<bool> {};
}  // namespace

TEST_P(OneSidedStreamingPrepareTest, GeneratorEqualsTwoSidedTwin) {
    bool const smaller = GetParam();
    SizingResult const gen =
        prepare_and_measure(generator_model(), host_blocks(512, 48000, smaller));
    SizingResult const twin =
        prepare_and_measure(generator_twin_model(), host_blocks(512, 48000, smaller));

    EXPECT_EQ(gen.m_latency, twin.m_latency);
    EXPECT_EQ(gen.m_num_structs, twin.m_num_structs);
    EXPECT_EQ(gen.m_receive, twin.m_receive);
    ASSERT_EQ(gen.m_send.size(), 1u);
    EXPECT_EQ(gen.m_send[0], 0u) << "A generator has no streamable input, so no send ring.";
    ASSERT_EQ(gen.m_latency.size(), 1u);
    EXPECT_GT(gen.m_latency[0], 0u) << "The streamable output still has a latency.";
}

TEST_P(OneSidedStreamingPrepareTest, AnalyserHasNoStreamLatency) {
    bool const smaller = GetParam();
    SizingResult const ana =
        prepare_and_measure(analyser_model(), host_blocks(512, 48000, smaller));
    SizingResult const twin =
        prepare_and_measure(analyser_twin_model(), host_blocks(512, 48000, smaller));

    ASSERT_EQ(ana.m_latency.size(), 1u);
    EXPECT_EQ(ana.m_latency[0], 0u) << "A non-streamable output carries no stream latency.";
    ASSERT_EQ(ana.m_receive.size(), 1u);
    EXPECT_EQ(ana.m_receive[0], 0u) << "A non-streamable output has no receive ring.";
    EXPECT_EQ(ana.m_send, twin.m_send) << "The input side is identical to the twin.";
    EXPECT_EQ(ana.m_num_structs, twin.m_num_structs);
}

// Issue #98: with allow_smaller_buffers the adjusted-latency pass collected entries for
// streamable outputs only and then indexed the synced vector by output tensor index --
// an empty vector when every output is non-streamable (crash in sync_latencies()), a
// short one for a mixed output list (out-of-bounds read into m_latency). Both passes
// now build one entry per output tensor. The models are the issue's (Silero-VAD
// shaped: probability + recurrent-state outputs); the oracle for the mixed case is the
// non-adjusted pass, which always handled non-streamable outputs correctly.
TEST_P(OneSidedStreamingPrepareTest, NonStreamableOutputsKeepLatencyIndexAligned) {
    bool const smaller = GetParam();
    // 576 samples moving 512 per inference beside a [2, 1, 128] state.
    const std::vector<SizingSlot> inputs{{.m_elements = 576, .m_hop = 512},
                                         {.m_elements = 256, .m_hop = 0}};
    SizingHostBlocks const host = host_blocks(512, 16000, smaller);

    // Case 1: every output non-streamable.
    SizingResult const all_static = prepare_and_measure(
        anira_test::sizing_model(inputs,
                                 {{.m_elements = 1, .m_hop = 0}, {.m_elements = 256, .m_hop = 0}},
                                 2),
        host);
    ASSERT_EQ(all_static.m_latency.size(), 2u);
    EXPECT_EQ(all_static.m_latency, (std::vector<unsigned int>{0, 0}))
        << "Non-streamable outputs carry no stream latency.";
    EXPECT_EQ(all_static.m_receive, (std::vector<size_t>{0, 0}))
        << "Non-streamable outputs have no receive rings.";

    // Case 2: a streamable result plus a non-streamable state tensor.
    anira::ModelConfig const mixed =
        anira_test::sizing_model(inputs,
                                 {{.m_elements = 1, .m_hop = 1}, {.m_elements = 256, .m_hop = 0}},
                                 2);
    SizingResult const adjusted = prepare_and_measure(mixed, host);
    SizingResult const plain = prepare_and_measure(mixed, host_blocks(512, 16000, false));
    ASSERT_EQ(adjusted.m_latency.size(), 2u);
    ASSERT_EQ(plain.m_latency.size(), 2u);
    EXPECT_EQ(adjusted.m_latency[1], 0u) << "The state tensor keeps a latency of 0.";
    EXPECT_EQ(adjusted.m_receive[1], 0u);
    EXPECT_GE(adjusted.m_latency[0], plain.m_latency[0])
        << "The smaller-buffer pass may only raise the streamed output's latency.";
    EXPECT_LE(adjusted.m_latency[0], plain.m_latency[0] + 512u)
        << "and by at most one host block -- anything else is an out-of-bounds read.";
    if (!smaller) { EXPECT_EQ(adjusted.m_latency, plain.m_latency); }
}

INSTANTIATE_TEST_SUITE_P(OneSidedStreaming,
                         OneSidedStreamingPrepareTest,
                         ::testing::Values(false, true),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "allow_smaller_buffers" : "static_buffer";
                         });

// Issue #235, step 9 of the realtime-inference workshop: a stateful model with one audio output
// (hop 2048, an internal latency of 2224) and its recurrent state as a State output, under host
// blocks of 512 at 44.1 kHz and a 20 ms budget. The inference queue is 1.25 hops (2560), so the
// session reports 2560 + 2224 = 4784; a non-streamed output must not round the queue up to two
// whole hops (4096 + 2224 = 6320).
TEST(SessionElementLatency, AStateOutputBesideOneStreamedOutputKeepsItsLatency) {
    SizingHostBlocks const host = host_blocks(512, 44100, false);
    constexpr double k_budget_ms = 20.0;
    constexpr int64_t k_internal = 2224;

    // The recurrent state as a declared State pair.
    anira::ModelConfig stateful = anira_test::custom_model(1);
    stateful.input(anira_test::stream_tensor("audio_in", 1, 2048, 2048));
    anira::TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 64).state_source("state_out");
    stateful.input(state_in);
    anira::TensorSpec audio_out = anira_test::stream_tensor("audio_out", 1, 2048, 2048);
    audio_out.latency(k_internal);
    stateful.output(audio_out);
    anira::TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 64);
    stateful.output(state_out);
    SizingResult const with_state = prepare_and_measure(stateful, host, k_budget_ms);
    EXPECT_EQ(with_state.m_latency, (std::vector<unsigned int>{4784, 0}));

    // A Static output in the state's place, first in the list.
    SizingResult const with_static = prepare_and_measure(
        anira_test::sizing_model({{.m_elements = 2048}},
                                 {{.m_elements = 64, .m_hop = 0}, {.m_elements = 2048}},
                                 1,
                                 std::nullopt,
                                 {0, k_internal}),
        host,
        k_budget_ms);
    EXPECT_EQ(with_static.m_latency, (std::vector<unsigned int>{0, 4784}));
}

// Several Streamed outputs meet on the grid of 1/g hops, g the gcd of their hops, not at whole
// hops. The workshop's timing (hop 2048, host blocks of 512 at 44.1 kHz, a 20 ms budget) puts the
// queue at 1.25 hops: two outputs of hop 2048 are coherent at 2560 already and report 2560 +
// 2224 = 4784 and 2560, where whole hops made it 6320 and 4096; beside an output of hop 512
// (g = 512) the queue is 640 samples of it, where whole hops made it 1024.
TEST(SessionElementLatency, StreamedOutputsMeetOnTheGcdGrid) {
    SizingHostBlocks const host = host_blocks(512, 44100, false);
    constexpr double k_budget_ms = 20.0;
    constexpr int64_t k_internal = 2224;

    SizingResult const equal_hops =
        prepare_and_measure(anira_test::sizing_model({{.m_elements = 2048}},
                                                     {{.m_elements = 2048}, {.m_elements = 2048}},
                                                     1,
                                                     std::nullopt,
                                                     {k_internal, 0}),
                            host,
                            k_budget_ms);
    EXPECT_EQ(equal_hops.m_latency, (std::vector<unsigned int>{2560 + k_internal, 2560}));

    SizingResult const quarter_hop =
        prepare_and_measure(anira_test::sizing_model({{.m_elements = 2048}},
                                                     {{.m_elements = 2048}, {.m_elements = 512}},
                                                     1,
                                                     std::nullopt,
                                                     {k_internal, 0}),
                            host,
                            k_budget_ms);
    EXPECT_EQ(quarter_hop.m_latency, (std::vector<unsigned int>{2560 + k_internal, 640}));
}

// The generator hang (#101): with allow_smaller_buffers the buffer-ratio countdown
// never terminated. Run the prepare on a detached thread against a deadline. A failing test
// leaks the fixture -- if prepare ever hangs again the detached thread must not touch a
// destroyed fixture (same pattern as SessionElementClearTest); a passing one destroys it.
namespace {
struct GeneratorPrepareFixture {
    std::optional<anira_test::SizingSession> m_handler;
    std::atomic<bool> m_prepared{false};
};
}  // namespace

TEST(OneSidedStreamingPrepareStandalone, GeneratorPrepareTerminates) {
    auto fixture = std::make_unique<GeneratorPrepareFixture>();
    GeneratorPrepareFixture* const raw = fixture.get();
    std::thread([raw] {
        raw->m_handler.emplace(generator_model(),
                               anira_test::sizing_contract(host_blocks(512, 48000, true),
                                                           generator_model(),
                                                           10.0,
                                                           0.0));
        raw->m_prepared.store(true, std::memory_order_release);
    }).detach();

    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fixture->m_prepared.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    if (!fixture->m_prepared.load(std::memory_order_acquire)) {
        leak_intentionally(fixture.release());  // the thread may still be inside prepare
        FAIL() << "prepare did not terminate for a generator with smaller blocks allowed (the "
                  "buffer-ratio countdown divided by the non-streamable reference input's size "
                  "0).";
    }
    ASSERT_TRUE(fixture->m_handler.has_value());
    if (fixture->m_handler.has_value()) {
        EXPECT_EQ(fixture->m_handler->prepared(), ANIRA_OK) << fixture->m_handler->message();
    }
}

TEST(OneSidedStreamingPrepareStandalone, ExplicitOutputReferenceEqualsInputReference) {
    // A two-sided model with equal input/output stream sizes: anchoring input 0 or output 0
    // gives the same ratios and hence the same result.
    SizingResult const by_input =
        prepare_and_measure(generator_twin_model(), host_blocks(2048, 48000, true));
    SizingResult const by_output = prepare_and_measure(
        generator_twin_model(anira_test::SizingAnchor{.m_is_input = false, .m_index = 0}),
        host_blocks(2048, 48000, true));

    EXPECT_EQ(by_input.m_latency, by_output.m_latency);
    EXPECT_EQ(by_input.m_num_structs, by_output.m_num_structs);
    EXPECT_EQ(by_input.m_send, by_output.m_send);
    EXPECT_EQ(by_input.m_receive, by_output.m_receive);
}

namespace {
// The status of a handler's create over the model, beside the pass-through on the custom row:
// an anchor the model config cannot have is refused there (ANIRA_ERROR_CONFIG), before any
// prepare.
anira_status create_status(const anira::ModelConfig& model) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_pipeline* pipeline = nullptr;
    anira_status status = anira_pipeline_create(&pipeline, &err);
    if (status != ANIRA_OK) { return status; }
    anira_test::add_passthrough(pipeline);
    const std::array<const anira_model_config*, 1> variants{model.native()};
    status = anira_pipeline_add_inference(pipeline, variants.data(), 1, nullptr, 0, &err);
    if (status == ANIRA_OK) {
        const anira_test::Context context(2);
        anira_handler* handler = nullptr;
        status = anira_handler_create(context.m_context, pipeline, &handler, &err);
        anira_handler_destroy(handler);
    }
    anira_pipeline_destroy(pipeline);
    return status;
}

anira::ModelConfig anchored_at(anira::ModelConfig model, const std::string& name) {
    model.anchor(name);
    return model;
}
}  // namespace

TEST(OneSidedStreamingPrepareStandalone, InvalidReferenceIsRefused) {
    // An explicit non-streamable input anchor on a generator.
    EXPECT_EQ(create_status(anchored_at(generator_model(), "in0")), ANIRA_ERROR_CONFIG);
    // An explicit non-streamable output anchor on an analyser.
    EXPECT_EQ(create_status(anchored_at(analyser_model(), "out0")), ANIRA_ERROR_CONFIG);
    // A name that is no tensor, both directions.
    EXPECT_EQ(create_status(anchored_at(generator_twin_model(), "in5")), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(create_status(anchored_at(generator_twin_model(), "out5")), ANIRA_ERROR_CONFIG);
    // No streamable tensor anywhere: a model only an Async contract runs (#318), which create
    // takes and a Hard prepare refuses, naming the missing stream.
    const anira::ModelConfig scalars = anira_test::sizing_model({{.m_elements = 4, .m_hop = 0}},
                                                                {{.m_elements = 1, .m_hop = 0}},
                                                                2);
    EXPECT_EQ(create_status(scalars), ANIRA_OK);
    const anira_test::Context context(2);
    anira_test::Handler handler(context, scalars);
    ASSERT_NE(handler.m_handler, nullptr) << handler.m_err.message;
    const anira::ContractHandle contract(anira::Hard{.host_block_min = 2048,
                                                     .host_block_max = 2048,
                                                     .host_rate = 48000,
                                                     .budget = std::chrono::milliseconds(1)});
    EXPECT_EQ(handler.prepare(contract), ANIRA_ERROR_CONFIG);
    EXPECT_NE(std::string(handler.m_err.message).find("no Streamed tensor"), std::string::npos)
        << handler.m_err.message;
}

// The contract-neutral part of a session on its own (#315): the core builds and prepares a
// session without a Hard half, over the form, the processor runner and the plan of a prepared
// handler's session. It has no Hard stream, runs on the inference threads, publishes its plan
// table, builds one chunk per instance and stamps a chunk from the table; the core releases it.
TEST(SessionWithoutHardStream, IsBuiltAndPreparedWithoutAHardContract) {
    const anira_test::Context context(2);
    anira_test::Handler handler(context, anira_test::mono_stream_model());
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    anira_handler& prepared = *handler.m_handler;
    const std::shared_ptr<SessionElement> hard_session = anira_test::session_of(&prepared);
    ASSERT_NE(hard_session, nullptr);
    ASSERT_TRUE(hard_session->has_hard_stream());
    ASSERT_FALSE(hard_session->m_plans.empty());
    const SessionElement::PlanSlot& hard_plan = *hard_session->m_plans.front();
    ASSERT_TRUE(hard_plan.m_registered) << "the pass-through engine is the pipeline's own";
    ASSERT_FALSE(prepared.m_pipeline.m_engines.empty());

    // One plan over the handler's engine with the record of its first plan, as the handler asks
    // for it: the core's pool serves it from the loaded model of the Hard session.
    engine::PlanRequest request;
    request.m_source = engine::Source::Registered;
    request.m_variant = hard_plan.m_variant;
    request.m_model = hard_plan.m_loaded->model();
    request.m_carrier = prepared.m_pipeline.m_engines.front();
    request.m_context = prepared.m_context;
    request.m_loaded = std::make_shared<engine::DescriptorLoaded>(
        request.m_carrier,
        0U,
        std::make_shared<const anira_model_config>(
            capi::clone_model_config(prepared.m_pipeline.m_variants.front())));
    std::vector<engine::PlanRequest> requests;
    requests.push_back(std::move(request));
    const VariantBounds bounds{
        .m_internal_latency = std::vector<size_t>(hard_session->num_outputs(), 0),
        .m_max_instances = 2};

    const std::shared_ptr<SessionElement> session =
        Core::create_session(nullptr,
                             *prepared.m_pp,
                             bounds,
                             prepared.m_derived,
                             nullptr,
                             std::move(requests),
                             prepared.m_context->m_config);
    ASSERT_NE(session, nullptr);
    EXPECT_EQ(Core::get_num_sessions(), 2);
    EXPECT_FALSE(session->has_hard_stream());
    EXPECT_EQ(session->execution(), ANIRA_EXECUTION_WORKER);
    EXPECT_TRUE(session->uses_inference_threads());
    EXPECT_FALSE(session->on_driver_thread());
    EXPECT_FALSE(session->one_chunk_at_a_time());
    EXPECT_FALSE(session->own_executor());
    EXPECT_EQ(session->m_num_instances, 2U);
    ASSERT_EQ(session->m_plans.size(), 1U);
    EXPECT_EQ(session->m_plans.front()->m_loaded, hard_plan.m_loaded)
        << "the pool serves the record the Hard session loaded";

    Core::prepare_session(session);
    EXPECT_TRUE(session->m_initialized.load());
    // One chunk per instance, each over the form's tensors, free, at its entry.
    EXPECT_EQ(session->m_num_structs, size_t{session->m_num_instances});
    ASSERT_EQ(session->m_struct_pool.size(), session->m_num_structs);
    for (size_t entry = 0; entry < session->m_struct_pool.size(); ++entry) {
        const SessionElement::ThreadSafeStruct& chunk = *session->m_struct_pool[entry];
        EXPECT_EQ(chunk.m_entry, entry);
        EXPECT_TRUE(chunk.m_free.load());
        ASSERT_EQ(chunk.m_input_tensors.size(), session->num_inputs());
        ASSERT_EQ(chunk.m_output_tensors.size(), session->num_outputs());
        const std::vector<int64_t>& dims = prepared.m_derived.m_inputs.front().m_dims;
        ASSERT_EQ(chunk.m_input_tensors.front().ndim, dims.size());
        for (size_t axis = 0; axis < dims.size(); ++axis) {
            EXPECT_EQ(chunk.m_input_tensors.front().shape[axis], dims[axis]) << "axis " << axis;
        }
        EXPECT_NE(chunk.m_input_tensors.front().handle.host.ptr, nullptr);
    }

    // The published plan table: a chunk is stamped from it with the selected plan and counts on
    // the plan's slot until its worker side is done.
    {
        const std::optional<SessionElement::PlanLease> lease = session->claim_plans();
        if (!lease.has_value()) {
            ADD_FAILURE() << "no lease on a table nobody reads";
            Core::release_session(session);
            return;
        }
        ASSERT_EQ(lease->data().m_slots.size(), 1U);
        SessionElement::ThreadSafeStruct& chunk = *session->m_struct_pool.front();
        session->stamp_selected_plan(chunk, lease->data());
        EXPECT_EQ(chunk.m_plan, 0U);
        EXPECT_EQ(chunk.m_slot, session->m_plans.front().get());
        EXPECT_EQ(session->m_plans.front()->active_chunks(), 1U);
        chunk.leave_slot();
        EXPECT_EQ(session->m_plans.front()->active_chunks(), 0U);
    }
    // Without a Hard stream a switch to another variant starts the state over.
    EXPECT_EQ(session->stamp_state_epoch(0), 0U);
    EXPECT_EQ(session->stamp_state_epoch(1), 1U);

    // The wait-free clear resets the free chunks alone: there is no stream to clear.
    SessionElement::ThreadSafeStruct& used = *session->m_struct_pool.front();
    used.m_time_stamp = 7;
    used.m_completion.complete();
    session->clear();
    EXPECT_EQ(used.m_time_stamp, 0U);
    EXPECT_FALSE(used.m_completion.done());

    Core::release_session(session);
    EXPECT_EQ(Core::get_num_sessions(), 1);
}

// A chunk's block is sized with every product and sum checked (#341): two buffers that fit the
// address space one by one but not together are refused (StatusError ANIRA_ERROR_CONFIG naming the
// slot), never wrapped into a smaller block, for any session.
TEST(SessionElementChunk, ABlockPastTheAddressSpaceIsRefused) {
    capi::DerivedSpec half;
    half.m_dtype = ANIRA_DTYPE_U8;
    half.m_dims = {static_cast<int64_t>(SIZE_MAX / 2 > INT64_MAX ? INT64_MAX : SIZE_MAX / 2)};
    const std::vector<capi::DerivedSpec> inputs{half};
    const std::vector<capi::DerivedSpec> outputs{half, half};
    try {
        const SessionElement::ThreadSafeStruct chunk(inputs,
                                                     outputs,
                                                     std::vector<bool>{false},
                                                     std::vector<bool>{false, false},
                                                     host_chunk_storage(),
                                                     64);
        ADD_FAILURE() << "a block past the address space was built";
    } catch (const StatusError& error) {
        EXPECT_EQ(error.status(), ANIRA_ERROR_CONFIG);
        EXPECT_NE(std::string(error.what()).find("address space"), std::string::npos)
            << error.what();
    }
}

// An Async session (#341): install_jobs gives it its job table and prepare() builds the table's
// parallel chunks, every one free; a claim takes a free chunk within the count and a release gives
// it back; a chunk stamped with a slot its job already counts on copies the plan's facts and takes
// no count of its own.
TEST(SessionWithJobs, ItsPoolIsTheTablesParallelChunks) {
    capi::Ports inputs{0};
    capi::Ports outputs{0};
    capi::ProcessorRunner runner{nullptr, inputs, outputs};
    const capi::Derived derived;
    auto session = std::make_shared<SessionElement>(0,
                                                    nullptr,
                                                    runner,
                                                    std::vector<size_t>{},
                                                    derived,
                                                    nullptr,
                                                    1);
    EXPECT_FALSE(session->has_jobs());
    session->install_jobs(std::make_unique<scheduler::JobTable>(scheduler::JobForm{}, 3, 4, 1));
    ASSERT_TRUE(session->has_jobs());
    EXPECT_EQ(session->jobs().parallel(), 3U);
    EXPECT_EQ(session->jobs().max_tickets(), 4U);
    session->prepare();
    EXPECT_EQ(session->m_num_structs, 3U);
    ASSERT_EQ(session->m_struct_pool.size(), 3U);
    EXPECT_EQ(session->free_job_chunks(), 3U);

    std::vector<uint32_t> entries;
    for (int i = 0; i < 3; ++i) {
        uint32_t entry = 99;
        ASSERT_TRUE(session->claim_job_chunk(entry));
        EXPECT_FALSE(session->m_struct_pool[entry]->m_free.load());
        entries.push_back(entry);
    }
    std::ranges::sort(entries);
    EXPECT_EQ(entries, (std::vector<uint32_t>{0, 1, 2})) << "three chunks, each once";
    uint32_t none = 99;
    EXPECT_FALSE(session->claim_job_chunk(none)) << "every chunk runs a job";
    EXPECT_EQ(none, 99U);
    EXPECT_EQ(session->free_job_chunks(), 0U);
    session->release_job_chunk(1);
    EXPECT_EQ(session->free_job_chunks(), 1U);
    uint32_t again = 99;
    ASSERT_TRUE(session->claim_job_chunk(again));
    EXPECT_EQ(again, 1U);
    for (const uint32_t entry : entries) { session->release_job_chunk(entry); }
    EXPECT_EQ(session->free_job_chunks(), 3U);

    SessionElement::PlanSlot slot;
    slot.m_variant = 2;
    slot.m_engine = ANIRA_ENGINE_ONNXRUNTIME;
    SessionElement::ThreadSafeStruct& chunk = *session->m_struct_pool.front();
    SessionElement::stamp_counted_slot(chunk, 7, &slot);
    EXPECT_EQ(chunk.m_plan, 7U);
    EXPECT_EQ(chunk.m_slot, &slot);
    EXPECT_EQ(chunk.m_variant, 2U);
    EXPECT_EQ(chunk.m_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_EQ(slot.active_chunks(), 0U) << "the job's submit holds the count";
    SessionElement::stamp_counted_slot(chunk, 0, nullptr);
    EXPECT_EQ(chunk.m_slot, nullptr);
    EXPECT_EQ(chunk.m_engine, ANIRA_ENGINE_NONE);
}

namespace {

/// A session without a Hard half, built through the core over a prepared C handler's form,
/// processor runner and plan record and made for `owner` (nullptr for none): registered
/// (Core::create_session), its registered plan's handle prepared with the session's own executor as
/// the handler prepares a registered engine's, and not yet prepared itself (Core::prepare_session);
/// nullptr when the handler has no session. Its request is not marked Async (PlanRequest::m_async),
/// so the session shares the Hard handler's loaded model, as a C Async handler never does; the
/// tests that use it run no call on a shared slot.
std::shared_ptr<SessionElement> session_without_hard_stream(anira_handler& prepared,
                                                            const anira_handler* owner) {
    const std::shared_ptr<SessionElement> hard_session = anira_test::session_of(&prepared);
    if (hard_session == nullptr) { return nullptr; }
    const SessionElement::PlanSlot& hard_plan = *hard_session->m_plans.front();
    engine::PlanRequest request;
    request.m_source = engine::Source::Registered;
    request.m_variant = hard_plan.m_variant;
    request.m_model = hard_plan.m_loaded->model();
    request.m_carrier = prepared.m_pipeline.m_engines.front();
    request.m_context = prepared.m_context;
    request.m_loaded = std::make_shared<engine::DescriptorLoaded>(
        request.m_carrier,
        0U,
        std::make_shared<const anira_model_config>(
            capi::clone_model_config(prepared.m_pipeline.m_variants.front())));
    std::vector<engine::PlanRequest> requests;
    requests.push_back(std::move(request));
    const VariantBounds bounds{
        .m_internal_latency = std::vector<size_t>(hard_session->num_outputs(), 0),
        .m_max_instances = ANIRA_INSTANCES_AUTO};
    std::shared_ptr<SessionElement> session = Core::create_session(owner,
                                                                   *prepared.m_pp,
                                                                   bounds,
                                                                   prepared.m_derived,
                                                                   nullptr,
                                                                   std::move(requests),
                                                                   prepared.m_context->m_config);
    SessionElement::PlanSlot& plan = *session->m_plans.front();
    plan.m_prepared = plan.m_loaded->prepare(
        engine::PrepareRequest{.m_exclusive = true, .m_own_executor = true, .m_info = nullptr});
    return session;
}

}  // namespace

// The executors of a session without a Hard half (#315): the inference threads run a stateful
// one's chunks on its own executor, as they run a held Hard session's, though the run list does
// not hold it (one chunk in its pool keeps it at one). Built and prepared through the core over a
// prepared stateful handler's form, processor runner and plan record; its plan's handle is
// prepared with an own executor as the handler prepares a registered engine's, and one chunk runs
// there. The context starts no threads: a thread of the test's own takes the chunk.
TEST(SessionWithoutHardStream, AStatefulOneRunsItsChunkOnItsOwnExecutor) {
    const anira_test::Context context(0);
    anira::ModelConfig model = anira_test::mono_stream_model();
    model.state(ANIRA_MODEL_STATEFUL);
    anira_test::Handler handler(context, model);
    ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK) << handler.m_err.message;
    anira_handler& prepared = *handler.m_handler;
    const std::shared_ptr<SessionElement> hard_session = anira_test::session_of(&prepared);
    ASSERT_NE(hard_session, nullptr);
    ASSERT_TRUE(hard_session->one_chunk_at_a_time())
        << "a stateful worker Hard session's chunks run one at a time";
    const std::shared_ptr<SessionElement> session = session_without_hard_stream(prepared, nullptr);
    ASSERT_NE(session, nullptr);
    EXPECT_FALSE(session->has_hard_stream());
    EXPECT_TRUE(session->stateful());
    EXPECT_TRUE(session->own_executor());
    EXPECT_TRUE(session->inference_threads_run_own_executor());
    EXPECT_FALSE(session->one_chunk_at_a_time()) << "the run list's hold is the Hard stream's";
    EXPECT_EQ(session->m_num_instances, 1U);
    const SessionElement::PlanSlot& plan = *session->m_plans.front();
    Core::prepare_session(session);
    ASSERT_EQ(session->m_struct_pool.size(), 1U) << "one chunk: one inference at a time";

    // One chunk of the session, stamped from the published table and pushed on its ring as the
    // driver thread pushes one, on a run list of the test's own with a unit posted for it: the
    // thread names the session's own executor and the engine runs (a stateful plan has no shared
    // slot, so the claim loop on the shared slots would complete the chunk as zeros).
    SessionElement::ThreadSafeStruct& chunk = *session->m_struct_pool.front();
    chunk.m_free.store(false);
    {
        const std::optional<SessionElement::PlanLease> lease = session->claim_plans();
        if (!lease.has_value()) {
            ADD_FAILURE() << "no lease on a table nobody reads";
            Core::release_session(session);
            return;
        }
        session->stamp_selected_plan(chunk, lease->data());
    }
    chunk.m_dispatch_generation = session->m_generation.load();
    chunk.m_state_epoch = session->stamp_state_epoch(chunk.m_variant);
    chunk.m_completed_as_zeros = false;
    ASSERT_EQ(chunk.m_slot, &plan);
    ASSERT_TRUE(session->m_actor.push(scheduler::ChunkRef{.m_entry = chunk.m_entry}));
    scheduler::RunLists lists;
    scheduler::RunList& list = lists.m_realtime;
    list.add(*session);
    list.post(1);
    {
        scheduler::InferenceThread thread(lists, ANIRA_WAIT_SPIN_BACKOFF);
        EXPECT_TRUE(thread.execute());
    }
    list.remove(*session);
    EXPECT_TRUE(chunk.m_completion.done());
    EXPECT_FALSE(chunk.m_completed_as_zeros) << "the own executor ran the engine";
    EXPECT_EQ(session->m_active_inferences->load(), 0);
    EXPECT_EQ(plan.active_chunks(), 0U);
    EXPECT_EQ(session->m_rt->rt_error(), ANIRA_OK);
    EXPECT_EQ(plan.m_engine_generation, chunk.m_dispatch_generation)
        << "the plan's first inference of the stream reset its engine and adopted the stamp";

    Core::release_session(session);
    EXPECT_EQ(Core::get_num_sessions(), 1);
}

// An Async session counts in the Hard reserve's facts from its prepare on, not from its
// registration (Core::create_session), so that the reserve's Warning is the prepare's that makes
// the reserve cover the threads (#342: "that prepare logs a Warning"). Two realtime threads and
// three Hard sessions of one inference each; an Async session built through the core over the first
// Hard handler's form, processor runner and plan record (as above) is registered and not yet
// prepared while the third Hard handler's destroy leaves the other two reserving both threads:
// that destroy finds no Async work there and stays silent, and the Async session's prepare warns.
// No engine or processor code runs between a C handler's registration and its prepare (a log sink
// may, for the edge cost's Info record, but only where a plan is dropped), so a session built by
// hand holds that window open.
TEST(SessionWithoutHardStream, CountsInTheReserveFromItsPrepareOn) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const anira_test::Context context(anira_test::Context::Groups{.m_realtime = 2, .m_normal = 1},
                                      ANIRA_LOG_WARNING);
    anira::ModelConfig stateful = anira_test::mono_stream_model();
    stateful.state(ANIRA_MODEL_STATEFUL);
    anira_test::Handler first(context, stateful);
    ASSERT_EQ(first.prepare(anira_test::explicit_contract()), ANIRA_OK) << first.m_err.message;
    anira_test::Handler second(context, anira_test::mono_stream_model(anira_test::k_block, 1));
    ASSERT_EQ(second.prepare(anira_test::explicit_contract()), ANIRA_OK) << second.m_err.message;
    std::optional<anira_test::Handler> third;
    third.emplace(context, anira_test::mono_stream_model(anira_test::k_block, 1));
    ASSERT_EQ(third->prepare(anira_test::explicit_contract()), ANIRA_OK) << third->m_err.message;
    ASSERT_NE(Core::hard_reserve(), nullptr);
    ASSERT_EQ(Core::hard_reserve()->hard(), 3U);

    const std::shared_ptr<SessionElement> session =
        session_without_hard_stream(*first.m_handler, nullptr);
    ASSERT_NE(session, nullptr);
    ASSERT_FALSE(session->has_hard_stream());

    third.reset();
    EXPECT_EQ(Core::hard_reserve()->hard(), 2U);
    EXPECT_FALSE(collector.has("reserve all", "native"))
        << "a change before the Async session's prepare warned for it";

    session->install_jobs(std::make_unique<scheduler::JobTable>(scheduler::JobForm{}, 1, 2, 1));
    Core::prepare_session(session);
    EXPECT_EQ(anira_test::count_records(collector, "reserve all 2 realtime threads", "native"), 1U)
        << "the Async session's prepare made the reserve cover the threads";
    Core::release_session(session);
}

// A re-prepare to an Async session gives its handler's held places (Core::ReserveHold) back at the
// Async session's prepare, before the groups' start re-reads the Warning: an Async session takes
// none, so the count of Hard inferences falls there, inside the hold, and the held place does not
// make the reserve cover the one realtime thread beside the new Async work. Built by hand as above
// (no model passes both a Hard and an Async contract in this pre-release, so no C handler takes
// this path yet): the hold of the Hard handler's one place, then an Async session made for that
// handler and prepared.
TEST(SessionWithoutHardStream, AnAsyncReprepareGivesTheHeldPlacesBackAtItsPrepare) {
    ASSERT_TRUE(anira_test::fresh_core());
    anira_test::RecordCollector collector;
    const anira_test::Context context(anira_test::Context::Groups{.m_realtime = 1, .m_normal = 1},
                                      ANIRA_LOG_WARNING);
    anira::ModelConfig stateful = anira_test::mono_stream_model();
    stateful.state(ANIRA_MODEL_STATEFUL);
    anira_test::Handler hard(context, stateful);
    ASSERT_EQ(hard.prepare(anira_test::explicit_contract()), ANIRA_OK) << hard.m_err.message;
    ASSERT_NE(Core::hard_reserve(), nullptr);
    ASSERT_EQ(Core::hard_reserve()->hard(), 1U);
    {
        const Core::ReserveHold hold(hard.m_handler);
        EXPECT_EQ(Core::hard_reserve()->hard(), 1U) << "the hold keeps the place counted";
        const std::shared_ptr<SessionElement> session =
            session_without_hard_stream(*hard.m_handler, hard.m_handler);
        ASSERT_NE(session, nullptr);
        session->install_jobs(std::make_unique<scheduler::JobTable>(scheduler::JobForm{}, 1, 2, 1));
        Core::prepare_session(session);
        EXPECT_EQ(Core::hard_reserve()->hard(), 0U)
            << "the Async session's prepare did not give the held place back";
        EXPECT_FALSE(collector.has("reserve all", "native"))
            << "the held place counted at the Async session's start";
        Core::release_session(session);
    }
    EXPECT_EQ(Core::hard_reserve()->hard(), 0U);
}

// The mark of a thread that runs a chunk (#307, #319): a session names the C handler it was made
// for, and ChunkMark::runs_chunk_of answers true for the handler of every session whose mark the
// calling thread holds, the innermost and each one outside it, and false for any other handler
// and on any other thread. A mark gives the chain back to the one outside it when it ends.
TEST(ChunkMark, NamesTheHandlersWhoseSessionsTheThreadRunsAChunkOf) {
    const anira_test::Context context(2);
    anira_test::Handler first(context, anira_test::mono_stream_model());
    anira_test::Handler second(context, anira_test::mono_stream_model());
    ASSERT_EQ(first.prepare(anira_test::explicit_contract()), ANIRA_OK) << first.m_err.message;
    ASSERT_EQ(second.prepare(anira_test::explicit_contract()), ANIRA_OK) << second.m_err.message;
    const std::shared_ptr<SessionElement> first_session = anira_test::session_of(first.m_handler);
    const std::shared_ptr<SessionElement> second_session = anira_test::session_of(second.m_handler);
    ASSERT_NE(first_session, nullptr);
    ASSERT_NE(second_session, nullptr);
    EXPECT_EQ(first_session->m_handler, first.m_handler);
    EXPECT_EQ(second_session->m_handler, second.m_handler);
    const anira_handler& one = *first.m_handler;
    const anira_handler& two = *second.m_handler;
    // What another thread answers for `handler` meanwhile.
    const auto elsewhere = [](const anira_handler& handler) {
        bool marked = true;
        std::thread([&marked, &handler] { marked = ChunkMark::runs_chunk_of(handler); }).join();
        return marked;
    };

    EXPECT_FALSE(ChunkMark::runs_chunk_of(one));
    EXPECT_FALSE(ChunkMark::runs_chunk_of(two));
    {
        const ChunkMark outer(*first_session);
        EXPECT_TRUE(ChunkMark::runs_chunk_of(one));
        EXPECT_FALSE(ChunkMark::runs_chunk_of(two));
        EXPECT_FALSE(elsewhere(one)) << "another thread runs no chunk";
        {
            const ChunkMark inner(*second_session);
            EXPECT_TRUE(ChunkMark::runs_chunk_of(two));
            EXPECT_TRUE(ChunkMark::runs_chunk_of(one)) << "the outer mark is in the chain";
        }
        EXPECT_TRUE(ChunkMark::runs_chunk_of(one));
        EXPECT_FALSE(ChunkMark::runs_chunk_of(two)) << "the inner mark gave the chain back";
    }
    EXPECT_FALSE(ChunkMark::runs_chunk_of(one));
    EXPECT_FALSE(ChunkMark::runs_chunk_of(two));
}
