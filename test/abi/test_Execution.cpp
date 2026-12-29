// The execution of a Hard contract (#266, #268): ANIRA_EXECUTION_WORKER runs a handler's
// inferences on the inference threads; ANIRA_EXECUTION_INLINE runs them on the driver thread,
// inside the Hard entry that completes the hop, on an executor of the handler's own, without the
// latency's queue term; ANIRA_EXECUTION_AUTO, the default, takes inline where every promise and
// every plan's inline load allow it, worker otherwise. Its surface (the C setter and getter, the
// contract file's key,
// anira::Hard), what an inline prepare builds (an own executor, a load without shared slots, the
// pass on the preparing thread, the resolved driver_ratio, the hooks' bits, the Warning for an
// engine without the real-time promise), and the stream: every inference inside its call, in
// order, every pre_process of a call before its inferences, the same samples as worker's at a
// latency without the queue term, no miss under any block sequence of the range, no clock read
// and no wait on the success path. Counts, orders, exact streams and thread identities; never a
// time. Its real-time proof (#267): the run of realtime_run.h inline on a real-time-safe engine
// and on the repository's registered engines that promise it, and worker's wait under a driver
// ratio, inside RealtimeSanitizer's scope (the desktop-tests-rtsan leg), and the death of an
// engine that promises and locks in its reset and of a promised hook that allocates.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <anira/compat/v2.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <ratio>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../../examples/benchmark/advanced-benchmark/ClearEngine.h"
#include "../../extras/models/BypassEngine.h"
#include "../../extras/models/model_files.h"
#include "../support/log_record_collector.h"
#include "float_face.h"
#include "handler_support.h"
#include "realtime_run.h"
#include "scheduler/Core.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::Context;
using anira_test::explicit_contract;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_custom;
using anira_test::k_rate;
using anira_test::mono_stream_model;

/// A C engine, under anira.v2.custom unless an id is given: the pass-through (output i a copy of
/// input i) that records what anira tells it. The load's shared slots and the prepares' flags
/// (ANIRA_PREPARE_OWN_EXECUTOR among them), and how many prepared handles and loaded models were
/// given back (control thread); per call whether it ran on the thread the test names as its
/// driver thread, on the handler's own executor (ANIRA_ENGINE_CALL_OWN_EXECUTOR, instance 0), and
/// the resets. Its descriptor's flags are the constructor's (ANIRA_ENGINE_FLAG_REALTIME_SAFE by
/// default: the body allocates, locks and blocks on nothing). Declared before the Handler that
/// runs it.
class RecordingEngine {
public:
    explicit RecordingEngine(uint32_t flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE,
                             const char* id = k_custom)
        : m_flags(flags), m_id(id) {}
    ~RecordingEngine() { anira_custom_engine_destroy(m_engine); }
    RecordingEngine(const RecordingEngine&) = delete;
    RecordingEngine& operator=(const RecordingEngine&) = delete;
    RecordingEngine(RecordingEngine&&) = delete;
    RecordingEngine& operator=(RecordingEngine&&) = delete;

    /// The engine object, created under anira.v2.custom on the first call.
    anira_custom_engine* engine() {
        if (m_engine == nullptr) {
            anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
            desc.user_data = this;
            desc.flags = m_flags;
            desc.process = process_slot;
            desc.reset = reset_slot;
            desc.load = load_slot;
            desc.unload = unload_slot;
            desc.prepare = prepare_slot;
            desc.unprepare = unprepare_slot;
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(anira_custom_engine_create(m_id, &desc, &m_engine, &err), ANIRA_OK)
                << err.message;
        }
        return m_engine;
    }

    /// The calls of the stream run from here on: the thread the test drives from.
    void expect_driver(std::thread::id driver) noexcept { m_driver = driver; }

    /// The id the engine object is created under.
    const char* id() const noexcept { return m_id; }

    int m_spin_ms = 0;  ///< every call spins this long before it copies

    std::mutex m_book;                       ///< the control thread's records below
    std::vector<uint32_t> m_instances_seen;  ///< anira_engine_load_info.instances per load
    std::vector<bool> m_own_executor_seen;   ///< ANIRA_PREPARE_OWN_EXECUTOR per prepare
    std::vector<uint32_t> m_flags_seen;      ///< anira_prepare_info.flags per prepare
    std::atomic<int> m_unloads{0};           ///< loaded models given back
    std::atomic<int> m_unprepares{0};        ///< prepared handles given back

    std::atomic<int> m_calls{0};             ///< process calls
    std::atomic<int> m_own_calls{0};         ///< with ANIRA_ENGINE_CALL_OWN_EXECUTOR, instance 0
    std::atomic<int> m_off_driver_calls{0};  ///< on another thread than expect_driver's
    std::atomic<int> m_resets{0};

private:
    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        auto* self = static_cast<RecordingEngine*>(user_data);
        self->m_calls.fetch_add(1);
        if (self->m_spin_ms > 0) {
            // A busy wait, so the call takes at least this long on any machine: an inference time
            // with a lower bound. It reads the clock and nothing else.
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(self->m_spin_ms);
            while (std::chrono::steady_clock::now() < until) {}
        }
        if ((ctx->flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U && ctx->instance == 0) {
            self->m_own_calls.fetch_add(1);
        }
        if (std::this_thread::get_id() != self->m_driver) { self->m_off_driver_calls.fetch_add(1); }
        return anira_test::passthrough(*ctx);
    }

    static void ANIRA_CALL reset_slot(const anira_engine_ctx* /*ctx*/,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
        static_cast<RecordingEngine*>(user_data)->m_resets.fetch_add(1);
    }

    static anira_status ANIRA_CALL load_slot(const anira_engine_load_info* info,
                                             void* user_data,
                                             void** /*out_loaded*/) noexcept {
        auto* self = static_cast<RecordingEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_instances_seen.push_back(info->instances);
        return ANIRA_OK;
    }

    static void ANIRA_CALL unload_slot(void* /*loaded*/, void* user_data) noexcept {
        static_cast<RecordingEngine*>(user_data)->m_unloads.fetch_add(1);
    }

    static void ANIRA_CALL unprepare_slot(void* /*prepared*/, void* user_data) noexcept {
        static_cast<RecordingEngine*>(user_data)->m_unprepares.fetch_add(1);
    }

    static anira_status ANIRA_CALL prepare_slot(const anira_prepare_info* info,
                                                void* /*loaded*/,
                                                void* user_data,
                                                void** /*out_prepared*/) noexcept {
        auto* self = static_cast<RecordingEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_own_executor_seen.push_back((info->flags & ANIRA_PREPARE_OWN_EXECUTOR) != 0U);
        self->m_flags_seen.push_back(info->flags);
        return ANIRA_OK;
    }

    uint32_t m_flags;
    const char* m_id;
    std::thread::id m_driver = std::this_thread::get_id();
    anira_custom_engine* m_engine = nullptr;
};

/// A Hard contract over `block`-sample host blocks of the mono stream at k_rate, an explicit 5 ms
/// budget without a warm-up, in `execution`.
anira::ContractHandle contract_of(anira_execution execution,
                                  uint32_t block = k_block,
                                  double driver_ratio = ANIRA_DRIVER_RATIO_AUTO) {
    anira::ContractHandle contract = explicit_contract(block, k_rate, ANIRA_MISS_ZEROS);
    contract.hard_execution(execution);
    contract.hard_driver_ratio(driver_ratio);
    return contract;
}

/// The plan rows of a prepared handler.
std::vector<anira_plan_info> rows_of(const anira_handler* handler) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    EXPECT_NE(report, nullptr);
    uint32_t count = anira_plan_report_num_plans(report);
    std::vector<anira_plan_info> rows(count);
    EXPECT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
              ANIRA_OK);
    return rows;
}

/// One block through anira_handler_process, in place, on the mono stream; the status.
anira_status process_inplace(anira_handler* handler, std::vector<float>& block) {
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    size_t delivered = 0;
    return anira_handler_process(handler, &io, 0, &io, 0, &delivered);
}

/// The samples `count` after `first` of a ramp that never repeats a value in a test's length.
std::vector<float> ramp_from(size_t first, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) { out[i] = static_cast<float>(first + i + 1) / 65536.0F; }
    return out;
}

/// Streams `blocks` (sample counts, in order) through an inline handler's ordinary process call
/// and checks every call: ANIRA_OK (never a miss), every output sample the input delayed by the
/// handler's reported latency. Returns the engine calls each process call made.
std::vector<int> stream_inline(anira_handler* handler,
                               RecordingEngine& engine,
                               std::span<const size_t> blocks) {
    anira_test::DelayLine line(anira_handler_get_latency(handler, 0));
    std::vector<int> calls;
    calls.reserve(blocks.size());
    size_t position = 0;
    for (size_t call = 0; call < blocks.size(); ++call) {
        std::vector<float> block = ramp_from(position, blocks[call]);
        position += blocks[call];
        const std::vector<float> expected = line.next(block);
        const int before = engine.m_calls.load();
        EXPECT_EQ(process_inplace(handler, block), ANIRA_OK) << "call " << call;
        calls.push_back(engine.m_calls.load() - before);
        for (size_t i = 0; i < block.size(); ++i) {
            if (block[i] != expected[i]) {
                ADD_FAILURE() << "call " << call << " of " << blocks.size() << ", sample " << i
                              << ": " << block[i] << ", expected " << expected[i];
                return calls;
            }
        }
    }
    return calls;
}

/// A record of the order of a processor's phases across the calls of one stream: 'P' for a
/// pre_process, 'I' for a before_inference. Written on the driver thread alone under inline.
struct PhaseLog {
    std::array<char, 4096> m_events{};
    std::atomic<size_t> m_size{0};

    void add(char event) noexcept {
        const size_t at = m_size.fetch_add(1);
        if (at < m_events.size()) { m_events[at] = event; }
    }
    std::string str() const { return {m_events.data(), std::min(m_size.load(), m_events.size())}; }
};

anira_status ANIRA_CALL logged_pre_process(const anira_processor_ctx* ctx,
                                           void* /*prepared*/,
                                           void* user_data) noexcept {
    static_cast<PhaseLog*>(user_data)->add('P');
    return anira_processor_default_pre_process(ctx);
}

anira_status ANIRA_CALL logged_before_inference(const anira_processor_ctx* /*ctx*/,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
    static_cast<PhaseLog*>(user_data)->add('I');
    return ANIRA_OK;
}

anira_status ANIRA_CALL quiet_hook(const anira_processor_ctx* /*ctx*/,
                                   void* /*prepared*/,
                                   void* /*user_data*/) noexcept {
    return ANIRA_OK;
}

/// A processor whose pre_process (the default fill) and before_inference log into `log`, every
/// phase promised real-time.
anira_processor_desc logging_processor(PhaseLog& log) {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &log;
    processor.pre_process = logged_pre_process;
    processor.before_inference = logged_before_inference;
    processor.realtime_phases =
        ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) |
        ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
        ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE) | ANIRA_PHASE_BIT(ANIRA_PHASE_RESET);
    return processor;
}

/// A processor that fills both inference hooks (doing nothing) with the bits `realtime_phases`.
anira_processor_desc hook_processor(uint32_t realtime_phases) {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.before_inference = quiet_hook;
    processor.after_inference = quiet_hook;
    processor.realtime_phases = realtime_phases;
    return processor;
}

constexpr uint32_t k_hook_bits =
    ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) | ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE);

/// A pass-through whose process allocates (and frees) on every call: real-time unsafe on purpose.
class AllocatingEngine : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        auto* volatile scratch = new (std::nothrow) int(1);
        delete scratch;
        return anira_test::passthrough(ctx);
    }
};

/// Output 0 a copy of input 0; output 1 (Static, one element) the block's peak, max |x|.
class PeakEngine : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* in = anira_tensor_data_f32(&ctx.inputs[0]);
        float* out = anira_tensor_data_f32(&ctx.outputs[0]);
        float* peak = anira_tensor_data_f32(&ctx.outputs[1]);
        if (in == nullptr || out == nullptr || peak == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        float largest = 0.0F;
        for (size_t i = 0; i < anira_test::elements_of(ctx.inputs[0]); ++i) {
            out[i] = in[i];
            largest = std::max(largest, std::abs(in[i]));
        }
        peak[0] = largest;
        return ANIRA_OK;
    }
};

/// Input 0 the stream, input 1 the State pair's input half; output 0 the stream plus the
/// state's first value, output 1 the State output half: that value plus one. The state counts the
/// inferences of the stream since it started.
class CountingStateEngine : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* in = anira_tensor_data_f32(&ctx.inputs[0]);
        const float* state_in = anira_tensor_data_f32(&ctx.inputs[1]);
        float* out = anira_tensor_data_f32(&ctx.outputs[0]);
        float* state_out = anira_tensor_data_f32(&ctx.outputs[1]);
        if (in == nullptr || state_in == nullptr || out == nullptr || state_out == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < anira_test::elements_of(ctx.inputs[0]); ++i) {
            out[i] = in[i] + state_in[0];
        }
        state_out[0] = state_in[0] + 1.0F;
        return ANIRA_OK;
    }
};

/// Output 0 a copy of input 0 (hop 512); output 1 (hop 256) every second sample of it.
class DecimatingEngine : public anira_test::GateEngine {
public:
    anira_status run(const anira_engine_ctx& ctx) noexcept override {
        const float* in = anira_tensor_data_f32(&ctx.inputs[0]);
        float* out = anira_tensor_data_f32(&ctx.outputs[0]);
        float* half = anira_tensor_data_f32(&ctx.outputs[1]);
        if (in == nullptr || out == nullptr || half == nullptr) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < anira_test::elements_of(ctx.inputs[0]); ++i) { out[i] = in[i]; }
        for (size_t i = 0; i < anira_test::elements_of(ctx.outputs[1]); ++i) {
            half[i] = in[2 * i];
        }
        return ANIRA_OK;
    }
};

/// mono_stream_model() with a Static output "peak" of one element.
anira::ModelConfig peak_model() {
    anira::ModelConfig model = mono_stream_model();
    model.output(anira_test::static_tensor("peak", {1}));
    return model;
}

/// mono_stream_model() with a declared State pair of two elements, inputs [in, state_in] and
/// outputs [out, state_out].
anira::ModelConfig counting_state_model() {
    anira::ModelConfig model = mono_stream_model();
    anira::TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 2);
    EXPECT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    anira::TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 2);
    model.input(state_in);
    model.output(state_out);
    return model;
}

/// mono_stream_model() with a second Streamed output "half" of a fixed window of 256: one hop of
/// input gives 512 samples of "out" and 256 of "half".
anira::ModelConfig two_hops_model() {
    anira::ModelConfig model = mono_stream_model();
    model.output(anira_test::stream_tensor("half", 1, k_block / 2, k_block / 2));
    return model;
}

/// A processor whose pre_process fails (ANIRA_ERROR_ENGINE) at its call `m_at` (0 the first),
/// the default fill run first so the input rings stay aligned.
struct FailingPreProcess {
    int m_at = -1;
    std::atomic<int> m_seen{0};
};

anira_status ANIRA_CALL failing_pre_process(const anira_processor_ctx* ctx,
                                            void* /*prepared*/,
                                            void* user_data) noexcept {
    auto* failing = static_cast<FailingPreProcess*>(user_data);
    const anira_status filled = anira_processor_default_pre_process(ctx);
    if (failing->m_seen.fetch_add(1) == failing->m_at) { return ANIRA_ERROR_ENGINE; }
    return filled;
}
/// A before_inference that calls anira_handler_reset on `m_handler` at its inference `m_at` (0
/// the first), on the driver thread inside the call: a reset from a hook.
struct ResettingHook {
    anira_handler* m_handler = nullptr;
    int m_at = -1;
    std::atomic<int> m_seen{0};
};

anira_status ANIRA_CALL resetting_before_inference(const anira_processor_ctx* /*ctx*/,
                                                   void* /*prepared*/,
                                                   void* user_data) noexcept {
    auto* hook = static_cast<ResettingHook*>(user_data);
    if (hook->m_seen.fetch_add(1) == hook->m_at) { anira_handler_reset(hook->m_handler); }
    return ANIRA_OK;
}

/// The death-test style for one scope, the one before restored at its end: a later death test of
/// the binary runs in the style it was given.
class DeathTestStyle {
public:
    explicit DeathTestStyle(const char* style) : m_before(GTEST_FLAG_GET(death_test_style)) {
        GTEST_FLAG_SET(death_test_style, style);
    }
    ~DeathTestStyle() { GTEST_FLAG_SET(death_test_style, m_before); }
    DeathTestStyle(const DeathTestStyle&) = delete;
    DeathTestStyle& operator=(const DeathTestStyle&) = delete;
    DeathTestStyle(DeathTestStyle&&) = delete;
    DeathTestStyle& operator=(DeathTestStyle&&) = delete;

private:
    std::string m_before;
};

/// A processor of that before_inference alone, promised real-time.
anira_processor_desc resetting_processor(ResettingHook& hook) {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &hook;
    processor.before_inference = resetting_before_inference;
    processor.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE);
    return processor;
}

/// A C engine under anira.v2.custom whose process is the pass-through and whose reset locks a
/// mutex: real-time unsafe on purpose. Its descriptor's flags are the constructor's; the resets
/// are counted. Declared before the Handler that runs it.
class LockingResetEngine {
public:
    explicit LockingResetEngine(uint32_t flags) {
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.user_data = this;
        desc.flags = flags;
        desc.process = anira_test::passthrough_process;
        desc.reset = reset_slot;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_custom_engine_create(k_custom, &desc, &m_engine, &err), ANIRA_OK)
            << err.message;
    }
    ~LockingResetEngine() { anira_custom_engine_destroy(m_engine); }
    LockingResetEngine(const LockingResetEngine&) = delete;
    LockingResetEngine& operator=(const LockingResetEngine&) = delete;
    LockingResetEngine(LockingResetEngine&&) = delete;
    LockingResetEngine& operator=(LockingResetEngine&&) = delete;

    const anira_custom_engine* engine() const noexcept { return m_engine; }

    // What the reset counts through its user data: mutable, so that a const engine counts.
    mutable std::atomic<int> m_resets{0};

private:
    static void ANIRA_CALL reset_slot(const anira_engine_ctx* /*ctx*/,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
        const auto* self = static_cast<const LockingResetEngine*>(user_data);
        const std::scoped_lock lock(self->m_mutex);
        self->m_resets.fetch_add(1);
    }

    mutable std::mutex m_mutex;
    anira_custom_engine* m_engine = nullptr;
};

/// An inference hook that allocates (and frees) on every call, real-time unsafe on purpose; it
/// counts its calls in the std::atomic<int> its user data names.
anira_status ANIRA_CALL allocating_hook(const anira_processor_ctx* /*ctx*/,
                                        void* /*prepared*/,
                                        void* user_data) noexcept {
    auto* volatile scratch = new (std::nothrow) int(1);
    delete scratch;
    static_cast<std::atomic<int>*>(user_data)->fetch_add(1);
    return ANIRA_OK;
}

/// A processor whose before_inference and after_inference are that hook, counting into `calls`,
/// with the promise `realtime_phases`.
anira_processor_desc allocating_hook_processor(std::atomic<int>& calls, uint32_t realtime_phases) {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &calls;
    processor.before_inference = allocating_hook;
    processor.after_inference = allocating_hook;
    processor.realtime_phases = realtime_phases;
    return processor;
}

/// The run of realtime_run.h on `handler` under `run`, without a meter: under RealtimeSanitizer
/// its check is the process surviving it.
void take_the_run(anira_test::RunHandler& handler, const anira_test::RunExecution& run) {
    anira_test::NoMeter meter;
    anira_test::drive_every_shape(handler, run, meter);
}

}  // namespace

// ---- the surface -------------------------------------------------------------------------------

// AUTO is the enum's zero, as the default of every anira enum that has one: a zeroed field or a
// value-initialised anira_execution reads "not resolved", never worker by accident.
static_assert(anira_execution{} == ANIRA_EXECUTION_AUTO, "AUTO is anira_execution's zero");

TEST(AbiExecution, AZeroedExecutionReadsAuto) {
    anira_execution execution = ANIRA_EXECUTION_HYBRID;
    std::memset(&execution, 0, sizeof(execution));
    EXPECT_EQ(execution, ANIRA_EXECUTION_AUTO);
    anira_plan_info row{};
    std::memset(&row, 0, sizeof(row));
    EXPECT_EQ(static_cast<anira_execution>(row.execution), ANIRA_EXECUTION_AUTO);
    const anira_plan_info none = ANIRA_PLAN_INFO_INIT;
    EXPECT_EQ(none.execution, static_cast<uint32_t>(ANIRA_EXECUTION_AUTO))
        << "no plan: nothing resolved";
}

TEST(AbiExecution, TheContractSaysAutoUntilSet) {
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(k_block, k_block, k_rate, &contract, &err), ANIRA_OK)
        << err.message;
    anira_execution execution = ANIRA_EXECUTION_FORCE32;
    ASSERT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
    EXPECT_EQ(execution, ANIRA_EXECUTION_AUTO) << "never set: the default";
    for (const anira_execution value : {ANIRA_EXECUTION_INLINE,
                                        ANIRA_EXECUTION_WORKER,
                                        ANIRA_EXECUTION_HYBRID,
                                        ANIRA_EXECUTION_AUTO}) {
        EXPECT_EQ(anira_contract_hard_set_execution(contract, value), ANIRA_OK);
        ASSERT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
        EXPECT_EQ(execution, value) << "the getter returns what was stored";
    }
    ASSERT_EQ(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_INLINE), ANIRA_OK);
    for (const auto value : {4, 7, 0x7ffffffe}) {
        EXPECT_EQ(anira_contract_hard_set_execution(contract, static_cast<anira_execution>(value)),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << value;
        ASSERT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
        EXPECT_EQ(execution, ANIRA_EXECUTION_INLINE) << "a refusal stores nothing";
    }
    EXPECT_EQ(anira_contract_hard_set_execution(nullptr, ANIRA_EXECUTION_INLINE),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_execution(contract, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_contract_hard_execution(nullptr, &execution), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract_destroy(contract);

    anira_contract* async = nullptr;
    ASSERT_EQ(anira_contract_create_async(&async, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(anira_contract_hard_set_execution(async, ANIRA_EXECUTION_INLINE),
              ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_execution(async, &execution), ANIRA_ERROR_WRONG_CONTRACT);
    anira_contract_destroy(async);
}

TEST(AbiExecution, AContractFileSpellsItAsAWord) {
    const auto execution_of = [](const std::string& entry, anira_status expected = ANIRA_OK) {
        std::string text = R"({"hard": {"budget": {"ms": 5}, "warmup": "none")";
        if (!entry.empty()) { text += ", " + entry; }
        text += "}}";
        anira_contract* contract = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status =
            anira_contract_from_json(text.c_str(), text.size(), &contract, &err);
        EXPECT_EQ(status, expected) << entry << ": " << err.message;
        anira_execution execution = ANIRA_EXECUTION_FORCE32;
        if (contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
        }
        anira_contract_destroy(contract);
        return execution;
    };
    EXPECT_EQ(execution_of(""), ANIRA_EXECUTION_AUTO) << "an absent key is the default";
    EXPECT_EQ(execution_of(R"("execution": "worker")"), ANIRA_EXECUTION_WORKER);
    EXPECT_EQ(execution_of(R"("execution": "inline")"), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(execution_of(R"("execution": "hybrid")"), ANIRA_EXECUTION_HYBRID);
    EXPECT_EQ(execution_of(R"("execution": "auto")"), ANIRA_EXECUTION_AUTO);
    for (const char* refused :
         {R"("execution": "Auto")", R"("execution": "Inline")", R"("execution": 1)"}) {
        EXPECT_EQ(execution_of(refused, ANIRA_ERROR_JSON), ANIRA_EXECUTION_FORCE32) << refused;
    }
}

TEST(AbiExecution, TheCppContractCarriesIt) {
    EXPECT_EQ(anira::Hard{}.execution, ANIRA_EXECUTION_AUTO);
    const anira::ContractHandle unset(
        anira::Hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate});
    EXPECT_EQ(unset.hard().execution, ANIRA_EXECUTION_AUTO);
    anira::Hard hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate};
    hard.execution = ANIRA_EXECUTION_INLINE;
    const anira::ContractHandle forced(hard);
    EXPECT_EQ(forced.hard().execution, ANIRA_EXECUTION_INLINE) << "the read-back";
    anira::ContractHandle set(
        anira::Hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate});
    set.hard_execution(ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(set.hard().execution, ANIRA_EXECUTION_INLINE);
    set.hard_execution(ANIRA_EXECUTION_AUTO);
    EXPECT_EQ(set.hard().execution, ANIRA_EXECUTION_AUTO);
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange) an unknown value on purpose
    EXPECT_THROW(set.hard_execution(static_cast<anira_execution>(7)), anira::Error);
}

// ---- what an inline prepare builds -------------------------------------------------------------

// The driver ratio left to the execution resolves to 0.5 under inline and to 0 under worker; an
// explicit share is kept as it is, under either.
TEST(AbiExecution, TheDriverRatioResolvesWithTheExecution) {
    const Context context(0);
    const auto resolved = [&context](anira_execution execution, double ratio) {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(execution, k_block, ratio)), ANIRA_OK)
            << handler.m_err.message;
        return anira_handler_get_driver_ratio(handler.m_handler);
    };
    EXPECT_EQ(resolved(ANIRA_EXECUTION_INLINE, ANIRA_DRIVER_RATIO_AUTO), 0.5);
    EXPECT_EQ(resolved(ANIRA_EXECUTION_WORKER, ANIRA_DRIVER_RATIO_AUTO), 0.0);
    EXPECT_EQ(resolved(ANIRA_EXECUTION_INLINE, 0.25), 0.25);
    EXPECT_EQ(resolved(ANIRA_EXECUTION_INLINE, 0.0), 0.0);
    EXPECT_EQ(resolved(ANIRA_EXECUTION_INLINE, 1.0), 1.0);
}

// The engine of a stateless inline handler builds one executor of its own over a load without a
// shared slot (ANIRA_PREPARE_OWN_EXECUTOR, no ANIRA_PREPARE_EXCLUSIVE, instances 0), and is
// never reset; a stateful one's prepare carries ANIRA_PREPARE_EXCLUSIVE beside it, and its
// engine is reset once per stream, at the stream's first inference. A worker handler of a
// stateless model runs on the shared slots (no ANIRA_PREPARE_OWN_EXECUTOR).
TEST(AbiExecution, AnInlineHandlerBuildsOneExecutorOfItsOwn) {
    const Context context(0);
    {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{0}))
            << "no shared slot an inline handler would never use";
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true}));
        EXPECT_EQ(engine.m_flags_seen, (std::vector<uint32_t>{ANIRA_PREPARE_OWN_EXECUTOR}))
            << "stateless: no EXCLUSIVE";
        const std::array<size_t, 8>
            blocks{k_block, k_block, k_block, k_block, k_block, k_block, k_block, k_block};
        stream_inline(handler.m_handler, engine, blocks);
        anira_handler_reset(handler.m_handler);
        stream_inline(handler.m_handler, engine, blocks);
        EXPECT_EQ(engine.m_calls.load(), 16);
        EXPECT_EQ(engine.m_own_calls.load(), 16) << "every call on the own executor, instance 0";
        EXPECT_EQ(engine.m_resets.load(), 0) << "a stateless model's engine is never reset";
    }
    {
        RecordingEngine engine;
        anira::ModelConfig model = mono_stream_model();
        model.state(ANIRA_MODEL_STATEFUL);
        Handler handler(context, model, {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{0}));
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true}));
        EXPECT_EQ(engine.m_flags_seen,
                  (std::vector<uint32_t>{ANIRA_PREPARE_EXCLUSIVE | ANIRA_PREPARE_OWN_EXECUTOR}));
        const std::array<size_t, 4> blocks{k_block, k_block, k_block, k_block};
        stream_inline(handler.m_handler, engine, blocks);
        EXPECT_EQ(engine.m_resets.load(), 1) << "the stream's first inference";
        anira_handler_reset(handler.m_handler);
        stream_inline(handler.m_handler, engine, blocks);
        EXPECT_EQ(engine.m_resets.load(), 2) << "the new stream's first inference";
        EXPECT_EQ(engine.m_own_calls.load(), 8);
    }
    {
        const Context pool(2);
        RecordingEngine engine;
        Handler handler(pool, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{false}));
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{2})) << "the model's two slots";
    }
}

// A filled inference hook runs on the driver thread under inline, so it needs its bit in
// realtime_phases there (ANIRA_ERROR_CONFIG naming the phase); under worker it needs none.
TEST(AbiExecution, AnInlineHookNeedsItsRealtimeBit) {
    const Context context(2);
    RecordingEngine engine;
    const std::array<anira_processor_desc, 1> unpromised{hook_processor(0)};
    Handler handler(context, mono_stream_model(), {}, unpromised, engine.engine());
    EXPECT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_ERROR_CONFIG);
    const std::string message = handler.m_err.message;
    EXPECT_NE(message.find("before_inference"), std::string::npos) << message;
    EXPECT_NE(message.find("ANIRA_EXECUTION_INLINE"), std::string::npos) << message;
    EXPECT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << handler.m_err.message;

    RecordingEngine promising;
    const std::array<anira_processor_desc, 1> promised{hook_processor(k_hook_bits)};
    Handler kept(context, mono_stream_model(), {}, promised, promising.engine());
    EXPECT_EQ(kept.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK) << kept.m_err.message;
}

// Forced inline runs on an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE, with one Warning that
// names the plan; an engine with the promise gets none.
TEST(AbiExecution, AnUnpromisedEngineRunsInlineWithAWarning) {
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    {
        RecordingEngine engine(/*flags=*/0);
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "without ANIRA_ENGINE_FLAG_REALTIME_SAFE, plan 0",
                                            "native"),
                  1U);
#endif
        const std::array<size_t, 4> blocks{k_block, k_block, k_block, k_block};
        stream_inline(handler.m_handler, engine, blocks);
        EXPECT_EQ(engine.m_own_calls.load(), 4) << "it runs all the same";
    }
    {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_test::count_records(collector,
                                            "without ANIRA_ENGINE_FLAG_REALTIME_SAFE",
                                            "native"),
                  0U);
    }
}

// An inline handler's add_variant names the added plans whose engine does not promise
// ANIRA_ENGINE_FLAG_REALTIME_SAFE, in the prepare's record opened by the entry's name; a promising
// engine's add, and a worker handler's, write none.
TEST(AbiExecution, AnAddedVariantNamesItsUnpromisedEngines) {
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    const anira::ModelConfig variant = mono_stream_model();
    const auto added_records = [&context, &variant](uint32_t flags,
                                                    anira_execution execution) -> size_t {
        RecordingEngine engine(flags);
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(execution)), ANIRA_OK) << handler.m_err.message;
        anira_test::RecordCollector collector;
        uint32_t index = 0;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_handler_add_variant(handler.m_handler, variant.native(), &index, &err),
                  ANIRA_OK)
            << err.message;
        EXPECT_EQ(index, 1U);
        return anira_test::count_records(collector,
                                         "anira_handler_add_variant: execution inline on an engine "
                                         "without ANIRA_ENGINE_FLAG_REALTIME_SAFE, plan 1 (",
                                         "native");
    };
#ifdef ENABLE_LOGGING
    EXPECT_EQ(added_records(0, ANIRA_EXECUTION_INLINE), 1U);
#endif
    EXPECT_EQ(added_records(ANIRA_ENGINE_FLAG_REALTIME_SAFE, ANIRA_EXECUTION_INLINE), 0U);
    EXPECT_EQ(added_records(0, ANIRA_EXECUTION_WORKER), 0U);
}

// An inline handler needs no inference thread: on a context without a pool its measured prepare
// runs the warm-up pass on the preparing thread (every engine call there), and the plan's row has
// the figure; a context with a pool starts no inference thread for it.
TEST(AbiExecution, AnInlinePrepareMeasuresOnThePreparingThread) {
    {
        const Context context(0);
        RecordingEngine engine;
        engine.expect_driver(std::this_thread::get_id());
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira::Hard hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate};
        hard.execution = ANIRA_EXECUTION_INLINE;
        ASSERT_EQ(handler.prepare(anira::ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
        EXPECT_GT(engine.m_calls.load(), 0) << "the pass ran";
        EXPECT_EQ(engine.m_off_driver_calls.load(), 0) << "every pass inference on this thread";
        EXPECT_EQ(engine.m_own_calls.load(), engine.m_calls.load());
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        const anira_plan_info& row = rows[0];
        EXPECT_NE(row.warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_NONE));
        EXPECT_GT(row.measured_ms, 0.0);
        EXPECT_EQ(row.rt_parallel, 1U);
        const std::array<size_t, 4> blocks{k_block, k_block, k_block, k_block};
        stream_inline(handler.m_handler, engine, blocks);
        EXPECT_EQ(engine.m_off_driver_calls.load(), 0);
    }
    {
        // The pool of this context, natively, would be started by a worker prepare. The core is
        // freed first, so no inference thread of an earlier test of the binary runs.
        ASSERT_TRUE(anira_test::fresh_core());
        ASSERT_EQ(anira::scheduler::InferenceThread::get_num_loop_active(), 0U);
        const Context context(2);
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira::scheduler::InferenceThread::get_num_loop_active(), 0U)
            << "no inference thread was started for an inline handler";
    }
}

// ---- the stream --------------------------------------------------------------------------------

// The differential: the same input through a worker handler and a forced-inline one gives the
// same samples, each at its own latency, and the two latencies differ by the queue term (one
// host block at this budget: 5 ms of a 10.7 ms block). Inline returns ANIRA_OK from the first
// call on, never ANIRA_MISSED, and every engine call ran on the driver thread, on the own executor.
TEST(AbiExecution, InlineGivesWorkersStreamWithoutTheQueueTerm) {
    constexpr size_t k_blocks = 32;
    std::vector<float> input;
    for (size_t call = 0; call < k_blocks; ++call) {
        const std::vector<float> block = ramp_from(call * k_block, k_block);
        input.insert(input.end(), block.begin(), block.end());
    }
    const auto run = [&input](anira_execution execution, size_t& latency) {
        // A worker stream waits for each block's inference (ANIRA_WAIT_FOREVER) so that no block
        // misses; an inline one calls the ordinary entry on a context without a pool.
        const bool worker = execution == ANIRA_EXECUTION_WORKER;
        const Context context(worker ? 2 : 0);
        RecordingEngine engine;
        engine.expect_driver(std::this_thread::get_id());
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(execution)), ANIRA_OK) << handler.m_err.message;
        latency = anira_handler_get_latency(handler.m_handler, 0);
        std::vector<float> output;
        for (size_t call = 0; call < k_blocks; ++call) {
            std::vector<float> block(
                input.begin() + static_cast<std::ptrdiff_t>(call * k_block),
                input.begin() + static_cast<std::ptrdiff_t>((call + 1) * k_block));
            const std::array<float*, 1> planes{block.data()};
            const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
            size_t delivered = 0;
            const anira_status status =
                worker ? anira_handler_process_wait(handler.m_handler,
                                                    &io,
                                                    0,
                                                    &io,
                                                    0,
                                                    &delivered,
                                                    ANIRA_WAIT_FOREVER)
                       : anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
            EXPECT_EQ(status, ANIRA_OK) << "call " << call;
            output.insert(output.end(), block.begin(), block.end());
        }
        if (!worker) {
            EXPECT_EQ(engine.m_calls.load(), static_cast<int>(k_blocks));
            EXPECT_EQ(engine.m_off_driver_calls.load(), 0) << "every call on the driver thread";
            EXPECT_EQ(engine.m_own_calls.load(), static_cast<int>(k_blocks));
        }
        return output;
    };
    size_t worker_latency = 0;
    size_t inline_latency = 0;
    const std::vector<float> by_worker = run(ANIRA_EXECUTION_WORKER, worker_latency);
    const std::vector<float> by_inline = run(ANIRA_EXECUTION_INLINE, inline_latency);
    EXPECT_EQ(inline_latency, 0U) << "a block of one hop: no buffer-adaptation delay either";
    EXPECT_EQ(worker_latency - inline_latency, k_block) << "the queue term, one host block";
    ASSERT_EQ(by_worker.size(), input.size());
    ASSERT_EQ(by_inline.size(), input.size());
    for (size_t n = 0; n < input.size(); ++n) {
        const float worker_expected = n >= worker_latency ? input[n - worker_latency] : 0.0F;
        const float inline_expected = n >= inline_latency ? input[n - inline_latency] : 0.0F;
        ASSERT_EQ(by_worker[n], worker_expected) << "worker, sample " << n;
        ASSERT_EQ(by_inline[n], inline_expected) << "inline, sample " << n;
    }
}

// Every session whose inferences the inference threads run is sized for an idle inference thread's
// worst pickup under the pool's wait strategy (InferenceThread::worst_pickup), once per call, as a
// delay of a job's start (#297): a worker's, a stateful worker's (one instance) and a worker's on
// threads the host lends the pool (a context of 0 threads, whose sessions get the same margin); an
// inline session, whose call runs its inferences itself, for none. Host blocks of one hop, no
// driver ratio: a budget half the margin below one hop period is done inside the next call alone,
// and a call later with the pickup, so the latency is the calculator's at the budget and the
// margin, one host block later than the budget's alone. Under both wait strategies, each on a fresh
// core (the pool's strategy is its first user's).
TEST(AbiExecution, EverySessionOnTheInferenceThreadsIsSizedForThePickup) {
    constexpr double k_hop_period_ms = 1000.0 * k_block / k_rate;
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        const double margin_ms = anira::scheduler::InferenceThread::worst_pickup_ms(wait);
        ASSERT_GT(margin_ms, 0.0);
        const double budget_ms = k_hop_period_ms - (margin_ms / 2.0);
        for (const bool stateful : {false, true}) {
            SCOPED_TRACE(stateful ? "stateful worker" : "worker");
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(2, wait);
            RecordingEngine engine;
            anira::ModelConfig model = mono_stream_model();
            if (stateful) { model.state(ANIRA_MODEL_STATEFUL); }
            Handler handler(context, model, {}, {}, engine.engine());
            anira::ContractHandle contract =
                explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, 0.0, budget_ms);
            contract.hard_execution(ANIRA_EXECUTION_WORKER);
            ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
            const std::shared_ptr<anira::SessionElement> session =
                anira_test::session_of(handler.m_handler);
            ASSERT_NE(session, nullptr);
            EXPECT_EQ(session->m_num_instances, stateful ? 1U : 2U);
            // The budget apart from the margin, in anira::Budget's whole nanoseconds.
            EXPECT_NEAR(session->hard_stream().m_budget.peak(), budget_ms, 1e-6);
            EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms, margin_ms);
            const anira::LatencyCalculator alone(session->m_derived,
                                                 session->hard_stream().m_contract,
                                                 session->m_num_instances,
                                                 session->hard_stream().m_budget,
                                                 0.0);
            const anira::LatencyCalculator with_margin(session->m_derived,
                                                       session->hard_stream().m_contract,
                                                       session->m_num_instances,
                                                       session->hard_stream().m_budget,
                                                       margin_ms);
            EXPECT_TRUE(with_margin.is_feasible());
            EXPECT_EQ(alone.get_synced_output_latencies()[0], k_block)
                << "the budget alone: done inside the next call";
            EXPECT_EQ(with_margin.get_synced_output_latencies()[0], 2 * k_block)
                << "the pickup once: a call later";
            EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), 2 * k_block)
                << "the margin decides";
        }
        {
            // No warm-up runs (the explicit budget's), so the prepare needs no thread in its loop.
            SCOPED_TRACE("worker on threads the host lends");
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(0, wait);
            RecordingEngine engine;
            Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
            ASSERT_EQ(
                handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, 0.0, budget_ms)
                                    .hard_execution(ANIRA_EXECUTION_WORKER)),
                ANIRA_OK)
                << handler.m_err.message;
            const std::shared_ptr<anira::SessionElement> session =
                anira_test::session_of(handler.m_handler);
            ASSERT_NE(session, nullptr);
            EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms, margin_ms);
            EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), 2 * k_block)
                << "the margin decides";
        }
        {
            SCOPED_TRACE("inline");
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(2, wait);
            RecordingEngine engine;
            Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
            ASSERT_EQ(
                handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, 0.0, budget_ms)
                                    .hard_execution(ANIRA_EXECUTION_INLINE)),
                ANIRA_OK)
                << handler.m_err.message;
            const std::shared_ptr<anira::SessionElement> session =
                anira_test::session_of(handler.m_handler);
            ASSERT_NE(session, nullptr);
            EXPECT_EQ(session->hard_stream().m_pickup_margin_ms, 0.0)
                << "an inline call picks up nothing";
            EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U)
                << "a block of one hop: no buffer-adaptation delay, no queue term, no pickup";
        }
    }
}

// The margin is the pool's wait strategy's, and the pool's strategy is the core's first user's: a
// context that asks for another one later (a Warning the core writes) gets the core's strategy for
// its sessions, and the margin taken for it, both ways round. The session records the strategy
// (HardStream::m_pickup_wait), which tells the two apart where their margins are equal.
TEST(AbiExecution, ThePickupMarginFollowsThePoolsWaitStrategy) {
    for (const auto& [first, later] : {std::pair{ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING},
                                       std::pair{ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}}) {
        SCOPED_TRACE(first == ANIRA_WAIT_BLOCKING ? "blocking first" : "spin with backoff first");
        ASSERT_TRUE(anira_test::fresh_core());
        const Context core_user(2, first);
        const Context context(2, later);
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
            << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        EXPECT_EQ(session->hard_stream().m_pickup_wait, first) << "the core's strategy";
        EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms,
                         anira::scheduler::InferenceThread::worst_pickup_ms(first))
            << "the margin taken for it";
    }
}

// Every row of a plan report says the pickup margin its plan's latency is sized with
// (anira_plan_info.pickup_margin_ms, #303), the session's (HardStream::m_pickup_margin_ms): the
// worst pickup of the pool's wait strategy for a worker plan, a stateful one included, and 0 for an
// inline plan. Under both wait strategies, each set explicitly on a fresh core (the pool's strategy
// is its first user's). The rows of a variant added at run time carry the playing stream's margin,
// and a removed variant's row keeps what it said. An unprepared handler has no rows, and the row a
// caller starts from (ANIRA_PLAN_INFO_INIT) says 0. A caller whose header ends before the field
// gets its rows without it: the bytes behind its record keep what they held.
TEST(AbiExecution, EveryRowSaysThePickupMarginItsPlanIsSizedWith) {
    const anira_plan_info init = ANIRA_PLAN_INFO_INIT;
    EXPECT_EQ(init.pickup_margin_ms, 0.0);
    struct Case {
        const char* m_name;
        anira_execution m_execution;
        bool m_stateful;
    };
    const std::array<Case, 3> cases{{
        {.m_name = "worker", .m_execution = ANIRA_EXECUTION_WORKER, .m_stateful = false},
        {.m_name = "stateful worker", .m_execution = ANIRA_EXECUTION_WORKER, .m_stateful = true},
        {.m_name = "inline", .m_execution = ANIRA_EXECUTION_INLINE, .m_stateful = false},
    }};
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        const double margin_ms = anira::scheduler::InferenceThread::worst_pickup_ms(wait);
        ASSERT_GT(margin_ms, 0.0);
        for (const Case& c : cases) {
            SCOPED_TRACE(c.m_name);
            const double expected = c.m_execution == ANIRA_EXECUTION_INLINE ? 0.0 : margin_ms;
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(2, wait);
            RecordingEngine engine;
            anira::ModelConfig model = mono_stream_model();
            if (c.m_stateful) { model.state(ANIRA_MODEL_STATEFUL); }
            Handler handler(context, model, {}, {}, engine.engine());
            EXPECT_EQ(anira_handler_plan_report(handler.m_handler), nullptr) << "unprepared";
            ASSERT_EQ(handler.prepare(contract_of(c.m_execution)), ANIRA_OK)
                << handler.m_err.message;
            {
                const std::shared_ptr<anira::SessionElement> session =
                    anira_test::session_of(handler.m_handler);
                ASSERT_NE(session, nullptr);
                EXPECT_EQ(session->hard_stream().m_pickup_wait, wait);
                EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms, expected)
                    << "the one source";
            }
            for (const anira_plan_info& row : rows_of(handler.m_handler)) {
                EXPECT_EQ(row.execution, static_cast<uint32_t>(c.m_execution));
                EXPECT_DOUBLE_EQ(row.pickup_margin_ms, expected);
            }

            // A variant added at run time, then removed: its rows carry the stream's margin, and
            // keep it once marked removed.
            uint32_t index = 99;
            anira_error err = ANIRA_ERROR_INIT;
            ASSERT_EQ(anira_handler_add_variant(handler.m_handler, model.native(), &index, &err),
                      ANIRA_OK)
                << err.message;
            ASSERT_EQ(index, 1U);
            std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
            ASSERT_EQ(rows.size(), 2U);
            EXPECT_DOUBLE_EQ(rows[1].pickup_margin_ms, expected) << "an added variant's row";
            ASSERT_EQ(anira_handler_remove_variant(handler.m_handler, 1, &err), ANIRA_OK)
                << err.message;
            rows = rows_of(handler.m_handler);
            ASSERT_EQ(rows.size(), 2U);
            EXPECT_EQ(rows[1].state, static_cast<uint32_t>(ANIRA_PLAN_REMOVED));
            EXPECT_DOUBLE_EQ(rows[1].pickup_margin_ms, expected) << "a removed row keeps it";

            // A caller whose header ends before the margin: the execution in front of it is
            // written, the margin behind its record keeps what it held (room for one row of two
            // here, so the call says there are more).
            anira_plan_info short_row = ANIRA_PLAN_INFO_INIT;
            short_row.pickup_margin_ms = 7.0;
            uint32_t count = 1;
            EXPECT_EQ(anira_plan_report_plans(
                          anira_handler_plan_report(handler.m_handler),
                          static_cast<uint32_t>(offsetof(anira_plan_info, pickup_margin_ms)),
                          &count,
                          &short_row),
                      ANIRA_INCOMPLETE);
            EXPECT_EQ(count, 2U);
            EXPECT_EQ(short_row.execution, static_cast<uint32_t>(c.m_execution));
            EXPECT_EQ(short_row.pickup_margin_ms, 7.0) << "a field behind the header was written";
        }
    }
}

// The records print the margin a row carries: the plan report's line of every plan ("pickup
// margin 0.100 ms", 0 for an inline plan) and a worker plan's measurement record, at a prepare and
// for a plan add_variant brings, beside its load ("pickup margin 0.100 ms, counted once per
// call", as hybrid's record and the session's say it); an inline plan's record names none. Under
// both wait strategies, each set explicitly on a fresh core; the expected text is formatted from
// worst_pickup_ms (anira_test::pickup_text), since the margins differ per platform.
TEST(AbiExecution, TheRecordsNameThePickupMarginOfEveryPlan) {
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        const std::string pickup = anira_test::pickup_text(wait);
        {
            SCOPED_TRACE("worker");
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(2, wait, ANIRA_LOG_INFO);
            anira_test::RecordCollector collector;
            RecordingEngine engine;
            Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
            ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
                << handler.m_err.message;
            uint32_t index = 99;
            anira_error err = ANIRA_ERROR_INIT;
            ASSERT_EQ(anira_handler_add_variant(handler.m_handler,
                                                mono_stream_model().native(),
                                                &index,
                                                &err),
                      ANIRA_OK)
                << err.message;
#ifdef ENABLE_LOGGING
            const std::string line = "anira_handler_prepare: plan 0: variant 0, engine " +
                                     std::string(k_custom) +
                                     ", provider cpu, execution worker, budget 5.000 ms "
                                     "(explicit), pickup margin " +
                                     pickup + ", memory ";
            EXPECT_EQ(anira_test::count_records(collector, line.c_str(), "native"), 1U) << line;
            // The prepare's plan and the added one, the add's record under its own subject.
            const std::string record =
                "no warm-up; real-time factor 0.47 of 2 parallel inferences "
                "(load 0.23; pickup margin " +
                pickup +
                ", counted once per call) from the explicit budget 5.000 ms: "
                "unmeasured";
            EXPECT_EQ(anira_test::count_records(collector, record.c_str(), "native"), 2U) << record;
            const anira_test::RecordCollector::Record added =
                anira_test::find_record(collector,
                                        "anira_handler_add_variant: variants[1]: plan 1 (",
                                        "native");
            EXPECT_NE(added.m_message.find(record), std::string::npos) << added.m_message;
#endif
        }
        {
            SCOPED_TRACE("inline");
            ASSERT_TRUE(anira_test::fresh_core());
            const Context context(2, wait, ANIRA_LOG_INFO);
            anira_test::RecordCollector collector;
            RecordingEngine engine;
            Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
            ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
                << handler.m_err.message;
#ifdef ENABLE_LOGGING
            const std::string line = "anira_handler_prepare: plan 0: variant 0, engine " +
                                     std::string(k_custom) +
                                     ", provider cpu, execution inline, budget 5.000 ms "
                                     "(explicit), pickup margin 0.000 ms, memory ";
            EXPECT_EQ(anira_test::count_records(collector, line.c_str(), "native"), 1U) << line;
            const anira_test::RecordCollector::Record record =
                anira_test::find_record(collector, "execution inline (inline load", "native");
            EXPECT_EQ(record.m_message.find("pickup"), std::string::npos) << record.m_message;
#endif
        }
    }
}

// Through the ordinary entry, for host blocks of 1/4, 1, 3/2 and 4 hops: the engine runs every
// inference the call completes, inside the call (one call in four; one; one or two; four), the
// latency is the buffer adaptation's alone, (q - 1) / q hops, and every block is delivered.
TEST(AbiExecution, ACallRunsTheInferencesItCompletes) {
    struct Case {
        size_t m_block;
        size_t m_latency;
        std::vector<int> m_calls;  ///< engine calls per process call, the pattern repeating
    };
    const std::array<Case, 4> cases{{
        {.m_block = k_block / 4, .m_latency = 3 * k_block / 4, .m_calls = {0, 0, 0, 1}},
        {.m_block = k_block, .m_latency = 0, .m_calls = {1}},
        {.m_block = 3 * k_block / 2, .m_latency = k_block / 2, .m_calls = {1, 2}},
        {.m_block = 4 * k_block, .m_latency = 0, .m_calls = {4}},
    }};
    const Context context(0);
    for (const Case& c : cases) {
        RecordingEngine engine;
        engine.expect_driver(std::this_thread::get_id());
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(
            handler.prepare(contract_of(ANIRA_EXECUTION_INLINE, static_cast<uint32_t>(c.m_block))),
            ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), c.m_latency)
            << "block " << c.m_block;
        const std::vector<size_t> blocks(16, c.m_block);
        const std::vector<int> calls = stream_inline(handler.m_handler, engine, blocks);
        for (size_t call = 0; call < calls.size(); ++call) {
            EXPECT_EQ(calls[call], c.m_calls[call % c.m_calls.size()])
                << "block " << c.m_block << ", call " << call;
        }
        EXPECT_EQ(engine.m_off_driver_calls.load(), 0) << "block " << c.m_block;
    }
}

// Every pre_process of a call runs before its inferences (as under worker): a block of four hops
// forms four chunks, then runs four inferences.
TEST(AbiExecution, ACallFormsEveryChunkBeforeItsInferences) {
    const Context context(0);
    RecordingEngine engine;
    PhaseLog log;
    const std::array<anira_processor_desc, 1> processors{logging_processor(log)};
    Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE, 4 * k_block)), ANIRA_OK)
        << handler.m_err.message;
    const std::array<size_t, 3> blocks{4 * k_block, 4 * k_block, 4 * k_block};
    stream_inline(handler.m_handler, engine, blocks);
    EXPECT_EQ(log.str(), "PPPPIIIIPPPPIIIIPPPPIIII");
}

// #228's pattern over a range from 1 sample to a hop: no block misses under inline, and every
// sample is the input at the latency the range reports (P - 1 samples).
TEST(AbiExecution, AVaryingBlockSequenceNeverMisses) {
    const Context context(0);
    RecordingEngine engine;
    Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
    anira::Hard hard{.host_block_min = 1,
                     .host_block_max = k_block,
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_INLINE;
    ASSERT_EQ(handler.prepare(anira::ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
    EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), k_block - 1);
    const std::array<size_t, 12> pattern{512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3};
    std::vector<size_t> blocks;
    for (int round = 0; round < 40; ++round) {
        blocks.insert(blocks.end(), pattern.begin(), pattern.end());
    }
    stream_inline(handler.m_handler, engine, blocks);
}

// The _wait twins of an inline handler never wait, and need no inference thread: a finite timeout
// and ANIRA_WAIT_FOREVER deliver the block the call's own inference produced.
TEST(AbiExecution, TheTwinsOfAnInlineHandlerNeverWait) {
    const Context context(0);
    RecordingEngine engine;
    Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
        << handler.m_err.message;
    for (const double timeout_ms : {0.0, 5.0, ANIRA_WAIT_FOREVER}) {
        std::vector<float> block = ramp_from(0, k_block);
        const std::vector<float> expected = block;
        const std::array<float*, 1> planes{block.data()};
        const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
        size_t delivered = 0;
        EXPECT_EQ(
            anira_handler_process_wait(handler.m_handler, &io, 0, &io, 0, &delivered, timeout_ms),
            ANIRA_OK)
            << timeout_ms;
        EXPECT_EQ(delivered, k_block);
        EXPECT_EQ(block, expected) << "latency 0: the call's own inference, " << timeout_ms;
    }
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK) << "nothing recorded";
}

// No clock and no wait on inline's success path, by construction and through two seams: a stream
// chunk is never timed, so the three times of every struct (which a timed inference and a filled
// hook would write) keep a sentinel across a stream whose processor fills both inference hooks;
// and no chunk's semaphore is ever called (nobody waited, nobody released).
TEST(AbiExecution, AnInlineStreamReadsNoClockAndWaitsForNothing) {
    const Context context(0);
    RecordingEngine engine;
    const std::array<anira_processor_desc, 1> processors{hook_processor(k_hook_bits)};
    Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE, 2 * k_block)), ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    constexpr int64_t k_sentinel = -7;
    for (const auto& chunk : session->m_struct_pool) {
        chunk->m_inference_ns = k_sentinel;
        chunk->m_before_inference_ns = k_sentinel;
        chunk->m_after_inference_ns = k_sentinel;
    }
    const std::vector<size_t> blocks(16, 2 * k_block);
    stream_inline(handler.m_handler, engine, blocks);
    EXPECT_EQ(engine.m_calls.load(), 32);
    for (const auto& chunk : session->m_struct_pool) {
        EXPECT_FALSE(chunk->m_timed);
        EXPECT_EQ(chunk->m_inference_ns, k_sentinel) << "entry " << chunk->m_entry;
        EXPECT_EQ(chunk->m_before_inference_ns, k_sentinel) << "entry " << chunk->m_entry;
        EXPECT_EQ(chunk->m_after_inference_ns, k_sentinel) << "entry " << chunk->m_entry;
        EXPECT_EQ(chunk->m_completion.semaphore().waits(), 0U) << "entry " << chunk->m_entry;
        EXPECT_EQ(chunk->m_completion.semaphore().releases(), 0U) << "entry " << chunk->m_entry;
        EXPECT_TRUE(chunk->m_free.load()) << "every chunk collected in its own call";
    }
}

// A reset inside a call: a before_inference that calls anira_handler_reset at the second
// inference of the second call of four hops (outside the thread contract, which allows a hook the
// [callback-safe] entries alone, but a hook can do it). The rest of that call's chunks are stale:
// the batch runner does not run them but completes them as zeros at once, so their plan slot's
// count is back when the call returns (a removal never waits for a next call) and the next call's
// reclaim frees their structs: no struct of the pool stays taken and nothing is ever dropped, call
// after call. The call whose block the
// reset emptied owes the stream that block (the catch-up), which the host's own reset between two
// calls clears: from there the stream is exact again.
TEST(AbiExecution, AResetFromAHookLeavesNoChunkBehind) {
    const Context context(0);
    RecordingEngine engine;
    ResettingHook hook;
    hook.m_at = 5;
    const std::array<anira_processor_desc, 1> processors{resetting_processor(hook)};
    Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
    hook.m_handler = handler.m_handler;
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE, 4 * k_block)), ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const auto all_free = [&session] {
        return std::ranges::all_of(session->m_struct_pool,
                                   [](const auto& chunk) { return chunk->m_free.load(); });
    };
    std::vector<float> block = ramp_from(0, 4 * k_block);
    EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
    EXPECT_TRUE(all_free());
    block = ramp_from(4 * k_block, 4 * k_block);
    EXPECT_FALSE(ANIRA_FAILED(process_inplace(handler.m_handler, block))) << "the reset's call";
    EXPECT_EQ(engine.m_calls.load(), 6) << "the reset's chunk ran; the two behind it did not";
    for (const std::shared_ptr<anira::SessionElement::PlanSlot>& slot : session->m_plans) {
        ASSERT_NE(slot, nullptr);
        EXPECT_EQ(slot->active_chunks(), 0U) << "a stale chunk holds its plan slot past its call";
    }
    EXPECT_FALSE(all_free()) << "the call's four chunks are freed by the next call's reclaim";
    for (size_t call = 0; call < 8; ++call) {
        block = ramp_from((call + 2) * 4 * k_block, 4 * k_block);
        EXPECT_FALSE(ANIRA_FAILED(process_inplace(handler.m_handler, block))) << "call " << call;
        EXPECT_TRUE(all_free()) << "call " << call << ": a struct stayed taken";
    }
    EXPECT_EQ(engine.m_calls.load(), 6 + 32) << "every later call ran its four inferences";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK) << "nothing was dropped";
    anira_handler_reset(handler.m_handler);
    const std::vector<size_t> blocks(8, 4 * k_block);
    stream_inline(handler.m_handler, engine, blocks);
    EXPECT_TRUE(all_free());
}

// ---- RealtimeSanitizer's scope ------------------------------------------------------------------

// The engine exemption: an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE that allocates in its
// process runs clean inline (its call is outside RealtimeSanitizer's scope, the Warning's case);
// the same engine with the flag is inside the scope, and on an RTSan build the ordinary entry dies
// at its first inference.
TEST(AbiExecution, OnlyAPromisingEngineRunsInsideRealtimeSanitizersScope) {
    const Context context(0);
    {
        AllocatingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        const int pass = engine.m_calls.load();
        for (size_t call = 0; call < 4; ++call) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::vector<float> input = block;
            EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK) << "call " << call;
            EXPECT_EQ(block, input) << "call " << call;
        }
        EXPECT_EQ(engine.m_calls.load(), pass + 4);
    }
#ifdef ANIRA_WITH_RTSAN
    const DeathTestStyle threadsafe("threadsafe");
    EXPECT_DEATH(
        {
            AllocatingEngine engine;
            engine.m_flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE;
            Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
            static_cast<void>(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)));
            std::vector<float> block = ramp_from(0, k_block);
            static_cast<void>(process_inplace(handler.m_handler, block));
        },
        "RealtimeSanitizer: unsafe-library-call.*real-time unsafe function `malloc`");
#endif
}

// The engine exemption covers an engine's reset as it covers its process: a stateful handler's
// engine without the flag whose reset locks a mutex runs clean inline (its reset, at each
// stream's first inference, is outside the scope). On an RTSan build a promise broken inside the
// scope dies: the same engine with the flag, in its reset at the stream's first inference
// (pthread_mutex_lock); and inference hooks that promise real-time safety and allocate, at an
// inline handler's first inference (malloc).
TEST(AbiExecution, ABrokenRealtimePromiseIsCaught) {
    const Context context(0);
    anira::ModelConfig stateful = mono_stream_model();
    stateful.state(ANIRA_MODEL_STATEFUL);
    {
        const LockingResetEngine engine(/*flags=*/0);
        Handler handler(context, stateful, {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        for (size_t call = 0; call < 4; ++call) {
            if (call == 2) { anira_handler_reset(handler.m_handler); }
            std::vector<float> block = ramp_from(call * k_block, k_block);
            EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK) << "call " << call;
        }
        EXPECT_EQ(engine.m_resets.load(), 2) << "each stream's first inference";
    }
#ifdef ANIRA_WITH_RTSAN
    const DeathTestStyle threadsafe("threadsafe");
    EXPECT_DEATH(
        {
            const LockingResetEngine engine(ANIRA_ENGINE_FLAG_REALTIME_SAFE);
            Handler handler(context, stateful, {}, {}, engine.engine());
            static_cast<void>(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)));
            std::vector<float> block = ramp_from(0, k_block);
            static_cast<void>(process_inplace(handler.m_handler, block));
        },
        "RealtimeSanitizer: unsafe-library-call.*real-time unsafe function `pthread_mutex_lock`");
    std::atomic<int> calls{0};
    const std::array<anira_processor_desc, 1> processors{
        allocating_hook_processor(calls, k_hook_bits)};
    EXPECT_DEATH(
        {
            RecordingEngine engine;
            Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
            static_cast<void>(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)));
            std::vector<float> block = ramp_from(0, k_block);
            static_cast<void>(process_inplace(handler.m_handler, block));
        },
        "RealtimeSanitizer: unsafe-library-call.*real-time unsafe function `malloc`");
#endif
}

// A processor phase without its bit in realtime_phases runs outside RealtimeSanitizer's scope on
// whichever thread runs it, as an engine without the flag does: inference hooks that allocate and
// promise nothing, legal under worker execution, run clean on the inference threads, every
// inference calling both (on an RTSan build the hooks' allocations would end the process
// otherwise, since anira's code around them is checked there). Under inline execution such hooks
// never run: prepare refuses them (AnInlineHookNeedsItsRealtimeBit).
TEST(AbiExecution, AnUnpromisedHookRunsOutsideTheScope) {
    const Context context(2);
    std::atomic<int> calls{0};
    RecordingEngine engine;
    const std::array<anira_processor_desc, 1> processors{
        allocating_hook_processor(calls, /*realtime_phases=*/0)};
    Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
        << handler.m_err.message;
    for (size_t call = 0; call < 4; ++call) {
        std::vector<float> block = ramp_from(call * k_block, k_block);
        const std::array<float*, 1> planes{block.data()};
        const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
        size_t delivered = 0;
        EXPECT_EQ(anira_handler_process_wait(handler.m_handler,
                                             &io,
                                             0,
                                             &io,
                                             0,
                                             &delivered,
                                             ANIRA_WAIT_FOREVER),
                  ANIRA_OK)
            << "call " << call;
    }
    EXPECT_EQ(engine.m_calls.load(), 4);
    EXPECT_EQ(engine.m_off_driver_calls.load(), 4) << "every inference on an inference thread";
    EXPECT_EQ(calls.load(), 8) << "both hooks of every inference";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
}

// ---- the real-time run (#267) ------------------------------------------------------------------

// The whole inline call inside RealtimeSanitizer's scope: realtime_run.h's run on its engine,
// which promises real-time safety, through every block shape, the six Hard entries and the four
// twins from a nonblocking function, with resets, a variant switch from a second thread and Static
// stores from a third. On an RTSan build an allocation, a lock or a blocking call anywhere in it
// ends the process. On every build no call fails or misses, and every phase of the processor, the
// engine's process and its reset (each stream's first inference, each switch) ran.
TEST(AbiExecution, TheInlineRunIsRealtimeSafe) {
    const Context context(0);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    take_the_run(handler, {.m_execution = ANIRA_EXECUTION_INLINE});
    EXPECT_GT(engine.m_calls.load(), 0);
    EXPECT_GT(engine.m_resets.load(), 0);
    EXPECT_GT(counts.m_pre_process.load(), 0);
    EXPECT_GT(counts.m_post_process.load(), 0);
    EXPECT_GT(counts.m_before_inference.load(), 0);
    EXPECT_GT(counts.m_after_inference.load(), 0);
    EXPECT_GT(counts.m_reset.load(), 0);
}

// The registered engines of the repository that promise real-time safety take the same inline run
// inside the scope, through the C++ engine face (anira::Engine): the examples' BypassEngine
// (extras/models), the advanced benchmark's ClearEngine, and the 2.x pass-through of
// anira/compat/v2.hpp.
TEST(AbiExecution, TheRegisteredEnginesThatPromiseTakeTheInlineRun) {
    const Context context(0);
    const std::array<std::shared_ptr<anira::Engine>, 3> engines{
        std::make_shared<BypassEngine>(),
        std::make_shared<ClearEngine>(),
        std::make_shared<anira::v2::PassthroughEngine>()};
    for (const std::shared_ptr<anira::Engine>& engine : engines) {
        SCOPED_TRACE(engine->id());
        anira_test::PhaseCounts counts;
        anira::Pipeline pipeline;
        pipeline.add_engine(engine);
        anira_test::RunHandler handler(context, pipeline, engine->id().c_str(), counts);
        take_the_run(handler, {.m_execution = ANIRA_EXECUTION_INLINE});
        EXPECT_GT(counts.m_before_inference.load(), 0);
    }
}

// Worker's ordinary entries under a driver ratio above 0 wait for their block outside the scope
// and run the rest of the call inside it, under either driver_wait and on a pool of either
// strategy: the run on worker at a ratio of 0.5 on a context with a pool (the inference hooks run
// on its threads), without the twins, whose wait a nonblocking caller would bring into the scope.
// The run proves the waits happened (drive_every_shape): calls took the ratio's wait, polling no
// word under BLOCKING and polling a chunk's word under SPIN_BACKOFF. On the default pool
// (ANIRA_WAIT_BLOCKING natively, #302) a submit wakes an inference thread asleep on the job
// queue's semaphore, the wake outside the scope
// (ASubmitWakesASleepingInferenceThreadOutsideTheScope); on a SPIN_BACKOFF pool no thread ever
// sleeps there and the whole entry but the ratio's wait is inside it.
TEST(AbiExecution, AWorkerRunWaitsOutsideTheScopeUnderARatio) {
    for (const anira_wait_strategy pool : {anira_test::k_default_wait, ANIRA_WAIT_SPIN_BACKOFF}) {
        SCOPED_TRACE(pool == ANIRA_WAIT_BLOCKING ? "pool blocking" : "pool spin");
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(2, pool);
        const anira_test::RealtimeEngine engine;
        anira_test::PhaseCounts counts;
        anira::Pipeline pipeline;
        anira_test::add_engine(pipeline.native(), engine.engine());
        anira_test::RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
        const uint64_t blocking = anira::scheduler::InferenceThread::num_blocking_waits();
        for (const anira_wait_strategy wait : {ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}) {
            SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "driver_wait blocking" : "driver_wait spin");
            take_the_run(handler,
                         {.m_execution = ANIRA_EXECUTION_WORKER,
                          .m_driver_ratio = 0.5,
                          .m_driver_wait = wait});
        }
        EXPECT_GT(engine.m_calls.load(), 0);
        if (pool == ANIRA_WAIT_SPIN_BACKOFF) {
            EXPECT_EQ(anira::scheduler::InferenceThread::num_blocking_waits(), blocking)
                << "a thread of a spinning pool waited on the run list's semaphore";
            EXPECT_EQ(anira::Core::num_realtime_sleepers(), 0U);
        }
    }
}

// A BLOCKING ratio wait whose chunk is not done when its spin ends sleeps on the chunk's semaphore,
// outside the scope (#302): worker execution at a ratio of 0.5 under driver_wait BLOCKING, four
// hops per call (the wait's share is 21 ms), on an engine whose gate holds every inference (the
// session's latency is 0: each call needs the chunks it forms itself). Before each call nothing is
// in flight and the gate is closed; a second thread opens it once a chunk's semaphore counts a
// wait, or once the call returned without one. No chunk of the call can be done before the gate
// opens, so its wait cannot end in the spin, and every call slept on a chunk's semaphore (unless
// the deadline passed inside the spin, 21 ms after the call began: not on a machine that runs the
// suite). The calls took the ratio's wait and polled no word; under RealtimeSanitizer the whole
// entry but that wait is inside the scope, and nothing is reported. drive_every_shape says nothing
// of whether a run's BLOCKING waits sleep (the pass-through takes no time); this case does.
TEST(AbiExecution, ABlockingRatioWaitSleepsOnTheChunkOutsideTheScope) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(2);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context, pipeline, anira_test::k_realtime_engine_id, counts);
    constexpr int k_hops = 4;
    constexpr size_t k_call_block = k_hops * k_block;
    const anira_test::BlockShape four_hops{.m_name = "four hops",
                                           .m_min = k_call_block,
                                           .m_max = k_call_block,
                                           .m_blocks = {k_call_block}};
    ASSERT_EQ(handler.prepare(anira_test::run_contract(four_hops,
                                                       {.m_execution = ANIRA_EXECUTION_WORKER,
                                                        .m_driver_ratio = 0.5,
                                                        .m_driver_wait = ANIRA_WAIT_BLOCKING,
                                                        .m_budget_ms = 1.0})),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U)
        << "a call would need a chunk of an earlier call, done before it waits";
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    if (session->hard_stream().m_contract.m_driver_wait != ANIRA_WAIT_BLOCKING) {
        GTEST_SKIP() << "the prepare resolved BLOCKING to SPIN_BACKOFF: the driver thread may not "
                        "block here (WebAssembly)";
    }
    const uint64_t ratio_waits = handler.m_handler->m_manager->ratio_waits();
    const uint32_t polls = anira::CompletionWord::polls();
    std::vector<float> block(k_call_block, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    constexpr int k_calls = 32;
    for (int call = 0; call < k_calls; ++call) {
        SCOPED_TRACE(call);
        const int exits = engine.m_exits.load();
        const uint32_t sleeps = anira_test::semaphore_waits(*session);
        engine.close_gate();
        std::atomic<bool> returned{false};
        std::thread opener([&] {
            while (!returned.load() && anira_test::semaphore_waits(*session) == sleeps) {
                std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            engine.open_gate();
        });
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
        returned.store(true);
        opener.join();
        EXPECT_FALSE(ANIRA_FAILED(status)) << status;
        EXPECT_GT(anira_test::semaphore_waits(*session), sleeps)
            << "the call's BLOCKING wait did not sleep on a chunk's semaphore";
        // Nothing in flight before the next call: its four inferences left the engine.
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (engine.m_exits.load() < exits + k_hops &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        ASSERT_GE(engine.m_exits.load(), exits + k_hops) << "the call's inferences never ran";
    }
    EXPECT_EQ(engine.m_gate_timeouts.load(), 0);
    EXPECT_EQ(handler.m_handler->m_manager->ratio_waits() - ratio_waits,
              static_cast<uint64_t>(k_calls))
        << "a call did not take the ratio's wait";
    EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polled";
}

// The default pool waits for work by ANIRA_WAIT_BLOCKING (natively, #302): an idle inference
// thread spins briefly and then sleeps on the run list's semaphore, and the submit that hands it
// a chunk wakes it, a system call on the driver thread inside the ordinary entry. The wake alone
// runs outside RealtimeSanitizer's scope (scheduler::RunList::wake), as the ratio's wait does; the
// add to the count before it and the rest of the call stay inside. Every call here
// is made while the pool's one thread sleeps there (Core::num_realtime_sleepers), so every submit
// wakes it: on an RTSan build a wake inside the scope ends the process. Worker execution at a
// driver ratio of 0, whose entries never wait.
TEST(AbiExecution, ASubmitWakesASleepingInferenceThreadOutsideTheScope) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(1);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context,
                                   pipeline,
                                   anira_test::k_realtime_engine_id,
                                   counts,
                                   /*with_state=*/false);
    const anira_test::BlockShape one_hop{.m_name = "one hop",
                                         .m_min = k_block,
                                         .m_max = k_block,
                                         .m_blocks = {k_block}};
    ASSERT_EQ(handler.prepare(anira_test::run_contract(
                  one_hop,
                  {.m_execution = ANIRA_EXECUTION_WORKER, .m_driver_ratio = 0.0})),
              ANIRA_OK)
        << handler.m_err.message;
    if (anira_test::k_default_wait != ANIRA_WAIT_BLOCKING) {
        GTEST_SKIP() << "no inference thread sleeps on the run list here (WebAssembly)";
    }
    const auto until = [](const auto& condition) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (!condition()) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    };
    std::vector<float> block(k_block, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    const int ran = engine.m_calls.load();
    constexpr int k_calls = 16;
    for (int call = 0; call < k_calls; ++call) {
        SCOPED_TRACE(call);
        ASSERT_TRUE(until([] { return anira::Core::num_realtime_sleepers() == 1U; }))
            << "the idle inference thread never slept on the run list";
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
        EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << status;
        ASSERT_TRUE(until([&] { return engine.m_calls.load() > ran + call; }))
            << "the woken thread never ran the call's inference";
    }
}

// A call that forms several chunks wakes the inference threads asleep on the run list once, not
// once per chunk (#302): each chunk's unit is added at once and the call wakes behind its
// formation loop (scheduler::RunList::add_units, wake). A wake per chunk would call the kernel
// again for a thread the first wake woke already, since a woken thread deregisters only once it
// runs. The pool's one thread sleeps before every call of four hops; a call makes one wake call,
// or none where the thread's slice ended during the call and it took the chunks awake.
TEST(AbiExecution, ACallOfSeveralChunksWakesTheSleepersOnce) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(1);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context,
                                   pipeline,
                                   anira_test::k_realtime_engine_id,
                                   counts,
                                   /*with_state=*/false);
    constexpr uint32_t k_hops = 4;
    const anira_test::BlockShape four_hops{.m_name = "four hops",
                                           .m_min = k_hops * k_block,
                                           .m_max = k_hops * k_block,
                                           .m_blocks = {k_hops * k_block}};
    ASSERT_EQ(handler.prepare(anira_test::run_contract(
                  four_hops,
                  {.m_execution = ANIRA_EXECUTION_WORKER, .m_driver_ratio = 0.0})),
              ANIRA_OK)
        << handler.m_err.message;
    if (anira_test::k_default_wait != ANIRA_WAIT_BLOCKING) {
        GTEST_SKIP() << "no inference thread sleeps on the run list here (WebAssembly)";
    }
    const auto until = [](const auto& condition) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (!condition()) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    };
    std::vector<float> block(size_t{k_hops} * k_block, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    const int ran = engine.m_calls.load();
    uint32_t woken = 0;
    constexpr int k_calls = 16;
    for (int call = 0; call < k_calls; ++call) {
        SCOPED_TRACE(call);
        ASSERT_TRUE(until([] { return anira::Core::num_realtime_sleepers() == 1U; }))
            << "the idle inference thread never slept on the run list";
        const uint32_t before = anira::Core::num_realtime_wake_calls();
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
        EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << status;
        const uint32_t wakes = anira::Core::num_realtime_wake_calls() - before;
        EXPECT_LE(wakes, 1U) << "a wake per chunk";
        woken += wakes;
        ASSERT_TRUE(until([&] {
            return engine.m_calls.load() >= ran + (call + 1) * static_cast<int>(k_hops);
        })) << "the woken thread never ran the call's inferences";
    }
    EXPECT_GE(woken, 1U) << "no call woke the sleeping thread";
}

// A hybrid call's offers wake the inference threads asleep on the run list once, as a worker
// call's chunks do (#302): each offer's unit is added at once and the call wakes behind its loop
// (Core::push_offers). The pool's three threads sleep before every call of four hops, whose
// three offers would otherwise wake them three times, once per offer. A call makes one wake
// call, or none where every thread's slice ended during the call.
TEST(AbiExecution, AHybridCallsOffersWakeTheSleepersOnce) {
    ASSERT_TRUE(anira_test::fresh_core());
    constexpr uint32_t k_threads = 3;
    const Context context(k_threads);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context,
                                   pipeline,
                                   anira_test::k_realtime_engine_id,
                                   counts,
                                   /*with_state=*/false);
    constexpr uint32_t k_hops = 4;
    const anira_test::BlockShape four_hops{.m_name = "four hops",
                                           .m_min = k_hops * k_block,
                                           .m_max = k_hops * k_block,
                                           .m_blocks = {k_hops * k_block}};
    ASSERT_EQ(handler.prepare(anira_test::run_contract(
                  four_hops,
                  {.m_execution = ANIRA_EXECUTION_HYBRID, .m_driver_ratio = 0.0})),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    if (anira_test::k_default_wait != ANIRA_WAIT_BLOCKING) {
        GTEST_SKIP() << "no inference thread sleeps on the run list here (WebAssembly)";
    }
    const auto until = [](const auto& condition) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(anira_test::k_wait_s);
        while (!condition()) {
            if (std::chrono::steady_clock::now() > deadline) { return false; }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        return true;
    };
    std::vector<float> block(size_t{k_hops} * k_block, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    const uint64_t offers = anira::scheduler::RunList::num_offers_served() +
                            anira::scheduler::RunList::num_offers_dropped();
    uint32_t woken = 0;
    constexpr int k_calls = 16;
    for (int call = 0; call < k_calls; ++call) {
        SCOPED_TRACE(call);
        ASSERT_TRUE(until([] { return anira::Core::num_realtime_sleepers() == k_threads; }))
            << "the idle inference threads never all slept on the run list";
        const uint32_t before = anira::Core::num_realtime_wake_calls();
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered);
        EXPECT_TRUE(status == ANIRA_OK || status == ANIRA_MISSED) << status;
        const uint32_t wakes = anira::Core::num_realtime_wake_calls() - before;
        EXPECT_LE(wakes, 1U) << "a wake per offer";
        woken += wakes;
        // Every offer of the call is taken (served, or dropped for a chunk the driver thread
        // claimed first) before the threads are asked to sleep again.
        ASSERT_TRUE(until([&] {
            return anira::scheduler::RunList::num_offers_served() +
                       anira::scheduler::RunList::num_offers_dropped() >=
                   offers + static_cast<uint64_t>(call + 1) * (k_hops - 1);
        })) << "the woken threads never took the call's offers";
    }
    EXPECT_GE(woken, 1U) << "no call woke the sleeping threads";
}

// Hybrid execution (#260) is inside the scope up to its wait: the run without the State pair (a
// stateful model resolves to inline) on a context of three inference threads, whose calls of four
// hops offer every chunk but the first to the inference threads and run every chunk no inference
// thread took on the driver thread's own executor, the promising engine's calls inside the scope;
// the wait for the helpers' chunks is outside it, under either driver_wait. With every batch inside
// half a call (5 ms, d = 0) and with one call later (30 ms, d = 1). The twins are driven at a
// timeout of 0, whose wait ends at its start and never sleeps: the twin's body, its chunks offered
// to the inference threads included, is inside the scope in full (a longer twin's wait is the
// host's choice to block, which the library does not exempt). Whether an inference thread serves
// one of the run's offers is timing alone (the pass-through takes no time, so the driver thread
// often claims every chunk of a call before an idle inference thread wakes, and where a sleep ends
// on the system's timer tick, 15.6 ms on Windows, it always does); one more call of four hops makes
// it certain by order: its first chunk waits on the driver thread until an inference thread has
// entered a chunk of the same call.
TEST(AbiExecution, TheHybridRunIsRealtimeSafeUpToItsWait) {
    const Context context(3);
    const anira_test::RealtimeEngine engine;
    anira_test::PhaseCounts counts;
    anira::Pipeline pipeline;
    anira_test::add_engine(pipeline.native(), engine.engine());
    anira_test::RunHandler handler(context,
                                   pipeline,
                                   anira_test::k_realtime_engine_id,
                                   counts,
                                   /*with_state=*/false);
    for (const anira_wait_strategy wait : {ANIRA_WAIT_BLOCKING, ANIRA_WAIT_SPIN_BACKOFF}) {
        for (const double budget_ms : {5.0, 30.0}) {
            SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "driver_wait blocking" : "driver_wait spin");
            SCOPED_TRACE(budget_ms);
            take_the_run(handler,
                         {.m_execution = ANIRA_EXECUTION_HYBRID,
                          .m_driver_wait = wait,
                          .m_budget_ms = budget_ms});
        }
    }
    EXPECT_GT(engine.m_calls.load(), 0);
    EXPECT_GT(counts.m_before_inference.load(), 0);

    const std::vector<anira_test::BlockShape> shapes = anira_test::block_shapes();
    const auto four_hops = std::ranges::find_if(shapes, [](const anira_test::BlockShape& shape) {
        return shape.m_max == 4 * k_block;
    });
    ASSERT_NE(four_hops, shapes.end());
    ASSERT_EQ(handler.prepare(
                  anira_test::run_contract(*four_hops, {.m_execution = ANIRA_EXECUTION_HYBRID})),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    std::vector<float> block(four_hops->m_max, 0.25F);
    const std::array<float*, 1> planes{block.data()};
    const anira_tensor io = anira_test::planar_f32(planes.data(), 1, block.size());
    const uint64_t served = anira::scheduler::RunList::num_offers_served();
    engine.arm_own_wait();
    size_t delivered = 0;
    EXPECT_FALSE(
        ANIRA_FAILED(anira_handler_process(handler.m_handler, &io, 0, &io, 0, &delivered)));
    EXPECT_EQ(engine.m_own_timeouts.load(), 0) << "no inference thread entered the call's chunk";
    EXPECT_GT(anira::scheduler::RunList::num_offers_served(), served)
        << "an inference thread served an offer of the driver thread's call";
}

// ---- failures --------------------------------------------------------------------------------

// A failure keeps the stream's contract inline: an engine that fails a call on the driver thread
// delivers zeros at that chunk's position with ANIRA_ERROR_ENGINE in rt_error; a pre_process that
// fails completes its chunk as zeros, unrun; a host that pushes and never pops fills the receive
// ring and the hops behind it are dropped (ANIRA_ERROR_CAPACITY). The stream is exact again behind
// each.
TEST(AbiExecution, InlineFailuresKeepTheStreamsContract) {
    const Context context(0);
    {
        anira_test::GateEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        std::vector<float> block = ramp_from(0, k_block);
        EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
        engine.m_fail_next.store(ANIRA_ERROR_ENGINE);
        block = ramp_from(k_block, k_block);
        EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
        anira_test::expect_all(block, 0.0F, "the failed chunk");
        EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_ENGINE);
        block = ramp_from(2 * k_block, k_block);
        const std::vector<float> input = block;
        EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
        EXPECT_EQ(block, input) << "exact behind the failure";
    }
    {
        RecordingEngine engine;
        FailingPreProcess failing;
        failing.m_at = 1;
        anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
        processor.user_data = &failing;
        processor.pre_process = failing_pre_process;
        processor.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS);
        const std::array<anira_processor_desc, 1> processors{processor};
        Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        std::vector<float> block = ramp_from(0, k_block);
        EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
        block = ramp_from(k_block, k_block);
        EXPECT_FALSE(ANIRA_FAILED(process_inplace(handler.m_handler, block)));
        anira_test::expect_all(block, 0.0F, "the chunk whose pre_process failed");
        EXPECT_EQ(engine.m_calls.load(), 1) << "the failed chunk never reached the engine";
        EXPECT_NE(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
        block = ramp_from(2 * k_block, k_block);
        const std::vector<float> input = block;
        EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
        EXPECT_EQ(block, input) << "exact behind the failure";
    }
    {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        // The receive ring holds the pool's two hops: two pushes are collected, two more run and
        // keep their structs, and the fifth finds no free struct.
        for (size_t call = 0; call < 5; ++call) {
            const std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::array<const float*, 1> planes{block.data()};
            const anira_tensor in = anira_test::planar_f32(planes.data(), 1, block.size());
            EXPECT_FALSE(ANIRA_FAILED(anira_handler_push_data(handler.m_handler, &in, 0)));
        }
        EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_CAPACITY);
        EXPECT_EQ(engine.m_calls.load(), 4) << "every chunk formed ran in its call";
    }
}

// ---- the other entries
// ---------------------------------------------------------------------------

// Every Hard entry of an inline handler serves its block at once, without an inference thread: a
// push and the ordinary pop behind it, the pop twin, and a generator's pop, which forms and runs
// its chunk in the call.
TEST(AbiExecution, EveryEntryOfAnInlineHandlerServesItsBlock) {
    const Context context(0);
    {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        for (size_t call = 0; call < 6; ++call) {
            const std::vector<float> input = ramp_from(call * k_block, k_block);
            const std::array<const float*, 1> in_planes{input.data()};
            const anira_tensor in = anira_test::planar_f32(in_planes.data(), 1, input.size());
            ASSERT_EQ(anira_handler_push_data(handler.m_handler, &in, 0), ANIRA_OK);
            std::vector<float> output(k_block, -1.0F);
            const std::array<float*, 1> out_planes{output.data()};
            const anira_tensor out = anira_test::planar_f32(out_planes.data(), 1, output.size());
            size_t delivered = 0;
            const anira_status status =
                call % 2 == 0
                    ? anira_handler_pop_data(handler.m_handler, &out, 0, &delivered)
                    : anira_handler_pop_data_wait(handler.m_handler, &out, 0, &delivered, 5.0);
            EXPECT_EQ(status, ANIRA_OK) << "call " << call;
            EXPECT_EQ(delivered, k_block);
            EXPECT_EQ(output, input) << "call " << call;
        }
    }
    {
        anira_test::SleepingParamFillEngine generator;
        const std::vector<anira_backend_id> none;
        Handler handler(context, anira_test::generator_model(), none, {}, generator.engine());
        anira::ContractHandle contract = explicit_contract(2048, k_rate, ANIRA_MISS_ZEROS);
        contract.hard_execution(ANIRA_EXECUTION_INLINE);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        for (int call = 0; call < 4; ++call) {
            const std::array<float, 4> param{1.0F + static_cast<float>(call), 0.0F, 0.0F, 0.0F};
            const anira_tensor value = anira_test::whole_f32(param.data(), {1, 4});
            ASSERT_EQ(anira_handler_set_static_input(handler.m_handler, 0, &value), ANIRA_OK);
            std::vector<float> output(2048, -1.0F);
            const std::array<float*, 1> planes{output.data()};
            const anira_tensor out = anira_test::planar_f32(planes.data(), 1, output.size());
            size_t delivered = 0;
            EXPECT_EQ(anira_handler_pop_data(handler.m_handler, &out, 0, &delivered), ANIRA_OK);
            anira_test::expect_all(output, param[0], "the generator's block of this call");
        }
    }
}

// ---- state, Static outputs, a switch, two streams
// ------------------------------------------------

// What a stream carries besides its samples comes with the call that forms it: a Static output is
// the peak of the call's own block, a declared State pair counts the inferences of the stream (a
// reset starts it over), and a switch to another variant under ANIRA_VARIANT_STATE_FRESH, selected
// on the driver thread between two calls, starts the state over at the switch's block.
TEST(AbiExecution, InlineCarriesStateStaticOutputsAndSwitches) {
    const Context context(0);
    {
        PeakEngine engine;
        Handler handler(context, peak_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        for (size_t call = 0; call < 4; ++call) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const float peak = anira_test::gain_peak(block, 1.0F);
            const std::array<float*, 1> planes{block.data()};
            const std::array<anira_tensor, 1> inputs{
                anira_test::planar_f32(planes.data(), 1, block.size())};
            float captured = -1.0F;
            const std::array<anira_tensor, 2> outputs{
                anira_test::planar_f32(planes.data(), 1, block.size()),
                anira_test::whole_f32(&captured, {1})};
            std::array<size_t, 2> delivered{};
            EXPECT_EQ(anira_handler_process_multi(handler.m_handler,
                                                  inputs.data(),
                                                  1,
                                                  outputs.data(),
                                                  2,
                                                  delivered.data()),
                      ANIRA_OK);
            EXPECT_EQ(captured, peak) << "call " << call << ": the peak of its own block";
        }
    }
    {
        CountingStateEngine engine;
        Handler handler(context, counting_state_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        const auto expect_count = [&handler](size_t call, float count) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::vector<float> input = block;
            EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK) << "call " << call;
            for (size_t i = 0; i < block.size(); ++i) {
                ASSERT_EQ(block[i], input[i] + count) << "call " << call << ", sample " << i;
            }
        };
        for (size_t call = 0; call < 4; ++call) { expect_count(call, static_cast<float>(call)); }
        anira_handler_reset(handler.m_handler);
        expect_count(4, 0.0F);
        expect_count(5, 1.0F);
    }
    {
        CountingStateEngine engine;
        const anira::ModelConfig model = counting_state_model();
        const std::array<const anira_model_config*, 2> variants{model.native(), model.native()};
        Handler handler(context, variants, {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        for (size_t call = 0; call < 3; ++call) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::vector<float> input = block;
            EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
            EXPECT_EQ(block[0], input[0] + static_cast<float>(call));
        }
        ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
        for (size_t call = 3; call < 5; ++call) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::vector<float> input = block;
            EXPECT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK);
            EXPECT_EQ(block[0], input[0] + static_cast<float>(call - 3))
                << "call " << call << ": the switch's block starts the state over";
        }
    }
}

// Two Streamed outputs of different hops (512 and 256 per inference) under a host range from 1
// sample to a hop: every call of a varying sequence delivers both outputs without a miss, each
// the input (every second sample of it on the second) at the latency the handler reports for it.
TEST(AbiExecution, TwoStreamsOfDifferentHopsNeverRunDry) {
    const Context context(0);
    DecimatingEngine engine;
    Handler handler(context, two_hops_model(), {}, {}, engine.engine());
    anira::Hard hard{.host_block_min = 1,
                     .host_block_max = k_block,
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_INLINE;
    ASSERT_EQ(handler.prepare(anira::ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
    const size_t latency_out = anira_handler_get_latency(handler.m_handler, 0);
    const size_t latency_half = anira_handler_get_latency(handler.m_handler, 1);
    std::vector<float> input;
    std::vector<float> by_out;
    std::vector<float> by_half;
    const std::array<size_t, 12> pattern{512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3};
    for (int round = 0; round < 20; ++round) {
        for (const size_t size : pattern) {
            std::vector<float> block = ramp_from(input.size(), size);
            const size_t before = input.size();
            input.insert(input.end(), block.begin(), block.end());
            // The second output moves half a sample per input sample: what the input's total
            // has added to floor(total / 2).
            const size_t half_size = (input.size() / 2) - (before / 2);
            std::vector<float> out(size, -1.0F);
            std::vector<float> half(std::max<size_t>(half_size, 1), -1.0F);
            const std::array<float*, 1> in_planes{block.data()};
            const std::array<float*, 1> out_planes{out.data()};
            const std::array<float*, 1> half_planes{half.data()};
            const std::array<anira_tensor, 1> inputs{
                anira_test::planar_f32(in_planes.data(), 1, size)};
            const std::array<anira_tensor, 2> outputs{
                anira_test::planar_f32(out_planes.data(), 1, size),
                anira_test::planar_f32(half_planes.data(), 1, half_size)};
            std::array<size_t, 2> delivered{};
            ASSERT_EQ(anira_handler_process_multi(handler.m_handler,
                                                  inputs.data(),
                                                  1,
                                                  outputs.data(),
                                                  2,
                                                  delivered.data()),
                      ANIRA_OK)
                << "round " << round << ", block of " << size;
            by_out.insert(by_out.end(), out.begin(), out.end());
            by_half.insert(by_half.end(),
                           half.begin(),
                           half.begin() + static_cast<std::ptrdiff_t>(half_size));
        }
    }
    for (size_t n = 0; n < by_out.size(); ++n) {
        ASSERT_EQ(by_out[n], n >= latency_out ? input[n - latency_out] : 0.0F) << "out " << n;
    }
    for (size_t n = 0; n < by_half.size(); ++n) {
        ASSERT_EQ(by_half[n], n >= latency_half ? input[2 * (n - latency_half)] : 0.0F)
            << "half " << n;
    }
}

// ---- the C++ handler and the figure index ------------------------------------------------------

TEST(AbiExecution, TheCxxHandlerAnswersTheExecution) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(0).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = mono_stream_model();
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model, {});
    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.get_execution(), ANIRA_EXECUTION_AUTO) << "unprepared: nothing resolved";
    anira::Hard hard{.host_block_min = static_cast<double>(k_block),
                     .host_block_max = static_cast<double>(k_block),
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    hard.execution = ANIRA_EXECUTION_INLINE;
    ASSERT_NO_THROW(static_cast<void>(handler.prepare(hard)));
    EXPECT_EQ(handler.get_execution(), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(handler.get_driver_ratio(), 0.5);
}

// An inline handler's figure is its own: its load has no shared slot, so the model's record is
// another key than a worker handler's of the same stateless model. A worker prepare measures, an
// inline prepare of the same model measures again, and a second worker prepare reuses the first's.
TEST(AbiExecution, InlineAndWorkerFiguresHaveTheirOwnKeys) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(2);
    RecordingEngine engine;
    const auto outcome_of = [&context, &engine](anira_execution execution) {
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira::Hard hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate};
        hard.execution = execution;
        EXPECT_EQ(handler.prepare(anira::ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        return rows.empty() ? ANIRA_WARMUP_OUTCOME_FORCE32
                            : static_cast<anira_warmup_outcome>(rows[0].warmup_outcome);
    };
    EXPECT_NE(outcome_of(ANIRA_EXECUTION_WORKER), ANIRA_WARMUP_OUTCOME_REUSED);
    EXPECT_NE(outcome_of(ANIRA_EXECUTION_INLINE), ANIRA_WARMUP_OUTCOME_REUSED)
        << "the inline figure is measured, not the worker's reused";
    EXPECT_EQ(outcome_of(ANIRA_EXECUTION_WORKER), ANIRA_WARMUP_OUTCOME_REUSED);
    EXPECT_EQ(outcome_of(ANIRA_EXECUTION_INLINE), ANIRA_WARMUP_OUTCOME_REUSED);
}

// ---- the report --------------------------------------------------------------------------------

// What the last prepare resolved: anira_handler_get_execution, every row's execution and the
// plan line of the report's log say the mode; AUTO, nothing resolved, while unprepared and for a
// NULL handler, also after a refused prepare, as the driver ratio's getter answers its AUTO. A
// row's engine_flags are the plan's engine's as its loaded model answers them.
TEST(AbiExecution, TheReportSaysTheExecution) {
    EXPECT_EQ(anira_handler_get_execution(nullptr), ANIRA_EXECUTION_AUTO);
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    RecordingEngine engine;
    Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
    EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_AUTO) << "unprepared";
    EXPECT_EQ(anira_handler_plan_report(handler.m_handler), nullptr) << "and no plan rows";
    {
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_INLINE)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_INLINE);
        for (const anira_plan_info& row : rows_of(handler.m_handler)) {
            EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
            EXPECT_EQ(row.engine_flags, static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE));
            EXPECT_EQ(row.rt_parallel, 1U);
        }
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "plan 0: variant 0, engine anira.v2.custom, provider "
                                            "cpu, execution inline, budget 5.000 ms",
                                            "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector,
                                            "anira_handler_prepare: execution inline, driver "
                                            "ratio 0.50, inline load ",
                                            "native"),
                  1U);
#endif
    }
    // A refused prepare (the host blocks left unset) leaves the handler unprepared: AUTO again,
    // no longer the inline the last prepare resolved.
    EXPECT_EQ(handler.prepare(anira::ContractHandle(anira::Hard{})), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_AUTO)
        << "a refused prepare";
    {
        const Context pool(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
        anira_test::RecordCollector collector;
        RecordingEngine other;
        Handler worker(pool, mono_stream_model(), {}, {}, other.engine());
        ASSERT_EQ(worker.prepare(contract_of(ANIRA_EXECUTION_WORKER)), ANIRA_OK)
            << worker.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(worker.m_handler), ANIRA_EXECUTION_WORKER);
        for (const anira_plan_info& row : rows_of(worker.m_handler)) {
            EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_WORKER));
        }
#ifdef ENABLE_LOGGING
        EXPECT_EQ(
            anira_test::count_records(collector, ", provider cpu, execution worker, ", "native"),
            1U);
#endif
    }
}

// The inline verdict reads the inline load against the resolved driver ratio: a measured plan
// whose block period is ages long is comfortable at the default ratio (0.5) and only marginal at
// a ratio of 0; at a host rate of 1e12 one block's period is below a nanosecond, so every figure
// is not real-time. The record names the pass's place and the load against the ratio.
TEST(AbiExecution, TheInlineVerdictReadsTheLoadAgainstTheRatio) {
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    const auto verdict_of = [&context](double host_rate, double driver_ratio) {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira::Hard hard{.host_block_min = k_block,
                         .host_block_max = k_block,
                         .host_rate = host_rate};
        hard.execution = ANIRA_EXECUTION_INLINE;
        hard.driver_ratio = driver_ratio;
        hard.warmup = ANIRA_WARMUP_FIXED;
        hard.warmup_iterations = 4;
        EXPECT_EQ(handler.prepare(anira::ContractHandle(hard)), ANIRA_OK) << handler.m_err.message;
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        return rows.empty() ? ANIRA_RT_VERDICT_FORCE32
                            : static_cast<anira_rt_verdict>(rows[0].rt_verdict);
    };
    anira_test::RecordCollector collector;
    EXPECT_EQ(verdict_of(1e-3, ANIRA_DRIVER_RATIO_AUTO), ANIRA_RT_COMFORTABLE);
    EXPECT_EQ(verdict_of(1e-3, 0.0), ANIRA_RT_MARGINAL) << "at a ratio of 0 at best marginal";
    EXPECT_EQ(verdict_of(1e12, ANIRA_DRIVER_RATIO_AUTO), ANIRA_RT_NOT_REALTIME);
#ifdef ENABLE_LOGGING
    EXPECT_GE(anira_test::count_records(collector,
                                        " on the preparing thread; real-time factor ",
                                        "native"),
              3U);
    EXPECT_EQ(anira_test::count_records(collector,
                                        "against the driver ratio 0.50): NOT real-time on this "
                                        "machine; the host's callback will overrun",
                                        "native"),
              1U);
#endif
}

// ---- auto ---------------------------------------------------------------------------------------

namespace {

/// A Hard contract under ANIRA_EXECUTION_AUTO over host blocks from `block_min` to `block_max` of
/// the mono stream (hop 512) at `host_rate`: an explicit budget (5 ms) and no warm-up, so the
/// budget is every plan's figure and the time rule is exact (no clock in the decision), unless a
/// `warmup_iterations` above 0 measures the figure (the budget then sizes a worker session alone).
anira::ContractHandle auto_contract(double block_min,
                                    double block_max,
                                    double host_rate,
                                    double driver_ratio = ANIRA_DRIVER_RATIO_AUTO,
                                    uint32_t warmup_iterations = 0,
                                    double budget_ms = 5.0) {
    anira::Hard hard{.host_block_min = block_min,
                     .host_block_max = block_max,
                     .host_rate = host_rate,
                     .budget = std::chrono::duration<double, std::milli>(budget_ms)};
    hard.warmup = ANIRA_WARMUP_FIXED;
    hard.warmup_iterations = warmup_iterations;
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = ANIRA_EXECUTION_AUTO;
    hard.driver_ratio = driver_ratio;
    return anira::ContractHandle(hard);
}

/// What a prepared handler resolved: anira_handler_get_execution, which every row's execution
/// must say too.
anira_execution resolved_execution(const Handler& handler) {
    const anira_execution execution = anira_handler_get_execution(handler.m_handler);
    for (const anira_plan_info& row : rows_of(handler.m_handler)) {
        EXPECT_EQ(row.execution, static_cast<uint32_t>(execution));
    }
    return execution;
}

}  // namespace

// A contract that says nothing about the execution is auto's (#268's default): over an engine
// that promises real-time safety and whose budget fits (1 ms of a 10.7 ms block) the handler runs
// inline, built once; over an engine that does not, worker, with nothing built inline, as before
// the default changed. A built-in engine promises nothing: such a handler runs worker.
TEST(AbiExecution, AnUnsetContractIsAuto) {
    const Context context(2);
    anira::Hard hard{.host_block_min = k_block,
                     .host_block_max = k_block,
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(1)};
    hard.warmup = ANIRA_WARMUP_NONE;
    const anira::ContractHandle unset(hard);
    {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(unset), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_INLINE);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true}));
    }
    {
        RecordingEngine engine(/*flags=*/0);
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(handler.prepare(unset), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_WORKER);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.0);
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{2})) << "no inline build";
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{false}));
    }
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    const anira::ModelConfig half = anira::ModelConfig::from_file(k_variant_gain_half_model_json);
    for (const anira_engine engine : engines) {
        SCOPED_TRACE(anira_test::engine_word(engine));
        const std::array<anira_backend_id, 1> candidates{anira_test::cpu_backend(engine)};
        Handler handler(context, half, candidates);
        ASSERT_EQ(handler.prepare(unset), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_WORKER);
    }
}

// The promises and the time rule hold: auto takes inline. The budget of 5 ms over a fixed block of
// one hop (10.7 ms at 48 kHz) is an inline load of 0.47, below the default ratio 0.5. One build,
// the inline one (a load without shared slots, the own executor), the ratio resolved as inline's,
// the latency without the queue term, every call on the driver thread, and one Info record saying
// why; no Warning, every engine having promised.
TEST(AbiExecution, AutoTakesInlineWhereEveryPromiseAndFigureFits) {
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    RecordingEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    const std::array<anira_processor_desc, 1> processors{hook_processor(k_hook_bits)};
    Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
    anira_test::RecordCollector collector;
    ASSERT_EQ(handler.prepare(auto_contract(k_block, k_block, k_rate)), ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
    EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{0})) << "one build, inline";
    EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true}));
    EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U) << "no queue term";
    const std::array<size_t, 4> blocks{k_block, k_block, k_block, k_block};
    stream_inline(handler.m_handler, engine, blocks);
    EXPECT_EQ(engine.m_own_calls.load(), 4);
    EXPECT_EQ(engine.m_off_driver_calls.load(), 0);
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "anira_handler_prepare: execution auto resolves to inline: "
                                        "every plan's engine and every filled inference hook "
                                        "promise real-time safety, and every plan's inline load is "
                                        "below the driver ratio 0.50 (0.47 at most)",
                                        "native"),
              1U);
    EXPECT_EQ(
        anira_test::count_records(collector, "without ANIRA_ENGINE_FLAG_REALTIME_SAFE", "native"),
        0U);
#endif
}

// A missing promise keeps auto on worker, and nothing is built inline (the engine saw one load,
// with the shared slots, and one prepare without an own executor): an engine without
// ANIRA_ENGINE_FLAG_REALTIME_SAFE, or a filled inference hook without its bit in realtime_phases,
// which is no error under auto. The ratio resolves as worker's; one Info record names the reason,
// and no Warning is written (nothing runs inline).
TEST(AbiExecution, AutoTakesWorkerWithoutEveryPromise) {
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    {
        RecordingEngine engine(/*flags=*/0);
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(auto_contract(k_block, k_block, k_rate)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_WORKER);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.0);
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{2})) << "no inline build";
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{false}));
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "execution auto resolves to worker: models[0] on "
                                            "anira.v2.custom runs on an engine",
                                            "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector,
                                            "runs on an engine without "
                                            "ANIRA_ENGINE_FLAG_REALTIME_SAFE; nothing is built "
                                            "inline",
                                            "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector, "execution inline on", "native"), 0U);
#endif
    }
    {
        RecordingEngine engine;
        const std::array<anira_processor_desc, 1> unpromised{hook_processor(0)};
        Handler handler(context, mono_stream_model(), {}, unpromised, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(auto_contract(k_block, k_block, k_rate)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_WORKER);
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{false})) << "no inline build";
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "execution auto resolves to worker: the processor "
                                            "fills before_inference without its bit in "
                                            "realtime_phases; nothing is built inline",
                                            "native"),
                  1U);
#endif
    }
}

// The time rule's edge against the driver ratio inline resolves to: the budget of 5 ms over a
// block of one hop at 48 kHz is an inline load of exactly 0.46875. Auto takes inline below the
// ratio and worker at it or above, the default 0.5 and an explicit ratio alike; at a ratio of 0
// never inline. An explicit ratio is answered as it is in either execution.
TEST(AbiExecution, AutoWeighsTheInlineLoadAgainstTheDriverRatio) {
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    const auto resolved = [&context](double driver_ratio) {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        EXPECT_EQ(handler.prepare(auto_contract(k_block, k_block, k_rate, driver_ratio)), ANIRA_OK)
            << handler.m_err.message;
        if (driver_ratio != ANIRA_DRIVER_RATIO_AUTO) {
            EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), driver_ratio);
        }
        return resolved_execution(handler);
    };
    anira_test::RecordCollector collector;
    EXPECT_EQ(resolved(ANIRA_DRIVER_RATIO_AUTO), ANIRA_EXECUTION_INLINE) << "0.46875 < 0.5";
    EXPECT_EQ(resolved(0.47), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(resolved(0.46875), ANIRA_EXECUTION_WORKER) << "not below the ratio";
    EXPECT_EQ(resolved(0.25), ANIRA_EXECUTION_WORKER);
    EXPECT_EQ(resolved(0.0), ANIRA_EXECUTION_WORKER) << "at a ratio of 0 never inline";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "execution auto resolves to worker: every plan: inline "
                                        "load 0.47, not below the driver ratio 0.25 (the explicit "
                                        "budget, 5.000 ms per inference); nothing is built inline",
                                        "native"),
              1U);
#endif
}

// The time rule counts every block of the host's range, host_block_min included: over hop 512 at a
// budget of 5 ms, a fixed block of 512 at 48 kHz is an inline load of 0.47 (inline), a range from
// 256 twice that (worker), and a range from 1 sample the budget over one sample's period, 240 at
// 48 kHz (worker): the inference time times the host rate. At 50 Hz that is 0.25, and auto takes
// inline for the range from 1 sample, whose stream then never misses; at 100 Hz exactly 0.5, not
// below the default ratio.
TEST(AbiExecution, AutoCountsTheWholeHostBlockRange) {
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    const auto resolved = [&context](double block_min, double host_rate) {
        RecordingEngine engine;
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        EXPECT_EQ(handler.prepare(auto_contract(block_min, k_block, host_rate)), ANIRA_OK)
            << handler.m_err.message;
        return resolved_execution(handler);
    };
    anira_test::RecordCollector collector;
    EXPECT_EQ(resolved(k_block, k_rate), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(resolved(k_block / 2.0, k_rate), ANIRA_EXECUTION_WORKER) << "0.9375";
    EXPECT_EQ(resolved(1, k_rate), ANIRA_EXECUTION_WORKER) << "5 ms x 48 kHz = 240";
    EXPECT_EQ(resolved(1, 100.0), ANIRA_EXECUTION_WORKER) << "5 ms x 100 Hz = 0.5";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "every plan: inline load 240.00, not below the "
                                        "driver ratio 0.50",
                                        "native"),
              1U);
#endif

    // 5 ms x 50 Hz = 0.25: inline over the range from 1 sample, and #228's pattern never misses.
    RecordingEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
    ASSERT_EQ(handler.prepare(auto_contract(1, k_block, 50.0)), ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(resolved_execution(handler), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), k_block - 1);
    const std::array<size_t, 12> pattern{512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3};
    std::vector<size_t> blocks;
    for (int round = 0; round < 4; ++round) {
        blocks.insert(blocks.end(), pattern.begin(), pattern.end());
    }
    stream_inline(handler.m_handler, engine, blocks);
    EXPECT_EQ(engine.m_off_driver_calls.load(), 0);
}

namespace {

/// What a processor's prepare and unprepare saw: how many times each ran.
struct LifecycleCounts {
    std::atomic<int> m_prepares{0};
    std::atomic<int> m_unprepares{0};
};

anira_status ANIRA_CALL counted_prepare(const anira_prepare_info* /*info*/,
                                        void* user_data,
                                        void** /*out_prepared*/) noexcept {
    static_cast<LifecycleCounts*>(user_data)->m_prepares.fetch_add(1);
    return ANIRA_OK;
}

void ANIRA_CALL counted_unprepare(void* /*prepared*/, void* user_data) noexcept {
    static_cast<LifecycleCounts*>(user_data)->m_unprepares.fetch_add(1);
}

/// hook_processor() with every hook's bit, an id (so the handlers of every test pipeline share the
/// figure its hooks are part of) and a prepare and unprepare that count into `counts`.
anira_processor_desc counted_hook_processor(LifecycleCounts& counts) {
    anira_processor_desc processor = hook_processor(k_hook_bits);
    processor.id = "test.auto.hooks";
    processor.user_data = &counts;
    processor.prepare = counted_prepare;
    processor.unprepare = counted_unprepare;
    return processor;
}

}  // namespace

// A contract that warms up, with no figure in the index: auto builds inline and its pass measures
// every plan on the preparing thread, the processor's inference hooks included. At the host rate
// where the pickup margin is 1e4 samples (1e8 at 0.1 ms, 2e7 at Windows' 0.5 ms) a block's period
// is 5.12 us (25.6 us) and every engine call spins 1 ms, so no figure fits on any machine (an
// inline load near 200, or 40, against the ratio of 0.5): the handler is built once more, as
// worker, within the same call, and the rows, the verdict and the ratio are worker's. The inline
// build is given back exactly once: the engine's inline load and prepare, then its unprepare and
// unload, the processor's prepare and unprepare, before the worker build's. One record of auto's
// choice, which says the inline build was replaced. The explicit budget of a nanosecond and the
// pickup margin (1e4 samples, about 20 hops) size that worker session: a small one (42 entries, a
// latency of 20 blocks), bounded below so that a larger margin or rate cannot grow it unnoticed
// (at 1e12 the 0.1 ms margin was 1e8 samples, a session of gigabytes that the macOS and Android
// CI legs' memory killer ended). A second prepare of the model and hooks finds the inline figure
// in the index under the key with the hooks, the key the inline pass stored it under, and decides
// before building: worker alone, no inline build, no second record of a replacement.
TEST(AbiExecution, AutoBuildsWorkerAgainWhenTheInlinePassDoesNotFit) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    RecordingEngine engine;
    engine.m_spin_ms = 1;
    LifecycleCounts processor;
    const std::array<anira_processor_desc, 1> processors{counted_hook_processor(processor)};
    const double rate =
        1e7 / anira::scheduler::InferenceThread::worst_pickup_ms(ANIRA_WAIT_SPIN_BACKOFF);
    const anira::ContractHandle contract =
        auto_contract(k_block, k_block, rate, ANIRA_DRIVER_RATIO_AUTO, 4, /*budget_ms=*/1e-6);
    anira_test::RecordCollector collector;
    {
        Handler handler(context, mono_stream_model(), {}, processors, engine.engine());
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_WORKER);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.0);
        EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{0, 2})) << "inline, then worker";
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true, false}));
        EXPECT_EQ(engine.m_unprepares.load(), 1) << "the inline build's handle, given back once";
        EXPECT_EQ(engine.m_unloads.load(), 1) << "the inline load, held by nobody else";
        EXPECT_EQ(processor.m_prepares.load(), 2) << "the inline build's, then the worker's";
        EXPECT_EQ(processor.m_unprepares.load(), 1) << "the inline build's, once";
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_TRUE(rows[0].rt_verdict == static_cast<uint32_t>(ANIRA_RT_MARGINAL) ||
                    rows[0].rt_verdict == static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME))
            << "worker's verdict, from worker's own figure over two instances: "
            << rows[0].rt_verdict;
        EXPECT_NE(rows[0].warmup_outcome, static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED))
            << "the worker pass measured its own key";
        EXPECT_LE(anira_handler_num_entries(handler.m_handler), 128U) << "a small session";
        EXPECT_LE(anira_handler_get_latency(handler.m_handler, 0), 32U * k_block);
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector, "execution auto resolves to", "native"), 1U)
            << "one record per prepare";
        EXPECT_EQ(anira_test::count_records(collector,
                                            "execution auto resolves to worker: models[0] on "
                                            "anira.v2.custom: inline load ",
                                            "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector, "(the inline pass's figure, ", "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector, "; built again as worker", "native"), 1U);
#endif
    }
    EXPECT_EQ(engine.m_unprepares.load(), 2) << "the worker build's handle, at the destroy";
    EXPECT_EQ(engine.m_unloads.load(), 2);
    EXPECT_EQ(processor.m_unprepares.load(), 2);
    {
        Handler again(context, mono_stream_model(), {}, processors, engine.engine());
        ASSERT_EQ(again.prepare(contract), ANIRA_OK) << again.m_err.message;
        EXPECT_EQ(resolved_execution(again), ANIRA_EXECUTION_WORKER);
        EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true, false, false}))
            << "decided from the index, under the hooks' key: no inline build";
        EXPECT_EQ(processor.m_prepares.load(), 3) << "the worker build's alone";
    }
    EXPECT_EQ(engine.m_unprepares.load(), 3);
    EXPECT_EQ(processor.m_unprepares.load(), 3);
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "execution auto resolves to", "native"), 2U);
    EXPECT_EQ(anira_test::count_records(collector, "(the model's figure, ", "native"), 1U);
    EXPECT_EQ(anira_test::count_records(collector, "; built again as worker", "native"), 1U)
        << "the second prepare built nothing inline";
#endif
}

namespace {

/// A handler over two variants of the mono stream on three registered engines: variant 0 with the
/// rows of `shared` (anira.v2.custom) and `first`, variant 1 with the rows of `shared` and `last`;
/// four plans, two of each variant, in that order. Destroyed with the object.
struct TwoVariantHandler {
    TwoVariantHandler(const Context& context,
                      RecordingEngine& shared,
                      RecordingEngine& first,
                      RecordingEngine& last) {
        anira::ModelConfig variant0 = mono_stream_model();
        variant0.add_model_path(first.id(), "custom-processor");
        anira::ModelConfig variant1 = mono_stream_model();
        variant1.add_model_path(last.id(), "custom-processor");
        anira_pipeline* pipeline = nullptr;
        EXPECT_EQ(anira_pipeline_create(&pipeline, &m_err), ANIRA_OK) << m_err.message;
        anira_test::add_engine(pipeline, shared.engine());
        anira_test::add_engine(pipeline, first.engine());
        anira_test::add_engine(pipeline, last.engine());
        const std::array<const anira_model_config*, 2> variants{variant0.native(),
                                                                variant1.native()};
        EXPECT_EQ(anira_pipeline_add_inference(pipeline, variants.data(), 2, nullptr, 0, &m_err),
                  ANIRA_OK)
            << m_err.message;
        EXPECT_EQ(anira_handler_create(context.m_context, pipeline, &m_handler, &m_err), ANIRA_OK)
            << m_err.message;
        anira_pipeline_destroy(pipeline);
    }
    ~TwoVariantHandler() { anira_handler_destroy(m_handler); }
    TwoVariantHandler(const TwoVariantHandler&) = delete;
    TwoVariantHandler& operator=(const TwoVariantHandler&) = delete;
    TwoVariantHandler(TwoVariantHandler&&) = delete;
    TwoVariantHandler& operator=(TwoVariantHandler&&) = delete;

    anira_status prepare(const anira::ContractHandle& contract) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), &m_err);
    }

    /// The execution the prepare resolved, which every one of the four rows must say too.
    anira_execution execution() const {
        const anira_execution resolved = anira_handler_get_execution(m_handler);
        const std::vector<anira_plan_info> rows = rows_of(m_handler);
        EXPECT_EQ(rows.size(), 4U) << "two plans of each variant";
        for (const anira_plan_info& row : rows) {
            EXPECT_EQ(row.execution, static_cast<uint32_t>(resolved));
        }
        return resolved;
    }

    anira_handler* m_handler = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// Whether an engine saw no prepare with an executor of its own since its `from`-th prepare.
bool built_nothing_inline(const RecordingEngine& engine, size_t from = 0) {
    for (size_t prepare = from; prepare < engine.m_own_executor_seen.size(); ++prepare) {
        if (engine.m_own_executor_seen[prepare]) { return false; }
    }
    return true;
}

}  // namespace

// Auto asks its question of every plan of the table, the plans of every variant included: two
// variants of two plans each (anira.v2.custom and a second engine). On promising engines alone the
// handler runs inline, every one of the four rows saying so. With the second plan of the second
// variant on an engine without the promise it runs worker, nothing is built inline on any engine,
// and the record names that plan by its entry, its variant and its engine.
TEST(AbiExecution, AutoAsksEveryPlanOfEveryVariant) {
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    const auto run = [&context](uint32_t last_engine_flags) {
        RecordingEngine shared;
        RecordingEngine first(ANIRA_ENGINE_FLAG_REALTIME_SAFE, "test.first");
        RecordingEngine last(last_engine_flags, "test.last");
        TwoVariantHandler handler(context, shared, first, last);
        EXPECT_EQ(handler.prepare(auto_contract(k_block, k_block, k_rate)), ANIRA_OK)
            << handler.m_err.message;
        const anira_execution execution = handler.execution();
        if (execution == ANIRA_EXECUTION_WORKER) {
            for (const RecordingEngine* engine : {&shared, &first, &last}) {
                EXPECT_TRUE(built_nothing_inline(*engine)) << engine->id();
            }
        }
        return execution;
    };
    anira_test::RecordCollector collector;
    EXPECT_EQ(run(ANIRA_ENGINE_FLAG_REALTIME_SAFE), ANIRA_EXECUTION_INLINE);
    EXPECT_EQ(run(0), ANIRA_EXECUTION_WORKER);
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "execution auto resolves to worker: models[1] of "
                                        "variants[1] on test.last runs on an engine without "
                                        "ANIRA_ENGINE_FLAG_REALTIME_SAFE; nothing is built inline",
                                        "native"),
              1U);
#endif
}

// Auto's time rule over two variants under a warm-up: the inline pass measures every plan of both
// variants on the preparing thread, and the check after the build walks the table across them.
// The second plan of the second variant spins 200 ms per inference; at a host rate of 2560 Hz a
// block of one hop lasts 200 ms, so its inline load is at least 1 against the ratio 0.5, while the
// pass-through plans take microseconds (a margin of thousands). The handler is built again as
// worker, every engine having seen the inline build first, and the record names that plan "of
// variants[1]" and the inline pass's figure. A second prepare decides from the index before
// anything is built, each variant's registered plans keyed with that variant's own text: worker,
// nothing built inline, the record naming the same plan and the model's figure.
TEST(AbiExecution, AutoTimesEveryPlanOfEveryVariant) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(2, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    RecordingEngine shared;
    RecordingEngine first(ANIRA_ENGINE_FLAG_REALTIME_SAFE, "test.first");
    RecordingEngine last(ANIRA_ENGINE_FLAG_REALTIME_SAFE, "test.last");
    last.m_spin_ms = 200;
    const anira::ContractHandle contract =
        auto_contract(k_block, k_block, 2560.0, ANIRA_DRIVER_RATIO_AUTO, /*warmup_iterations=*/1);
    anira_test::RecordCollector collector;
    {
        TwoVariantHandler handler(context, shared, first, last);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(handler.execution(), ANIRA_EXECUTION_WORKER);
        for (const RecordingEngine* engine : {&shared, &first, &last}) {
            EXPECT_FALSE(built_nothing_inline(*engine)) << engine->id() << ": the inline build";
        }
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "execution auto resolves to worker: models[1] of "
                                            "variants[1] on test.last: inline load ",
                                            "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector, "(the inline pass's figure, ", "native"),
                  1U);
        EXPECT_EQ(anira_test::count_records(collector, "; built again as worker", "native"), 1U);
#endif
    }
    const std::array<size_t, 3> prepared{shared.m_own_executor_seen.size(),
                                         first.m_own_executor_seen.size(),
                                         last.m_own_executor_seen.size()};
    {
        TwoVariantHandler again(context, shared, first, last);
        ASSERT_EQ(again.prepare(contract), ANIRA_OK) << again.m_err.message;
        EXPECT_EQ(again.execution(), ANIRA_EXECUTION_WORKER);
        EXPECT_TRUE(built_nothing_inline(shared, prepared[0]));
        EXPECT_TRUE(built_nothing_inline(first, prepared[1]));
        EXPECT_TRUE(built_nothing_inline(last, prepared[2]));
    }
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector,
                                        "execution auto resolves to worker: models[1] of "
                                        "variants[1] on test.last: inline load ",
                                        "native"),
              2U);
    EXPECT_EQ(anira_test::count_records(collector, "(the model's figure, ", "native"), 1U);
    EXPECT_EQ(anira_test::count_records(collector, "; built again as worker", "native"), 1U);
#endif
}

// A contract that warms up, at a host rate of 1e-3 (a block's period of ages): the inline pass's
// figure fits, and the inline build stands, its row comfortable, as the verdict under inline reads
// the same load the rule did. A second prepare reuses the inline figure, still inline.
TEST(AbiExecution, AutoKeepsTheInlineBuildWhenThePassFits) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(0, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    RecordingEngine engine;
    anira_test::RecordCollector collector;
    for (const bool reused : {false, true}) {
        SCOPED_TRACE(reused ? "the figure reused" : "the figure measured");
        Handler handler(context, mono_stream_model(), {}, {}, engine.engine());
        ASSERT_EQ(
            handler.prepare(auto_contract(k_block, k_block, 1e-3, ANIRA_DRIVER_RATIO_AUTO, 4)),
            ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(resolved_execution(handler), ANIRA_EXECUTION_INLINE);
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE));
        EXPECT_EQ(rows[0].warmup_outcome == static_cast<uint32_t>(ANIRA_WARMUP_OUTCOME_REUSED),
                  reused);
    }
    EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{true, true})) << "inline builds alone";
#ifdef ENABLE_LOGGING
    EXPECT_EQ(anira_test::count_records(collector, "execution auto resolves to inline", "native"),
              2U);
#endif
}

// ---- the built-in engines -----------------------------------------------------------------------

// Forced inline runs on every built-in engine of the build, none of which promises real-time
// safety (a Warning, and the calls outside RealtimeSanitizer's scope): the bundled model of
// y = 0.5 x on a 512-sample mono stream, its pass on the preparing thread over a context without
// a pool, then a stream through the ordinary entry, every block the input times 0.5 at latency 0,
// every call ANIRA_OK.
TEST(AbiExecution, EveryBuiltInEngineRunsInlineWhenForced) {
    const std::vector<anira_engine> engines = anira_test::built_in_engines();
    if (engines.empty()) { GTEST_SKIP() << "no built-in engine in this build"; }
    const anira::ModelConfig half = anira::ModelConfig::from_file(k_variant_gain_half_model_json);
    const Context context(0);
    for (const anira_engine engine : engines) {
        SCOPED_TRACE(anira_test::engine_word(engine));
        const std::array<anira_backend_id, 1> candidates{anira_test::cpu_backend(engine)};
        Handler handler(context, half, candidates);
        anira::ContractHandle contract =
            anira_test::file_contract(k_variant_gain_contract_json, k_block);
        contract.hard_execution(ANIRA_EXECUTION_INLINE);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].engine, static_cast<uint32_t>(engine));
        EXPECT_EQ(rows[0].execution, static_cast<uint32_t>(ANIRA_EXECUTION_INLINE));
        EXPECT_EQ(rows[0].engine_flags & ANIRA_ENGINE_FLAG_REALTIME_SAFE, 0U);
        ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
        for (size_t call = 0; call < 16; ++call) {
            std::vector<float> block = ramp_from(call * k_block, k_block);
            const std::vector<float> input = block;
            ASSERT_EQ(process_inplace(handler.m_handler, block), ANIRA_OK) << "call " << call;
            for (size_t i = 0; i < block.size(); ++i) {
                ASSERT_EQ(block[i], 0.5F * input[i]) << "call " << call << ", sample " << i;
            }
        }
    }
}
