// The run of the real-time cases (#267): a pipeline with every per-chunk piece a Hard call can
// run, and the block shapes and entries it is driven through on the driver thread. Three
// executables drive it: test_abi under RealtimeSanitizer (test_Execution.cpp, checked by the
// desktop-tests-rtsan leg), test_clock, which counts the driver thread's clock reads across it
// (test_DriverClock.cpp), and test_allocation, which counts its requests to operator new
// (test_HardEntryAllocation.cpp).
//
//   the pipeline   two variants of run_model() (a mono Streamed stream, a Static input, a Static
//                  output and a declared State pair, so the session is stateful and its engine
//                  is reset at each stream's first inference and behind each variant switch), on
//                  an engine the caller adds to the pipeline, and realtime_processor(), which
//                  fills all five per-chunk phases and promises each. A hybrid handler (#260)
//                  runs the model without the State pair, which would make it inline, and drives
//                  its twins at a timeout of 0 (Twins::Immediate).
//   the drive      k_run_blocks blocks of one BlockShape (1/4, 1, 3/2 and 4 hops, and #228's
//                  sequence over a range from 1 sample to a hop) through the six Hard entries in
//                  turn (process, process_multi, push_data with pop_data, push_data_multi with
//                  pop_data_multi) and, for an inline or a hybrid handler, the four _wait twins,
//                  each called from a function declared ANIRA_NONBLOCKING; anira_handler_reset
//                  every k_reset_every blocks.
//   the bystanders meanwhile a second thread switches the variant back and forth (the contract's
//                  default ANIRA_VARIANT_STATE_FRESH) and a third stores the Static input.
//
// A meter (an object with enter() and leave(): NoMeter, or a CountingMeter over a per-thread
// counter) is told on the driver thread when each entry starts and when it returns; it sees
// nothing of the test's own code between the calls. drive_every_shape() is the run the three
// binaries take: every shape prepared, checked and driven, the meter summed over all of them.
#ifndef ANIRA_TEST_ABI_REALTIME_RUN_H
#define ANIRA_TEST_ABI_REALTIME_RUN_H

#include <anira/abi/config.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "../support/rtsan_disabled.h"
#include "capi/handler.h"
#include "capi/handles.h"
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/SessionElement.h"

namespace anira_test {

inline constexpr size_t k_run_blocks = 4096;   ///< the blocks of one drive
inline constexpr size_t k_reset_every = 1024;  ///< a drive resets the handler every this many
inline constexpr uint32_t k_gain_slot = 1;     ///< run_model()'s Static input, by input slot

// ---- the engine and the processor ---------------------------------------------------------------

inline constexpr const char* k_realtime_engine_id = "org.anira.test.realtime";

/// A C engine that keeps ANIRA_ENGINE_FLAG_REALTIME_SAFE: process is the pass-through
/// (passthrough(): the stream, the Static input into the Static output, the State pair's input
/// half into its output half) and reset does nothing; both count their calls, and nothing else
/// but process's wait at a closed gate, when a case closes it (close_gate).
/// ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, so run_model() names it by an entry without a source.
/// Declared before the handler that runs it.
class RealtimeEngine {
public:
    RealtimeEngine() {
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.user_data = this;
        desc.flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE | ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;
        desc.process = process_slot;
        desc.reset = reset_slot;
        anira_error err = ANIRA_ERROR_INIT;
        EXPECT_EQ(anira_custom_engine_create(k_realtime_engine_id, &desc, &m_engine, &err),
                  ANIRA_OK)
            << err.message;
    }
    ~RealtimeEngine() { anira_custom_engine_destroy(m_engine); }
    RealtimeEngine(const RealtimeEngine&) = delete;
    RealtimeEngine& operator=(const RealtimeEngine&) = delete;
    RealtimeEngine(RealtimeEngine&&) = delete;
    RealtimeEngine& operator=(RealtimeEngine&&) = delete;

    const anira_custom_engine* engine() const noexcept { return m_engine; }

    /// The next call on a handler's own executor (ANIRA_ENGINE_CALL_OWN_EXECUTOR) waits until a
    /// call on a shared slot has entered since, at most k_wait_s (m_own_timeouts counts a wait that
    /// ran out): a hybrid call's first chunk, on the driver thread, then still runs while an
    /// inference thread serves an offer of the same call, so the offer is served by order and not
    /// by how soon an idle inference thread wakes. The wait sleeps outside RealtimeSanitizer's
    /// scope. Off until armed.
    void arm_own_wait() const noexcept {
        m_shared_target.store(m_shared_entered.load() + 1);
        m_own_waits.store(true);
    }

    /// While the gate is closed, every call waits in process, before its pass-through, until
    /// open_gate(), at most k_wait_s (m_gate_timeouts counts a wait that ran out): no chunk can
    /// be done before the case opens it, so a wait of the driver thread for one cannot end in its
    /// spin. For a handler on worker execution, whose calls run on the inference threads (on the
    /// session's own executor: the State pair makes it stateful). The wait sleeps outside
    /// RealtimeSanitizer's scope. Open until closed.
    void close_gate() const noexcept { m_gate_closed.store(true); }
    void open_gate() const noexcept { m_gate_closed.store(false); }

    // What the callbacks count through their user data: mutable, so that a const engine counts.
    mutable std::atomic<int> m_calls{0};
    mutable std::atomic<int> m_resets{0};
    mutable std::atomic<int> m_shared_entered{0};  ///< calls on a shared slot
    mutable std::atomic<int> m_own_timeouts{0};    ///< armed waits that ran out at k_wait_s
    mutable std::atomic<int> m_exits{0};           ///< calls that returned from process
    mutable std::atomic<int> m_gate_timeouts{0};   ///< gate waits that ran out at k_wait_s

private:
    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        const auto* self = static_cast<const RealtimeEngine*>(user_data);
        self->m_calls.fetch_add(1);
        self->wait_at_the_gate();
        if ((ctx->flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) == 0U) {
            self->m_shared_entered.fetch_add(1);
        } else if (self->m_own_waits.exchange(false)) {
            self->wait_for_a_shared_call();
        }
        const anira_status status = passthrough(*ctx);
        self->m_exits.fetch_add(1);
        return status;
    }

    void wait_at_the_gate() const noexcept {
        if (!m_gate_closed.load()) { return; }
        const RtsanDisabled waiting_on_purpose;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_wait_s);
        while (m_gate_closed.load()) {
            if (std::chrono::steady_clock::now() > deadline) {
                m_gate_timeouts.fetch_add(1);
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(20));
        }
    }

    void wait_for_a_shared_call() const noexcept {
        const RtsanDisabled waiting_on_purpose;
        const int target = m_shared_target.load();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_wait_s);
        while (m_shared_entered.load() < target) {
            if (std::chrono::steady_clock::now() > deadline) {
                m_own_timeouts.fetch_add(1);
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    static void ANIRA_CALL reset_slot(const anira_engine_ctx* /*ctx*/,
                                      void* /*prepared*/,
                                      void* user_data) noexcept {
        static_cast<const RealtimeEngine*>(user_data)->m_resets.fetch_add(1);
    }

    anira_custom_engine* m_engine = nullptr;
    mutable std::atomic<bool> m_own_waits{false};
    mutable std::atomic<int> m_shared_target{0};
    mutable std::atomic<bool> m_gate_closed{false};
};

/// The calls of each phase of realtime_processor(), on whichever thread ran it.
struct PhaseCounts {
    std::atomic<int> m_pre_process{0};
    std::atomic<int> m_post_process{0};
    std::atomic<int> m_before_inference{0};
    std::atomic<int> m_after_inference{0};
    std::atomic<int> m_reset{0};
};

inline anira_status ANIRA_CALL counted_pre_process(const anira_processor_ctx* ctx,
                                                   void* /*prepared*/,
                                                   void* user_data) noexcept {
    static_cast<PhaseCounts*>(user_data)->m_pre_process.fetch_add(1);
    return anira_processor_default_pre_process(ctx);
}

inline anira_status ANIRA_CALL counted_post_process(const anira_processor_ctx* ctx,
                                                    void* /*prepared*/,
                                                    void* user_data) noexcept {
    static_cast<PhaseCounts*>(user_data)->m_post_process.fetch_add(1);
    return anira_processor_default_post_process(ctx);
}

inline anira_status ANIRA_CALL counted_before_inference(const anira_processor_ctx* /*ctx*/,
                                                        void* /*prepared*/,
                                                        void* user_data) noexcept {
    static_cast<PhaseCounts*>(user_data)->m_before_inference.fetch_add(1);
    return ANIRA_OK;
}

inline anira_status ANIRA_CALL counted_after_inference(const anira_processor_ctx* /*ctx*/,
                                                       void* /*prepared*/,
                                                       void* user_data) noexcept {
    static_cast<PhaseCounts*>(user_data)->m_after_inference.fetch_add(1);
    return ANIRA_OK;
}

inline void ANIRA_CALL counted_reset(const anira_processor_ctx* /*ctx*/,
                                     void* /*prepared*/,
                                     void* user_data) noexcept {
    static_cast<PhaseCounts*>(user_data)->m_reset.fetch_add(1);
}

/// A processor that fills all five per-chunk phases, each promised real-time (its bit in
/// realtime_phases): pre_process and post_process count and run the default bodies, the two
/// inference hooks and reset only count, into `counts`.
inline anira_processor_desc realtime_processor(PhaseCounts& counts) {
    anira_processor_desc processor = ANIRA_PROCESSOR_DESC_INIT;
    processor.user_data = &counts;
    processor.pre_process = counted_pre_process;
    processor.post_process = counted_post_process;
    processor.before_inference = counted_before_inference;
    processor.after_inference = counted_after_inference;
    processor.reset = counted_reset;
    processor.realtime_phases =
        ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) |
        ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
        ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE) | ANIRA_PHASE_BIT(ANIRA_PHASE_RESET);
    return processor;
}

// ---- the model and the handler ----------------------------------------------------------------

/// The run's model on the engine `engine_id`, named by an entry without a source: inputs [in,
/// gain, state_in], outputs [out, peak, state_out]. "in" and "out" are a mono Streamed tensor of
/// one hop (k_block), "gain" and "peak" Static tensors of one element, "state_in" and
/// "state_out" a declared State pair of two elements. Equal element counts slot by slot, so the
/// pass-through engines carry every slot. Without `with_state` the State pair is left out (inputs
/// [in, gain], outputs [out, peak]): a stateless model, which hybrid execution needs (a stateful
/// one resolves to inline), its three shared slots the pool's.
inline anira::ModelConfig run_model(const char* engine_id, bool with_state = true) {
    anira::ModelConfig model;
    model.add_model(engine_id);
    model.input(stream_tensor("in", 1, k_block, k_block));
    model.input(static_tensor("gain", {1}));
    model.output(stream_tensor("out", 1, k_block, k_block));
    model.output(static_tensor("peak", {1}));
    if (!with_state) {
        model.max_instances(3);
        return model;
    }
    anira::TensorSpec state_in("state_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_in.axis(0, ANIRA_AXIS_ANY, 2);
    EXPECT_EQ(anira_tensor_spec_set_state_source(state_in.native(), "state_out"), ANIRA_OK);
    anira::TensorSpec state_out("state_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STATE);
    state_out.axis(0, ANIRA_AXIS_ANY, 2);
    model.input(state_in);
    model.output(state_out);
    return model;
}

/// The slots of either side of run_model(): three with the State pair, two without.
inline uint32_t run_slots(bool with_state) noexcept {
    return with_state ? 3U : 2U;
}

/// The registered engine `engine_id` on the CPU path, as the candidate of an inference stage.
inline anira::BackendId cpu_candidate(const char* engine_id) {
    return {.struct_size = sizeof(anira_backend_id),
            .engine = ANIRA_ENGINE_CUSTOM,
            .provider = ANIRA_PROVIDER_CPU,
            .engine_id = engine_id};
}

/// A handler over the run's pipeline: the engine `engine_id` names, which the caller added to
/// `pipeline` before, two variants of run_model(engine_id, with_state) on it, and
/// realtime_processor(counts). The handler copies the pipeline at create; `counts` outlives the
/// handler.
class RunHandler {
public:
    RunHandler(const Context& context,
               anira::Pipeline& pipeline,
               const char* engine_id,
               PhaseCounts& counts,
               bool with_state = true)
        : m_slots(run_slots(with_state)) {
        const anira::ModelConfig model = run_model(engine_id, with_state);
        pipeline.add_inference({model, model}, {cpu_candidate(engine_id)});
        const anira_processor_desc processor = realtime_processor(counts);
        EXPECT_EQ(anira_pipeline_add_processor(pipeline.native(), &processor, &m_err), ANIRA_OK)
            << m_err.message;
        EXPECT_EQ(anira_handler_create(context.m_context, pipeline.native(), &m_handler, &m_err),
                  ANIRA_OK)
            << m_err.message;
    }
    ~RunHandler() { anira_handler_destroy(m_handler); }
    RunHandler(const RunHandler&) = delete;
    RunHandler& operator=(const RunHandler&) = delete;
    RunHandler(RunHandler&&) = delete;
    RunHandler& operator=(RunHandler&&) = delete;

    anira_status prepare(const anira::ContractHandle& contract) {
        m_err = ANIRA_ERROR_INIT;
        return anira_handler_prepare(m_handler, contract.native(), &m_err);
    }

    uint32_t m_slots;  ///< the slots of either side (run_slots)
    anira_handler* m_handler = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

// ---- the contract and the block shapes --------------------------------------------------------

/// A host block range and the blocks a drive takes inside it, in order, repeated.
struct BlockShape {
    const char* m_name;
    uint32_t m_min;
    uint32_t m_max;
    std::vector<size_t> m_blocks;
};

/// The shapes every run goes through: blocks of 1/4, 1, 3/2 and 4 hops, and #228's sequence
/// over a range from 1 sample to a hop.
inline std::vector<BlockShape> block_shapes() {
    return {
        {.m_name = "a quarter hop", .m_min = 128, .m_max = 128, .m_blocks = {128}},
        {.m_name = "one hop", .m_min = 512, .m_max = 512, .m_blocks = {512}},
        {.m_name = "three halves of a hop", .m_min = 768, .m_max = 768, .m_blocks = {768}},
        {.m_name = "four hops", .m_min = 2048, .m_max = 2048, .m_blocks = {2048}},
        {.m_name = "a range from 1 sample to a hop",
         .m_min = 1,
         .m_max = 512,
         .m_blocks = {512, 37, 1, 512, 256, 1, 1, 511, 64, 32, 512, 3}},
    };
}

/// How a run's handler executes: the contract's execution, driver_ratio and driver_wait (unset:
/// the platform's default), and whether its prepare measures (the default warm-up) or takes an
/// explicit budget of `m_budget_ms` without a pass (5 ms: under hybrid every call's batch fits half
/// a call; 30 ms: the batch of a call of four hops is collected one call later).
struct RunExecution {
    anira_execution m_execution = ANIRA_EXECUTION_INLINE;
    double m_driver_ratio = ANIRA_DRIVER_RATIO_AUTO;
    std::optional<anira_wait_strategy> m_driver_wait;
    bool m_measured = false;
    double m_budget_ms = 5.0;
};

/// The run's Hard contract over `shape` at k_rate, blocks a miss fills with zeros.
inline anira::ContractHandle run_contract(const BlockShape& shape, const RunExecution& run) {
    anira::Hard hard{.host_block_min = static_cast<double>(shape.m_min),
                     .host_block_max = static_cast<double>(shape.m_max),
                     .host_rate = k_rate};
    if (!run.m_measured) {
        hard.budget = std::chrono::duration<double, std::milli>(run.m_budget_ms);
        hard.warmup = ANIRA_WARMUP_NONE;
    }
    hard.on_miss = ANIRA_MISS_ZEROS;
    hard.execution = run.m_execution;
    hard.driver_ratio = run.m_driver_ratio;
    hard.driver_wait = run.m_driver_wait;
    return anira::ContractHandle(hard);
}

// ---- the bystanders ---------------------------------------------------------------------------

/// The handler's two other threads while a drive runs: one switches the variant back and
/// forth, one stores the Static input, each in a loop with a short sleep until this object is
/// destroyed. Their entries are [thread-safe] ANIRA_NONBLOCKING, so RealtimeSanitizer checks
/// them on their own threads. Declared after the handler, so they stop before it goes.
class Bystanders {
public:
    explicit Bystanders(anira_handler* handler)
        : m_switcher([this, handler] { switch_variants(handler); })
        , m_storer([this, handler] { store_static_input(handler); }) {}
    ~Bystanders() {
        m_stop.store(true);
        m_switcher.join();
        m_storer.join();
    }
    Bystanders(const Bystanders&) = delete;
    Bystanders& operator=(const Bystanders&) = delete;
    Bystanders(Bystanders&&) = delete;
    Bystanders& operator=(Bystanders&&) = delete;

    /// Returns once each thread has landed one more call than when it was called, so that the
    /// stream around it has a switch and a store in it; fails after k_wait_s.
    void await_progress() const {
        const int switches = m_switches.load();
        const int stores = m_stores.load();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(k_wait_s);
        while (m_switches.load() == switches || m_stores.load() == stores) {
            if (std::chrono::steady_clock::now() > deadline) {
                ADD_FAILURE() << "a bystander made no call in " << k_wait_s << " s";
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    int switches() const noexcept { return m_switches.load(); }
    int stores() const noexcept { return m_stores.load(); }

private:
    void switch_variants(anira_handler* handler) {
        uint32_t variant = 0;
        while (!m_stop.load()) {
            variant ^= 1U;
            if (anira_handler_set_variant(handler, variant) == ANIRA_OK) {
                m_switches.fetch_add(1);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    void store_static_input(anira_handler* handler) {
        float gain = 0.0F;
        while (!m_stop.load()) {
            gain = gain >= 1.0F ? 0.0F : gain + 0.125F;
            const anira_tensor value = whole_f32(&gain, {1});
            if (anira_handler_set_static_input(handler, k_gain_slot, &value) == ANIRA_OK) {
                m_stores.fetch_add(1);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    std::atomic<bool> m_stop{false};
    std::atomic<int> m_switches{0};
    std::atomic<int> m_stores{0};
    std::thread m_switcher;
    std::thread m_storer;
};

// ---- the drive --------------------------------------------------------------------------------

/// The _wait twins, each called from a function declared ANIRA_NONBLOCKING: under
/// RealtimeSanitizer the twin's body runs in a real-time context, as when a host calls it from
/// its audio callback. For a twin that never sleeps: an inline handler's, and a hybrid handler's
/// at a timeout of 0 (a twin that waits sleeps or enters the kernel, which RealtimeSanitizer
/// reports; the library exempts the ordinary entries' wait under the driver ratio alone, not a
/// twin's, whose wait is the host's choice).
inline anira_status process_wait_nonblocking(anira_handler* handler,
                                             const anira_tensor* in,
                                             const anira_tensor* out,
                                             size_t* delivered,
                                             double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return anira_handler_process_wait(handler, in, 0, out, 0, delivered, timeout_ms);
}

inline anira_status process_multi_wait_nonblocking(anira_handler* handler,
                                                   const anira_tensor* inputs,
                                                   const anira_tensor* outputs,
                                                   uint32_t slots,
                                                   size_t* delivered,
                                                   double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return anira_handler_process_multi_wait(handler,
                                            inputs,
                                            slots,
                                            outputs,
                                            slots,
                                            delivered,
                                            timeout_ms);
}

inline anira_status pop_data_wait_nonblocking(anira_handler* handler,
                                              const anira_tensor* out,
                                              size_t* delivered,
                                              double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return anira_handler_pop_data_wait(handler, out, 0, delivered, timeout_ms);
}

inline anira_status pop_data_multi_wait_nonblocking(anira_handler* handler,
                                                    const anira_tensor* outputs,
                                                    uint32_t slots,
                                                    size_t* delivered,
                                                    double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return anira_handler_pop_data_multi_wait(handler, outputs, slots, delivered, timeout_ms);
}

/// A meter that measures nothing: the drive under RealtimeSanitizer alone.
struct NoMeter {
    void enter() noexcept {}
    void leave() noexcept {}
};

/// A meter that sums how far a per-thread counter moved while the driver thread was inside an
/// entry: `m_read` reads the calling thread's counter (test_clock's clock reads,
/// test_allocation's requests to operator new) and must itself read no clock and allocate
/// nothing.
struct CountingMeter {
    uint64_t (*m_read)() noexcept = nullptr;
    uint64_t m_entered = 0;
    uint64_t m_count = 0;
    uint64_t m_calls = 0;  ///< the calls metered

    void enter() noexcept {
        ++m_calls;
        m_entered = m_read();
    }
    void leave() noexcept { m_count += m_read() - m_entered; }
};

/// The _wait twins a drive calls: none; an inline handler's (5 ms and ANIRA_WAIT_FOREVER, which
/// never wait: the call collects what it ran); a hybrid handler's at a timeout of 0, whose wait
/// ends at its start (each chunk's word read once, never a sleep), so that the whole twin, the
/// call's chunks offered to the inference threads included, stays inside RealtimeSanitizer's scope.
enum class Twins : uint8_t { None, Inline, Immediate };

/// What a drive's Hard calls returned: their number, the misses (a success), the failures
/// (ANIRA_FAILED) and the first failure's status.
struct DriveTally {
    size_t m_calls = 0;
    size_t m_missed = 0;
    size_t m_failed = 0;
    anira_status m_first_failure = ANIRA_OK;
};

/// Drives a prepared handler of run_model() through k_run_blocks blocks of `shape` on the
/// calling thread, its driver thread: block b takes form b % 4 of the six Hard entries (process;
/// process_multi; push_data then pop_data; push_data_multi then pop_data_multi), and with
/// `twins` other than Twins::None form b % 8, whose last four are the twins from a nonblocking
/// function (Twins::Inline: process_wait with a 5 ms timeout; process_multi_wait with
/// ANIRA_WAIT_FOREVER; push_data then pop_data_wait, 5 ms; push_data_multi then
/// pop_data_multi_wait, forever. Twins::Immediate: the same four at a timeout of 0). The multi
/// forms leave the Static input out (the bystanders store it), read the Static output and carry the
/// empty tensor at the State positions. anira_handler_reset every k_reset_every blocks. Halfway it
/// waits for the bystanders' progress, when there are bystanders. `meter` is told around every
/// entry. `slots` is the handler's slots of either side (RunHandler::m_slots): the multi forms
/// carry that many tensors, the State positions last.
template <class Meter>
DriveTally drive(anira_handler* handler,
                 const BlockShape& shape,
                 Twins twins,
                 const Bystanders* bystanders,
                 Meter& meter,
                 uint32_t slots = 3) {
    constexpr uint32_t k_slots = 3;
    const bool immediate = twins == Twins::Immediate;
    const double timeout_ms = immediate ? 0.0 : 5.0;
    const double forever_ms = immediate ? 0.0 : ANIRA_WAIT_FOREVER;
    std::vector<float> input(shape.m_max);
    std::vector<float> output(shape.m_max);
    float peak = 0.0F;
    const std::array<float*, 1> in_planes{input.data()};
    const std::array<float*, 1> out_planes{output.data()};
    const anira_tensor empty = empty_planar_f32(1);
    DriveTally tally;
    const auto metered = [&meter, &tally](const auto& call) {
        meter.enter();
        const anira_status status = call();
        meter.leave();
        ++tally.m_calls;
        if (status == ANIRA_MISSED) { ++tally.m_missed; }
        if (ANIRA_FAILED(status) && tally.m_failed++ == 0) { tally.m_first_failure = status; }
    };
    const size_t forms = twins == Twins::None ? 4 : 8;
    size_t position = 0;
    for (size_t b = 0; b < k_run_blocks; ++b) {
        if (bystanders != nullptr && b == k_run_blocks / 2) { bystanders->await_progress(); }
        if (b > 0 && b % k_reset_every == 0) {
            meter.enter();
            anira_handler_reset(handler);
            meter.leave();
        }
        const size_t samples = shape.m_blocks[b % shape.m_blocks.size()];
        for (size_t i = 0; i < samples; ++i) {
            input[i] = static_cast<float>((position + i) % 4096) / 4096.0F;
        }
        position += samples;
        const anira_tensor in = planar_f32(in_planes.data(), 1, samples);
        const anira_tensor out = planar_f32(out_planes.data(), 1, samples);
        const std::array<anira_tensor, k_slots> inputs{in, empty, empty};
        const std::array<anira_tensor, k_slots> outputs{out, whole_f32(&peak, {1}), empty};
        std::array<size_t, k_slots> counts{};
        size_t delivered = 0;
        switch (b % forms) {
            case 0:
                metered(
                    [&] { return anira_handler_process(handler, &in, 0, &out, 0, &delivered); });
                break;
            case 1:
                metered([&] {
                    return anira_handler_process_multi(handler,
                                                       inputs.data(),
                                                       slots,
                                                       outputs.data(),
                                                       slots,
                                                       counts.data());
                });
                break;
            case 2:
                metered([&] { return anira_handler_push_data(handler, &in, 0); });
                metered([&] { return anira_handler_pop_data(handler, &out, 0, &delivered); });
                break;
            case 3:
                metered(
                    [&] { return anira_handler_push_data_multi(handler, inputs.data(), slots); });
                metered([&] {
                    return anira_handler_pop_data_multi(handler,
                                                        outputs.data(),
                                                        slots,
                                                        counts.data());
                });
                break;
            case 4:
                metered([&] {
                    return process_wait_nonblocking(handler, &in, &out, &delivered, timeout_ms);
                });
                break;
            case 5:
                metered([&] {
                    return process_multi_wait_nonblocking(handler,
                                                          inputs.data(),
                                                          outputs.data(),
                                                          slots,
                                                          counts.data(),
                                                          forever_ms);
                });
                break;
            case 6:
                metered([&] { return anira_handler_push_data(handler, &in, 0); });
                metered([&] {
                    return pop_data_wait_nonblocking(handler, &out, &delivered, timeout_ms);
                });
                break;
            default:
                metered(
                    [&] { return anira_handler_push_data_multi(handler, inputs.data(), slots); });
                metered([&] {
                    return pop_data_multi_wait_nonblocking(handler,
                                                           outputs.data(),
                                                           slots,
                                                           counts.data(),
                                                           forever_ms);
                });
                break;
        }
    }
    return tally;
}

/// The semaphore waits counted on every chunk of a session so far: the driver thread's waits
/// asleep on a chunk under driver_wait BLOCKING.
inline uint32_t semaphore_waits(const anira::SessionElement& session) {
    uint32_t waits = 0;
    for (const auto& chunk : session.m_struct_pool) {
        waits += chunk->m_completion.semaphore().waits();
    }
    return waits;
}

/// The run under `run` through every block shape, each prepared with the explicit budget and
/// driven with the bystanders beside it (the twins under inline and hybrid execution); `meter` sums
/// over every shape. Per shape: every plan row has the run's execution and an engine that
/// promises real-time safety; no call fails; under inline execution none misses; both
/// bystanders landed calls; and under worker execution at a driver ratio above 0 calls took the
/// ratio's wait and waited the way the resolved driver_wait says (unset: the platform's default;
/// where the driver thread may not block, BLOCKING resolves to SPIN_BACKOFF): polling no word
/// under BLOCKING, asleep on none under SPIN_BACKOFF. That a SPIN_BACKOFF wait polls a chunk's
/// word is said of the whole run, not of each shape: a wait whose chunk is done when it starts
/// polls nothing, and a quarter hop's waits mostly meet their chunks done (about a thousand polls
/// in 4096 calls on an idle machine, none at all on a loaded one, where the woken inference thread
/// of a BLOCKING pool can finish every chunk first), while a shape of a hop or more polls some
/// hundred thousand times. A BLOCKING wait
/// spins on the word before it sleeps (detail::spin_then_block, #302) and the pass-through takes
/// no time, so whether one of the run's waits reaches the chunk's semaphore is timing alone and
/// nothing is said of it here (AbiExecution.ABlockingRatioWaitSleepsOnTheChunkOutsideTheScope
/// sleeps there behind an engine's closed gate, test_Wait by construction). Under hybrid
/// execution (#260) a shape of at most one hop a call resolves to inline; whether a hybrid call
/// waits depends on the inference threads, so nothing is said of its waits. The multi forms carry
/// the handler's slots (RunHandler::m_slots).
template <class Meter>
void drive_every_shape(RunHandler& handler, const RunExecution& run, Meter& meter) {
    const bool inline_execution = run.m_execution == ANIRA_EXECUTION_INLINE;
    const bool waits = run.m_execution == ANIRA_EXECUTION_WORKER && run.m_driver_ratio > 0.0;
    const bool spins = anira::capi::resolved_driver_wait(run.m_driver_wait.value_or(
                           anira::capi::k_default_wait)) == ANIRA_WAIT_SPIN_BACKOFF;
    const uint32_t run_polls = anira::CompletionWord::polls();
    for (const BlockShape& shape : block_shapes()) {
        SCOPED_TRACE(shape.m_name);
        ASSERT_EQ(handler.prepare(run_contract(shape, run)), ANIRA_OK) << handler.m_err.message;
        const anira_execution resolved =
            run.m_execution == ANIRA_EXECUTION_HYBRID && shape.m_max <= k_block
                ? ANIRA_EXECUTION_INLINE
                : run.m_execution;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), resolved);
        const anira_plan_report* report = anira_handler_plan_report(handler.m_handler);
        ASSERT_NE(report, nullptr);
        uint32_t count = anira_plan_report_num_plans(report);
        std::vector<anira_plan_info> rows(count);
        ASSERT_EQ(anira_plan_report_plans(report, sizeof(anira_plan_info), &count, rows.data()),
                  ANIRA_OK);
        for (const anira_plan_info& row : rows) {
            EXPECT_EQ(row.execution, static_cast<uint32_t>(resolved));
            EXPECT_NE(row.engine_flags & ANIRA_ENGINE_FLAG_REALTIME_SAFE, 0U);
        }
        const std::shared_ptr<anira::SessionElement> session = session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const uint64_t ratio_waits = handler.m_handler->m_manager->ratio_waits();
        const uint32_t sleeps = semaphore_waits(*session);
        const uint32_t polls = anira::CompletionWord::polls();
        DriveTally tally;
        {
            const Bystanders bystanders(handler.m_handler);
            tally = drive(handler.m_handler,
                          shape,
                          inline_execution                            ? Twins::Inline
                          : run.m_execution == ANIRA_EXECUTION_HYBRID ? Twins::Immediate
                                                                      : Twins::None,
                          &bystanders,
                          meter,
                          handler.m_slots);
            EXPECT_GT(bystanders.switches(), 0);
            EXPECT_GT(bystanders.stores(), 0);
        }
        EXPECT_EQ(tally.m_failed, 0U) << "the first failure: " << tally.m_first_failure;
        EXPECT_GT(tally.m_calls, 0U);
        if (inline_execution) { EXPECT_EQ(tally.m_missed, 0U); }
        if (waits) {
            EXPECT_GT(handler.m_handler->m_manager->ratio_waits(), ratio_waits)
                << "no call took the ratio's wait";
            if (spins) {
                EXPECT_EQ(semaphore_waits(*session), sleeps) << "a spinning wait slept";
            } else {
                EXPECT_EQ(anira::CompletionWord::polls(), polls) << "a blocking wait polled";
            }
        }
    }
    if (waits && spins) {
        EXPECT_NE(anira::CompletionWord::polls(), run_polls) << "no wait of the run polled a word";
    }
}

}  // namespace anira_test

#endif  // ANIRA_TEST_ABI_REALTIME_RUN_H
