// Hybrid execution (#260): ANIRA_EXECUTION_HYBRID runs a handler's inferences on the driver thread
// as inline does, and shares a call that runs several inferences with the inference threads: every
// chunk but the first is offered to them, and an inference thread serves the offer on a shared slot
// of the plan's pooled model when one is free at once, and the driver thread runs, on the
// handler's own executor, every chunk no inference thread took. The latency is sized as a
// worker's with the driver thread as one more parallel inference (k = 1 + the model's shared
// slots, at most the pool's threads) and the driver ratio as its wait share; a call whose block
// is not deliverable waits for the oldest chunk in flight until its start plus the ratio's share
// of its block's period, and a chunk not done by then is a miss.
//
// What is checked: the surface and the resolution (a stateful model, a range in which no call
// runs two inferences, a context without a pool: inline, with an Info record); the pooled model
// and the own executor; the stream (worker's and inline's samples), the latency against the
// calculator's worker term at n = k (one batch and several, the pickup margin once per call);
// parallel calls by order (the driver thread's on its own executor, the helpers' on shared
// slots, each executor on views of its own); the wait that follows the block, a varying sequence
// that needs an earlier call's helper chunk; a busy pool, which degrades to inline's work and
// drops the offers (at a reachable deadline too, where it overruns the call); a late helper
// chunk, which is a miss and not a stall; the twins by the host's timeout, the pop twin and a
// twin without an inference thread; a generator; the verdict (the worse of the stream's and the
// driver thread's share), the rows and the records; an added variant beside the stream and its
// Warning; a removal behind running offers; the promises; a Static output a helper
// captured; the offer's paths of instance-aware dispatch and a sequence that wrapped onto
// another plan, stepped by a thread of the test's own (InferenceThread::execute) behind a pool
// held busy on another engine, and a seam inside the offer's service
// (RunList::set_pick_seam, PickSeamPoint::OfferPopped). Counts, orders and exact streams; a wait
// that must end early has a deadline of seconds that a passing run never reaches (host rate 50 Hz:
// a hop of 512 samples lasts 10.24 s), and a time is only ever waited past, never raced.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../support/log_record_collector.h"
#include "../support/rtsan_disabled.h"
#include "engines/Adapter.h"  // IWYU pragma: keep (the complete engine::Loaded)
#include "float_face.h"
#include "handler_support.h"
#include "scheduler/CompletionWord.h"
#include "scheduler/Core.h"
#include "scheduler/HardStream.h"
#include "scheduler/InferenceManager.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/LatencyCalculator.h"
#include "scheduler/RunList.h"
#include "scheduler/SessionElement.h"

namespace {

using anira_test::Context;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_custom;
using anira_test::k_rate;
using Clock = std::chrono::steady_clock;
using anira::scheduler::InferenceThread;
using anira::scheduler::RunList;

/// A host block of four hops: a call forms four chunks.
constexpr uint32_t k_call = 4 * k_block;
/// The pool of the hybrid tests' contexts and the shared slots of their model: k = 1 + 3.
constexpr uint32_t k_pool = 3;
constexpr uint32_t k_slots = 3;
constexpr uint32_t k_parallel = 1 + std::min(k_slots, k_pool);
/// A hop of 512 samples at 50 Hz lasts 10.24 s: a ratio's deadline a passing run never reaches.
constexpr double k_slow_rate = 50.0;
/// A finite timeout a passing run never reaches.
constexpr double k_long_ms = 1000.0 * anira_test::k_wait_s;

/// A thread the test marks: the engine counts the shared calls it runs (m_shared_on_marked).
thread_local bool t_marked = false;

/// Waits until `condition` holds, at most k_wait_s; whether it held.
template <typename Condition>
bool wait_until(Condition condition) {
    const auto deadline = Clock::now() + std::chrono::seconds(anira_test::k_wait_s);
    while (!condition()) {
        if (Clock::now() > deadline) { return false; }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    return true;
}

/// A C engine under anira.v2.custom: the pass-through that tells the driver thread's calls (on
/// the handler's own executor, ANIRA_ENGINE_CALL_OWN_EXECUTOR) from the helpers' (on a shared
/// slot), records the load's shared slots and the prepares' ANIRA_PREPARE_OWN_EXECUTOR, and holds
/// calls on request: the next own call until a shared call has entered (arm_own_wait) or while
/// the own gate is closed (m_hold_next_own), the next shared call until an own call has entered
/// (arm_shared_wait), and the next shared call, or every one, while the shared gate is closed.
/// Every hold is bounded by k_wait_s (m_timeouts counts the ones that ran out). An own call sleeps
/// m_own_sleep_us first (a slow model on the driver thread). A second output (a Static one) gets
/// 1 from an own call and 2 from a shared one. It records the view each call gets (the context's
/// address): the first per executor, and every call whose view is another one
/// (m_view_changes). ANIRA_ENGINE_FLAG_REALTIME_SAFE by default. Declared before the Handler that
/// runs it.
class HybridEngine {
public:
    explicit HybridEngine(uint32_t flags = ANIRA_ENGINE_FLAG_REALTIME_SAFE) : m_flags(flags) {}
    ~HybridEngine() {
        m_shared_open.store(true);
        anira_custom_engine_destroy(m_engine);
    }
    HybridEngine(const HybridEngine&) = delete;
    HybridEngine& operator=(const HybridEngine&) = delete;
    HybridEngine(HybridEngine&&) = delete;
    HybridEngine& operator=(HybridEngine&&) = delete;

    /// The engine object, created under anira.v2.custom on the first call.
    anira_custom_engine* engine() {
        if (m_engine == nullptr) {
            anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
            desc.user_data = this;
            desc.flags = m_flags;
            desc.process = process_slot;
            desc.load = load_slot;
            desc.prepare = prepare_slot;
            anira_error err = ANIRA_ERROR_INIT;
            EXPECT_EQ(anira_custom_engine_create(k_custom, &desc, &m_engine, &err), ANIRA_OK)
                << err.message;
        }
        return m_engine;
    }

    /// The thread the test drives from: the own calls run there, the shared calls elsewhere.
    void expect_driver(std::thread::id driver) noexcept { m_driver = driver; }

    /// The next own call waits until one more shared call has entered than have now.
    void arm_own_wait() noexcept {
        m_shared_target.store(m_shared_entered.load() + 1);
        m_own_waits.store(true);
    }

    /// The next shared call waits until one more own call has entered than have now.
    void arm_shared_wait() noexcept {
        m_own_target.store(m_own_entered.load() + 1);
        m_shared_waits.store(true);
    }

    /// The view the first own call got, and the first shared call on `instance`.
    const void* own_view() const noexcept { return m_own_view.load(); }
    const void* shared_view(uint32_t instance) const noexcept {
        return instance < m_shared_views.size() ? m_shared_views[instance].load() : nullptr;
    }

    std::atomic<bool> m_shared_open{true};        ///< a held shared call waits while false
    std::atomic<bool> m_hold_next_shared{false};  ///< the next shared call is held
    std::atomic<bool> m_hold_shared{false};       ///< every shared call is held
    std::atomic<bool> m_own_open{true};           ///< a held own call waits while false
    std::atomic<bool> m_hold_next_own{false};     ///< the next own call is held
    std::atomic<int> m_own_sleep_us{0};           ///< every own call sleeps this long first

    std::mutex m_book;                       ///< the control thread's records below
    std::vector<uint32_t> m_instances_seen;  ///< anira_engine_load_info.instances per load
    std::vector<bool> m_own_executor_seen;   ///< ANIRA_PREPARE_OWN_EXECUTOR per prepare

    std::atomic<int> m_calls{0};
    std::atomic<int> m_own_calls{0};
    std::atomic<int> m_shared_calls{0};
    std::atomic<int> m_shared_entered{0};
    std::atomic<int> m_own_entered{0};
    std::atomic<int> m_own_off_driver{0};        ///< own calls on another thread than the driver
    std::atomic<int> m_shared_on_driver{0};      ///< shared calls on the driver thread
    std::atomic<int> m_shared_on_marked{0};      ///< shared calls on a thread the test marked
    std::atomic<int> m_view_changes{0};          ///< calls whose view is not their executor's first
    std::atomic<int> m_own_nonzero_instance{0};  ///< own calls whose instance is not 0
    std::atomic<int> m_timeouts{0};              ///< holds that ran out at k_wait_s

private:
    /// A hold sleeps between its looks: the engine promises real-time safety, so its call on the
    /// driver thread is inside RealtimeSanitizer's scope, and the test's own hold is taken out of
    /// it (an RTSan build; nothing otherwise).
    template <typename Condition>
    void hold_until(Condition condition) noexcept {
        const anira_test::RtsanDisabled holding_on_purpose;
        if (!wait_until(condition)) { m_timeouts.fetch_add(1); }
    }

    /// Keeps the first view an executor's call got in `first`; a later call on another counts.
    void see_view(std::atomic<const void*>& first, const void* view) noexcept {
        const void* expected = nullptr;
        if (!first.compare_exchange_strong(expected, view) && expected != view) {
            m_view_changes.fetch_add(1);
        }
    }

    static anira_status ANIRA_CALL process_slot(const anira_engine_ctx* ctx,
                                                void* /*prepared*/,
                                                void* user_data) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const bool on_driver = std::this_thread::get_id() == self->m_driver;
        const bool own = (ctx->flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U;
        if (own) {
            self->m_own_calls.fetch_add(1);
            self->m_own_entered.fetch_add(1);
            self->see_view(self->m_own_view, ctx);
            if (ctx->instance != 0U) { self->m_own_nonzero_instance.fetch_add(1); }
            if (!on_driver) { self->m_own_off_driver.fetch_add(1); }
            if (self->m_own_waits.exchange(false)) {
                const int target = self->m_shared_target.load();
                self->hold_until(
                    [self, target] { return self->m_shared_entered.load() >= target; });
            }
            if (self->m_hold_next_own.exchange(false)) {
                self->hold_until([self] { return self->m_own_open.load(); });
            }
            if (const int sleep_us = self->m_own_sleep_us.load(); sleep_us > 0) {
                const anira_test::RtsanDisabled sleeping_on_purpose;
                std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
            }
        } else {
            self->m_shared_calls.fetch_add(1);
            self->m_shared_entered.fetch_add(1);
            if (ctx->instance < self->m_shared_views.size()) {
                self->see_view(self->m_shared_views[ctx->instance], ctx);
            }
            if (on_driver) { self->m_shared_on_driver.fetch_add(1); }
            if (t_marked) { self->m_shared_on_marked.fetch_add(1); }
            if (self->m_shared_waits.exchange(false)) {
                const int target = self->m_own_target.load();
                self->hold_until([self, target] { return self->m_own_entered.load() >= target; });
            }
            if (self->m_hold_shared.load() || self->m_hold_next_shared.exchange(false)) {
                self->hold_until([self] { return self->m_shared_open.load(); });
            }
        }
        anira_status status = anira_test::passthrough(*ctx);
        // A Static output (one element), when the model has one: who ran the chunk.
        if (status == ANIRA_OK && ctx->num_outputs > 1) {
            if (auto* const value =
                    static_cast<float*>(anira_tensor_data(&ctx->outputs[1], ANIRA_DTYPE_F32));
                value != nullptr) {
                *value = own ? 1.0F : 2.0F;
            } else {
                status = ANIRA_ERROR_INVALID_ARGUMENT;
            }
        }
        self->m_calls.fetch_add(1);
        return status;
    }

    static anira_status ANIRA_CALL load_slot(const anira_engine_load_info* info,
                                             void* user_data,
                                             void** /*out_loaded*/) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_instances_seen.push_back(info->instances);
        return ANIRA_OK;
    }

    static anira_status ANIRA_CALL prepare_slot(const anira_prepare_info* info,
                                                void* /*loaded*/,
                                                void* user_data,
                                                void** /*out_prepared*/) noexcept {
        auto* self = static_cast<HybridEngine*>(user_data);
        const std::scoped_lock lock(self->m_book);
        self->m_own_executor_seen.push_back((info->flags & ANIRA_PREPARE_OWN_EXECUTOR) != 0U);
        return ANIRA_OK;
    }

    uint32_t m_flags;
    std::thread::id m_driver = std::this_thread::get_id();
    std::atomic<bool> m_own_waits{false};
    std::atomic<int> m_shared_target{0};
    std::atomic<bool> m_shared_waits{false};
    std::atomic<int> m_own_target{0};
    std::atomic<const void*> m_own_view{nullptr};
    std::array<std::atomic<const void*>, k_slots> m_shared_views{};
    anira_custom_engine* m_engine = nullptr;
};

/// The mono stream of one hop on the engine, `slots` shared slots.
anira::ModelConfig hybrid_model(uint32_t slots = k_slots) {
    return anira_test::mono_stream_model(k_block, slots);
}

/// hybrid_model() with a Static input "gain" and a Static output "peak", one element each: the
/// engine writes into "peak" who ran the chunk (1 the driver thread, 2 a helper).
anira::ModelConfig static_model() {
    anira::ModelConfig model = anira_test::custom_model(k_slots);
    model.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    model.input(anira_test::static_tensor("gain", {1}));
    model.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    model.output(anira_test::static_tensor("peak", {1}));
    return model;
}

/// A generator: a Static input "param" of one element and the mono stream out, k_slots shared
/// slots. Its calls form chunks by the demand on the output.
anira::ModelConfig generator_model() {
    anira::ModelConfig model = anira_test::custom_model(k_slots);
    model.input(anira_test::static_tensor("param", {1}));
    model.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    return model;
}

/// A Hard contract over host blocks from `block_min` to `block_max` samples at `rate`, an explicit
/// budget of `budget_ms` without a warm-up, blocks a miss fills with zeros, in `execution`.
anira::ContractHandle contract_of(anira_execution execution,
                                  double rate,
                                  double budget_ms,
                                  uint32_t block_max = k_call,
                                  uint32_t block_min = 0,
                                  double driver_ratio = ANIRA_DRIVER_RATIO_AUTO) {
    anira::ContractHandle contract = anira_test::explicit_contract(block_max,
                                                                   rate,
                                                                   ANIRA_MISS_ZEROS,
                                                                   driver_ratio,
                                                                   budget_ms,
                                                                   /*warmup_iterations=*/0);
    if (block_min != 0) { contract.hard_host_blocks(block_min, block_max, rate); }
    contract.hard_execution(execution);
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

/// The samples `count` after `first` of a ramp that never repeats a value in a test's length.
std::vector<float> ramp_from(size_t first, size_t count) {
    std::vector<float> out(count);
    for (size_t i = 0; i < count; ++i) { out[i] = static_cast<float>(first + i + 1) / 65536.0F; }
    return out;
}

/// One call over a mono block: the ordinary process, or its twin with `timeout_ms`.
struct Call {
    anira_status m_status = ANIRA_OK;
    std::vector<float> m_out;
};

Call process(anira_handler* handler,
             const std::vector<float>& in,
             std::optional<double> timeout_ms = std::nullopt) {
    Call call;
    call.m_out.assign(in.size(), -1.0F);
    const std::array<const float*, 1> in_planes{in.data()};
    const std::array<float*, 1> out_planes{call.m_out.data()};
    const anira_tensor in_tensor = anira_test::planar_f32(in_planes.data(), 1, in.size());
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, in.size());
    size_t delivered = 0;
    call.m_status = timeout_ms
                        ? anira_handler_process_wait(handler,
                                                     &in_tensor,
                                                     0,
                                                     &out_tensor,
                                                     0,
                                                     &delivered,
                                                     *timeout_ms)
                        : anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered);
    return call;
}

/// Streams `blocks` (sample counts, in order) of a ramp through `handler`, each call the
/// ordinary process or the twin with `timeout_ms`, and checks every call: ANIRA_OK and every
/// sample the input delayed by the handler's reported latency. Returns the whole output.
std::vector<float> stream(anira_handler* handler,
                          std::span<const size_t> blocks,
                          std::optional<double> timeout_ms = std::nullopt) {
    anira_test::DelayLine line(anira_handler_get_latency(handler, 0));
    std::vector<float> output;
    size_t position = 0;
    for (size_t index = 0; index < blocks.size(); ++index) {
        const std::vector<float> block = ramp_from(position, blocks[index]);
        position += blocks[index];
        const std::vector<float> expected = line.next(block);
        const Call call = process(handler, block, timeout_ms);
        EXPECT_EQ(call.m_status, ANIRA_OK) << "call " << index;
        if (call.m_out != expected) {
            ADD_FAILURE() << "call " << index << " of " << blocks.size()
                          << ": the block is not the input at the latency";
            return output;
        }
        output.insert(output.end(), call.m_out.begin(), call.m_out.end());
    }
    return output;
}

/// The semaphore waits of every struct of a session so far.
uint32_t semaphore_waits(const anira::SessionElement& session) {
    uint32_t waits = 0;
    for (const auto& chunk : session.m_struct_pool) {
        waits += chunk->m_completion.semaphore().waits();
    }
    return waits;
}

/// Whether the driver thread is inside a wait for a chunk of `session`: asleep on a semaphore
/// (BLOCKING, the native default: a struct's WAITER bit) or polling a word since `polls`.
bool driver_waits(const anira::SessionElement& session, uint32_t polls) {
    if (anira::CompletionWord::polls() != polls) { return true; }
    return std::ranges::any_of(session.m_struct_pool,
                               [](const auto& chunk) { return chunk->m_completion.has_waiter(); });
}

/// Opens the engine's shared gate from a thread of its own once the driver thread waits for a
/// chunk of `session` (driver_waits), then, when `after` is above 0, that much later. After
/// k_wait_s it opens the gate anyway, and in_time() says false.
class Opener {
public:
    Opener(HybridEngine& engine,
           const anira::SessionElement& session,
           std::chrono::milliseconds after = std::chrono::milliseconds(0))
        : m_polls(anira::CompletionWord::polls()), m_thread([this, &engine, &session, after] {
            m_in_time.store(wait_until([&] { return driver_waits(session, m_polls); }));
            if (after.count() > 0) { std::this_thread::sleep_for(after); }
            engine.m_shared_open.store(true);
        }) {}
    ~Opener() { join(); }
    Opener(const Opener&) = delete;
    Opener& operator=(const Opener&) = delete;
    Opener(Opener&&) = delete;
    Opener& operator=(Opener&&) = delete;

    /// Whether the gate opened because the driver thread waited, not at k_wait_s (joins).
    bool in_time() {
        join();
        return m_in_time.load();
    }

private:
    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

    std::atomic<bool> m_in_time{false};
    uint32_t m_polls;
    std::thread m_thread;  ///< last: it starts in the constructor's initialiser list
};

/// The custom row alone: the engine is every handler's only plan.
std::vector<anira_backend_id> custom_only() {
    return {{.struct_size = sizeof(anira_backend_id),
             .engine = ANIRA_ENGINE_CUSTOM,
             .provider = ANIRA_PROVIDER_CPU,
             .engine_id = k_custom}};
}

/// A gate engine that counts the calls inside it.
class CountingGate : public anira_test::GateEngine {
public:
    anira_status process(const anira_engine_ctx& ctx) noexcept override {
        m_entered.fetch_add(1);
        return GateEngine::process(ctx);
    }

    std::atomic<int> m_entered{0};
};

/// Holds every inference thread of the pool inside an engine of its own: a worker handler of the
/// mono stream on a gate (another engine object, so another loaded model: the hybrid handlers'
/// shared slots stay free), whose k_pool calls wait on the closed gate. No inference thread then
/// takes an offer of a hybrid call until release() or the end of the object, and a test steps the
/// run list with a thread of its own (HostThread). Its latency covers the k_pool calls, so none of
/// them misses a block: a missed block's chunk would be passed over, not run into the gate.
class BusyPool {
public:
    explicit BusyPool(const Context& context)
        : m_handler(context,
                    anira_test::mono_stream_model(k_block, k_pool),
                    custom_only(),
                    {},
                    m_gate.engine()) {
        anira::ContractHandle contract =
            contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0, k_block);
        contract.hard_latency("out", static_cast<uint32_t>(k_pool * k_block));
        EXPECT_EQ(m_handler.prepare(contract), ANIRA_OK) << m_handler.m_err.message;
    }

    /// Closes the gate and makes every inference thread run into it; whether they all did.
    bool occupy() {
        m_gate.m_open.store(false);
        for (size_t block = 0; block < k_pool; ++block) {
            // The latency's zeros: the worker's blocks wait for nothing (its ratio resolves to 0).
            if (ANIRA_FAILED(
                    process(m_handler.m_handler, ramp_from(block * k_block, k_block)).m_status)) {
                return false;
            }
        }
        return wait_until([this] { return m_gate.m_entered.load() == static_cast<int>(k_pool); });
    }

    /// Opens the gate: the inference threads finish the gate's calls and take chunks again.
    void release() { m_gate.m_open.store(true); }

private:
    CountingGate m_gate;  ///< before the handler that runs it
    Handler m_handler;
    anira_test::DestroyFirst m_destroy_first{m_handler, &m_gate};
};

/// An inference thread of the test's own, never started: execute() takes a unit of the run list
/// and runs one chunk (an offer's or a worker chunk) on the calling thread.
class HostThread {
public:
    HostThread() : m_thread(anira::Core::make_inference_thread(ANIRA_THREAD_REALTIME)) {}

    /// Whether the call ran a chunk.
    bool execute() { return m_thread->execute(); }

private:
    std::unique_ptr<InferenceThread> m_thread;
};

/// Sets the offer's seam of a pick (RunList::set_pick_seam at PickSeamPoint::OfferPopped) to
/// `seam` for its life.
class OfferSeam {
public:
    explicit OfferSeam(std::function<void()> seam) : m_seam(std::move(seam)) {
        RunList::set_pick_seam(&call, this);
    }
    /// Removed while the handler's threads may still pick (the object dies ahead of its test's
    /// handler): behind the removal a grace period ends every pick that loaded the seam, so none
    /// calls into this object once it is gone (#340).
    ~OfferSeam() {
        RunList::set_pick_seam(nullptr, nullptr);
        anira::Core::synchronize_run_lists();
    }
    OfferSeam(const OfferSeam&) = delete;
    OfferSeam& operator=(const OfferSeam&) = delete;
    OfferSeam(OfferSeam&&) = delete;
    OfferSeam& operator=(OfferSeam&&) = delete;

    std::atomic<int> m_calls{0};

private:
    static void call(void* context, RunList::PickSeamPoint point) {
        if (point != RunList::PickSeamPoint::OfferPopped) { return; }
        auto* self = static_cast<OfferSeam*>(context);
        self->m_calls.fetch_add(1);
        self->m_seam();
    }

    std::function<void()> m_seam;
};

/// Runs `body` on a thread of its own; join() waits for it.
class Background {
public:
    explicit Background(std::function<void()> body) : m_thread(std::move(body)) {}
    ~Background() { join(); }
    Background(const Background&) = delete;
    Background& operator=(const Background&) = delete;
    Background(Background&&) = delete;
    Background& operator=(Background&&) = delete;

    void join() {
        if (m_thread.joinable()) { m_thread.join(); }
    }

private:
    std::thread m_thread;
};

/// A Static output of one element: its value after the latest collected inference.
float static_output(anira_handler* handler, uint32_t slot) {
    float value = -1.0F;
    const anira_tensor out = anira_test::whole_f32(&value, {1});
    EXPECT_EQ(anira_handler_get_static_output(handler, slot, &out), ANIRA_OK);
    return value;
}

/// A hook that does nothing.
anira_status ANIRA_CALL quiet_hook(const anira_processor_ctx* /*ctx*/,
                                   void* /*prepared*/,
                                   void* /*user_data*/) noexcept {
    return ANIRA_OK;
}

}  // namespace

// ---- the surface and the resolution ------------------------------------------------------------

// ANIRA_EXECUTION_HYBRID round-trips through the C setter and getter and anira::Hard (the
// contract file's "hybrid": AbiExecution.AContractFileSpellsItAsAWord); a prepared handler
// answers it (anira_handler_get_execution, every row's execution, rt_parallel k) and resolves the
// driver ratio left to the execution to 0.5.
TEST(AbiHybrid, TheContractCarriesHybrid) {
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_hard(k_block, k_block, k_rate, &contract, &err), ANIRA_OK)
        << err.message;
    ASSERT_EQ(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_HYBRID), ANIRA_OK);
    anira_execution execution = ANIRA_EXECUTION_FORCE32;
    ASSERT_EQ(anira_contract_hard_execution(contract, &execution), ANIRA_OK);
    EXPECT_EQ(execution, ANIRA_EXECUTION_HYBRID);
    anira_contract_destroy(contract);

    anira::Hard hard{.host_block_min = k_block, .host_block_max = k_block, .host_rate = k_rate};
    hard.execution = ANIRA_EXECUTION_HYBRID;
    EXPECT_EQ(anira::ContractHandle(hard).hard().execution, ANIRA_EXECUTION_HYBRID);

    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
    for (const anira_plan_info& row : rows_of(handler.m_handler)) {
        EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
        EXPECT_EQ(row.rt_parallel, k_parallel) << "k = 1 + min(shared slots, pool threads)";
    }
}

// A forced hybrid that can gain nothing over inline resolves to inline, with one Info record that
// says why: a stateful model, a host block range in which no call runs two inferences, a context
// without a pool. Where it gains something it stays hybrid and writes no such record.
TEST(AbiHybrid, AHybridThatCanGainNothingResolvesToInline) {
    struct Case {
        const char* m_name;
        uint32_t m_threads;
        bool m_stateful;
        uint32_t m_block;
        anira_execution m_resolved;
        const char* m_why;
    };
    const std::array<Case, 4> cases{{
        {.m_name = "stateful",
         .m_threads = k_pool,
         .m_stateful = true,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "stateful"},
        {.m_name = "one hop a call",
         .m_threads = k_pool,
         .m_stateful = false,
         .m_block = k_block,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "two inferences"},
        {.m_name = "no pool",
         .m_threads = 0,
         .m_stateful = false,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_INLINE,
         .m_why = "no inference threads"},
        {.m_name = "hybrid",
         .m_threads = k_pool,
         .m_stateful = false,
         .m_block = k_call,
         .m_resolved = ANIRA_EXECUTION_HYBRID,
         .m_why = nullptr},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.m_name);
        const Context context(c.m_threads, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
        HybridEngine engine;
        anira::ModelConfig model = hybrid_model();
        if (c.m_stateful) { model.state(ANIRA_MODEL_STATEFUL); }
        Handler handler(context, model, custom_only(), {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0, c.m_block)),
                  ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), c.m_resolved);
        EXPECT_EQ(anira_handler_get_driver_ratio(handler.m_handler), 0.5);
#ifdef ENABLE_LOGGING
        const size_t records =
            anira_test::count_records(collector, "execution hybrid resolves to inline", "native");
        if (c.m_why == nullptr) {
            EXPECT_EQ(records, 0U);
        } else {
            EXPECT_EQ(records, 1U);
            const anira_test::RecordCollector::Record record =
                anira_test::find_record(collector, "execution hybrid resolves to inline", "native");
            EXPECT_NE(record.m_message.find(c.m_why), std::string::npos) << record.m_message;
            EXPECT_EQ(record.m_level, static_cast<uint32_t>(ANIRA_LOG_INFO));
        }
#endif
    }
}

// A hybrid handler runs on the model's ordinary pooled load, the worker's record with its shared
// slots: a worker and a hybrid handler of one stateless model load it once, and the hybrid
// handler's prepare builds one executor of its own beside the slots (ANIRA_PREPARE_OWN_EXECUTOR),
// the worker's none.
TEST(AbiHybrid, AHybridHandlerSharesTheWorkersPooledModel) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler worker(context, hybrid_model(), custom_only(), {}, engine.engine());
    Handler hybrid(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(worker.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0)), ANIRA_OK)
        << worker.m_err.message;
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    const std::scoped_lock lock(engine.m_book);
    EXPECT_EQ(engine.m_instances_seen, (std::vector<uint32_t>{k_slots})) << "one load, pooled";
    EXPECT_EQ(engine.m_own_executor_seen, (std::vector<bool>{false, true}));
}

// ---- the stream --------------------------------------------------------------------------------

// The same input through a worker handler (its twin waiting forever, so no block misses), a
// forced inline one and a hybrid one gives the same samples, each at its own latency; hybrid's is
// inline's where its batch fits the driver ratio's share of a call (an explicit budget of 5 ms at
// 50 Hz), and every hybrid call delivers its block (ANIRA_OK).
TEST(AbiHybrid, TheStreamIsWorkersAndInlines) {
    const std::vector<size_t> blocks(24, k_call);
    const auto run = [&blocks](anira_execution execution, size_t& latency) {
        const Context context(execution == ANIRA_EXECUTION_INLINE ? 0 : k_pool);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(execution, k_slow_rate, 5.0)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), execution);
        latency = anira_handler_get_latency(handler.m_handler, 0);
        return stream(
            handler.m_handler,
            blocks,
            execution == ANIRA_EXECUTION_WORKER ? std::optional(ANIRA_WAIT_FOREVER) : std::nullopt);
    };
    size_t worker_latency = 0;
    size_t inline_latency = 0;
    size_t hybrid_latency = 0;
    const std::vector<float> by_worker = run(ANIRA_EXECUTION_WORKER, worker_latency);
    const std::vector<float> by_inline = run(ANIRA_EXECUTION_INLINE, inline_latency);
    const std::vector<float> by_hybrid = run(ANIRA_EXECUTION_HYBRID, hybrid_latency);
    EXPECT_EQ(hybrid_latency, inline_latency) << "the batch fits: inline's latency";
    EXPECT_EQ(by_worker.size(), by_hybrid.size());
    EXPECT_EQ(by_inline, by_hybrid) << "the same latency, the same samples";
}

// A call's inferences run in parallel, by order and not by time: the driver thread's first chunk
// is held until a helper's has started, every call ran its four inferences, the driver thread's on
// the handler's own executor on the driver thread, the helpers' on shared slots elsewhere.
TEST(AbiHybrid, ACallsInferencesRunOnTheDriverAndTheInferenceThreadsAtOnce) {
    const Context context(k_pool);
    HybridEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const uint64_t served = RunList::num_offers_served();
    constexpr size_t k_calls = 16;
    std::vector<size_t> blocks(k_calls, k_call);
    engine.arm_own_wait();
    stream(handler.m_handler, std::span(blocks).first(1));
    EXPECT_GE(engine.m_shared_calls.load(), 1) << "a helper took a chunk of the first call";
    stream(handler.m_handler, std::span(blocks).subspan(1));
    EXPECT_EQ(engine.m_calls.load(), static_cast<int>(4 * k_calls)) << "every call ran four";
    EXPECT_EQ(engine.m_own_calls.load() + engine.m_shared_calls.load(),
              static_cast<int>(4 * k_calls));
    EXPECT_GE(engine.m_own_calls.load(), static_cast<int>(k_calls)) << "each call's first";
    EXPECT_EQ(engine.m_own_off_driver.load(), 0) << "the own executor's calls on the driver";
    EXPECT_EQ(engine.m_shared_on_driver.load(), 0) << "the shared slots' calls on the helpers";
    EXPECT_EQ(RunList::num_offers_served() - served,
              static_cast<uint64_t>(engine.m_shared_calls.load()))
        << "a helper's call is a served offer";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- the latency -------------------------------------------------------------------------------

// The latency is the calculator's worker term with the driver thread as one more parallel
// inference (n = k) and the driver ratio as its wait (beta = 0.5), checked against
// anira::LatencyCalculator at those values, entries included (twice the slot count): inline's
// where a call's batch fits half a call (5 ms of a 42.7 ms block of four hops), one host block
// more where it does not (30 ms: the batch is done 0.70 of a block after the call, collected one
// call later), and the calculator's infeasible case (kappa >= k) NOT_REALTIME. The calculator
// counts the session's pickup margin once per call, as the session's sizing does; it does not move
// these cases (ThePickupMarginSizesTheInferenceThreadsChunks). The verdict
// (TheVerdictIsTheWorseOfTheStreamsAndTheDriverThreadsShare) is certain here at the extreme host
// rates whatever the machine.
TEST(AbiHybrid, TheLatencyIsTheWorkerTermWithTheDriverThreadAsOneMoreInference) {
    const Context context(k_pool);
    struct Case {
        double m_budget_ms;
        uint32_t m_latency;
        anira_rt_verdict m_verdict;
    };
    const std::array<Case, 3> cases{{
        {.m_budget_ms = 5.0, .m_latency = 0, .m_verdict = ANIRA_RT_UNMEASURED},
        {.m_budget_ms = 30.0, .m_latency = k_call, .m_verdict = ANIRA_RT_UNMEASURED},
        {.m_budget_ms = 50.0, .m_latency = 0, .m_verdict = ANIRA_RT_UNMEASURED},
    }};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.m_budget_ms);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, c.m_budget_ms)),
                  ANIRA_OK)
            << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        EXPECT_EQ(session->m_num_instances, k_parallel);
        const anira::LatencyCalculator calculator(session->m_derived,
                                                  session->hard_stream().m_contract,
                                                  k_parallel,
                                                  c.m_budget_ms,
                                                  session->hard_stream().m_pickup_margin_ms);
        EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0),
                  calculator.get_synced_output_latencies()[0]);
        EXPECT_EQ(anira_handler_num_entries(handler.m_handler), 2 * calculator.get_num_structs());
        if (c.m_budget_ms < 40.0) {
            EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), c.m_latency);
            EXPECT_TRUE(calculator.is_feasible());
        } else {
            EXPECT_FALSE(calculator.is_feasible()) << "kappa 4.69 against k = 4";
        }
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].rt_parallel, k_parallel);
        EXPECT_EQ(rows[0].rt_verdict, static_cast<uint32_t>(c.m_verdict)) << "no warm-up";
    }
    // Measured verdicts, at host rates that make them certain whatever the machine: at the rate
    // where the pickup margin under the pool's strategy (the context's default) is 1e4 samples
    // (1e8 at 0.1 ms, 2e7 at Windows' 0.5 ms under SPIN_BACKOFF) a hop lasts 5.12 us (25.6 us), and
    // the margin the driver thread's share counts once per call (19.5 hop periods) alone makes that
    // share, one inference and one pickup per block of four hops, 4.9 blocks at least, whatever the
    // figure (NOT_REALTIME); at 1e-3 every figure is far below a hop (COMFORTABLE). The warm-up's
    // figure is reported (the pass on the preparing thread). The session is sized for the explicit
    // budget of 1 ns and the margin once (HardStream::m_pickup_margin_ms): a batch done 4.9
    // blocks after its call, collected five calls later, 48 entries and a latency of five calls at
    // the fast rate. The margin is a time, so the rate stays moderate: at 1e12 the 0.1 ms margin is
    // 1e8 samples, a session of 390,640 entries and 4 GB, which the memory killer of the Android
    // emulator and the iOS simulator ends with SIGKILL. The bounds on the session keep a later
    // margin, or a sizing that counts it more often, from growing it unnoticed.
    const double fast_rate =
        1e7 / anira::scheduler::InferenceThread::worst_pickup_ms(anira_test::k_default_wait);
    for (const double rate : {fast_rate, 1e-3}) {
        SCOPED_TRACE(rate);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                       rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       ANIRA_DRIVER_RATIO_AUTO,
                                                                       1e-6,
                                                                       /*warmup_iterations=*/2);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        const double margin_hops =
            anira::LatencyCalculator::hop_periods(session->m_derived,
                                                  session->hard_stream().m_contract,
                                                  session->hard_stream().m_pickup_margin_ms);
        if (rate > 1.0) {
            EXPECT_GE(margin_hops, 4.0) << "the margin alone fills the driver thread's block";
        }
        EXPECT_LE(anira_handler_num_entries(handler.m_handler), 128U) << "a small session";
        EXPECT_LE(anira_handler_get_latency(handler.m_handler, 0), 32U * k_call);
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 1U);
        EXPECT_EQ(rows[0].execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
        EXPECT_EQ(rows[0].rt_verdict,
                  static_cast<uint32_t>(rate > 1.0 ? ANIRA_RT_NOT_REALTIME : ANIRA_RT_COMFORTABLE));
    }
}

// ---- the wait ----------------------------------------------------------------------------------

// The wait follows the block: with an explicit budget whose batch is collected one call later
// (d = 1: 28.8 s at 50 Hz, a batch done 0.70 of a block after its call), a call's helper chunk is
// not waited for in its own call, whose block the latency's earlier samples make deliverable, but
// in the next call, whose block needs it. A helper chunk held until the driver thread waits proves
// the wait; the stream stays exact.
TEST(AbiHybrid, TheWaitFollowsTheBlock) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 28800.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), k_call) << "one call later";
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    anira_test::DelayLine line(k_call);
    const std::vector<float> first = ramp_from(0, k_call);
    const std::vector<float> second = ramp_from(k_call, k_call);
    // The first call: its first chunk waits for a helper, which holds the chunk it took.
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const uint32_t waits = semaphore_waits(*session);
    const uint32_t polls = anira::CompletionWord::polls();
    const Call one = process(handler.m_handler, first);
    EXPECT_EQ(one.m_status, ANIRA_OK);
    EXPECT_EQ(one.m_out, line.next(first));
    EXPECT_EQ(semaphore_waits(*session), waits) << "the call did not wait for its own chunk";
    EXPECT_EQ(anira::CompletionWord::polls(), polls);
    EXPECT_FALSE(session->hard_stream().m_time_stamps.empty()) << "the held chunk is in flight";
    // The next call needs it: it waits, and the gate opens once it does.
    Opener opener(engine, *session);
    const Call two = process(handler.m_handler, second);
    EXPECT_TRUE(opener.in_time()) << "the second call waited for the first call's chunk";
    EXPECT_EQ(two.m_status, ANIRA_OK);
    EXPECT_EQ(two.m_out, line.next(second));
    EXPECT_GT(semaphore_waits(*session), waits) << "asleep on the held chunk's semaphore";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// A varying block sequence (#228's kind): hop 512, blocks up to 4096, an explicit budget of 3.5
// hop periods, the ratio 0.5, k = 4. A call of 1024 samples forms two chunks whose batch the
// calculator collects two calls later (d = 2 for that block), but a call of 4096 right after it
// needs the second of them at once. The latency over sequences of blocks covers that (#330); the
// contract declares three blocks of 512 instead (between the short call's own chunks and the long
// call's need), so that the wait happens. In the 1024 call the driver thread's chunk waits until a
// helper took the second, which is held until the driver thread waits; the 4096 call waits for it
// in its own call and delivers its block without a miss. The preconditions come from the handler
// and the calculator at run time.
TEST(AbiHybrid, ALongerCallWaitsForAnEarlierCallsHelperChunk) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    constexpr double k_hop_period_ms = 1000.0 * k_block / k_slow_rate;
    constexpr uint32_t k_short = 2 * k_block;
    constexpr uint32_t k_long = 8 * k_block;
    anira::ContractHandle contract =
        contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 3.5 * k_hop_period_ms, k_long, 1);
    contract.hard_latency("out", 3 * k_block);
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    const size_t latency = anira_handler_get_latency(handler.m_handler, 0);
    // The short call needs none of its own chunks; the long call after it needs the second.
    ASSERT_GE(latency, k_short);
    ASSERT_GT(k_short + k_long - latency, k_block);
    anira::capi::HardContract short_block = session->hard_stream().m_contract;
    short_block.m_host_block_min = k_short;
    short_block.m_host_block_max = k_short;
    ASSERT_EQ(anira::LatencyCalculator::hybrid_delay(session->m_derived,
                                                     short_block,
                                                     k_parallel,
                                                     3.5 * k_hop_period_ms,
                                                     session->hard_stream().m_pickup_margin_ms),
              2)
        << "a stamp would name the call two later";
    anira_test::DelayLine line(latency);
    const std::vector<float> first = ramp_from(0, k_short);
    const std::vector<float> second = ramp_from(k_short, k_long);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const uint32_t waits = semaphore_waits(*session);
    const Call one = process(handler.m_handler, first);
    EXPECT_EQ(one.m_status, ANIRA_OK);
    EXPECT_EQ(one.m_out, line.next(first));
    EXPECT_EQ(semaphore_waits(*session), waits);
    Opener opener(engine, *session);
    const Call two = process(handler.m_handler, second);
    EXPECT_TRUE(opener.in_time()) << "the long call waited for the short call's helper chunk";
    EXPECT_EQ(two.m_status, ANIRA_OK) << "delivered without a miss";
    EXPECT_EQ(two.m_out, line.next(second));
    // The sequence goes on, varying inside the range, every block delivered: through twins of a
    // long timeout, which wait by the same block rule, since a call of one sample's period has a
    // deadline of 10 ms at this rate.
    const std::array<size_t, 10> more{1, 512, 4096, 1024, 37, 3584, 2048, 511, 4096, 1536};
    size_t position = k_short + k_long;
    for (const size_t samples : more) {
        const std::vector<float> block = ramp_from(position, samples);
        position += samples;
        const Call call = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(call.m_status, ANIRA_OK) << samples;
        EXPECT_EQ(call.m_out, line.next(block)) << samples;
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// The _wait twins wait by the host's timeout, not by the driver ratio (QH22): with a helper chunk
// held past the ratio's deadline (half a 42.7 ms block at 48 kHz), the ordinary entry misses (the
// chunk released once it returned), and a twin with a 20 s timeout, its chunk released 100 ms after
// the driver thread began to wait, delivers its block. ANIRA_WAIT_FOREVER collects every chunk in
// flight, its own call's included.
TEST(AbiHybrid, TheTwinsWaitByTheHostsTimeout) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    // A helper's chunk held: the call's first chunk waits until a helper has entered one (by
    // order, not by how soon an idle inference thread wakes), and that one is held.
    const auto hold_a_helper_chunk = [&engine] {
        engine.arm_own_wait();
        engine.m_shared_open.store(false);
        engine.m_hold_next_shared.store(true);
    };
    // The ordinary entry, its chunk released only once the call has returned: its deadline may
    // pass before the driver thread begins to wait (where a sleep ends on the system's timer tick,
    // 15.6 ms on Windows, the helper's pickup and the first chunk's hold take that long), and the
    // call misses all the same.
    hold_a_helper_chunk();
    const Call ordinary = process(handler.m_handler, ramp_from(0, k_call));
    EXPECT_EQ(ordinary.m_status, ANIRA_MISSED) << "the ratio's deadline passed";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK) << "a miss is not recorded";
    engine.m_shared_open.store(true);
    // The late chunk's samples are caught up by the next call, which waits forever.
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    const Call caught_up =
        process(handler.m_handler, ramp_from(k_call, k_call), ANIRA_WAIT_FOREVER);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp_from(k_call, k_call)) << "the late block discarded";
    EXPECT_TRUE(session->hard_stream().m_time_stamps.empty()) << "forever: nothing left in flight";
    // The twin, its chunk released 100 ms after the driver thread began to wait: a timeout of 20 s
    // that no timer tick reaches.
    hold_a_helper_chunk();
    Opener opener(engine, *session, std::chrono::milliseconds(100));
    const Call twin = process(handler.m_handler, ramp_from(size_t{2} * k_call, k_call), k_long_ms);
    EXPECT_TRUE(opener.in_time()) << "the twin waited for the held chunk";
    EXPECT_EQ(twin.m_status, ANIRA_OK) << "the twin's timeout, not the ratio's deadline";
    EXPECT_EQ(twin.m_out, ramp_from(size_t{2} * k_call, k_call));
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- contention --------------------------------------------------------------------------------

// A busy pool degrades a hybrid call to inline's work: another handler of the same pooled model
// holds every inference thread inside its engine, so no offer is served; every chunk runs on the
// driver thread. Every block is delivered here because the pass-through takes no time and the
// deadline is unreachable: a model whose call of four inferences outlasts the block overruns the
// host's callback instead (ABusyPoolAtAReachableDeadlineOverrunsTheCallRatherThanMiss). Each call
// takes back the offers nobody claimed (dropped, none counted in flight), so a prepare while the
// pool stays busy waits for none, and once the pool is free nothing of the session is left behind.
TEST(AbiHybrid, ABusyPoolDegradesToInlinesWork) {
    const Context context(k_pool);
    HybridEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    Handler worker(context, hybrid_model(), custom_only(), {}, engine.engine());
    Handler hybrid(context, hybrid_model(), custom_only(), {}, engine.engine());
    const anira_test::DestroyFirst destroy_worker{worker};
    // The worker's latency covers its k_pool calls below, so none misses a block: a missed
    // block's chunk would be passed over (#338), not run into the held engine.
    ASSERT_EQ(worker.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0, k_block)
                                 .hard_latency("out", static_cast<uint32_t>(k_pool * k_block))),
              ANIRA_OK)
        << worker.m_err.message;
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    // The worker's three chunks take the three inference threads and the model's three slots.
    engine.m_shared_open.store(false);
    engine.m_hold_shared.store(true);
    for (size_t block = 0; block < k_pool; ++block) {
        // The latency's zeros: the worker's blocks wait for nothing (its ratio resolves to 0).
        ASSERT_FALSE(
            ANIRA_FAILED(process(worker.m_handler, ramp_from(block * k_block, k_block)).m_status));
    }
    ASSERT_TRUE(wait_until([&] { return engine.m_shared_entered.load() == 3; }));
    const std::shared_ptr<anira::SessionElement> session = anira_test::session_of(hybrid.m_handler);
    ASSERT_NE(session, nullptr);
    const int own_before = engine.m_own_calls.load();
    const uint64_t served = RunList::num_offers_served();
    const uint64_t dropped = RunList::num_offers_dropped();
    const std::vector<size_t> blocks(16, k_call);
    stream(hybrid.m_handler, blocks);
    EXPECT_EQ(engine.m_own_calls.load() - own_before, static_cast<int>(4 * blocks.size()))
        << "every chunk on the driver thread";
    EXPECT_EQ(engine.m_own_off_driver.load(), 0);
    EXPECT_EQ(engine.m_shared_on_driver.load(), 0);
    EXPECT_TRUE(session->m_actor.empty()) << "each call took back the offers nobody claimed";
    EXPECT_EQ(session->m_active_inferences->load(), 0) << "an offer on a ring is not in flight";
    EXPECT_EQ(RunList::num_offers_dropped() - dropped, 3 * blocks.size())
        << "three offers a call, every one dropped";
    EXPECT_EQ(RunList::num_offers_served(), served);
    // A prepare while the pool stays busy waits for nothing of the session.
    ASSERT_EQ(hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << hybrid.m_err.message;
    const std::shared_ptr<anira::SessionElement> prepared =
        anira_test::session_of(hybrid.m_handler);
    ASSERT_NE(prepared, nullptr);
    stream(hybrid.m_handler, std::span(blocks).first(4));
    EXPECT_TRUE(prepared->m_actor.empty());
    engine.m_hold_shared.store(false);
    engine.m_shared_open.store(true);
    EXPECT_TRUE(wait_until([&] { return engine.m_shared_entered.load() == 3; }));
    EXPECT_EQ(prepared->m_active_inferences->load(), 0);
    for (const auto& slot : prepared->m_plans) {
        ASSERT_NE(slot, nullptr);
        EXPECT_EQ(slot->active_chunks(), 0U);
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// A late helper chunk under contention is a miss, not a stall: a helper's chunk is held past the
// deadline of the call that needs it (half a block at 48 kHz). The call returns ANIRA_MISSED with
// its block filled under on_miss, nothing recorded in rt_error; once the chunk is done, the next
// call (a twin that waits forever) discards the late samples and is exact again, and so is the
// ordinary stream after it.
TEST(AbiHybrid, ALateHelperChunkIsAMissNotAStall) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const auto started = Clock::now();
    const Call missed = process(handler.m_handler, ramp_from(0, k_call));
    EXPECT_LT(Clock::now() - started, std::chrono::seconds(anira_test::k_wait_s / 2))
        << "the call returned at its deadline";
    EXPECT_EQ(missed.m_status, ANIRA_MISSED);
    EXPECT_EQ(missed.m_out, std::vector<float>(k_call, 0.0F)) << "ANIRA_MISS_ZEROS";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    engine.m_shared_open.store(true);
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    const Call caught_up =
        process(handler.m_handler, ramp_from(k_call, k_call), ANIRA_WAIT_FOREVER);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp_from(k_call, k_call));
    const std::vector<size_t> blocks(8, k_call);
    for (size_t call = 0; call < blocks.size(); ++call) {
        const Call next =
            process(handler.m_handler, ramp_from((2 + call) * k_call, k_call), k_long_ms);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, ramp_from((2 + call) * k_call, k_call)) << call;
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- the report, the records, an added variant -------------------------------------------------

// The measurement record of a hybrid plan prints the load of its k parallel inferences, the
// largest delay of a call's batch in calls with the pickup margin it counts once (the pool's
// strategy, this context's on a fresh core) and the inline load (the driver thread alone); the
// session's record names the execution, the ratio, k and the pickup margin; the plan line says
// "execution hybrid" and the pickup margin. Under both wait strategies, each set explicitly.
TEST(AbiHybrid, TheRecordsSayHybrid) {
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(k_pool, wait, ANIRA_LOG_INFO);
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 30.0)), ANIRA_OK)
            << handler.m_err.message;
#ifdef ENABLE_LOGGING
        const std::string pickup = anira_test::pickup_text(wait);
        const anira_test::RecordCollector::Record plan =
            anira_test::find_record(collector, "execution hybrid (load", "native");
        EXPECT_NE(plan.m_message.find("of 4 parallel inferences"), std::string::npos)
            << plan.m_message;
        EXPECT_NE(plan.m_message.find("collected up to 1 calls later, pickup margin " + pickup +
                                      ", counted once per call;"),
                  std::string::npos)
            << plan.m_message;
        EXPECT_NE(plan.m_message.find("inline load"), std::string::npos) << plan.m_message;
        const char* head =
            "anira_handler_prepare: execution hybrid, driver ratio 0.50, 4 parallel inferences";
        ASSERT_EQ(anira_test::count_records(collector, head, "native"), 1U);
        const std::string session = anira_test::find_record(collector, head, "native").m_message;
        EXPECT_NE(session.find(", pickup margin " + pickup + ", counted once per call: "),
                  std::string::npos)
            << session;
        // The plan line, one per plan, names the pickup margin the row carries.
        const std::string line =
            "execution hybrid, budget 30.000 ms (explicit), pickup margin " + pickup + ", memory ";
        EXPECT_EQ(anira_test::count_records(collector, line.c_str(), "native"),
                  anira_plan_report_num_plans(anira_handler_plan_report(handler.m_handler)))
            << line;
#endif
    }
}

// An added variant keeps the handler's execution: its build is a hybrid session's (its pass on
// the calling thread, ANIRA_PREPARE_OWN_EXECUTOR), its row says HYBRID with k parallel
// inferences, and the stream runs on across the add, every block exact.
TEST(AbiHybrid, AnAddedVariantRunsHybridBesideTheStream) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const std::vector<size_t> blocks(8, k_call);
    const std::vector<float> before = stream(handler.m_handler, blocks);
    anira::ModelConfig variant;
    variant.add_model_path(k_custom, "custom-processor-variant");
    variant.max_instances(k_slots);
    variant.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    variant.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_handler_add_variant(handler.m_handler, variant.native(), &index, &err),
              ANIRA_OK)
        << err.message;
    EXPECT_EQ(index, 1U);
    const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
    EXPECT_EQ(rows[1].rt_parallel, k_parallel);
    {
        const std::scoped_lock lock(engine.m_book);
        EXPECT_TRUE(engine.m_own_executor_seen.back());
    }
    ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
    anira_test::DelayLine line(anira_handler_get_latency(handler.m_handler, 0));
    static_cast<void>(line.next(ramp_from(0, size_t{8} * k_call)));
    for (size_t call = 0; call < 8; ++call) {
        const std::vector<float> block = ramp_from((8 + call) * k_call, k_call);
        const Call next = process(handler.m_handler, block);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, line.next(block)) << call;
    }
}

// A reset with a helper's chunk in flight makes it stale: the call before the reset misses (the
// chunk held past its twin's 20 ms), the reset leaves the chunk to its inference thread, whose
// result is discarded and whose struct the next call's reclaim frees once it is done; the stream
// starts over and is exact, and no struct stays taken.
TEST(AbiHybrid, AResetMakesAHelpersChunkInFlightStale) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    EXPECT_EQ(process(handler.m_handler, ramp_from(0, k_call), 20.0).m_status, ANIRA_MISSED);
    anira_handler_reset(handler.m_handler);
    engine.m_shared_open.store(true);
    ASSERT_TRUE(wait_until([&] { return engine.m_calls.load() == 4; }));
    for (size_t call = 0; call < 8; ++call) {
        const std::vector<float> block = ramp_from((1 + call) * k_call, k_call);
        const Call next = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, block) << call;
    }
    EXPECT_TRUE(session->hard_stream().m_time_stamps.empty());
    EXPECT_TRUE(std::ranges::all_of(session->m_struct_pool, [](const auto& chunk) {
        return chunk->m_free.load();
    })) << "the stale chunk's struct came back";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- review round 1 of #292 --------------------------------------------------------------------

namespace {

/// A hybrid call of `block` on a thread of its own whose first chunk is held on the driver thread
/// (the own gate) until the test opens it; returns once the driver thread is inside it.
std::unique_ptr<Background> held_call(HybridEngine& engine,
                                      anira_handler* handler,
                                      Call& call,
                                      std::vector<float> block) {
    engine.m_own_open.store(false);
    engine.m_hold_next_own.store(true);
    const int entered = engine.m_own_entered.load();
    auto driver = std::make_unique<Background>(
        [handler, &call, input = std::move(block)] { call = process(handler, input); });
    EXPECT_TRUE(wait_until([&engine, entered] { return engine.m_own_entered.load() > entered; }));
    return driver;
}

/// A hybrid and a worker handler of one stateless model of one shared slot (k = 2), on a context
/// whose pool a BusyPool holds: the hybrid calls (two hops, one offer each, at 50 Hz) and the
/// worker's chunks wait on their rings until a HostThread of the test takes them.
struct OfferRig {
    static constexpr uint32_t k_pair = 2 * k_block;

    OfferRig() {
        EXPECT_EQ(m_worker.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0, k_block)),
                  ANIRA_OK)
            << m_worker.m_err.message;
        EXPECT_EQ(m_hybrid.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0, k_pair)),
                  ANIRA_OK)
            << m_hybrid.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(m_hybrid.m_handler), ANIRA_EXECUTION_HYBRID);
        m_session = anira_test::session_of(m_hybrid.m_handler);
        EXPECT_TRUE(m_busy.occupy());
    }

    /// The one plan's slot: its loaded model.
    anira::SessionElement::PlanSlot& slot() const { return *m_session->m_plans[0]; }

    /// Whether the model's one shared slot is free (claimed and given back here).
    bool slot_free() const {
        anira::engine::Loaded& loaded = slot().m_prepared->loaded();
        uint32_t instance = 0;
        if (!loaded.try_claim(instance)) { return false; }
        loaded.release(instance);
        return true;
    }

    Context m_context{k_pool};
    HybridEngine m_engine;
    BusyPool m_busy{m_context};
    Handler m_worker{m_context, hybrid_model(1), custom_only(), {}, m_engine.engine()};
    Handler m_hybrid{m_context, hybrid_model(1), custom_only(), {}, m_engine.engine()};
    std::shared_ptr<anira::SessionElement> m_session;
};

/// A variant of the mono stream on another model path (another loaded model), k_slots slots.
anira::ModelConfig variant_model(const char* path) {
    anira::ModelConfig variant;
    variant.add_model_path(k_custom, path);
    variant.max_instances(k_slots);
    variant.input(anira_test::stream_tensor("in", 1, k_block, k_block));
    variant.output(anira_test::stream_tensor("out", 1, k_block, k_block));
    return variant;
}

/// anira_handler_add_variant of variant_model(`path`); the index it got.
uint32_t add_variant(anira_handler* handler, const char* path) {
    const anira::ModelConfig variant = variant_model(path);
    uint32_t index = 99;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_handler_add_variant(handler, variant.native(), &index, &err), ANIRA_OK)
        << err.message;
    return index;
}

}  // namespace

// The verdict is the worse of two: a worker's of k parallel inferences, and the inline verdict of
// the driver thread's share of a block against the driver ratio: its ceil(c / k) inferences of a
// call of c hops and the session's pickup margin once over the block, at the worst block of the
// range. Every measured row's verdict is that function of its own
// real-time factor, whatever the machine measured: the oracle below walks the range's blocks as
// the calculator does. A sleep never measures shorter than it slept, so each slow row is at least
// MARGINAL by the share alone. Over hop 512 at 48 kHz and k = 4:
// - blocks of 2048 (c = k): a driver-thread call of 25 ms has a share of at least 0.59, above the
//   ratio's half (where a worker's verdict holds 0.59 against 0.75); a call of no time is
//   COMFORTABLE;
// - blocks of 2560 (c = 5 > k): the driver thread runs two of a call's inferences, a share of 2/5
//   of the factor, at least 0.56 for a call of 15 ms (c / k inferences would give 0.35);
// - a range from 512 to 2048: its block of one hop puts a whole inference on the driver thread,
//   the share the factor itself, at least 0.75 for a call of 8 ms (blocks of 2048 alone: 0.19);
// - at a host rate of 1e-3 every figure is far below a hop period: COMFORTABLE at the ratio 0.5,
//   MARGINAL at a ratio of 0, which nothing fits.
// The record prints the share.
TEST(AbiHybrid, TheVerdictIsTheWorseOfTheStreamsAndTheDriverThreadsShare) {
    const Context context(k_pool, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_INFO);
    struct Row {
        uint32_t m_block_min = k_call;
        uint32_t m_block_max = k_call;
        int m_sleep_us = 0;
        double m_rate = k_rate;
        double m_ratio = ANIRA_DRIVER_RATIO_AUTO;
    };
    struct Measured {
        anira_plan_info m_row{};
        double m_margin_ms = 0.0;
    };
    const auto measure = [&context](const Row& row) {
        HybridEngine engine;
        engine.m_own_sleep_us.store(row.m_sleep_us);
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(row.m_block_max,
                                                                       row.m_rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       row.m_ratio,
                                                                       1e-6,
                                                                       /*warmup_iterations=*/2);
        if (row.m_block_min != row.m_block_max) {
            contract.hard_host_blocks(row.m_block_min, row.m_block_max, row.m_rate);
        }
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        Measured measured;
        EXPECT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        EXPECT_EQ(rows.size(), 1U);
        if (!rows.empty()) { measured.m_row = rows[0]; }
        if (const auto session = anira_test::session_of(handler.m_handler); session != nullptr) {
            measured.m_margin_ms = session->hard_stream().m_pickup_margin_ms;
        }
        return measured;
    };
    const auto rank = [](uint32_t verdict) {
        return verdict == ANIRA_RT_NOT_REALTIME ? 3 : verdict == ANIRA_RT_MARGINAL ? 2 : 1;
    };
    // The two rules over a measured row: the worker's load, and the share over every block of
    // the range (the two ends and every whole block between), its inferences at the row's
    // real-time factor and the pickup margin once per call.
    const auto expected_of = [&rank](const Row& row, const Measured& measured) {
        const anira_plan_info& info = measured.m_row;
        const double ratio = row.m_ratio == ANIRA_DRIVER_RATIO_AUTO ? 0.5 : row.m_ratio;
        const double load = info.rt_factor / static_cast<double>(info.rt_parallel);
        const uint32_t worker = load >= 1.0    ? ANIRA_RT_NOT_REALTIME
                                : load >= 0.75 ? ANIRA_RT_MARGINAL
                                               : ANIRA_RT_COMFORTABLE;
        const double pickup = measured.m_margin_ms * row.m_rate / (1000.0 * k_block);
        double share = 0.0;
        for (uint32_t block = row.m_block_min; block <= row.m_block_max; ++block) {
            const double chunks = std::ceil(static_cast<double>(block) / k_block);
            const double batches = std::ceil(chunks / static_cast<double>(info.rt_parallel));
            share = std::max(
                share,
                ((batches * info.rt_factor) + pickup) * k_block / static_cast<double>(block));
        }
        const uint32_t driver = share >= 1.0    ? ANIRA_RT_NOT_REALTIME
                                : share < ratio ? ANIRA_RT_COMFORTABLE
                                                : ANIRA_RT_MARGINAL;
        return rank(driver) > rank(worker) ? driver : worker;
    };
    anira_test::RecordCollector collector;
    const std::array<Row, 4> cases{{
        {.m_sleep_us = 25000},
        {.m_block_min = 5 * k_block, .m_block_max = 5 * k_block, .m_sleep_us = 15000},
        {.m_block_min = k_block, .m_block_max = k_call, .m_sleep_us = 8000},
        {.m_sleep_us = 0},
    }};
    for (const Row& row : cases) {
        SCOPED_TRACE(::testing::Message() << "blocks " << row.m_block_min << " to "
                                          << row.m_block_max << ", " << row.m_sleep_us << " us");
        const Measured measured = measure(row);
        EXPECT_EQ(measured.m_row.rt_parallel, k_parallel);
        EXPECT_EQ(measured.m_row.rt_verdict, expected_of(row, measured))
            << "factor " << measured.m_row.rt_factor;
        if (row.m_sleep_us > 0) {
            EXPECT_GE(rank(measured.m_row.rt_verdict), 2)
                << "factor " << measured.m_row.rt_factor << ": the share is above the ratio";
        } else {
            EXPECT_EQ(measured.m_row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_COMFORTABLE))
                << "factor " << measured.m_row.rt_factor;
        }
    }
    EXPECT_EQ(measure({.m_rate = 1e-3}).m_row.rt_verdict,
              static_cast<uint32_t>(ANIRA_RT_COMFORTABLE));
    EXPECT_EQ(measure({.m_rate = 1e-3, .m_ratio = 0.0}).m_row.rt_verdict,
              static_cast<uint32_t>(ANIRA_RT_MARGINAL))
        << "at a ratio of 0 the driver thread's share fits nothing, a worker's verdict would";
#ifdef ENABLE_LOGGING
    EXPECT_GE(anira_test::count_records(collector,
                                        "the driver thread's share 0.00 against the driver ratio "
                                        "0.00",
                                        "native"),
              1U);
#endif
}

// The latency counts an idle inference thread's worst pickup once per call: an inference time half
// the margin below the edge where a call's batch stops fitting the ratio's share (two hop periods
// for a call of four hops, k = 4, ratio 0.5) is sized one call later, as the calculator gives it
// at the time and the margin, where the time alone gives inline's latency. The margin is the
// pool's wait strategy's (InferenceThread::worst_pickup): the backoff schedule's longest sleep
// under SPIN_BACKOFF, one semaphore wake under BLOCKING.
TEST(AbiHybrid, ThePickupMarginSizesTheInferenceThreadsChunks) {
    constexpr double k_hop_period_ms = 1000.0 * k_block / k_rate;
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(k_pool, wait);
        const double margin_ms = InferenceThread::worst_pickup_ms(wait);
        ASSERT_GT(margin_ms, 0.0);
        const double time_ms = 2.0 * k_hop_period_ms - margin_ms / 2.0;
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, time_ms)), ANIRA_OK)
            << handler.m_err.message;
        const std::shared_ptr<anira::SessionElement> session =
            anira_test::session_of(handler.m_handler);
        ASSERT_NE(session, nullptr);
        EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms, margin_ms);
        const anira::capi::Derived& derived = session->m_derived;
        const anira::capi::HardContract& hard = session->hard_stream().m_contract;
        const anira::LatencyCalculator alone(derived, hard, k_parallel, time_ms, 0.0);
        const anira::LatencyCalculator with_margin(derived, hard, k_parallel, time_ms, margin_ms);
        EXPECT_EQ(alone.get_synced_output_latencies()[0], 0U) << "the time alone fits the share";
        EXPECT_EQ(with_margin.get_synced_output_latencies()[0], k_call);
        EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), k_call) << "the margin decides";
        EXPECT_EQ(anira::LatencyCalculator::hybrid_delay(derived, hard, k_parallel, time_ms, 0.0),
                  0);
        EXPECT_EQ(
            anira::LatencyCalculator::hybrid_delay(derived, hard, k_parallel, time_ms, margin_ms),
            1);
    }
}

// Every row of a hybrid handler says the pickup margin the session is sized with
// (anira_plan_info.pickup_margin_ms, #303, HardStream::m_pickup_margin_ms): the worst pickup
// of the pool's wait strategy, under both strategies, each set explicitly on a fresh core. A
// variant added beside the stream carries it too, and its verdict reads it: the worse of the
// worker's load and the driver thread's share, its one batch of a call of k hops and the row's
// margin once over the block (TheVerdictIsTheWorseOfTheStreamsAndTheDriverThreadsShare's rule).
// The host rate puts the margin at 0.6 of a block, above the ratio's half, so a row that left it
// out would read COMFORTABLE for a pass-through's figure: each row is at least MARGINAL.
TEST(AbiHybrid, EveryRowSaysThePickupMarginTheSessionIsSizedWith) {
    for (const anira_wait_strategy wait : {ANIRA_WAIT_SPIN_BACKOFF, ANIRA_WAIT_BLOCKING}) {
        SCOPED_TRACE(wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin with backoff");
        ASSERT_TRUE(anira_test::fresh_core());
        const Context context(k_pool, wait);
        const double margin_ms = InferenceThread::worst_pickup_ms(wait);
        ASSERT_GT(margin_ms, 0.0);
        // 2.4 hop periods of margin over a block of k = 4 hops.
        const double rate = 2.4 * 1000.0 * k_block / margin_ms;
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                       rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       ANIRA_DRIVER_RATIO_AUTO,
                                                                       1e-6,
                                                                       /*warmup_iterations=*/2);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        {
            const std::shared_ptr<anira::SessionElement> session =
                anira_test::session_of(handler.m_handler);
            ASSERT_NE(session, nullptr);
            EXPECT_EQ(session->hard_stream().m_pickup_wait, wait);
            EXPECT_DOUBLE_EQ(session->hard_stream().m_pickup_margin_ms, margin_ms)
                << "the one source";
        }
        anira::ModelConfig variant;
        variant.add_model_path(k_custom, "custom-processor-variant");
        variant.max_instances(k_slots);
        variant.input(anira_test::stream_tensor("in", 1, k_block, k_block));
        variant.output(anira_test::stream_tensor("out", 1, k_block, k_block));
        uint32_t index = 99;
        anira_error err = ANIRA_ERROR_INIT;
        ASSERT_EQ(anira_handler_add_variant(handler.m_handler, variant.native(), &index, &err),
                  ANIRA_OK)
            << err.message;
        const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
        ASSERT_EQ(rows.size(), 2U);
        for (const anira_plan_info& row : rows) {
            SCOPED_TRACE(row.variant);
            EXPECT_EQ(row.execution, static_cast<uint32_t>(ANIRA_EXECUTION_HYBRID));
            EXPECT_DOUBLE_EQ(row.pickup_margin_ms, margin_ms);
            ASSERT_EQ(row.rt_parallel, k_parallel);
            ASSERT_NE(row.rt_verdict, static_cast<uint32_t>(ANIRA_RT_UNMEASURED));
            const double load = row.rt_factor / static_cast<double>(row.rt_parallel);
            const uint32_t worker = load >= 1.0    ? ANIRA_RT_NOT_REALTIME
                                    : load >= 0.75 ? ANIRA_RT_MARGINAL
                                                   : ANIRA_RT_COMFORTABLE;
            const double pickup_hops = row.pickup_margin_ms * rate / (1000.0 * k_block);
            const double share = (row.rt_factor + pickup_hops) * k_block / k_call;
            const uint32_t driver = share >= 1.0  ? ANIRA_RT_NOT_REALTIME
                                    : share < 0.5 ? ANIRA_RT_COMFORTABLE
                                                  : ANIRA_RT_MARGINAL;
            const auto rank = [](uint32_t verdict) {
                return verdict == ANIRA_RT_NOT_REALTIME ? 3 : verdict == ANIRA_RT_MARGINAL ? 2 : 1;
            };
            EXPECT_EQ(row.rt_verdict, rank(driver) > rank(worker) ? driver : worker)
                << "factor " << row.rt_factor;
            EXPECT_GE(rank(row.rt_verdict), 2) << "the margin alone is 0.6 of the block";
        }
    }
}

// The calculator's oracle at n = k for a call of more chunks than k, at a host rate whose
// deadlines a stream reaches: blocks of eight hops (4096 at 48 kHz, 85.3 ms) and k = 4 run two
// batches a call. At 30 ms the second batch is done 0.71 of a block after the call and collected
// one call later (d = 1), where one batch of eight (k = 8) would fit the ratio's half (d = 0); its
// chunks are the call's last four, so the latency is that call's eight hops behind them, four
// (the calculator's m = 1 term). Latency and entries are the calculator's at the session's budget
// and its pickup margin, once per call, and an ordinary stream of the pass-through is exact.
TEST(AbiHybrid, TheLatencyOfACallOfSeveralBatchesIsTheCalculators) {
    const Context context(k_pool);
    constexpr uint32_t k_eight = 8 * k_block;
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 30.0, k_eight)), ANIRA_OK)
        << handler.m_err.message;
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    ASSERT_EQ(session->m_num_instances, k_parallel);
    const anira::LatencyCalculator calculator(session->m_derived,
                                              session->hard_stream().m_contract,
                                              k_parallel,
                                              session->hard_stream().m_budget,
                                              session->hard_stream().m_pickup_margin_ms);
    EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0),
              calculator.get_synced_output_latencies()[0]);
    EXPECT_EQ(anira_handler_num_entries(handler.m_handler), 2 * calculator.get_num_structs());
    EXPECT_EQ(anira_handler_get_latency(handler.m_handler, 0), 4 * k_block);
    EXPECT_EQ(anira::LatencyCalculator::hybrid_delay(session->m_derived,
                                                     session->hard_stream().m_contract,
                                                     k_parallel,
                                                     session->hard_stream().m_budget,
                                                     session->hard_stream().m_pickup_margin_ms),
              1)
        << "the second batch";
    EXPECT_EQ(anira::LatencyCalculator::hybrid_delay(session->m_derived,
                                                     session->hard_stream().m_contract,
                                                     8,
                                                     session->hard_stream().m_budget,
                                                     session->hard_stream().m_pickup_margin_ms),
              0)
        << "one batch would fit the ratio's half";
    const std::vector<size_t> blocks(16, k_eight);
    stream(handler.m_handler, blocks);
    // The last call's second batch is collected one call later (d = 1) and no call follows the
    // last block, so its inferences may still run when stream() returns (TSan's leg read 127 once,
    // #340): every call ran its eight once they are done, and none ran more.
    const auto all = static_cast<int>(8 * blocks.size());
    EXPECT_TRUE(wait_until([&engine, all] { return engine.m_calls.load() >= all; }))
        << engine.m_calls.load() << " calls of " << all;
    EXPECT_EQ(engine.m_calls.load(), all);
}

// ---- an offer's paths of instance-aware dispatch (#197) ---------------------------------------

// An offer whose pick claimed the model's slot runs on it (the pick chose it by its session's
// priority, then its deadline): a worker chunk pushed meanwhile (the seam, inside the offer's
// pick) finds the one slot taken, so no unit is posted for it and a second thread of the test
// runs nothing; it waits on its ring. The serving thread runs the offer, gives the slot back and
// posts the unit that runs the worker's chunk. The driver thread collects the offer's chunk.
TEST(AbiHybrid, AChunkPushedWhileAnOfferHoldsTheSlotWaitsOnItsRing) {
    OfferRig rig;
    HostThread serving;
    HostThread pushing;
    const std::shared_ptr<anira::SessionElement> worker =
        anira_test::session_of(rig.m_worker.m_handler);
    ASSERT_NE(worker, nullptr);
    bool ran_early = true;
    const OfferSeam seam([&] {
        static_cast<void>(process(rig.m_worker.m_handler, ramp_from(0, k_block)));
        ran_early = pushing.execute();
    });
    const uint64_t served = RunList::num_offers_served();
    const uint64_t dropped = RunList::num_offers_dropped();
    Call call;
    std::unique_ptr<Background> driver =
        held_call(rig.m_engine, rig.m_hybrid.m_handler, call, ramp_from(0, OfferRig::k_pair));
    t_marked = true;
    EXPECT_TRUE(serving.execute()) << "the offer";
    t_marked = false;
    EXPECT_EQ(seam.m_calls.load(), 1);
    EXPECT_FALSE(ran_early) << "the worker's chunk ran while the offer held the one slot";
    EXPECT_EQ(RunList::num_offers_served() - served, 1U);
    EXPECT_EQ(RunList::num_offers_dropped(), dropped);
    EXPECT_EQ(rig.m_engine.m_shared_on_marked.load(), 1) << "the offer's chunk, on its thread";
    EXPECT_TRUE(rig.slot_free());
    EXPECT_EQ(worker->m_actor.size(), 1U) << "the worker's chunk waits on its ring";
    EXPECT_TRUE(pushing.execute()) << "the worker's chunk, on the unit the release posted";
    EXPECT_TRUE(worker->m_actor.empty());
    EXPECT_EQ(rig.m_engine.m_shared_calls.load(), 2);
    rig.m_engine.m_own_open.store(true);
    driver->join();
    EXPECT_EQ(call.m_status, ANIRA_OK);
    EXPECT_EQ(call.m_out, ramp_from(0, OfferRig::k_pair));
    EXPECT_EQ(rig.m_engine.m_own_calls.load(), 1) << "the driver thread ran its first chunk alone";
    EXPECT_EQ(rig.m_engine.m_timeouts.load(), 0);
}

// An offer whose thread claimed the model's slot and then loses the chunk to the driver thread
// gives the slot back: the seam opens the driver thread's gate inside the offer's pick and waits
// until the driver thread has claimed the chunk behind its first. The offer counts as dropped
// (by the pick, or by the call that took it back first), no chunk runs on the serving thread, no
// shared call runs, and the slot is free afterwards.
TEST(AbiHybrid, AnOfferThatLosesItsChunkToTheDriverThreadGivesItsSlotBack) {
    OfferRig rig;
    HostThread serving;
    const OfferSeam seam([&rig] {
        rig.m_engine.m_own_open.store(true);
        const anira::SessionElement::ThreadSafeStruct& second =
            *rig.m_session->hard_stream().m_batch[1];
        EXPECT_TRUE(wait_until([&second] { return !second.m_completion.unclaimed(); }));
    });
    const uint64_t dropped = RunList::num_offers_dropped();
    Call call;
    std::unique_ptr<Background> driver =
        held_call(rig.m_engine, rig.m_hybrid.m_handler, call, ramp_from(0, OfferRig::k_pair));
    EXPECT_FALSE(serving.execute()) << "the offer was dropped: no chunk ran";
    EXPECT_EQ(seam.m_calls.load(), 1);
    driver->join();
    EXPECT_EQ(RunList::num_offers_dropped() - dropped, 1U);
    EXPECT_EQ(rig.m_engine.m_shared_calls.load(), 0);
    EXPECT_TRUE(rig.slot_free()) << "the slot went back";
    EXPECT_EQ(call.m_status, ANIRA_OK);
    EXPECT_EQ(call.m_out, ramp_from(0, OfferRig::k_pair));
    EXPECT_EQ(rig.m_engine.m_own_calls.load(), 2) << "the driver thread ran the chunk it claimed";
    EXPECT_EQ(rig.m_engine.m_timeouts.load(), 0);
}

// A served offer ends as a worker chunk's run does: behind its chunk it gives the slot back and
// posts a unit for the chunk that may start behind the release. The offer's inference is held
// while a worker chunk, which finds the one slot taken, waits on its ring; once the inference is
// done, a second thread of the test runs that chunk on the unit the release posted, and the slot
// is free afterwards. The driver thread collects the offer's chunk.
TEST(AbiHybrid, AServedOfferPostsForTheChunkWaitingForItsSlot) {
    OfferRig rig;
    HostThread serving;
    HostThread pushing;
    const std::shared_ptr<anira::SessionElement> worker =
        anira_test::session_of(rig.m_worker.m_handler);
    ASSERT_NE(worker, nullptr);
    rig.m_engine.m_shared_open.store(false);
    rig.m_engine.m_hold_next_shared.store(true);
    const uint64_t served = RunList::num_offers_served();
    Call call;
    std::unique_ptr<Background> driver =
        held_call(rig.m_engine, rig.m_hybrid.m_handler, call, ramp_from(0, OfferRig::k_pair));
    Background helper([&serving] {
        t_marked = true;
        EXPECT_TRUE(serving.execute()) << "the offer";
    });
    ASSERT_TRUE(wait_until([&rig] { return rig.m_engine.m_shared_entered.load() == 1; }));
    static_cast<void>(process(rig.m_worker.m_handler, ramp_from(0, k_block)));
    EXPECT_FALSE(pushing.execute()) << "no unit for a chunk whose model is busy";
    EXPECT_EQ(worker->m_actor.size(), 1U) << "it waits on its ring for the offer's slot";
    rig.m_engine.m_shared_open.store(true);
    helper.join();
    EXPECT_EQ(RunList::num_offers_served() - served, 1U);
    EXPECT_EQ(rig.m_engine.m_shared_on_marked.load(), 1) << "the offer's chunk, on its thread";
    EXPECT_TRUE(pushing.execute()) << "the worker's chunk, on the unit the release posted";
    EXPECT_TRUE(worker->m_actor.empty());
    EXPECT_EQ(rig.m_engine.m_shared_calls.load(), 2);
    EXPECT_TRUE(rig.slot_free());
    rig.m_engine.m_own_open.store(true);
    driver->join();
    EXPECT_EQ(call.m_status, ANIRA_OK);
    EXPECT_EQ(call.m_out, ramp_from(0, OfferRig::k_pair));
    EXPECT_EQ(rig.m_engine.m_own_calls.load(), 1) << "the driver thread ran its first chunk alone";
    EXPECT_EQ(rig.m_engine.m_timeouts.load(), 0);
}

// An offer claims its chunk by the formation's 24-bit claim sequence alone, which wraps, so an
// offer a pick took off its ring may find its struct holding a later formation of the same
// sequence on another plan by the time it claims the chunk. The seam forces it: inside the pick,
// between the offer's pop and its claim, the call finishes (its driver thread runs both chunks),
// the handler switches to the other variant, the session's claim sequence is set back, and the
// next call forms the same structs in the same order under the other variant, its first chunk
// held on the driver thread. The old offer's claim then takes the new chunk, which the pick
// completes as zeros inside its read section (the offer's model is still protected there), never
// run on the slot of the offer's model: a dropped hop (ANIRA_ERROR_CAPACITY in rt_error), the call
// delivers its silence at that hop and the driver thread's samples at the other, and no shared
// call ran.
TEST(AbiHybrid, AnOfferWhoseSequenceWrappedOntoAnotherPlanCompletesItsChunkAsZeros) {
    constexpr uint32_t k_pair = 2 * k_block;
    const Context context(k_pool);
    HybridEngine engine;
    BusyPool busy(context);
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0, k_pair)),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(add_variant(handler.m_handler, "custom-processor-variant"), 1U);
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    ASSERT_TRUE(busy.occupy());
    const uint32_t sequence = session->hard_stream().m_claim_sequence;
    // The first call, variant 0, its first chunk held on the driver thread; a thread of the test
    // takes its offer.
    Call first;
    Call second;
    std::unique_ptr<Background> driver =
        held_call(engine, handler.m_handler, first, ramp_from(0, k_pair));
    std::unique_ptr<Background> next;
    const OfferSeam seam([&] {
        engine.m_own_open.store(true);
        driver->join();
        EXPECT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
        session->hard_stream().m_claim_sequence = sequence;
        next = held_call(engine, handler.m_handler, second, ramp_from(k_pair, k_pair));
    });
    const uint64_t dropped = RunList::num_offers_dropped();
    const int shared = engine.m_shared_calls.load();
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    HostThread stepping;
    // The pick completes the wrapped chunk as zeros inside itself (SessionElement::claim_offer);
    // the second call's own offer for the struct then finds it claimed: no chunk runs here.
    EXPECT_FALSE(stepping.execute()) << "the first call's offer ran a chunk";
    EXPECT_EQ(seam.m_calls.load(), 1);
    EXPECT_EQ(first.m_status, ANIRA_OK);
    EXPECT_EQ(first.m_out, ramp_from(0, k_pair)) << "the driver thread ran both chunks";
    EXPECT_EQ(RunList::num_offers_dropped() - dropped, 2U) << "the wrapped offer and the next";
    EXPECT_EQ(engine.m_shared_calls.load(), shared) << "nothing ran on the first plan's slot";
    ASSERT_NE(next, nullptr);
    engine.m_own_open.store(true);
    next->join();
    EXPECT_EQ(second.m_status, ANIRA_OK);
    std::vector<float> expected = ramp_from(k_pair, k_pair);
    std::fill(expected.begin() + k_block, expected.end(), 0.0F);
    EXPECT_EQ(second.m_out, expected)
        << "the wrapped chunk is zeros, the driver thread's chunk not";
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_ERROR_CAPACITY) << "a dropped hop";
    const std::vector<float> after = ramp_from(size_t{2} * k_pair, k_pair);
    EXPECT_EQ(process(handler.m_handler, after).m_out, after) << "the stream goes on";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- removal, an added variant, the promises ---------------------------------------------------

// A removal waits for the variant's offers as for its chunks, and no offer outlives its call.
// With the pool held busy, two calls of variant 0 take back the offers nobody claimed, so after a
// switch to variant 1, anira_handler_remove_variant(0) returns ANIRA_OK with the pool still busy.
// Then a helper's chunk in flight: a chunk of an added variant 2 held inside the engine past its
// call's twin; its removal waits until the chunk is done, and the stream runs on in variant 1.
TEST(AbiHybrid, ARemovalFindsNoOfferLeftAndWaitsForARunningOne) {
    const Context context(k_pool);
    HybridEngine engine;
    BusyPool busy(context);
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(add_variant(handler.m_handler, "custom-processor-variant"), 1U);
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    std::atomic<bool> removed{false};
    std::atomic<anira_status> status{ANIRA_ERROR_INTERNAL};
    const auto remove = [&](uint32_t variant) {
        removed.store(false);
        return std::make_unique<Background>([&, variant] {
            status.store(anira_handler_remove_variant(handler.m_handler, variant, nullptr));
            removed.store(true);
        });
    };

    ASSERT_TRUE(busy.occupy());
    stream(handler.m_handler, std::vector<size_t>(2, k_call));
    EXPECT_TRUE(session->m_actor.empty()) << "the calls took back their offers";
    EXPECT_EQ(session->m_active_inferences->load(), 0);
    ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
    std::unique_ptr<Background> remover = remove(0);
    remover->join();
    EXPECT_EQ(status.load(), ANIRA_OK) << "with the pool still busy";
    busy.release();

    ASSERT_EQ(add_variant(handler.m_handler, "custom-processor-third"), 2U);
    ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 2), ANIRA_OK);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    EXPECT_EQ(process(handler.m_handler, ramp_from(0, k_call), 20.0).m_status, ANIRA_MISSED);
    ASSERT_EQ(anira_handler_set_variant(handler.m_handler, 1), ANIRA_OK);
    remover = remove(2);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    EXPECT_FALSE(removed.load()) << "the removal waits for the helper's chunk";
    engine.m_shared_open.store(true);
    remover->join();
    EXPECT_EQ(status.load(), ANIRA_OK);
    const Call caught_up =
        process(handler.m_handler, ramp_from(k_call, k_call), ANIRA_WAIT_FOREVER);
    EXPECT_EQ(caught_up.m_status, ANIRA_OK);
    EXPECT_EQ(caught_up.m_out, ramp_from(k_call, k_call));
    for (size_t call = 0; call < 4; ++call) {
        const std::vector<float> block = ramp_from((2 + call) * k_call, k_call);
        const Call next = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(next.m_status, ANIRA_OK) << call;
        EXPECT_EQ(next.m_out, block) << call;
    }
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// An added variant whose figure needs more calls than the hybrid stream is sized for warns (its
// figure's delay above the stream's): the stream is sized for an explicit 5 ms at 48 kHz (d = 0),
// and the added plan's pass, on the calling thread, measures a driver-thread call of 25 ms
// (d = 1: 0.59 of a block, above the ratio's half). One whose figure fits writes none.
TEST(AbiHybrid, AnAddedVariantThatNeedsMoreCallsWarns) {
    const Context context(k_pool, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    const auto warnings = [&context](int sleep_us) -> size_t {
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                       k_rate,
                                                                       ANIRA_MISS_ZEROS,
                                                                       ANIRA_DRIVER_RATIO_AUTO,
                                                                       5.0,
                                                                       /*warmup_iterations=*/2);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        EXPECT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        engine.m_own_sleep_us.store(sleep_us);
        anira_test::RecordCollector collector;
        EXPECT_EQ(add_variant(handler.m_handler, "custom-processor-variant"), 1U);
        engine.m_own_sleep_us.store(0);
        return anira_test::count_records(collector, "the hybrid stream is sized for", "native");
    };
    const size_t slow = warnings(25000);
    const size_t fast = warnings(0);
#ifdef ENABLE_LOGGING
    EXPECT_EQ(slow, 1U);
    EXPECT_EQ(fast, 0U);
#else
    static_cast<void>(slow);
    static_cast<void>(fast);
#endif
}

// The longest measurement record arrives whole: an added hybrid plan's, with the hook times it
// adds as an estimate (the prepare's pass measured a spinning processor's), its pass beside the
// playing stream, the hybrid factor with the pickup margin and the verdict that the host's callback
// overruns. At 1 MHz a block of 2048 lasts 2.048 ms, and the hooks alone take 3 ms of each
// inference, so both loads are above 1 whatever the machine: the verdict, and the record's end,
// are known. The record is longer than a buffer of 512 bytes holds; its tail is compared whole.
TEST(AbiHybrid, AnAddedPlansRecordWithHookTimesArrivesWhole) {
    ASSERT_TRUE(anira_test::fresh_core());
    const Context context(k_pool, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    HybridEngine engine;
    anira_processor_desc hooks = anira_test::spinning_processor();
    hooks.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
                            ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE);
    const std::array<anira_processor_desc, 1> processors{hooks};
    Handler handler(context, hybrid_model(), custom_only(), processors, engine.engine());
    anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                   1e6,
                                                                   ANIRA_MISS_ZEROS,
                                                                   ANIRA_DRIVER_RATIO_AUTO,
                                                                   0.1,
                                                                   /*warmup_iterations=*/2);
    contract.hard_execution(ANIRA_EXECUTION_HYBRID);
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    anira_test::RecordCollector collector;
    ASSERT_EQ(add_variant(handler.m_handler, "custom-processor-variant"), 1U);
    const std::vector<anira_plan_info> rows = rows_of(handler.m_handler);
    ASSERT_EQ(rows.size(), 2U);
    EXPECT_EQ(rows[1].hook_source, static_cast<uint32_t>(ANIRA_HOOK_SOURCE_ESTIMATED));
    EXPECT_EQ(rows[1].rt_verdict, static_cast<uint32_t>(ANIRA_RT_NOT_REALTIME));
#ifdef ENABLE_LOGGING
    const char* pass =
        ", estimated from the last prepare) on the calling thread, beside the playing stream; "
        "real-time factor ";
    ASSERT_EQ(anira_test::count_records(collector, pass, "native"), 1U);
    const std::string record = anira_test::find_record(collector, pass, "native").m_message;
    EXPECT_GT(record.size(), 511U) << record;
    EXPECT_EQ(record.rfind("anira_handler_add_variant: variants[1]: plan 1 (", 0), 0U) << record;
    EXPECT_NE(record.find(", pickup margin " + anira_test::pickup_text(ANIRA_WAIT_SPIN_BACKOFF) +
                          ", counted once per call; inline load "),
              std::string::npos)
        << record;
    const std::string tail =
        ", the driver thread alone): NOT real-time on this machine; the host's callback will "
        "overrun, which no miss policy fills";
    ASSERT_GE(record.size(), tail.size()) << record;
    EXPECT_EQ(record.substr(record.size() - tail.size()), tail) << record;
#endif
}

// The promises are inline's: a filled inference hook without its bit is refused with
// ANIRA_ERROR_CONFIG naming hybrid execution (it runs on the driver thread), one with its bit
// prepares; an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE prepares with one Warning naming the
// execution and runs, a promising one gets none.
TEST(AbiHybrid, ThePromisesAreInlines) {
    const Context context(k_pool, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_WARNING);
    anira_processor_desc hooks = ANIRA_PROCESSOR_DESC_INIT;
    hooks.before_inference = quiet_hook;
    hooks.after_inference = quiet_hook;
    {
        HybridEngine engine;
        const std::array<anira_processor_desc, 1> unpromised{hooks};
        Handler handler(context, hybrid_model(), custom_only(), unpromised, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)),
                  ANIRA_ERROR_CONFIG);
        const std::string message = handler.m_err.message;
        EXPECT_NE(message.find("before_inference"), std::string::npos) << message;
        EXPECT_NE(message.find("ANIRA_EXECUTION_HYBRID"), std::string::npos) << message;
        EXPECT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_WORKER, k_slow_rate, 5.0)), ANIRA_OK)
            << handler.m_err.message;
    }
    {
        HybridEngine engine;
        anira_processor_desc promised = hooks;
        promised.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE) |
                                   ANIRA_PHASE_BIT(ANIRA_PHASE_AFTER_INFERENCE);
        const std::array<anira_processor_desc, 1> processors{promised};
        Handler handler(context, hybrid_model(), custom_only(), processors, engine.engine());
        EXPECT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
            << handler.m_err.message;
    }
    for (const uint32_t flags : {0U, static_cast<uint32_t>(ANIRA_ENGINE_FLAG_REALTIME_SAFE)}) {
        SCOPED_TRACE(flags);
        HybridEngine engine(flags);
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "execution hybrid on an engine without "
                                            "ANIRA_ENGINE_FLAG_REALTIME_SAFE, plan 0",
                                            "native"),
                  flags == 0U ? 1U : 0U);
#endif
        stream(handler.m_handler, std::vector<size_t>(4, k_call));
        EXPECT_EQ(engine.m_timeouts.load(), 0);
    }
}

// ---- the twins, a generator, the views ---------------------------------------------------------

// The pop twin of a hybrid handler waits by the host's timeout for the chunks the inference
// threads took: a push of four hops never waits and leaves a helper's chunk held, and
// pop_data_wait with a long timeout waits until that chunk is done (the gate opens once it waits)
// and delivers the block.
TEST(AbiHybrid, ThePopTwinWaitsForTheInferenceThreadsChunks) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
    const std::shared_ptr<anira::SessionElement> session =
        anira_test::session_of(handler.m_handler);
    ASSERT_NE(session, nullptr);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const std::vector<float> block = ramp_from(0, k_call);
    const std::array<const float*, 1> in_planes{block.data()};
    const anira_tensor in = anira_test::planar_f32(in_planes.data(), 1, block.size());
    ASSERT_EQ(anira_handler_push_data(handler.m_handler, &in, 0), ANIRA_OK);
    EXPECT_FALSE(engine.m_shared_open.load()) << "the push returned with the chunk held";
    EXPECT_FALSE(session->hard_stream().m_time_stamps.empty());
    Opener opener(engine, *session);
    std::vector<float> out(k_call, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, out.size());
    size_t delivered = 0;
    EXPECT_EQ(anira_handler_pop_data_wait(handler.m_handler, &out_tensor, 0, &delivered, k_long_ms),
              ANIRA_OK);
    EXPECT_TRUE(opener.in_time()) << "the pop waited for the helper's chunk";
    EXPECT_EQ(delivered, size_t{k_call});
    EXPECT_EQ(out, block);
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// A hybrid twin needs no inference thread to begin with, and is not refused without one (a
// worker's is, ANIRA_ERROR_INVALID_STATE): with the pool stopped behind the prepare
// (anira::Core::shutdown, the unload hook's backstop, which leaves the session registered and
// writes an Error record of it), a twin's call shares nothing, runs every chunk on the driver
// thread and delivers its block, with nothing in rt_error.
TEST(AbiHybrid, AHybridTwinWithoutAnInferenceThreadRunsInlinesWork) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    {
        const anira_test::RecordCollector collector;
        anira::Core::shutdown();
    }
    ASSERT_FALSE(InferenceThread::any_loop_active());
    for (size_t call = 0; call < 4; ++call) {
        const std::vector<float> block = ramp_from(call * k_call, k_call);
        const Call twin = process(handler.m_handler, block, k_long_ms);
        EXPECT_EQ(twin.m_status, ANIRA_OK) << call;
        EXPECT_EQ(twin.m_out, block) << call;
    }
    EXPECT_EQ(anira_handler_rt_error(handler.m_handler), ANIRA_OK);
    EXPECT_EQ(engine.m_own_calls.load(), 16);
    EXPECT_EQ(engine.m_shared_calls.load(), 0);
}

// A generator shares a call by its demand (InferenceManager::forms_several_chunks's generator
// branch): a pop of four hops forms four chunks from the demand and shares them (its first chunk
// held until a helper's has started), and the call takes the ratio's wait, which a call that
// cannot share does not; a pop of one hop forms one chunk and takes none. Every pop delivers its
// block.
TEST(AbiHybrid, AGeneratorSharesACallByItsDemand) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, generator_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    const anira::InferenceManager& manager = *handler.m_handler->m_manager;
    const auto pop = [&handler](size_t samples) {
        std::vector<float> out(samples, -1.0F);
        const std::array<float*, 1> planes{out.data()};
        const anira_tensor tensor = anira_test::planar_f32(planes.data(), 1, samples);
        size_t delivered = 0;
        EXPECT_EQ(anira_handler_pop_data(handler.m_handler, &tensor, 0, &delivered), ANIRA_OK);
        EXPECT_EQ(delivered, samples);
    };
    const uint64_t waits = manager.ratio_waits();
    engine.arm_own_wait();
    pop(k_call);
    EXPECT_EQ(manager.ratio_waits(), waits + 1) << "four hops of demand: the call shares, waits";
    EXPECT_GE(engine.m_shared_calls.load(), 1) << "a helper took a chunk";
    pop(k_block);
    EXPECT_EQ(manager.ratio_waits(), waits + 1) << "one hop: nothing to share, no wait";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// The driver thread's calls and a helper's run at once on views of their own: the own executor's
// (the prepared handle's last) and each shared slot's, by instance. The driver thread's first
// chunk waits until a helper's call has entered and that call until the driver thread's has, so
// the two are inside the engine together, and a stream runs on after. Each executor's calls get
// one view throughout, never another executor's, and an own call's instance is 0. Under
// ThreadSanitizer the two at once are the race this would be if they shared a view.
TEST(AbiHybrid, TheDriverThreadAndAHelperRunOnViewsOfTheirOwn) {
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    engine.arm_own_wait();
    engine.arm_shared_wait();
    const std::vector<size_t> blocks(16, k_call);
    stream(handler.m_handler, blocks);
    EXPECT_EQ(engine.m_timeouts.load(), 0) << "the two calls met inside the engine";
    EXPECT_EQ(engine.m_view_changes.load(), 0) << "one view per executor";
    EXPECT_EQ(engine.m_own_nonzero_instance.load(), 0);
    const void* own = engine.own_view();
    ASSERT_NE(own, nullptr);
    size_t seen = 0;
    for (uint32_t instance = 0; instance < k_slots; ++instance) {
        const void* view = engine.shared_view(instance);
        if (view == nullptr) { continue; }
        ++seen;
        EXPECT_NE(view, own) << "instance " << instance << " ran on the own executor's view";
        for (uint32_t other = instance + 1; other < k_slots; ++other) {
            EXPECT_NE(view, engine.shared_view(other)) << instance << " and " << other;
        }
    }
    EXPECT_GE(seen, 1U);
}

// ---- contention, the miss policies, a Static output --------------------------------------------

// A busy pool at a deadline a stream reaches (48 kHz: a block of four hops lasts 42.7 ms, the
// ratio's share 21.3 ms) is inline's work in full, with no look at the clock: each of the driver
// thread's inferences takes 12 ms, the call runs all four (48 ms, past the block's period) and
// delivers its block (ANIRA_OK: nothing in flight, nothing missed). That is the documented price
// of a busy pool: the host's callback overruns, as a forced inline handler's of that model would,
// and nothing caps the call at the ratio's share.
TEST(AbiHybrid, ABusyPoolAtAReachableDeadlineOverrunsTheCallRatherThanMiss) {
    const Context context(k_pool);
    HybridEngine engine;
    BusyPool busy(context);
    Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_rate, 5.0)), ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
    ASSERT_TRUE(busy.occupy());
    engine.m_own_sleep_us.store(12000);
    const std::vector<float> block = ramp_from(0, k_call);
    const auto started = Clock::now();
    const Call call = process(handler.m_handler, block);
    const auto took = Clock::now() - started;
    EXPECT_EQ(call.m_status, ANIRA_OK);
    EXPECT_EQ(call.m_out, block);
    EXPECT_GE(took, std::chrono::milliseconds(48)) << "four inferences, one after the other";
    EXPECT_EQ(engine.m_own_calls.load(), 4);
    EXPECT_EQ(engine.m_shared_calls.load(), 0);
}

// A late helper chunk fills the call by its on_miss as every miss does: ANIRA_MISS_BYPASS delivers
// the input block, ANIRA_MISS_HOLD_LAST the block delivered before (the first call's).
TEST(AbiHybrid, ALateHelperChunkFillsByTheMissPolicy) {
    const Context context(k_pool);
    for (const anira_miss_policy policy : {ANIRA_MISS_BYPASS, ANIRA_MISS_HOLD_LAST}) {
        SCOPED_TRACE(policy == ANIRA_MISS_BYPASS ? "bypass" : "hold last");
        HybridEngine engine;
        Handler handler(context, hybrid_model(), custom_only(), {}, engine.engine());
        anira::ContractHandle contract = anira_test::explicit_contract(k_call,
                                                                       k_rate,
                                                                       policy,
                                                                       ANIRA_DRIVER_RATIO_AUTO,
                                                                       5.0,
                                                                       /*warmup_iterations=*/0);
        contract.hard_execution(ANIRA_EXECUTION_HYBRID);
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
        ASSERT_EQ(anira_handler_get_latency(handler.m_handler, 0), 0U);
        const std::vector<float> first = ramp_from(0, k_call);
        EXPECT_EQ(process(handler.m_handler, first, k_long_ms).m_out, first);
        engine.arm_own_wait();
        engine.m_shared_open.store(false);
        engine.m_hold_next_shared.store(true);
        const std::vector<float> second = ramp_from(k_call, k_call);
        const Call missed = process(handler.m_handler, second);
        EXPECT_EQ(missed.m_status, ANIRA_MISSED);
        EXPECT_EQ(missed.m_out, policy == ANIRA_MISS_BYPASS ? second : first);
        engine.m_shared_open.store(true);
        ASSERT_TRUE(wait_until([&engine] { return engine.m_calls.load() == 8; }));
        const std::vector<float> third = ramp_from(size_t{2} * k_call, k_call);
        const Call caught_up = process(handler.m_handler, third, ANIRA_WAIT_FOREVER);
        EXPECT_EQ(caught_up.m_status, ANIRA_OK);
        EXPECT_EQ(caught_up.m_out, third);
        EXPECT_EQ(engine.m_timeouts.load(), 0);
    }
}

// A call that requests no Streamed output never waits in an ordinary entry, and the Static
// outputs its helpers' chunks capture arrive with later calls (QH27): a push of two hops leaves its
// second chunk to a helper, held inside the engine, and returns at once with nothing collected
// ("peak" still 0); once the chunk is done, the next call collects both chunks, and "peak" reads
// 2, what the helper's chunk captured (the driver thread's chunk writes 1).
TEST(AbiHybrid, AStaticOutputAHelperCapturedArrivesWithALaterCall) {
    constexpr uint32_t k_pair = 2 * k_block;
    const Context context(k_pool);
    HybridEngine engine;
    Handler handler(context, static_model(), custom_only(), {}, engine.engine());
    ASSERT_EQ(handler.prepare(contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0, k_pair)),
              ANIRA_OK)
        << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    engine.arm_own_wait();
    engine.m_shared_open.store(false);
    engine.m_hold_next_shared.store(true);
    const std::vector<float> block = ramp_from(0, k_pair);
    const std::array<const float*, 1> in_planes{block.data()};
    const anira_tensor in = anira_test::planar_f32(in_planes.data(), 1, block.size());
    ASSERT_EQ(anira_handler_push_data(handler.m_handler, &in, 0), ANIRA_OK);
    EXPECT_FALSE(engine.m_shared_open.load()) << "the push returned with the chunk held";
    EXPECT_EQ(static_output(handler.m_handler, 1), 0.0F) << "nothing collected yet";
    engine.m_shared_open.store(true);
    ASSERT_TRUE(wait_until([&engine] { return engine.m_calls.load() == 2; }));
    std::vector<float> out(k_pair, -1.0F);
    const std::array<float*, 1> out_planes{out.data()};
    const anira_tensor out_tensor = anira_test::planar_f32(out_planes.data(), 1, out.size());
    size_t delivered = 0;
    EXPECT_EQ(anira_handler_pop_data(handler.m_handler, &out_tensor, 0, &delivered), ANIRA_OK);
    EXPECT_EQ(out, block);
    EXPECT_EQ(static_output(handler.m_handler, 1), 2.0F) << "the helper's capture, a call later";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}

// ---- a control entry from a helper's chunk (#307) ----------------------------------------------

namespace {

/// What helper_reentering_hook() calls on its handler from a helper's chunk, once it is armed,
/// and what it got back.
struct HelperReentry {
    anira_handler* m_handler = nullptr;
    std::thread::id m_driver;  ///< the driver thread, whose chunks the hook leaves alone
    const anira::ModelConfig* m_model = nullptr;
    const anira::ContractHandle* m_contract = nullptr;
    std::atomic<bool> m_armed{false};
    std::atomic<bool> m_done{false};
    std::thread::id m_thread;  ///< the thread the armed call ran on
    std::array<anira_status, 3> m_statuses{ANIRA_OK, ANIRA_OK, ANIRA_OK};  ///< remove, add, prepare
    std::array<std::string, 3> m_messages;
};

/// A before_inference that, armed, calls the four control entries of its handler once from the
/// first chunk an inference thread runs: anira_handler_remove_variant (variants[0], refused before
/// it is looked at), anira_handler_add_variant, anira_handler_prepare and anira_handler_destroy.
anira_status ANIRA_CALL helper_reentering_hook(const anira_processor_ctx* /*ctx*/,
                                               void* /*prepared*/,
                                               void* user_data) noexcept {
    auto& reentry = *static_cast<HelperReentry*>(user_data);
    if (std::this_thread::get_id() == reentry.m_driver || !reentry.m_armed.exchange(false)) {
        return ANIRA_OK;
    }
    // Unsafe on purpose: the refusals make their messages on this thread.
    const anira_test::RtsanDisabled unchecked;
    reentry.m_thread = std::this_thread::get_id();
    std::array<anira_error, 3> errors{ANIRA_ERROR_INIT, ANIRA_ERROR_INIT, ANIRA_ERROR_INIT};
    reentry.m_statuses[0] = anira_handler_remove_variant(reentry.m_handler, 0, errors.data());
    uint32_t variant = 0;
    reentry.m_statuses[1] = anira_handler_add_variant(reentry.m_handler,
                                                      reentry.m_model->native(),
                                                      &variant,
                                                      &errors[1]);
    reentry.m_statuses[2] =
        anira_handler_prepare(reentry.m_handler, reentry.m_contract->native(), &errors[2]);
    for (size_t entry = 0; entry < errors.size(); ++entry) {
        reentry.m_messages.at(entry) = errors.at(entry).message;
    }
    anira_handler_destroy(reentry.m_handler);
    reentry.m_done.store(true);
    return ANIRA_OK;
}

}  // namespace

// #307 under hybrid execution: a control entry called from a processor's hook on an inference
// thread that took an offered chunk is refused as on a worker's inference thread (prepare, add and
// remove ANIRA_ERROR_INVALID_STATE, the message saying why; destroy does nothing and logs one
// Error), instead of waiting for that chunk. The driver thread's own first chunk waits until a
// helper's shared call has entered, so a helper runs a chunk of the first call, and its hook calls
// the four control entries once (the driver thread's chunks run inside its Hard entry, refused
// there: VariantSet.AControlEntryFromInsideAnInlineCallIsRefused). The stream is exact throughout.
TEST(AbiHybrid, AControlEntryFromAHelpersChunkIsRefused) {
    const Context context(k_pool);
    HybridEngine engine;
    engine.expect_driver(std::this_thread::get_id());
    HelperReentry reentry;
    anira_processor_desc hook = ANIRA_PROCESSOR_DESC_INIT;
    hook.user_data = &reentry;
    hook.before_inference = helper_reentering_hook;
    hook.realtime_phases = ANIRA_PHASE_BIT(ANIRA_PHASE_BEFORE_INFERENCE);
    const std::array<anira_processor_desc, 1> processors{hook};
    anira_drain_log();
    anira_test::RecordCollector collector;
    const anira::ModelConfig model = hybrid_model();
    Handler handler(context, model, custom_only(), processors, engine.engine());
    const anira::ContractHandle contract = contract_of(ANIRA_EXECUTION_HYBRID, k_slow_rate, 5.0);
    ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << handler.m_err.message;
    ASSERT_EQ(anira_handler_get_execution(handler.m_handler), ANIRA_EXECUTION_HYBRID);
    reentry.m_handler = handler.m_handler;
    reentry.m_driver = std::this_thread::get_id();
    reentry.m_model = &model;
    reentry.m_contract = &contract;

    reentry.m_armed.store(true);
    engine.arm_own_wait();
    stream(handler.m_handler, std::vector<size_t>(4, k_call));
    ASSERT_TRUE(reentry.m_done.load()) << "no helper ran a chunk of the first call";
    EXPECT_NE(reentry.m_thread, std::this_thread::get_id());
    const char* inside_chunk =
        "called on an inference thread inside a chunk of the same handler's session";
    for (size_t entry = 0; entry < reentry.m_statuses.size(); ++entry) {
        SCOPED_TRACE(entry);
        EXPECT_EQ(reentry.m_statuses.at(entry), ANIRA_ERROR_INVALID_STATE);
        EXPECT_NE(reentry.m_messages.at(entry).find(inside_chunk), std::string::npos)
            << reentry.m_messages.at(entry);
    }
    anira_drain_log();
#ifdef ENABLE_LOGGING
    const std::string destroyed = std::string("anira_handler_destroy: ") + inside_chunk;
    EXPECT_EQ(anira_test::count_records(collector, destroyed.c_str(), "native"), 1U);
#endif
    EXPECT_GE(engine.m_shared_calls.load(), 1);
    EXPECT_EQ(rows_of(handler.m_handler).size(), 1U) << "a refused add added";
    EXPECT_EQ(engine.m_timeouts.load(), 0);
}
