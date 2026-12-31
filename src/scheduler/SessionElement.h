#ifndef ANIRA_SESSIONELEMENT_H
#define ANIRA_SESSIONELEMENT_H

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <tanh/core/threading/RCU.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "../utils/RcuReaderSlot.h"
#include "../utils/RealtimeSanitizer.h"
#include "../utils/RtLatch.h"
#include "Actor.h"
#include "ChunkStorage.h"
#include "CompletionWord.h"
#include "JobView.h"

namespace anira {

/// The Hard stream's part of a session (src/scheduler/HardStream.h): the rings' sizing, the
/// latency, the fills and the deadline rule of a session built under a Hard contract. Held
/// through a smart pointer, which needs no complete type here (the destructor of the session is
/// defined where it is complete).
class HardStream;

namespace scheduler {
/// The Async contract's part of a session (src/scheduler/JobTable.h): the form of its jobs and
/// the ticket table. Held like the Hard stream.
class JobTable;
}  // namespace scheduler

namespace engine {
/// The engine room's interface (src/engines/Adapter.h): the loaded model a plan of the session
/// runs on and the session's prepared handle over it. Held through smart pointers, which need
/// no complete type here (the destructor of the session is defined where the types are
/// complete); no engine header is included by any public header.
class Loaded;
class Prepared;
}  // namespace engine

namespace capi {
/// The processor of a C-created handler's session (src/capi/processor.h, private): what the
/// session runs every phase of a chunk on, and what holds the handler's two port vectors, the
/// rings of the session's Streamed slots among them. Held by reference; the session's .cpp
/// files include the private header.
class ProcessorRunner;
/// What the validator derived for the handler's model config, and the Hard half of the
/// contract the handler was prepared under (src/capi/validate.h and src/capi/handles.h,
/// private): the session reads the first, its Hard stream the second, by reference, for as long
/// as it lives; the handler holds both.
struct Derived;
struct DerivedSpec;
struct HardContract;
}  // namespace capi

struct CustomLatencies;
struct RingDtypes;

/**
 * @brief What a session is sized by over the variants of its handler's inference stage.
 *
 * The variants of a stage have one form (capi::check_same_form), which the session reads from
 * the handler's derivation, and differ in what the stream cannot see. Two figures of the model
 * configs size the session beside the form, and the handler hands them over as values: the
 * session holds no model config. The internal latency is free per variant, so the handler
 * resolves it over every variant; the instance count is part of the form of a shared handler,
 * one value for every variant.
 */
struct VariantBounds {
    /// Per output tensor: the model's own latency in samples of its stream (the spec's
    /// latency), the largest any variant declares. The reported latency carries it, and the
    /// receive ring is primed without it, so a variant with less plays that many samples
    /// early. One entry per tensor of the output list; 0 for an output without a stream.
    std::vector<size_t> m_internal_latency;
    /// The shared instances of a stateless model: the max_instances the variants declare, one
    /// value under the form rule (ANIRA_INSTANCES_AUTO: the count is left to the pool), or a
    /// count resolved before (the playing session's, for the session
    /// anira_handler_add_variant builds its plans in). What Core::create_session resolves the
    /// session's instance count from, by the rule every plan's loaded model takes for the
    /// value its variant declares. Not read for a stateful session, whose variants may
    /// differ in it.
    uint32_t m_max_instances = ANIRA_INSTANCES_AUTO;
};

/**
 * @brief Session management class for individual inference instances
 *
 * The SessionElement class represents a single inference session, managing all
 * resources and state required for neural network inference processing. Each session
 * is independent and can have different configurations, backends, and processing
 * parameters while sharing the global inference thread pool and core.
 *
 * A session has two parts. The contract-neutral part, this class, is what any scheduling
 * contract uses: the form of the stream (capi::Derived: every tensor's extents, hop and channel
 * count, the anchor, the statefulness), the plan table and its publication, the chunk pool, the
 * executors (the plans' prepared handles, an own executor for a stateful or a driver-thread
 * session), the generation and the state epoch, and the counts (the instances, the chunks, the
 * jobs in flight). The Hard stream's part (HardStream, hard_stream()) is what a stream of host
 * blocks needs on top: the contract's Hard half, the latency, the rings' sizing, the collection
 * order, the fills of dropped hops and the deadline rule. A session built under a Hard contract
 * has both (Core::create_session with a Hard half); one built without has the neutral part
 * alone, runs its chunks on the inference threads and sizes its pool by its instances.
 *
 * The session's configuration is the C handler's, read by reference and never copied: what the
 * validator derived for its variants (the form) and, for the Hard stream, the contract's Hard
 * half (capi::HardContract: the host blocks, the budget, the driver ratio). The handler installs
 * them before it builds the session and keeps them until the session is released.
 *
 * @note Each session has a unique ID and maintains its own processing state
 *       while participating in the global inference scheduling system.
 */
class SessionElement {
public:
    /**
     * @brief Constructor that initializes a session with specified components
     *
     * Creates a new session element with a unique ID and associates it with the C handler's
     * processor runner and configuration, and its Hard stream when a Hard half is given. The
     * session is not fully initialized until prepare() is called.
     *
     * @param new_session_id Unique identifier for this session
     * @param handler The C handler the session is made for (see m_handler), nullptr for none
     * @param processor The handler's processor runner: every phase of a chunk runs on it, and
     * its port vectors hold the Hard stream's rings (it outlives the session)
     * @param internal_latency The model's own latency of every output, the largest over the
     * handler's variants (VariantBounds::m_internal_latency), copied
     * @param derived The form of the stream: what the validator derived for the handler's
     * variants under the contract, the same for every one (it outlives the session)
     * @param hard The Hard half of the contract the handler is prepared under, which the
     * session's Hard stream reads (it outlives the session); nullptr builds a session without a
     * Hard stream
     * @param num_instances The instance count, resolved by Core::create_session (1 for a
     * stateful session and for an inline one, else the max_instances the handler's variants
     * declare, ANIRA_INSTANCES_AUTO the pool's size, clamped to the pool, plus 1 for a hybrid
     * session's driver thread)
     * @param rt_latch The real-time latch this session records its failures into (see m_rt):
     * a 3.x handler's own, so anira_handler_rt_error reads one word; nullptr (a 2.x session)
     * gives the session its own latch (m_rt_own)
     * @param selection The atomic that holds the session's selected plan (see m_current_plan):
     * a 3.x handler's own, so anira_handler_get_plan reads one word of the handler; nullptr
     * (a 2.x session) gives the session its own (m_current_plan_own). Set to 0 here.
     */
    SessionElement(int new_session_id,
                   const anira_handler* handler,
                   capi::ProcessorRunner& processor,
                   std::vector<size_t> internal_latency,
                   const capi::Derived& derived,
                   const capi::HardContract* hard,
                   uint32_t num_instances,
                   anira::RtLatch* rt_latch = nullptr,
                   std::atomic<uint32_t>* selection = nullptr);
    // Defined where HardStream is complete (SessionElement.cpp).
    ~SessionElement();
    SessionElement(const SessionElement&) = delete;
    SessionElement& operator=(const SessionElement&) = delete;
    SessionElement(SessionElement&&) = delete;
    SessionElement& operator=(SessionElement&&) = delete;

    /**
     * @brief Wait-free clear of the session's driver-thread-owned state.
     *
     * Resets the Hard stream's driver-thread state (the rings of the Streamed slots, timestamp
     * bookkeeping, latency re-seed; HardStream::clear) and any ThreadSafeStruct that is currently
     * free, but never touches a struct that a worker still holds in flight
     * (m_free == false). It therefore does NOT require Core::quiesce_session()
     * as a precondition and never blocks the caller.
     *
     * Correctness is provided by the session generation (see m_generation): the
     * caller (Core::reset_session) bumps the generation first, which makes every
     * already-dispatched inference "stale" — its result is ignored by
     * the collection (Core::collect_next) and its struct is reclaimed by
     * Core::reclaim_stale_structs() (run from new_data_submitted()) once the
     * worker publishes completion. Valid for all session types; the stateful
     * dispatch chain is reconciled separately (see HardStream::discard_pending_dispatches()
     * and the generation filter in HardStream::try_acquire_next_dispatch()).
     */
    void clear();

    /**
     * @brief Prepares the session: its Hard stream for the contract it reads, then its chunks
     *
     * With a Hard stream: calculates the latencies, sizes the ring of every Streamed slot in its
     * stream port and resets the dispatch chain (HardStream::prepare), for the contract's host
     * blocks, budget and driver ratio, then builds as many chunks as the Hard stream asks for.
     * Without one: builds one chunk per instance (m_num_instances), the parallel inferences the
     * session runs. Either way the plans' reset boundaries, the state epoch and the plan the
     * stream starts on start over. This method must be called before the session can process
     * data.
     *
     * @param custom_latencies A caller's latency per output tensor (see CustomLatencies; empty
     * keeps every computed latency); entries for non-streamable outputs are ignored, their
     * latency is always 0. Read by the Hard stream alone.
     * @param ring_dtypes The element type of every send and receive ring, per slot (see
     * RingDtypes; float32 for every slot the vectors do not name); the ring sizes are element
     * counts, so they do not depend on it. Read by the Hard stream alone.
     * @throws std::invalid_argument if the contract's host blocks cannot size the session (see
     *         LatencyCalculator), or if a ring dtype is not one of the scalar dtypes the rings
     *         store
     * @throws StatusError ANIRA_ERROR_CONFIG for a chunk whose storage does not fit the address
     *         space (ThreadSafeStruct), and std::bad_alloc. A throw leaves the pool half built:
     *         the session is fit only to be released (every caller releases it)
     */
    void prepare(const CustomLatencies& custom_latencies, const RingDtypes& ring_dtypes);
    /// prepare() with every computed latency and float32 rings.
    void prepare();

    /// Whether the session has a Hard stream: it was built under a Hard contract.
    bool has_hard_stream() const noexcept { return m_hard_stream != nullptr; }
    /// The session's Hard stream: the caller knows the session has one (has_hard_stream()). One
    /// load, legal on the driver thread.
    HardStream& hard_stream() noexcept ANIRA_NONBLOCKING {
        assert(m_hard_stream != nullptr && "the Hard stream of a session built without one");
        return *m_hard_stream;
    }
    const HardStream& hard_stream() const noexcept ANIRA_NONBLOCKING {
        assert(m_hard_stream != nullptr && "the Hard stream of a session built without one");
        return *m_hard_stream;
    }

    /**
     * @brief Makes the session an Async one: its job table (the form of its jobs, the ticket
     * table), installed by the C handler's Async prepare before the session's prepare
     *
     * The session's prepare then builds the table's parallel chunks, each with storage for the
     * slots the form gives storage, and its ring of the run list holds a job reference per ticket,
     * pushed by any thread at once (scheduler::Actor::push_shared). The table gets the reader slots
     * of the plan table a submit claims (scheduler::JobTable::with_plans). A session without a Hard
     * stream alone; control thread, while the session is off the run list.
     */
    void install_jobs(std::unique_ptr<scheduler::JobTable> jobs);
    /// Whether the session is an Async one (install_jobs()).
    bool has_jobs() const noexcept { return m_jobs != nullptr; }
    /// The session's job table: the caller knows the session has one (has_jobs()).
    scheduler::JobTable& jobs() noexcept ANIRA_NONBLOCKING {
        assert(m_jobs != nullptr && "the job table of a session without one");
        return *m_jobs;
    }
    const scheduler::JobTable& jobs() const noexcept ANIRA_NONBLOCKING {
        assert(m_jobs != nullptr && "the job table of a session without one");
        return *m_jobs;
    }

    /**
     * @name The chunk pool of an Async session (has_jobs())
     *
     * The pool holds the table's parallel chunks; a job runs on one, claimed by the run list's
     * pick before it takes the job (scheduler::RunList::take), so that no job is taken without
     * one, and given back by the thread that ran it, behind the job's end, before it looks at the
     * list again. The count is what the pick reads first (sequentially consistent: a release's
     * look and a pick pair as the run list's posts do).
     * @{
     */
    /// Claims a free chunk: its entry, or false when every chunk runs a job.
    bool claim_job_chunk(uint32_t& entry) noexcept ANIRA_NONBLOCKING;
    /// Gives a chunk claim_job_chunk() handed out back.
    void release_job_chunk(uint32_t entry) noexcept ANIRA_NONBLOCKING;
    /// How many chunks are free now.
    uint32_t free_job_chunks() const noexcept ANIRA_NONBLOCKING {
        return m_free_job_chunks.load(std::memory_order::seq_cst);
    }
    /** @} */

    /**
     * @name The facts of the configuration the core reads
     *
     * Read from what the validator derived for the handler's variants (the form they share)
     * and, for the execution, the Hard contract (m_derived, the Hard stream's
     * HardStream::m_contract), one source each, by reference. A slot is a tensor's position in
     * its side of the model config.
     * @{
     */
    /// The number of input and output tensors of the model config.
    size_t num_inputs() const noexcept;
    size_t num_outputs() const noexcept;
    /// A slot's hop: the samples per channel one inference consumes or produces on a
    /// Streamed slot (its window minus its context); 0 for a slot without a stream (Static,
    /// State), which has no ring.
    size_t input_hop(size_t slot) const noexcept;
    size_t output_hop(size_t slot) const noexcept;
    /// A slot's hop under the anchor hop `anchor_hop` (D22, ThreadSafeStruct::m_anchor_hop): a
    /// Streamed slot that follows the anchor hop (capi::DerivedSpec::m_follow_den above 0) advances
    /// anchor_hop * m_follow_num / m_follow_den, every other slot its own hop (input_hop(),
    /// output_hop()). Where the calls of the session run one anchor hop this is that hop's.
    size_t input_hop_at(size_t slot, int64_t anchor_hop) const noexcept;
    size_t output_hop_at(size_t slot, int64_t anchor_hop) const noexcept;
    /// The anchor elements `elements` of input `slot` cover, for a Streamed slot that follows the
    /// anchor hop: elements * m_follow_den / m_follow_num, rounded down, at most INT64_MAX;
    /// nothing for any other slot (std::nullopt), whose own hop is its unit.
    std::optional<int64_t> input_anchor_elements(size_t slot, size_t elements) const noexcept;
    /// A slot's channel count: the Channel axis extent of a Streamed slot, 1 without one and
    /// for every other slot.
    size_t input_channels(size_t slot) const noexcept;
    size_t output_channels(size_t slot) const noexcept;
    /// The reference stream: the model config's anchor as the validator resolved it (the named
    /// Streamed tensor, else the first Streamed input, else the first Streamed output), the
    /// stream the contract's host blocks count in.
    bool reference_is_input() const noexcept;
    size_t reference_slot() const noexcept;
    /// Whether the model carries state from one inference to the next (capi::Derived::
    /// m_stateful: a stateful model or a declared State pair): the session runs one inference
    /// at a time and in order, and its plans' engines reset at the first inference of every
    /// stream. The model's fact, whatever the execution.
    bool stateful() const noexcept;
    /// The session's execution (GLOSSARY.md): the one the handler's prepare resolved into the
    /// contract its Hard stream reads (capi::HardContract::m_execution), WORKER, INLINE or HYBRID,
    /// never AUTO; WORKER for a session without a Hard stream, whose chunks the inference threads
    /// run (only the Hard contract runs inline: execution_under()). The execution's fact,
    /// whatever the model. What a switch over the execution reads:
    /// under worker execution the inference threads run every chunk; under inline execution the
    /// call runs and collects every chunk it forms, so it never waits for one; under hybrid
    /// execution its calls that run two inferences or more hand every chunk but the first to the
    /// inference threads as offers (Core::run_batch), which an inference thread serves on a
    /// shared slot of the plan's pooled model when one is free at once, and its instance count is
    /// k, the driver thread's executor plus the shared slots the pool can run
    /// (Core::create_session), the latency's parallel inferences. A plain read, safe on the
    /// driver thread.
    anira_execution execution() const noexcept;
    /// The execution of a session built with the Hard half `hard` (Core::create_session asks
    /// before the session exists): the Hard half's, or WORKER without one.
    static anira_execution execution_under(const capi::HardContract* hard) noexcept;
    /// Whether the session runs its inferences on the driver thread: inline or hybrid execution
    /// (capi::runs_on_driver_thread over execution()). Such a session's chunks are the call's
    /// that forms them, which runs them (Core::run_batch); under hybrid execution an inference
    /// thread may claim one through the call's offer on the run list.
    bool on_driver_thread() const noexcept;
    /// Whether the session runs its inferences on the inference threads: worker or hybrid
    /// execution (capi::uses_inference_threads over execution()). Such a session is on the run
    /// list and starts the inference threads (Core::prepare_session); an inline session's call
    /// collects every chunk it forms, and nothing of it is on the run list.
    bool uses_inference_threads() const noexcept;
    /// Whether the inference threads run the session's chunks on its own executor
    /// (Core::k_own) instead of the claim loop on the shared slots: a stateful session under
    /// worker execution, stateful() && !on_driver_thread(), whatever its contract. Its chunks run
    /// one at a time and in order: its actor on the run list is held by the thread that runs one
    /// (one_chunk_at_a_time); a session with neither part holds one chunk in its pool (one
    /// instance).
    bool inference_threads_run_own_executor() const noexcept;
    /// Whether the run list runs the session's chunks one at a time, in order: a session with a
    /// Hard stream or a job table whose chunks the inference threads run on its own executor
    /// (scheduler::Actor::try_hold): a stateful Async session's jobs run one at a time in submit
    /// order (D12).
    bool one_chunk_at_a_time() const noexcept;
    /// Whether the session runs on an executor of its own beside the shared slots of its plans'
    /// loaded models (engine::PrepareRequest::m_own_executor, ANIRA_PREPARE_OWN_EXECUTOR at the
    /// engines' prepare): stateful() || on_driver_thread(). A stateful session's
    /// calls claim no shared slot, and the driver thread of an inline or hybrid session runs every
    /// call it claims there; the inference threads call the shared slots alone (the job of a
    /// stateful worker session excepted, inference_threads_run_own_executor(), the own
    /// executor's one caller then), a hybrid session's helpers at once with the driver thread's
    /// own calls.
    bool own_executor() const noexcept;
    /** @} */

    /// One plan of the table (defined below): a chunk points at the slot of its plan.
    struct PlanSlot;

    /**
     * @brief Thread-safe data structure for concurrent inference processing
     *
     * This nested structure provides thread-safe coordination between the audio
     * thread and inference threads. Each structure can hold one inference request
     * and includes synchronization primitives to ensure safe concurrent access.
     *
     * The structure uses atomic operations and semaphores to coordinate:
     * - Availability checking (m_free)
     * - Completion notification (m_completion: one word, and a semaphore for a blocked waiter)
     * - Data integrity during concurrent access
     * - Timestamping for latency tracking
     */
    struct ThreadSafeStruct {
        /**
         * @brief The chunk's storage and its descriptors, built once by the session's prepare
         *
         * One block of `storage` holds the buffer of every slot of either side but a State
         * slot, each buffer starting on an `alignment` boundary, in the spec's dtype with the
         * spec's extents, zeroed. Every slot gets one descriptor over its buffer, with the
         * spec's rank, extents and dtype, the storage's domain and all-zero strides: what the
         * engine call
         * hands its adapter (anira_engine_ctx::inputs / outputs) and what a processor context
         * copies for a slot. A State slot has no buffer: its descriptor is the processor
         * runner's to bind over the pair's port ahead of every inference.
         *
         * @param inputs What the validator derived per input tensor: the spec's extents and
         * dtype (capi::DerivedSpec::m_dims, m_dtype), a Streamed slot's Time extent at the largest
         * window a call runs (SessionElement::prepare; shape_chunk narrows a chunk to its own)
         * @param outputs The same per output tensor
         * @param input_state Per input tensor: whether it is a State slot
         * @param output_state Per output tensor: whether it is a State slot
         * @param storage Where the block lives (host_chunk_storage() in this pre-release)
         * @param alignment The boundary every slot's buffer starts on, in bytes, a power of two
         * (the largest any of the session's plans' engines needs, buffer_alignment)
         * @throws StatusError ANIRA_ERROR_CONFIG when the block (each buffer's bytes and their
         * padded sum, every product and sum checked) does not fit the address space, naming the
         * slot; std::bad_alloc when it fits and cannot be allocated
         */
        ThreadSafeStruct(const std::vector<capi::DerivedSpec>& inputs,
                         const std::vector<capi::DerivedSpec>& outputs,
                         const std::vector<bool>& input_state,
                         const std::vector<bool>& output_state,
                         ChunkStorage& storage,
                         size_t alignment);
        ~ThreadSafeStruct() = default;
        // The descriptors name the block: one struct, one place.
        ThreadSafeStruct(const ThreadSafeStruct&) = delete;
        ThreadSafeStruct& operator=(const ThreadSafeStruct&) = delete;
        ThreadSafeStruct(ThreadSafeStruct&&) = delete;
        ThreadSafeStruct& operator=(ThreadSafeStruct&&) = delete;

        /// Zeroes the buffers of the chunk's inputs, State slots excepted (they have none).
        void zero_inputs() noexcept;
        /// Zeroes the buffers of the chunk's outputs: what a chunk that completes as zeros
        /// delivers. A State slot has no buffer; its pair keeps its own value.
        void zero_outputs() noexcept;

        /// The boundary every slot's buffer of this chunk starts on, in bytes.
        size_t alignment() const noexcept { return m_block.alignment(); }

        /// A slot's buffer in the chunk's storage: empty for a State slot, and for a slot an
        /// Async session gives no storage (scheduler::JobSlot::has_storage).
        std::span<std::byte> input_storage(size_t slot) const noexcept {
            return slot < m_input_bytes.size() ? m_input_bytes[slot] : std::span<std::byte>{};
        }
        std::span<std::byte> output_storage(size_t slot) const noexcept {
            return slot < m_output_bytes.size() ? m_output_bytes[slot] : std::span<std::byte>{};
        }

        /// Takes the chunk's plan slot off the chunk (m_slot is NULL afterwards): the caller
        /// holds the chunk, uses the slot for the rest of the chunk's worker side and gives the
        /// chunk's count back (PlanSlot::release_chunk) when it is done with the slot. NULL
        /// when the slot was taken before, or never stamped.
        PlanSlot* take_slot() noexcept;
        /// Ends the chunk's count on its plan slot, for a chunk that no inference thread runs
        /// (dropped before or at its push, discarded from its ring by a reset, completed as zeros
        /// by a release's or a prepare's quiesce): the slot is taken off the chunk and the count
        /// given back at once. Nothing for a chunk
        /// whose slot was taken before. The caller holds the chunk.
        void leave_slot() noexcept;

        std::atomic<bool> m_free{true};  ///< Atomic flag indicating if this structure is available
                                         ///< for use
        // Whether the chunk's inference is done, and whether a waiter sleeps for it (see
        // CompletionWord): the completer sets DONE (CompletionWord::complete) exactly once per
        // chunk, after its outputs; a wait reads it through Core::wait_for_chunk, every other
        // path reads it alone (CompletionWord::done); the driver thread clears it when it frees
        // the struct.
        CompletionWord m_completion;

        unsigned long m_time_stamp;  ///< Timestamp for latency tracking and debugging. Written
                                     ///< only on the session's driver thread — keep it
                                     ///< that way; it is a plain field.
        // Session generation this struct was dispatched under (stamped in
        // Core::pre_process). A wait-free reset bumps SessionElement::m_generation;
        // a dispatch whose stamp no longer matches is "stale" — its result is discarded
        // and the struct reclaimed. Written on the audio thread at dispatch, read on the
        // worker thread and audio thread; a dispatch's stamp is stable for its lifetime,
        // so a plain value (not atomic) is sufficient. 64-bit so the counter cannot
        // wrap within any realistic session lifetime (unsigned long is 32-bit on
        // LLP64/Windows).
        uint64_t m_dispatch_generation{0};
        // The state epoch this chunk was formed under (stamped in Core::pre_process beside
        // the dispatch generation, from SessionElement::m_state_epoch): the driver thread
        // opens a new one when it forms the first chunk on another variant than the chunk
        // before it under ANIRA_VARIANT_STATE_FRESH. The declared state's binding and the
        // plan's engine reset compare it as they compare the generation: a chunk of a new
        // epoch starts its plan's state over ahead of its inference. Unlike the generation
        // it makes no chunk stale: what is in flight across a variant switch is delivered.
        // Plain field, synced by the ring's push and pop like the stamps above.
        uint64_t m_state_epoch{0};
        // When the driver thread will collect this chunk, counted from the start of the call
        // that formed it (ChunkDeadline, D15): stamped in Core::pre_process ahead of the chunk's
        // dispatch for a chunk the inference threads may run, under worker execution by the
        // rule of HardStream::m_deadline_rule, under hybrid execution the call's own share, which
        // its offered chunks carry; 0 for an inline chunk, which its call runs, and for a warm-up
        // pass's. The run list adds the call's start (ChunkRef::m_deadline_ns). Plain field: a
        // worker's or a stateful session's job owns its struct until DONE, so the ring's push and
        // pop sync it like the stamps above; a hybrid chunk's only after a successful claim
        // (CompletionWord::claim_for_pool), since the driver thread may form another chunk in the
        // struct while an offer is still on its ring: the offer carries the deadline itself
        // (ChunkRef::m_deadline_ns).
        std::chrono::nanoseconds m_deadline_after_call{0};
        // The plan this chunk runs on: the dense index into SessionElement::m_plans,
        // stamped in Core::pre_process from SessionElement::m_current_plan with one load
        // (SessionElement::stamp_plan, which stamps the plan's slot and its copies below with
        // it). The hooks, the engine call and post_process all use what was stamped and never
        // read the session's atomic or its table again, so a plan switch that lands while the
        // chunk waits on its ring or is in flight cannot split it across two plans (or run two
        // engines, or none, for it). The index and not the backend: two plans may run on one
        // backend (two variants of a model, two providers of an engine), and only the index tells
        // them apart. Plain field: written on the driver thread at dispatch, stable for the
        // dispatch's lifetime, synced by the ring's push and pop like the two stamps above.
        uint32_t m_plan{0};
        // The slot of that plan, for the worker side alone: the chunk counts on it from the
        // stamp (PlanSlot::active_chunks) until whoever finishes the chunk's worker side took
        // the pointer off the chunk (take_slot, leave_slot) and gave the count back. NULL from
        // then on, and for a chunk never stamped: the driver thread's steps behind the
        // inference (post_process, the collection, the miss path) have the copies below and
        // never a slot, which nothing keeps alive for them. Plain field: written by the thread
        // that holds the chunk (the stamp; the taker, ahead of the chunk's done signal or of
        // its return to the free pool), synced by the ring's push and pop like the stamps above.
        PlanSlot* m_slot = nullptr;
        // What the chunk's plan reports, copied off its slot at the stamp: the variant and the
        // backend every phase's processor context names (PlanSlot::m_variant, m_engine,
        // m_provider and the two ids, the session's own strings, see SessionElement::intern_id)
        // and whether the plan's engine keeps its own aliasing of a declared State pair
        // (PlanSlot::m_state_alias). The processor runner reads these and nothing of the slot,
        // so the chunk's phases on the driver thread need no slot; the state epoch of the
        // stream compares the variant too (SessionElement::stamp_state_epoch). Variant 0, no
        // engine and no provider for an index the table did not have. Plain fields, written
        // with m_plan.
        uint32_t m_variant = 0;
        anira_engine m_engine = ANIRA_ENGINE_NONE;
        anira_provider m_provider = ANIRA_PROVIDER_NONE;
        const char* m_engine_id = nullptr;
        const char* m_provider_id = nullptr;
        bool m_state_alias = false;
        // Whether no call can deliver the chunk's samples any more: a call missed the block they
        // stand for, and the stream's catch-up discards each of them as it arrives
        // (InferenceManager::mark_undeliverable, on the driver thread, for the sessions it names).
        // An inference thread that takes the chunk after the store passes it over: zeros, unrun,
        // nothing recorded beyond the miss (InferenceThread::run_taken); one that took it before
        // runs it, and the catch-up discards its result as before.
        // Core::pre_process clears it ahead of the chunk's push, which carries the clear to the
        // thread that pops the chunk.
        std::atomic<bool> m_undeliverable{false};
        // Whether the chunk completed as zeros: dropped (SessionElement::complete_with_zeros:
        // a full ring, a failed pre_process, a stale or wrapped chunk), passed over (its block
        // already missed, m_undeliverable) or failed on the
        // inference thread (a throw, a failed before_inference or after_inference), its output
        // buffers zeroed. Core::pre_process resets it. The processor runner reads it in
        // post_process: such a chunk does not overwrite the handler's Static output store.
        // Plain field, synced by the ring's push and pop like the stamps above (written before the
        // done signal, read after it).
        bool m_completed_as_zeros{false};
        // Whether the chunk's inference is timed: set by a warm-up pass for its chunk
        // (Core::warm_up_inference), cleared by Core::pre_process for a stream's. Only a timed
        // chunk reads the clock (Core::run_inference, the processor runner's two inference
        // hooks) and writes the three times below; a stream's chunk reads none and leaves them
        // as they were, since nothing reads a stream chunk's times. Plain field, synced by the
        // ring's push and pop like the stamps above.
        bool m_timed{false};
        // The hops dropped while this chunk was the youngest one not yet collected: no slot
        // was free for them (HardStream::owe_fills). Their fill follows this chunk's
        // output into the receive rings, ahead of every later chunk. Driver thread only (set
        // by the submission, moved out by Core::post_process); Core::pre_process resets it.
        size_t m_fills_after{0};
        // How long the thread that ran this chunk's inference spent on it, in nanoseconds of
        // steady_clock: from its before_inference to its after_inference (the declared state's
        // feed and capture, the processor's hooks and the engine call; the wait for an instance
        // lies before it). Written for a timed chunk alone, by the thread that runs it, before the
        // done signal, read after it (the warm-up pass of a prepare reads it); 0 until the
        // chunk's first timed inference ran.
        int64_t m_inference_ns{0};
        // How long the processor's own before_inference and after_inference took inside that
        // inference, in nanoseconds of steady_clock: the processor's call, between two readings
        // the processor runner takes around it (capi::ProcessorRunner; for a hook that failed,
        // anira's record of the failure lies between them as well), so the declared state's
        // feed and capture and the engine call are outside. Written for a timed chunk alone. A
        // hook the processor does not fill is never timed, no clock is read for it and its field
        // stays 0; a filled hook faster than one step of the clock reads 0 too. Written before
        // the done signal and read after it, like m_inference_ns. An inference that fails ahead
        // of its after_inference leaves that field as an earlier one of the chunk wrote it: the
        // warm-up pass, the one reader, zeroes both ahead of every inference it submits and
        // gives up on one that failed (Core::warm_up_inference).
        int64_t m_before_inference_ns{0};
        int64_t m_after_inference_ns{0};
        // The struct's position in SessionElement::m_struct_pool: the chunk's entry
        // (anira_engine_ctx::entry, anira_processor_ctx::entry), set by prepare with the pool.
        uint32_t m_entry{0};
        // The chunk's continuity (D32; anira_engine_ctx::sequence, ANIRA_ENGINE_CALL_DISCONTINUITY,
        // anira_processor_continuity): its index in its stream (a Hard session's chunks since its
        // prepare or reset; an Async job's window in its stream) and whether a break comes ahead
        // of it. Plain fields of the thread that forms the chunk (the driver thread; an Async
        // window's runner), read by its engine call and its processor's phases, which follow on
        // the same thread or behind the push that hands the chunk over.
        uint32_t m_sequence{0};
        bool m_discontinuity{false};
        // The ticket of the job the chunk runs (anira_engine_ctx::ticket,
        // anira_processor_ctx::ticket): an Async job's, set by its run (scheduler::JobTable);
        // ANIRA_TICKET_INVALID for a Hard stream's chunk. Plain field of the thread that holds
        // the chunk.
        anira_ticket m_ticket{ANIRA_TICKET_INVALID};
        // The anchor hop the chunk runs (D22): the anchor elements its inference advances the
        // stream by, a legal anchor hop (capi::CallAnchorHops); every Streamed slot's hop and
        // window in the chunk follow from it (SessionElement::input_hop_at, shape_chunk). Set where
        // the chunk is formed (Core::pre_process, on the driver thread) or timed (Core::
        // warm_up_inference, at the window length its pass measures) by
        // SessionElement::shape_chunk. Plain field of the thread that holds the chunk where it
        // forms or times it (the driver thread, a prepare's control thread), read there and in the
        // collection and post_process of the driver thread: no inference thread reads it. What it
        // shapes, the descriptors' Time extents, reaches an inference thread with the chunk by the
        // ring's push and pop, like the stamps above.
        int64_t m_anchor_hop{0};
        // One descriptor per slot of either side over the chunk's storage (built by the
        // constructor; a State slot's bound by the processor runner per inference): the engine
        // call's anira_engine_ctx names these arrays, a processor context copies one for a
        // slot. Written by the thread that holds the struct, synced by the ring's push and pop like
        // the fields above.
        std::vector<anira_tensor> m_input_tensors;
        std::vector<anira_tensor> m_output_tensors;
        // An Async chunk's views of the window it runs (#346): one per slot of either side, sized
        // at the session's prepare (empty for a session without a job table), filled by the job's
        // run (scheduler::JobTable::run) ahead of the phases that read them. Fields of the thread
        // that holds the chunk.
        std::vector<scheduler::JobView> m_input_views;
        std::vector<scheduler::JobView> m_output_views;
        // The window of a job of several windows the chunk runs, as its pick claimed it: the
        // ticket << 32 | the window, k_no_job_window while none. Stored by the pick ahead of its
        // claim and cleared by the run behind the window's end, so that anira_handler_ticket_info
        // reads every window claimed and not ended in some chunk of the pool (the done prefix).
        static constexpr uint64_t k_no_job_window = UINT64_MAX;
        std::atomic<uint64_t> m_job_window{k_no_job_window};

    private:
        /// The one block of the chunk's buffers, from its storage, on the chunk's alignment.
        ChunkBlock m_block;
        /// Per slot of either side, its buffer in m_block; empty for a State slot.
        std::vector<std::span<std::byte>> m_input_bytes;
        std::vector<std::span<std::byte>> m_output_bytes;
    };

    /**
     * @brief Shapes a chunk for the anchor hop it runs (D22)
     *
     * Sets the chunk's anchor hop (ThreadSafeStruct::m_anchor_hop) and, where the calls of the
     * session vary in length (the Hard stream's capi::CallAnchorHops::varies), the Time extent of
     * every Streamed slot's descriptor to that slot's window there (capi::window_at_anchor_hop):
     * the chunk's buffers, built at the largest window a call runs, carry a packed prefix of
     * that window, channel c's at c times it, which the processor's phases and the engine call
     * read through the descriptor. Where they do not vary the descriptors keep the extents they
     * were built with. The caller holds the chunk. No allocation, no lock: the driver thread's.
     *
     * @param chunk The chunk, the caller's
     * @param anchor_hop A legal anchor hop at or below the largest a call runs
     */
    void shape_chunk(ThreadSafeStruct& chunk, int64_t anchor_hop) const noexcept ANIRA_NONBLOCKING;

    /// The session's chunks, built by prepare: m_num_structs of them (the Hard stream's count,
    /// twice its steady-state bound; else one per instance, see prepare), each a chunk's storage
    /// and descriptors, free or held by one chunk from its submission to its collection. An index
    /// into it is the chunk's entry (ThreadSafeStruct::m_entry). What the session's ring on the
    /// run list carries is that entry, so the ring never holds more chunks than this pool has
    /// structs.
    std::vector<std::shared_ptr<ThreadSafeStruct>> m_struct_pool;

    /// No chunk carries this dispatch stamp: what a plan's m_engine_generation holds after
    /// prepare, so that the plan's first inference of the session is its first of a new stream.
    static constexpr uint64_t k_no_generation = UINT64_MAX;

    /**
     * @brief One plan of the table: the adapter the plan runs on and what a chunk stamped
     * with the plan reports.
     *
     * An object of its own, at one address for its life: the table holds it by pointer, and so
     * does every chunk stamped with the plan (ThreadSafeStruct::m_slot) until its worker side is
     * finished. Neither copied nor moved.
     */
    struct PlanSlot {
        /// The loaded model the plan runs on (never null in a registered session): shared with
        /// the core's pool and with every other session on the same model, stateful sessions
        /// included, or this session's own (a 2.x custom backend, the roundtrip).
        std::shared_ptr<engine::Loaded> m_loaded;
        /// This session's handle over the loaded model, what the inference thread runs: made
        /// by Core::create_session for a built-in engine's and a 2.x plan, by the C handler's
        /// prepare (with the shared prepare record) for a registered engine's plan, and given
        /// back by Core::release_session after the session's in-flight inferences drained,
        /// before the loaded model is released. Declared after m_loaded, so it dies first.
        std::unique_ptr<engine::Prepared> m_prepared;
        /// A registered engine's plan: its Prepared is the C handler's to make, with the
        /// record of its prepare; null until then.
        bool m_registered = false;

        /// The loaded model whose shared instance a chunk of this plan claims before an inference
        /// thread takes it (the plan's handle claims one: engine::Prepared::claims_instance()),
        /// or null: a plan that runs on its own executor alone, or one not prepared yet.
        engine::Loaded* shared_model() const noexcept;

        // Defined in SessionElement.cpp, where the two engine-room types are complete: a
        // unique_ptr over a forward-declared type needs its deleter there, not here.
        PlanSlot();
        ~PlanSlot();
        PlanSlot(const PlanSlot&) = delete;
        PlanSlot& operator=(const PlanSlot&) = delete;
        PlanSlot(PlanSlot&&) = delete;
        PlanSlot& operator=(PlanSlot&&) = delete;
        /// The variant the plan runs: its index in the inference stage's list
        /// (anira_plan_info.variant), what a processor context reports for the chunk
        /// (anira_processor_ctx.variant; a chunk copies it at its stamp).
        uint32_t m_variant = 0;
        /// The backend a processor context reports for the chunk: a built-in engine, or
        /// ANIRA_ENGINE_CUSTOM with m_engine_id for a custom one, on a provider of the enum, or
        /// ANIRA_PROVIDER_CUSTOM with m_provider_id for a custom one. The two ids are the
        /// session's own strings (SessionElement::intern_id), NULL for a built-in engine and a
        /// provider of the enum: a chunk copies the pointers at its stamp, and they stay valid
        /// for the session's life whatever happens to the slot.
        anira_engine m_engine = ANIRA_ENGINE_NONE;
        anira_provider m_provider = ANIRA_PROVIDER_CPU;
        const char* m_engine_id = nullptr;
        const char* m_provider_id = nullptr;
        /// The plan's engine keeps its own aliasing of a declared State pair
        /// (ANIRA_ENGINE_FLAG_STATE_ALIAS in its flags): the processor runner binds one stable
        /// buffer as both halves of every pair for a chunk of this plan and never flips it.
        bool m_state_alias = false;
        /// The plan's engine promises real-time safety (ANIRA_ENGINE_FLAG_REALTIME_SAFE in its
        /// loaded model's flags, engine::Loaded::flags): its reset and process allocate, lock and
        /// block on nothing. A call on the session's own executor of an engine without the
        /// promise (a forced inline handler's, which its prepare warns about) runs outside
        /// RealtimeSanitizer's scope (the exemption Core::call_engine opens). Set by
        /// Core::create_session.
        bool m_realtime_safe = false;
        /// An Async session's plan (scheduler::JobTable), per slot of either side: whether the
        /// plan's engine binds the slot's memory in place (its edge ANIRA_EDGE_ZERO_COPY, moved by
        /// nobody), the plan's half of D10's rule under which a job's conforming tensor is bound
        /// in place; and the boundary its engine needs a bound buffer on
        /// (engine::Loaded::buffer_alignment). Set by the C handler's Async prepare before the
        /// session is on the run list, read by a submit through the plan table.
        std::vector<uint8_t> m_in_place_inputs;
        std::vector<uint8_t> m_in_place_outputs;
        size_t m_buffer_alignment = 0;
        /// An Async session's plan under a contract deadline (D17, #355): its figure, one window's
        /// inference as the prepare's warm-up pass measured it (or the model's figure an earlier
        /// prepare measured), which a submit copies into its job for admission
        /// (scheduler::JobRecord::m_figure_ms); negative for none (no contract deadline, a dynamic
        /// plan). Set by the C handler's Async prepare before the handler takes jobs, read by a
        /// submit through the plan table.
        double m_figure_ms = -1.0;
        /**
         * @brief The dispatch stamp this plan's engine last ran under: the plan's reset boundary
         *
         * A stateful session only, whose inferences run one at a time and in order (the
         * run list's hold, or the driver thread of an inline session): Core::run_inference
         * compares the chunk's dispatch stamp
         * with it, and a difference is this plan's first inference of a new stream (after
         * prepare, after a reset), so the plan's adapter resets its engine's own state right
         * before that inference's process and the stamp is adopted. Per plan, since every plan
         * runs its own executor: after a reset each plan is reset at its own first inference
         * of the new stream, whichever plan ran first, and a plan switch alone is no boundary.
         * Read and written by the one thread that runs the session's inferences: an inference
         * thread while it holds the session on the run list, the driver thread inside its call
         * under inline execution, prepare's thread in a warm-up pass of such a session; set to
         * k_no_generation by prepare, at quiescence. A shared (pooled) adapter
         * is never reset: only a stateful session gets here.
         */
        uint64_t m_engine_generation = k_no_generation;
        /// The state epoch this plan's engine last ran under, beside m_engine_generation and
        /// compared with it (ThreadSafeStruct::m_state_epoch): the plan's first inference of a
        /// new state epoch, behind a switch to another variant under
        /// ANIRA_VARIANT_STATE_FRESH, resets its engine too. Read and written like the
        /// generation; 0 after prepare.
        uint64_t m_engine_state_epoch = 0;

        /**
         * @brief Who still needs the slot: the chunks stamped with the plan whose worker side
         * is not finished
         *
         * A chunk counts from its stamp (SessionElement::stamp_plan) until nothing on the
         * worker side touches it or the slot any more: an inference thread finished its job
         * (run, failed or skipped as stale; after the thread gave its instance back), or the
         * chunk was dropped, discarded or completed as zeros without one
         * (ThreadSafeStruct::leave_slot). While it waits on its session's ring of the run list,
         * it counts. A ring's entry names the slot's model too, read by the inference threads'
         * picks: a slot taken out of the table is freed behind Core::wait_until_unused, which
         * waits for this count and then for the picks (scheduler::RunList::synchronize). The
         * count does not wait for the
         * driver thread: a chunk whose inference finished and that nobody collected does not
         * count. Zero therefore means that no inference thread reads the slot and none will
         * unless a new chunk is stamped with it.
         */
        uint32_t active_chunks() const noexcept {
            return m_active_chunks.load(std::memory_order::seq_cst);
        }
        /// Counts one in: the stamp, and an inference thread's own hold around a wait-list
        /// push. Sequentially consistent, like the session's count of its jobs.
        void retain_chunk() noexcept { m_active_chunks.fetch_add(1, std::memory_order::seq_cst); }
        /// Counts one out: the caller is done with the slot and does not touch it again.
        void release_chunk() noexcept { m_active_chunks.fetch_sub(1, std::memory_order::release); }

    private:
        static_assert(std::atomic<uint32_t>::is_always_lock_free,
                      "the stamp of a chunk on the driver thread requires a lock-free count");
        std::atomic<uint32_t> m_active_chunks{0};
    };

    /**
     * @brief The plans of the session, the control side: dense plan index -> the plan's slot.
     *
     * The list that OWNS the slots. Built by Core::create_session from the requests the C
     * handler gives it (engine::PlanRequest): exactly its plans, each an object of its own.
     * An index is a plan's for the session's life: a plan that is taken out leaves its entry
     * in place, empty (Core::take_plan_slot), and a plan that is added gets the next index
     * (Core::add_plan_slot). Never empty in a registered session.
     *
     * Read and changed on control threads only, never on a real-time path: by the control
     * thread of the session's handler (prepare, the warm-up's stamp, the report), and by the
     * core under its lifecycle lock, where the release of ANOTHER session walks the lists of
     * all registered sessions (which loaded model is still held). So the list changes under
     * the lifecycle lock alone (Core::create_session, add_plan_slot, take_plan_slot), and the
     * handler's control thread, the only one that changes it, reads it without the lock. The
     * driver thread never reads it: it stamps from the published table (m_plan_table).
     */
    std::vector<std::shared_ptr<PlanSlot>> m_plans;

    /**
     * @brief The plan table as the driver thread reads it: one published version
     *
     * Dense plan index -> the plan's slot, NULL at an index whose plan was taken out. The
     * pointers do not own: the slots are m_plans' (or, for a slot just taken out, its
     * remover's). A version is immutable once published, and it is destroyed later than it is
     * retired (by a later publication), so its destructor must not, and does not, look at a
     * slot.
     */
    struct PlanTable {
        std::vector<PlanSlot*> m_slots;
    };

    /// The stamp of a chunk whose count on `slot` its caller already holds (an Async job's,
    /// taken at its submit): the plan's index and what the slot reports, as stamp_slot() copies
    /// them, no count. The caller holds the chunk.
    static void stamp_counted_slot(ThreadSafeStruct& chunk,
                                   uint32_t plan,
                                   PlanSlot* slot) noexcept ANIRA_NONBLOCKING;

    /// A read lease on the published plan table: the version of the claim, for the lease's
    /// life (RcuReaderSlot::Lease).
    using PlanLease = RcuReaderSlot<PlanTable>::Lease;

    /**
     * @brief Claims the read lease on the published plan table
     *
     * What every entry of the driver thread holds for the whole call (the six Hard entries,
     * their _wait twins, the ring state, reset) and stamps its chunks from: the table's one
     * reader slot, claimed by compare-and-swap, so the driver thread need not always be the
     * same thread. One slot, because the driver thread's entries never overlap on one
     * session: a claim that finds the slot held has met a second driver thread. No
     * allocation, no lock.
     *
     * @return The lease, or nothing while another entry holds the slot
     * (ANIRA_ERROR_CONCURRENT_CALL; with one driver thread it does not happen)
     */
    std::optional<PlanLease> claim_plans() const noexcept ANIRA_NONBLOCKING {
        return m_plan_reader.claim();
    }

    /**
     * @brief Publishes m_plans as the table the driver thread stamps from
     *
     * One raw pointer per entry of the list, NULL for an empty one. Control thread (the
     * handler's, which alone changes the list); allocates and takes the table's writer lock.
     * A lease claimed from now on sees this version; one that is out keeps its own. When it
     * throws (std::bad_alloc) nothing was published. stage_plans() and commit_plans() in one
     * call.
     */
    void publish_plans();

    /// A plan table that is built and not yet published: what stage_plans() makes and
    /// commit_plans() publishes (thl::RCU::Staged). Dropped without a commit, it frees its
    /// table and the session is as it was.
    using StagedPlanTable = thl::RCU<PlanTable>::Staged;

    /**
     * @brief The first half of publish_plans(), for a list the caller is about to change
     *
     * Builds the table m_plans will be published as once the caller has appended `added` to
     * the list, in this order (Core::add_plan_slot), and emptied the entries `removed`
     * (Core::take_plan_slot), and makes the room the publication needs. Everything of the
     * publication that can fail happens here: when it throws (std::bad_alloc) nothing was
     * published and nothing changed. For a control entry that changes the list and what it
     * publishes beside the playing stream, and must have everything that can fail behind it
     * before the first change is visible (anira_handler_add_variant,
     * anira_handler_remove_variant).
     *
     * Control thread (the handler's). Between this call and commit_plans() of its result
     * nothing else publishes the table (thl::RCU::commit's rule: no publish_plans(), no
     * second commit); the handler's control lock keeps that.
     *
     * @param added The slots the caller appends before it commits, in the order it appends them
     * @param removed The indices of the list whose entries the caller empties before it commits
     * @return The table, to be given to commit_plans()
     */
    StagedPlanTable stage_plans(std::span<const std::shared_ptr<PlanSlot>> added = {},
                                std::span<const uint32_t> removed = {});

    /**
     * @brief The second half of publish_plans(): publishes a table stage_plans() built
     *
     * The list has been changed as stage_plans() was told (asserted): the table is m_plans,
     * entry for entry. Allocates nothing and cannot fail. Control thread; takes the table's
     * writer lock. A lease claimed from now on sees this version.
     */
    void commit_plans(StagedPlanTable&& table) noexcept;

    /**
     * @brief Waits until no read lease claimed before the last publish_plans() is still out
     *
     * When it returns, every entry of the driver thread that could stamp a chunk from an
     * older version has returned: a slot the newest version no longer names is never stamped
     * again. It frees nothing. The slot is its remover's to free, once nothing counts on it
     * any more (PlanSlot::active_chunks, Core::wait_until_unused). Control thread; blocks for
     * as long as such an entry runs (a _wait twin for its timeout).
     */
    void synchronize_plans() ANIRA_BLOCKING;

    /**
     * @brief The selected plan: the one the next submitted chunk is stamped with.
     *
     * The whole runtime selection is this one atomic (select_plan stores it, a chunk takes
     * it with one load in Core::pre_process), so concurrent callers have no pair to tear.
     * 0 when Core::create_session returns; the C handler selects its initial plan before the
     * first prepare. The atomic itself is the C handler's (anira_handler::m_selected_plan,
     * which outlives the session as its latch does), so the handler's getter reads the
     * selection without reaching into the session; a 2.x session refers to its own,
     * m_current_plan_own. A value may name an index the table a chunk is stamped from does not
     * have, or one whose plan was taken out: stamp_selected_plan says what the chunk runs then.
     */
    std::atomic<uint32_t> m_current_plan_own{0};
    std::atomic<uint32_t>& m_current_plan;

    /// Selects a plan: one relaxed store. False, and nothing stored, for an index the
    /// published table does not have (its count is an atomic the publication stores: the
    /// check reads no container, from whatever thread it runs).
    bool select_plan(uint32_t plan) noexcept;

    /// Selects `plan` if `expected` is still the selected plan: one compare-and-swap of the
    /// selection. False, nothing stored and `expected` the plan selected now, when another
    /// caller moved it meanwhile (or spuriously: the caller loops), so a selection computed
    /// from the selected plan (one axis of it kept, the other moved) is never stored over a
    /// newer one. `plan` is in range (the caller resolved it in the table).
    bool select_plan_if(uint32_t& expected, uint32_t plan) noexcept ANIRA_NONBLOCKING;

    /// No chunk has been formed since prepare: what m_last_variant holds then, so that the
    /// stream's first chunk is no variant switch.
    static constexpr uint32_t k_no_variant = UINT32_MAX;

    /**
     * @brief The state epoch of the stream: the variant switches that start the state over.
     *
     * Core::pre_process stamps every chunk with it (ThreadSafeStruct::m_state_epoch) and
     * opens a new one (stamp_state_epoch) when the chunk's plan runs another variant than the
     * chunk formed before it, under ANIRA_VARIANT_STATE_FRESH (the Hard contract's
     * m_variant_state); under ANIRA_VARIANT_STATE_KEEP, and for a plan switch inside one
     * variant, it stays. The state binding of the processor runner and the engine reset of
     * the inference thread compare the chunk's stamp with the one they last ran under.
     * Driver thread only, like m_last_variant; both start over at prepare.
     */
    uint64_t m_state_epoch = 0;
    uint32_t m_last_variant = k_no_variant;  ///< The variant of the chunk formed last

    /// The state epoch of a chunk formed on a plan of `variant` (the stamped chunk's copy,
    /// ThreadSafeStruct::m_variant), which becomes the chunk formed last: the current epoch, or
    /// a new one when the variant differs from the last chunk's under
    /// ANIRA_VARIANT_STATE_FRESH. Driver thread only; no allocation, no lock.
    uint64_t stamp_state_epoch(uint32_t variant) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Stamps a chunk of the stream with the selected plan, out of a published table
     *
     * Where a chunk of the stream gets its plan (Core::pre_process, on the driver thread),
     * and the one read of the plan table on a real-time path: `table` is the version of the
     * read lease the running entry holds, one for the whole call, so every chunk the call
     * forms is stamped from the same table. The chunk gets the index, the plan's slot, on which
     * it counts from here (PlanSlot::active_chunks), and the slot's variant, backend and
     * aliasing as copies (ThreadSafeStruct::m_variant and the fields beside it).
     *
     * The selection is loaded once. When `table` has no plan under it, the chunk runs the plan
     * of the chunk formed before it (m_applied_plan; the first plan the table has when that one
     * is gone too):
     * - an index beyond the table (a plan selected in a table published after the lease was
     *   claimed) changes nothing else: the selection stands, and the next call stamps it;
     * - an index whose plan was taken out moves the selection back to the plan the chunk runs
     *   (a compare-and-swap, so a selection made meanwhile stands) and records
     *   ANIRA_ERROR_NOT_FOUND in the session's latch, logged once.
     * A table without any plan, which a registered session never has, leaves the chunk
     * without a slot: its inference fails (ANIRA_ERROR_INTERNAL).
     *
     * Wait-free, no allocation, no lock. The caller holds the chunk (it took it from the free
     * pool).
     */
    void stamp_selected_plan(ThreadSafeStruct& chunk,
                             const PlanTable& table) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief Stamps a chunk with one plan of the session's own list (m_plans)
     *
     * The stamp of a chunk that is no part of the stream: a warm-up inference of plan `plan`,
     * on the control thread of the session's handler (Core::warm_up_inference), which reads
     * the list and not the published table. The selection and m_applied_plan are not touched.
     * An index the list does not have, or an empty entry, leaves the chunk without a slot.
     */
    void stamp_plan(ThreadSafeStruct& chunk, uint32_t plan) noexcept;

    /// The plan of the chunk of the stream formed last: what a chunk runs when the published
    /// table has no plan under the selection (stamp_selected_plan). The selected plan at
    /// prepare. Driver thread only, like the state epoch above.
    uint32_t m_applied_plan = 0;

    /// The boundary every chunk's buffers start on, in bytes: what prepare built the struct
    /// pool with, the largest any plan of m_plans asked for then
    /// (engine::Loaded::buffer_alignment). A plan added behind the prepare whose engine asks
    /// for more cannot bind the chunks in place. 0 before the first prepare.
    size_t m_chunk_alignment = 0;

    /**
     * @brief The session's own copy of an id string a plan names, for the session's life
     *
     * A custom engine's id or a custom provider's name of a plan request, kept once per
     * distinct string in a store the session owns and never shrinks: the pointer a plan slot
     * holds and a chunk copies (PlanSlot::m_engine_id, ThreadSafeStruct::m_engine_id), valid
     * until the session dies whatever happens to the slot. Allocates: the table's builder
     * calls it, on a control thread, never a real-time path.
     *
     * @param id The string; empty for a built-in engine or a provider of the enum
     * @return The stored string, or NULL for an empty one
     */
    const char* intern_id(const std::string& id);

    /**
     * @brief intern_id() in two steps: id strings that are not the session's yet
     *
     * For a control entry that must have everything that can fail behind it before it changes
     * the session (anira_handler_add_variant's commit). stage() answers with the pointer the
     * session holds the string under once adopt_ids() ran: the session's own copy when it has
     * the string already, else the copy this object makes, in a node that adopt_ids() moves
     * into the session's store, where it stays at its address. stage() allocates and may
     * throw; adopt_ids() does neither. Dropped without adopt_ids(), the object frees its
     * strings and the session is as it was (a pointer stage() gave for a new string is then
     * dangling). Control thread; nothing else interns in the session between the two calls
     * (the handler's control lock).
     */
    class StagedIds {
    public:
        /**
         * @param session The session the string is for
         * @param id The string; NULL or empty for a built-in engine or a provider of the enum
         * @return The string as the session holds it after adopt_ids(), or NULL for none
         */
        const char* stage(const SessionElement& session, const char* id);

    private:
        friend class SessionElement;
        std::set<std::string> m_ids;  ///< the strings the session lacks: node-based, as its store
    };

    /// The second half: the staged strings join the session's store, node by node. Allocates
    /// nothing and cannot fail.
    void adopt_ids(StagedIds&& ids) noexcept;

    const int m_session_id;  ///< Unique identifier for this session (immutable)

    std::atomic<bool> m_initialized{false};  ///< Atomic flag indicating if the session is fully
                                             ///< initialized
    /// The session's chunks an inference thread took: counted by the pick inside its read
    /// section of the run list, before it pops the chunk's reference (scheduler::RunList::take),
    /// and given back last by the thread that ran it (InferenceThread::run_taken), nothing of the
    /// session touched behind the decrement. What Core::quiesce_session waits down to zero
    /// behind the session's removal from the list (whose grace period covers the picks that
    /// could still count), so that no taken chunk is invisible to it, however late its thread
    /// is; a session dies on the control thread that released it, never on an inference
    /// thread.
    const std::shared_ptr<std::atomic<int>> m_active_inferences =
        std::make_shared<std::atomic<int>>(0);

    // Monotonic generation counter, bumped by Core::reset_session() (audio
    // thread) and Core::prepare_session() (control thread, quiescent). Every
    // inference dispatched under an earlier generation is "stale": its output is
    // discarded and its struct reclaimed, without the caller ever waiting for the
    // worker. Workers read it to decide whether to skip a stale dispatch. seq_cst
    // on the write pairs with the worker's seq_cst read of it, as m_initialized's
    // does. 64-bit: wrap-around (ABA) is unreachable even at per-block reset rates.
    std::atomic<uint64_t> m_generation{0};

    /// The session on the run list (D15): its ring of chunk references and its hold, prepared
    /// with the session (Core::prepare_session) and read by the inference threads' picks
    /// (scheduler::RunList::take).
    scheduler::Actor m_actor;

    /// The session's priority on its run list (D15): the C handler's resolved scheduling value
    /// (anira_handler_get_scheduling), set by the handler before the session's prepare; AUTO's
    /// value for a Hard handler (capi::k_auto_hard_priority) for a session built without one (a
    /// 2.x session, a test's). Read by Core::prepare_session alone, which hands it to the actor.
    int32_t m_priority;

    /// The session's scheduling class (D15): ANIRA_THREAD_REALTIME (every Hard session, an Async
    /// REALTIME handler's) on the REALTIME run list, ANIRA_THREAD_NORMAL (an Async NORMAL
    /// handler's) on the NORMAL list. Set by Core::create_session before the lock that registers
    /// the session publishes it, and never again: the plain reads of push_job (any thread, an
    /// audio thread included), the inference threads, release_session and the reserve's Warning
    /// rely on that.
    uint32_t m_work_class = ANIRA_THREAD_REALTIME;
    /// A NORMAL session's nice value, its fair-share weight's (Actor::weight_of_nice): set by the
    /// handler before the session's prepare, read by Core::prepare_session.
    int32_t m_nice = 0;

    /// Whether the session's prepare ran its part on the inference threads (Core::prepare_session
    /// sets it under the lifecycle lock, before the groups' start re-reads the reserve's Warning,
    /// and nothing clears it: the release unregisters the session in the same critical section):
    /// the reserve's facts read an Async session from then on
    /// (Core::async_on_realtime_threads_locked). Under the lifecycle lock.
    bool m_prepared_on_threads = false;

    /** @brief Complete a task without running inference: zero its output tensors and signal
     * completion. Used when a chunk is dropped (its ring had no room, its session is being
     * released, a reset made it stale) or passed over (ThreadSafeStruct::m_undeliverable: its
     * block already missed), so the chunk still yields (silent) output at its correct stream
     * position and the struct is freed normally.
     * The chunk stops counting on its plan slot ahead of the signal
     * (ThreadSafeStruct::leave_slot), unless an inference thread's job took the slot off it
     * before (a session momentarily uninitialized, the last resort): that job gives the count
     * back at its end. Does not throw. */
    void complete_with_zeros(const std::shared_ptr<ThreadSafeStruct>& thread_safe_struct) noexcept;

    /**
     * @brief The struct a hybrid call's offer names, while it holds the offer's formation
     * unclaimed: what an inference thread may claim for the offer (scheduler::RunList::take)
     *
     * The struct at `entry` of the pool, when the session runs (m_initialized: its pool stays as
     * it is while the session is on the run list, since a prepare rebuilds the pool only after it
     * took the session out of the list) and its completion word is UNCLAIMED with the claim
     * sequence `sequence` (CompletionWord::unclaimed). Reads the word alone, nothing else of the
     * struct, which may be the driver thread's.
     *
     * @param entry The struct's index in the pool (ThreadSafeStruct::m_entry)
     * @param sequence The formation's claim sequence
     * @return The struct, or nullptr: the session does not run, or the struct holds no unclaimed
     * chunk of that formation (claimed already, collected, or formed anew)
     */
    ThreadSafeStruct* offer_chunk(uint32_t entry, uint32_t sequence) const noexcept;

    /// What an inference thread's claim of an offered chunk came to (claim_offer()).
    enum class OfferClaim : uint8_t {
        Lost,     ///< the chunk is claimed already, or its struct holds another formation
        Claimed,  ///< the chunk is the inference threads' to run on the offer's model
        Wrapped,  ///< claimed, but of a later formation on another plan: completed as zeros
    };

    /**
     * @brief An inference thread claims the chunk the offer at `entry` names, for the model
     * whose instance its pick claimed
     *
     * One compare-and-swap of the struct's completion word from the formation's UNCLAIMED word
     * (CompletionWord::claim_for_pool), whose acquire makes the formation's stamps the claimer's
     * to read. The claim names the formation by its 24-bit sequence alone, which wraps: a chunk
     * of a later formation whose plan's shared model is not `model` is not run on it. It is a
     * dropped hop (ANIRA_ERROR_CAPACITY on the handler's latch) and completes as zeros at its
     * stream position here, inside the pick, while `model` is still protected by the pick's read
     * section of the run list. Inference thread, inside a pick.
     *
     * @param entry The struct's index in the pool
     * @param sequence The formation's claim sequence the offer carries
     * @param model The model whose shared instance the pick claimed for the offer
     */
    OfferClaim claim_offer(uint32_t entry, uint32_t sequence, const engine::Loaded* model) noexcept;

    /// The C handler the session is made for (its playing session, or the session an add builds
    /// for its variant), nullptr for a session built without one (a test's): what a control
    /// entry of a handler compares the sessions of the calling thread's chunks with
    /// (ChunkMark::runs_chunk_of). Never dereferenced by the session.
    const anira_handler* const m_handler;
    capi::ProcessorRunner& m_processor;  ///< The handler's processor runner: the four phases of
                                         ///< every chunk, and the port vectors of the rings
    /// The model's own latency of every output, in samples of its stream: the largest over the
    /// handler's variants (VariantBounds::m_internal_latency), one entry per output tensor.
    const std::vector<size_t> m_internal_latency;
    const capi::Derived& m_derived;  ///< The form of the stream: what the validator derived
                                     ///< for the handler's variants under the contract
    /// The instance count (Core::create_session: 1 for a stateful session and for an inline one,
    /// k = 1 + the count the variants declare for a hybrid one, the driver thread's executor
    /// beside the shared slots, else the count the variants declare; ANIRA_INSTANCES_AUTO
    /// resolved and the declared count clamped to the pool): the count the session is sized for
    /// (LatencyCalculator's n under a Hard contract, the chunk pool's size without one).
    const uint32_t m_num_instances;

    RtLatch m_rt_own;  ///< The session's own real-time latch: what m_rt points at when the
                       ///< constructor received no latch (a 2.x session); nothing reads its
                       ///< word, but a failed inference records ENGINE into it all the same
    RtLatch* m_rt;     ///< The real-time latch the session's failures are recorded into (a
                       ///< failed inference records ANIRA_ERROR_ENGINE on the inference
                       ///< thread): the 3.x handler's own (anira_handler_rt_error reads it),
                       ///< else &m_rt_own. Set by the constructor and published by the
                       ///< lifecycle lock that registers the session; never null

    size_t m_num_structs = 0;  ///< Number of allocated thread-safe structures: the Hard stream's
                               ///< count (HardStream::prepare: twice the steady-state bound of
                               ///< LatencyCalculator::get_num_structs(), so that the inferences a
                               ///< wait-free reset() strands until their workers finish never
                               ///< starve the fresh schedule), else m_num_instances (for testing
                               ///< access)

    /// The model's own latency of an output, in samples of its stream (the spec's latency, the
    /// largest over the variants: m_internal_latency).
    size_t output_model_latency(size_t slot) const noexcept;

private:
    /// The id strings of intern_id(): node-based, so a stored string never moves.
    std::set<std::string> m_interned_ids;

    /// The published plan table: what publish_plans() replaces and a read lease holds a
    /// version of. Empty until Core::create_session publishes the list it built.
    thl::RCU<PlanTable> m_plan_table;
    /// The reader slot of m_plan_table, the driver thread's, added once, here, on the control
    /// thread that makes the session; claim_plans() hands out its lease. Declared behind the
    /// table it reads.
    RcuReaderSlot<PlanTable> m_plan_reader{m_plan_table};
    /// The entries of the table published last (its indices, the empty ones included): what
    /// select_plan checks an index against, from any thread. Stored by publish_plans().
    std::atomic<uint32_t> m_num_published_plans{0};
    /// The free chunks of an Async session's pool (claim_job_chunk()).
    std::atomic<uint32_t> m_free_job_chunks{0};

    /// The stamp itself: the index and, for a slot, the count and the copies of what the slot
    /// reports; no slot, variant 0 and no backend for NULL. The caller holds the chunk.
    static void stamp_slot(ThreadSafeStruct& chunk,
                           uint32_t plan,
                           PlanSlot* slot) noexcept ANIRA_NONBLOCKING;

    /// The session's Hard stream (HardStream): made by the constructor when it is given a Hard
    /// half, null for a session built without one. Owned here; the stream refers back to the
    /// session.
    std::unique_ptr<HardStream> m_hard_stream;
    /// The session's job table (install_jobs()), null for a session that is no Async one.
    /// Declared behind the plan table, whose reader slots for submits it holds.
    std::unique_ptr<scheduler::JobTable> m_jobs;

#if DOXYGEN
    // Since Doxygen does not find classes structures nested in std::shared_ptr
    ThreadSafeStruct* __doxygen_force_0;  ///< Placeholder for Doxygen documentation
#endif
};

}  // namespace anira

#endif  // ANIRA_SESSIONELEMENT_H