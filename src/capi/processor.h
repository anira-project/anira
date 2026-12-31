#ifndef ANIRA_CAPI_PROCESSOR_H
#define ANIRA_CAPI_PROCESSOR_H
/*
 * The processor behind anira/abi/processor.h: the refcounted carrier of the one
 * anira_processor_desc a pipeline holds and the processor runner a C-created handler's session
 * runs every chunk on. Private to src/capi (and the tests through the src/ include directory):
 * nothing here enters the ABI.
 *
 * The phases of one chunk, in the order they run, with the library's own steps between them:
 *
 *   host end -> [reset]            the first chunk of a new stream only (after prepare, after
 *                                   anira_handler_reset), on the thread of pre_process: the
 *                                   processor's own state starts over; the accessors answer the
 *                                   role alone
 *            -> [pre_process]      driver thread under Hard: the ring of a Streamed slot to
 *                                   the model tensor, chunking and conversion
 *            -> bind State pairs    inference thread, the library's: the model's State input
 *                                   over the pair's read buffer, its State output over the
 *                                   write buffer (zeroed first at a new stream)
 *            -> [before_inference]  inference thread
 *            -> EDGE up             the library's: host-end domain -> engine domain (nothing
 *                                   in this pre-release, both are host memory)
 *            -> engine
 *            -> EDGE down           the library's
 *            -> [after_inference]   inference thread
 *            -> promote State pairs, the library's: the two buffers flip, unless the chunk failed
 *            -> [post_process]      driver thread under Hard: the model tensor back to the
 *                                   host end
 *
 * A bracketed phase is the processor's when its descriptor slot is filled and anira's default body
 * when the slot is NULL (pre_process, post_process) or nothing (the two hooks). A Static input
 * is materialised ahead of pre_process and a Static output captured behind post_process, by
 * the library, whoever fills the phase.
 */
#include <anira/abi/export.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "../scheduler/SessionElement.h"
#include "../utils/RingBuffer.h"
#include "../utils/RtLatch.h"
#include "port.h"
#include "validate.h"

namespace anira::capi {

/// The one processor of a pipeline: the descriptor copied by anira_pipeline_add_processor, with the
/// strings it names owned here. The pipeline and every handler created from it share the
/// carrier (anira_handler_create copies the pipeline); release fires once, when the last of
/// them dies. The processor has no name: a pipeline holds one, so every record about it says "the
/// processor" and its consumer rows read k_processor_consumer.
class ProcessorCarrier {
public:
    /// What the plan report's anira_plan_ext rows name as the consumer of the kinds the processor
    /// declares.
    static constexpr const char* k_processor_consumer = "processor";

    /// `desc` is already the library's own record (copied within the caller's struct_size over
    /// ANIRA_PROCESSOR_DESC_INIT and checked).
    explicit ProcessorCarrier(const anira_processor_desc& desc);
    ~ProcessorCarrier();
    ProcessorCarrier(const ProcessorCarrier&) = delete;
    ProcessorCarrier& operator=(const ProcessorCarrier&) = delete;
    ProcessorCarrier(ProcessorCarrier&&) = delete;
    ProcessorCarrier& operator=(ProcessorCarrier&&) = delete;

    /// The descriptor; consumed_kinds points into this carrier.
    const anira_processor_desc& desc() const noexcept { return m_desc; }
    const std::vector<std::string>& consumed_kinds() const noexcept { return m_kinds; }

    /// The processor's init slot, once per registration (per carrier), with the facts of the core
    /// in effect: the first call runs init and remembers a success, every later call answers
    /// ANIRA_OK at once; a refused init is not remembered, so the next call runs it again.
    /// ANIRA_OK without an init slot. Serialised by a mutex of the carrier: two handlers of one
    /// pipeline may prepare from two threads.
    anira_status ensure_init(const anira_init_info& info) const;

private:
    anira_processor_desc m_desc;
    std::string m_id;  ///< the descriptor's id, copied (m_desc.id names it; NULL for none)
    std::vector<std::string> m_kinds;
    std::vector<const char*> m_kind_pointers;
    mutable std::mutex m_init_mutex;
    mutable bool m_initialised = false;
};

/// What a pipeline's processor means to the validator: which ring-moving phases it fills, and the
/// extension kinds it declares, as the consumer ProcessorCarrier::k_processor_consumer. NULL is a
/// pipeline without a processor: the defaults everywhere.
ProcessorFacts processor_facts(const ProcessorCarrier* processor);

/// What anira_processor_ctx::frame names: what the six context accessors of anira/abi/processor.h
/// (anira_processor_input_role to anira_processor_output_tensor) read to answer for a slot, and
/// nothing else; the two default bodies go through the accessors. One lives on the stack of each
/// phase entry point of the processor for the duration of that call. Nothing in it is built per
/// slot: the accessors build what a processor asks for. A test of the default bodies fills one by
/// hand.
struct ProcessorFrame {
    /// The handler's ports per side, indexed by slot: the role of a slot is its port's arm, the
    /// ring of a Streamed slot its stream port's.
    const Ports* m_input_ports = nullptr;
    const Ports* m_output_ports = nullptr;
    /// The chunk's descriptors on the side the phase exposes (one anira_tensor per slot over
    /// the struct's buffer, ThreadSafeStruct::m_input_tensors / m_output_tensors): the inputs
    /// in pre_process and before_inference, the outputs in after_inference and post_process.
    /// The other side stays NULL, and its tensor accessor answers ANIRA_ERROR_INVALID_STATE.
    const std::vector<anira_tensor>* m_input_tensors = nullptr;
    const std::vector<anira_tensor>* m_output_tensors = nullptr;
    /// An Async job's views of the window on the side the phase moves (scheduler::JobView, one per
    /// slot, the chunk's): the inputs' in pre_process, the outputs' in post_process (#346). NULL
    /// in every other phase and under a Hard contract, whose host ends are rings: a frame with
    /// views has no ring to hand out, and the default bodies move the views instead.
    const std::vector<anira::scheduler::JobView>* m_input_views = nullptr;
    const std::vector<anira::scheduler::JobView>* m_output_views = nullptr;
    /// The latch a refused accessor records into (the session's); NULL records nothing.
    anira::RtLatch* m_rt = nullptr;
    /// The chunk's continuity (anira_processor_continuity, D32): its index in its stream and
    /// whether a break comes ahead of it; 0 and false in a reset, which runs on no chunk.
    uint32_t m_sequence = 0;
    bool m_discontinuity = false;
};

/// The processor the session of a C-created handler runs every chunk on: per phase it fills an
/// anira_processor_ctx and the ProcessorFrame it names on the stack and runs the processor's
/// filled slot of the phase, or the default body when the slot is NULL (pre_process,
/// post_process) or the pipeline has no processor, and returns the phase's status.
///
/// The scheduler hands every phase the chunk itself (the session's ThreadSafeStruct), whose
/// position in the session's pool is its entry (anira_processor_ctx::entry,
/// anira_handler_num_entries). The struct carries what the ctx needs: the engine and the
/// provider of the plan the chunk was stamped with (copied off the plan's slot at the stamp,
/// so no phase reads the session's plan table) and the descriptors of its tensors (what a
/// tensor accessor hands out, a copy of the struct's).
///
/// The processor reads the handler's two port vectors (port.h), indexed by slot: the role of
/// a slot is its port's arm and the ring of a slot its stream port's, both plain reads. The
/// Static tensors travel through their static ports, whole and typed: every one is
/// materialised into the model's input ahead of pre_process and captured from the model's
/// output behind post_process, each under its slot's latch. A chunk that completed as zeros
/// (dropped, or failed in a processor or in the engine) captures nothing: the port holds what the
/// model produced. The declared state travels by pointer, on the inference thread: as the
/// first step of before_inference, ahead of the processor's hook, the chunk's descriptor of every
/// State input is bound to the read buffer of its port's StateSlot and the descriptor of every
/// State output to the write buffer of the input it feeds (the port's partner), the pair's read
/// buffer zeroed first when the chunk's generation stamp is not the one the pair was last bound
/// under (a reset, a prepare); the engine reads and writes the two through the descriptors,
/// zero-copy where it binds caller memory; and as the last step of after_inference, behind the
/// processor's hook, every pair flips, so the produced state is the next inference's input, unless
/// the chunk failed: the read buffer keeps the last good state. The struct's own buffer of a
/// State slot has no buffer.
///
/// The registration is shared by every handler of the pipeline, the prepared pointer is this
/// handler's: what the processor's prepare handed back (set_prepared, after it returned) reaches
/// every phase call and the reset beside the registration's user_data. The processor's reset
/// boundary is here, on the thread that runs pre_process: a chunk whose dispatch stamp is not
/// the one the last pre_process ran under is the first of a new stream (after prepare, after
/// anira_handler_reset), and the processor's reset slot runs for it, with the chunk's context in
/// ANIRA_PHASE_RESET, before its pre_process. The chunk's stamp, never the session's atomic,
/// as on the inference thread.
class ProcessorRunner final {
public:
    /// `processor` (NULL for a pipeline without one) and the two port vectors must outlive the
    /// processor (the handler owns all three). The ports and the model's tensors are indexed
    /// by slot, the tensor's position in the model config's list of its side: the one
    /// numbering of the handler's entries too. The vectors are never resized and no arm
    /// changes while the processor lives.
    ProcessorRunner(const ProcessorCarrier* processor, Ports& input_ports, Ports& output_ports);

    /// Control thread, after the session's prepare and before its first chunk: the session (its
    /// latch is what a failed phase records into, its pool what the entries count) and the
    /// count check's scratch, sized by the stream ports' rings the prepare sized.
    void bind(anira::SessionElement& session);

    /// Control thread, after the processor's prepare returned: what it handed back for this
    /// handler, passed to every phase call and the reset from here on. NULL until then, and
    /// for a processor without a prepare.
    void set_prepared(void* prepared) noexcept { m_prepared = prepared; }

    /// The entries of the bound session: the size of its pool, what anira_handler_num_entries
    /// answers. 0 before bind().
    uint32_t num_entries() const noexcept {
        return m_session != nullptr ? static_cast<uint32_t>(m_session->m_struct_pool.size()) : 0U;
    }

    /// Whether the processor fills a phase that sees a chunk after its pre_process
    /// (before_inference, after_inference, post_process): what such a phase keeps of one chunk
    /// (an overlap buffer, a filter's history) reaches the next, so every chunk of its session
    /// runs (InferenceManager::mark_undeliverable).
    bool fills_a_phase_after_pre_process() const noexcept {
        return m_fills_before || m_fills_after || m_fills_post;
    }

    /// The handler's ports, indexed by slot; the session reads the rings of its Streamed slots
    /// through them (HardStream::send_ring / receive_ring).
    Ports& input_ports() noexcept { return m_input_ports; }
    Ports& output_ports() noexcept { return m_output_ports; }

    using Chunk = anira::SessionElement::ThreadSafeStruct;

    /// The four phases of a chunk, each returning its status (ANIRA_OK, or the status of the
    /// callback or the default body that failed, recorded): pre_process on the driver thread,
    /// whose failure completes the chunk as zeros without pushing it (Core::pre_process);
    /// before_inference and after_inference on the thread that runs the chunk's inference,
    /// whose failure skips the rest and zeroes the outputs (Core::run_inference); post_process
    /// on the driver thread, which every chunk reaches (the rings stay aligned whatever it
    /// returns). For a timed chunk (Chunk::m_timed, a warm-up pass's) the processor's own call
    /// of each inference hook is timed into the chunk (Chunk::m_before_inference_ns,
    /// m_after_inference_ns), which the pass reads; a stream's chunk and a hook the processor
    /// does not fill read no clock.
    anira_status pre_process(Chunk& chunk) noexcept;
    /// The processor's reset boundary of an Async job, on the inference thread that runs it,
    /// for a session whose jobs run one at a time (every job is a stream of its own: the
    /// processor's reset runs ahead of the job's first window, when filled; the windows of one job
    /// share its stamp).
    void begin_job(const Chunk& chunk) noexcept ANIRA_NONBLOCKING { reset_if_new_stream(chunk); }
    /// The two host-end phases of an Async job's window (#346), on the inference thread that runs
    /// it, over a frame that names the window's views (Chunk::m_input_views, m_output_views):
    /// the processor's filled slot, or the default body, which moves each staged view into its
    /// model end (pre_process) or each staged model end into its view (post_process). The status
    /// of the phase, a failure recorded as for a Hard chunk's.
    anira_status pre_process_job(Chunk& chunk) noexcept;
    anira_status post_process_job(Chunk& chunk) noexcept;
    anira_status before_inference(Chunk& chunk) noexcept;
    anira_status after_inference(Chunk& chunk) noexcept;
    anira_status post_process(Chunk& chunk) noexcept;

private:
    /// No chunk carries this dispatch stamp: the first pre_process after construction (every
    /// prepare rebuilds the processor) finds a new stream.
    static constexpr uint64_t k_no_generation = UINT64_MAX;

    /// The frame of one phase call: the ports and the latch, and the chunk's descriptors of
    /// the side the phase exposes (the two _with_ forms).
    ProcessorFrame make_frame() const noexcept ANIRA_NONBLOCKING;
    ProcessorFrame make_frame_with_inputs(const Chunk& chunk) const noexcept ANIRA_NONBLOCKING;
    ProcessorFrame make_frame_with_outputs(const Chunk& chunk) const noexcept ANIRA_NONBLOCKING;
    /// The eight scalars of a ctx for `chunk`, and `frame` as its frame; the reserved slots
    /// stay NULL.
    anira_processor_ctx make_ctx(anira_phase phase,
                                 const Chunk& chunk,
                                 const ProcessorFrame& frame) const noexcept ANIRA_NONBLOCKING;
    /// Whether the processor promises `phase` real-time: the phase's bit is in its
    /// realtime_phases (the processor's promise alone, not an engine's ANIRA_ENGINE_FLAG_*).
    bool promises_realtime(uint32_t phase) const noexcept ANIRA_NONBLOCKING;
    /// Runs the processor's slot of one phase (the caller checked that it is filled) with the
    /// prepared pointer; a status that is not ANIRA_OK is recorded and returned. A phase the
    /// processor does not promise real-time (promises_realtime()) runs outside RealtimeSanitizer's
    /// scope (detail::RtsanExempt around the processor's call alone), on any thread.
    anira_status run_phase(const anira_processor_ctx& ctx) noexcept ANIRA_NONBLOCKING;
    /// run_phase() for one of the two inference hooks; for a `timed` chunk (Chunk::m_timed)
    /// between two readings of steady_clock: `hook_ns` gets the time between them, in ns
    /// (Chunk::m_before_inference_ns, m_after_inference_ns): the processor's call, and for a hook
    /// that failed anira's record of the failure as well, which run_phase() makes behind the call
    /// (fail(): the latch and the log record). No time of a failed hook is ever reported: its
    /// chunk completes as zeros, and a warm-up pass gives up on such a job. A chunk that is not
    /// timed reads no clock and leaves `hook_ns` as it was. The two readings lie outside the
    /// scope RTSan checks, as Core::run_inference's own two do; run_phase() keeps a promised
    /// hook's call inside it.
    anira_status run_inference_hook(const anira_processor_ctx& ctx,
                                    bool timed,
                                    int64_t& hook_ns) noexcept;
    /// The processor's reset boundary: when the dispatch stamp of `chunk` is not the one the last
    /// pre_process ran under, it is the first chunk of a new stream (after prepare, after
    /// anira_handler_reset), so the processor's reset slot runs for it, when filled, with the
    /// chunk's context in ANIRA_PHASE_RESET over a frame without buffers (the accessors answer
    /// the role alone). The stamp is adopted either way.
    void reset_if_new_stream(const Chunk& chunk) noexcept ANIRA_NONBLOCKING;
    /// Records a failed phase: last-wins into rt_error, one record per kind naming the phase
    /// and `who` ran it (k_the_processor, k_the_default).
    void fail(const char* who, uint32_t phase, anira_status status) noexcept ANIRA_NONBLOCKING;
    /// The declared state around the engine call, on the inference thread (the class comment).
    /// bind_state is the one bind step: the chunk's descriptor of every State input over the
    /// read buffer of its port's StateSlot, in the spec's dtype, shape and domain, and the
    /// descriptor of every State output over the write buffer of the input it feeds, or over
    /// the same read buffer when the chunk's plan keeps its own aliasing
    /// (PlanSlot::m_state_alias); a field fill. promote_state flips every pair, what an
    /// inference produced being what the next one reads, unless the chunk's plan aliases, where
    /// the one buffer already holds the produced state.
    void bind_state(Chunk& chunk) noexcept ANIRA_NONBLOCKING;
    void promote_state(const Chunk& chunk) noexcept ANIRA_NONBLOCKING;
    /// Whether the chunk's plan keeps its own aliasing of the State pairs (the chunk's copy of
    /// its plan slot's flag, taken at the stamp).
    bool aliases_state(const Chunk& chunk) const noexcept ANIRA_NONBLOCKING;
    /// Gives every ring of one side the chunk's hop of its slot (anira_ring::set_hop), ahead of
    /// the phase that moves it: the slot's hop under the chunk's anchor hop (D22,
    /// SessionElement::input_hop_at, output_hop_at), what the default bodies move and the count
    /// check expects.
    void set_hops(Ports& ports, bool input, const Chunk& chunk) noexcept ANIRA_NONBLOCKING;
    /// The count check around the two ring-moving phases, over the stream ports of one side:
    /// snapshot() reads available() of every channel ahead of the phase; the check behind it
    /// repairs a shortfall (an input ring discards to its hop, an output ring is topped up with
    /// zeros) and, with `report`, records ANIRA_ERROR_CONFIG with one latched record for the first
    /// channel that moved another count than its hop.
    void snapshot(const Ports& ports) noexcept ANIRA_NONBLOCKING;
    void check_input_hops(bool report) noexcept ANIRA_NONBLOCKING;
    void check_output_hops(bool report) noexcept ANIRA_NONBLOCKING;
    void report_hop(uint32_t phase,
                    size_t tensor,
                    size_t channel,
                    size_t expected,
                    size_t moved) noexcept ANIRA_NONBLOCKING;
    /// Who the count check reports for a ring-moving phase: k_the_processor when the processor
    /// fills the phase, k_the_default when the default body ran.
    const char* mover(uint32_t phase) const noexcept ANIRA_NONBLOCKING;

    /// The words a record about a phase opens with: the processor's callback ran, or the default
    /// body did.
    static constexpr const char* k_the_processor = "the processor";
    static constexpr const char* k_the_default = "the default body";

    const ProcessorCarrier* m_processor;  ///< NULL: the defaults everywhere
    /// The handler's ports. The stream ports hold the rings; pre_process reads the static input
    /// ports, post_process writes the static output ports.
    Ports& m_input_ports;
    Ports& m_output_ports;
    bool m_fills_pre = false;     ///< the processor fills pre_process; else the default body runs
    bool m_fills_post = false;    ///< the same for post_process
    bool m_fills_before = false;  ///< the processor fills before_inference; else the hook returns
    bool m_fills_after = false;   ///< the same for after_inference
    bool m_has_state = false;     ///< a State input exists: the two hooks bind and promote
    anira::SessionElement* m_session = nullptr;  ///< bound by bind(); outlived by the handler's
                                                 ///< manager, which goes first
    /// What the processor's prepare handed back for this handler (set_prepared); NULL without one.
    void* m_prepared = nullptr;
    /// The dispatch stamp the last pre_process ran under; k_no_generation after construction.
    /// Written and read on the thread that runs pre_process alone.
    uint64_t m_pre_generation = k_no_generation;
    /// The count check's scratch: available() of every channel of every ring of one side,
    /// read ahead of the phase (one entry per channel, in slot order). Driver thread only.
    std::vector<size_t> m_before;
};

}  // namespace anira::capi

#endif  // ANIRA_CAPI_PROCESSOR_H
