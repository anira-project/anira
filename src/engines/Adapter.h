#ifndef ANIRA_ENGINES_ADAPTER_H
#define ANIRA_ENGINES_ADAPTER_H
/*
 * The engine room's interface: what every engine anira runs looks like from the scheduler,
 * built in or registered, in the shape of the C descriptor (anira/abi/engine.h) and its
 * lifecycle. Private to src/engines and the scheduler (and the tests through the src/ include
 * directory): nothing here enters the ABI. An adapter is what adapts an engine to this shape;
 * the files keep that word, the classes carry the lifecycle's.
 *
 * Three objects, the C lifecycle's levels as classes:
 *
 *   Loaded    one loaded model (the C loaded pointer): what load(model) loaded once, pooled by
 *             the core by the record of the model and the carrier of a registered engine and
 *             shared by every session whose plan describes that model, a session-exclusive
 *             session's included (exclusivity is no part of the pool's key any more). It holds
 *             the shared call slots (instances) and their busy flags: a shared call runs on
 *             a slot claimed for it (the first whose busy flag was clear), and the claimed
 *             slot's index travels in the context. The inference thread claims before it
 *             takes a chunk and never waits for a slot (try_claim, release, run_claimed); the
 *             claim loop the five 2.x processors each carried (claim_and_run, under
 *             run_shared) is here once more for a caller that runs a shared call directly.
 *   Prepared  one session's handle over a loaded model (the C prepared pointer): what
 *             Loaded::prepare hands back per session, held in the session's plan table beside
 *             the loaded model, and what the inference thread runs. For a session with an
 *             executor of its own (ANIRA_PREPARE_OWN_EXECUTOR at its prepare: an exclusive
 *             session's, a model declared stateful or with a declared State pair, whose
 *             inferences run one at a time under the run list's hold) it owns that executor. The
 *             caller chooses where a call runs, never the handle: run_own puts it on the own
 *             executor (ANIRA_ENGINE_CALL_OWN_EXECUTOR, no claim), run_shared and run_claimed
 *             on a claimed shared slot of the loaded model.
 *   Executor  one call slot of a loaded model: the engine's executor (a session, an
 *             interpreter, a method), what one process call runs on, never two at once. The
 *             built-in engines make them (ExecutorLoaded); a registered engine sizes its own.
 *
 * The adapter rule of anira/abi/engine.h binds here too: process reads every extent and every
 * memory handle from the context's tensors on every call, keeps nothing of them, and assumes
 * no tensor to be anira's own buffer.
 */
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../utils/StatusError.h"

namespace anira::engine {

/// One tensor of a loaded model as its engine is handed it: the canonical name, the export's
/// name where the entry's tensors record names the slot (empty otherwise: the slot then binds
/// by its canonical name where the engine's side has one, else by its position), the engine's
/// extents (the entry's layout applied to the spec's) at the largest window a call runs, the
/// spec's dtype and the element count as the record's builder states it (the product of the
/// extents; a call's extents and the warm-up's scratch count with template_elements, from the
/// extents themselves).
struct TensorInfo {
    /// The Time axis of the engine's tensor: its index among the engine's extents (the layout
    /// applied) and the smallest Time extent a call carries on it; the template's extent there
    /// (m_dims) is the largest. A call between the two runs at its own extent on an engine that
    /// sets ANIRA_ENGINE_FLAG_DYNAMIC_TIME (call_extents), every other axis at the template's.
    /// Every tensor's smallest extent of a record belongs to one call the model makes: the
    /// record builder derives them all from one smallest window (a time ratio's extent on each
    /// tensor), so the warm-up at the smallest extents is a call the model can run. Unset, the
    /// smallest extent is no extent: the template's is the only one (time_varies is false).
    struct TimeAxis {
        size_t m_index = 0;
        int64_t m_min = std::numeric_limits<int64_t>::max();

        bool operator==(const TimeAxis& other) const = default;
    };

    std::string m_name;
    std::string m_export_name;
    std::vector<int64_t> m_dims;
    anira_dtype m_dtype = ANIRA_DTYPE_F32;
    size_t m_num_elements = 0;
    std::optional<TimeAxis> m_time;  ///< none for a tensor without a Time axis

    /// Whether a call may carry another Time extent than the template's: the tensor has a Time
    /// axis whose smallest extent (1 for one below 1) lies below the template's.
    bool time_varies() const noexcept;

    /// The template's element count, the product of m_dims: 0 where an extent is not positive
    /// (an unbounded or an empty one, a data-dependent one) or the product does not fit a size_t.
    size_t template_elements() const noexcept;

    /// The axis whose extent the model decides (ANIRA_DATA_DEPENDENT in m_dims, D4): an output's,
    /// at most one; none for every other tensor. A call's extent on it is the destination's
    /// capacity (call_extents).
    std::optional<size_t> data_dependent_axis() const noexcept;

    bool operator==(const TensorInfo& other) const = default;
};

/// The engine extents of one call's tensor on a slot of the record, read from the call (the
/// engine rule): the template's (`slot.m_dims`) where the call carries the template's element
/// count; where it carries another and the slot has a Time axis, the template's with the Time
/// extent the call's, which is its element count over the product of the other extents (every
/// other axis is the template's: a layout only reorders the spec's axes and inserts unit ones,
/// so the call's own shape, in the spec's order, need not be the engine's), between the axis's
/// smallest extent and the template's. Written into the first `slot.m_dims.size()` entries of
/// `dims`, which holds at least that many (nothing allocates). Returns the call's element count,
/// 0 where the call fits neither (a call of no element, another count without a Time axis, a
/// Time extent outside the axis's range, a count the other extents do not divide) and for a
/// template without an element count (template_elements: an extent that is not positive, or a
/// product past a size_t). A slot with a data-dependent axis (TensorInfo::data_dependent_axis)
/// reads the call's own shape instead, which is in the engine's order and rank (the produced
/// extent is written back into it, CallSlot::deliver_data_dependent): any positive extent on
/// that axis, the destination's capacity; on a Time axis that varies, an extent within its
/// range; on every other axis the template's. A call of another rank fits none.
size_t call_extents(const TensorInfo& slot,
                    const anira_tensor& call,
                    std::span<int64_t> dims) noexcept;

/// One slot of a built-in adapter's executor: the loaded model's record of the slot, and what
/// the call that runs on it hands the engine, taken from the call's descriptor: its memory, its
/// element count and its engine extents (call_extents, into storage of the template's rank made
/// here, so a call allocates nothing for them). Points at the record's tensor, which the loaded
/// model keeps for the life of every executor it makes (Loaded::model); `engine` and `side`
/// ("input" or "output") are static strings, what a refusal names with the slot's index.
class CallSlot {
public:
    CallSlot(const TensorInfo& record, const char* engine, const char* side, size_t slot)
        : m_record(&record), m_engine(engine), m_side(side), m_slot(slot), m_dims(record.m_dims) {}

    /// A call's memory on the slot: one packed host block of `m_elements` elements of the
    /// record's dtype, at the engine extents `m_dims` (a view of the slot's storage, valid until
    /// the slot takes its next call or its executor binds anew).
    struct Memory {
        void* m_data = nullptr;
        size_t m_elements = 0;
        std::span<const int64_t> m_dims;
    };

    /// The record's tensor of the slot: its template, dtype and Time axis.
    const TensorInfo& record() const noexcept { return *m_record; }
    /// Takes `call` on the slot: its memory as one packed host block of its element count
    /// (host_packed), at its engine extents (call_extents). A call
    /// that fits no extent, or whose descriptor is no such block, is
    /// anira::StatusError(ANIRA_ERROR_INVALID_ARGUMENT) naming the engine, the side and slot (with
    /// the call's element count and what the slot takes: the template's extents and, for a Time
    /// axis that varies, the range of its extent); that failure path allocates, taking a call does
    /// not. (The slot's binding to the engine's tensor is load's; this is the call's memory.) A
    /// data-dependent output's descriptor carries the engine's rank and order, the record's (it
    /// takes the produced extent back, deliver_data_dependent), and is refused the same way,
    /// naming the rank, where it does not.
    Memory memory_of(const anira_tensor& call);

    /// Delivers what the runtime produced on a data-dependent output (D4): `produced`, the
    /// runtime's extents, `data` its packed elements of the record's dtype, against the call's
    /// `memory` (memory_of). Every extent but the data-dependent axis's must be the call's, else
    /// anira::StatusError(ANIRA_ERROR_ENGINE); past the capacity (the call's extent there) it is
    /// anira::StatusError(ANIRA_ERROR_CAPACITY) naming the engine, the slot, the produced extent
    /// and the capacity, and nothing is copied (nothing truncated); in either case neither the
    /// memory nor `descriptor` changes. Else the produced elements go into the front of the
    /// memory, packed in the produced shape, the rest of it untouched, and the produced extent
    /// into `descriptor`'s shape on that axis, where the caller reads it (explicit row-major
    /// strides are rewritten for the produced shape, so the descriptor describes the front
    /// block): the descriptor is in/out (Executor::process). A refusal fails the call: what the
    /// call's other outputs hold then is not the caller's to read. Returns the bytes copied. A
    /// slot without a data-dependent axis is anira::StatusError(ANIRA_ERROR_INTERNAL).
    size_t deliver_data_dependent(const Memory& memory,
                                  std::span<const int64_t> produced,
                                  const void* data,
                                  anira_tensor& descriptor) const;

private:
    const TensorInfo* m_record;
    const char* m_engine;
    const char* m_side;
    size_t m_slot;
    std::vector<int64_t> m_dims;
};

/// Zeroed scratch of `record`'s template element count and dtype in `bytes`, described by
/// `tensor` at the template's extents (the largest Time extent), or with `at_smallest` at the
/// smallest Time extent a call carries on it (the template's for a tensor whose Time axis does
/// not vary, TensorInfo::time_varies): what warm_up_over_scratch runs over. A data-dependent
/// axis is described at a capacity of 1: an adapter discards what its warm-up produces there.
/// Throws StatusError ANIRA_ERROR_CONFIG when the template's bytes do not fit the address space
/// (tensor_run::bytes_of): the scratch is never smaller than its descriptor.
void warm_up_scratch(const TensorInfo& record,
                     bool at_smallest,
                     std::vector<std::byte>& bytes,
                     anira_tensor& tensor);

/// The physical memory a record's provider computes in, against the host's, and why: what the
/// handler's context established for the provider's device (src/capi/memory.h, the
/// unified-memory probe of src/platform/memory_probe.h), ANIRA_MEMORY_UNIFIED with nothing
/// probed for a provider that runs over host memory (host_memory_provider). The class of a
/// device provider's edge follows it (provider_rule).
struct DeviceMemory {
    anira_memory_kind m_kind = ANIRA_MEMORY_UNKNOWN;
    /// What the probe saw ("CUDA device 0 'NVIDIA ...': CU_DEVICE_ATTRIBUTE_INTEGRATED 0"), or
    /// why it established nothing; empty for a host-memory provider.
    std::string m_why;
};

/// Whether a provider runs over host memory as it is, so that an engine binding a slot's
/// memory in place moves nothing: the CPU path (ANIRA_PROVIDER_CPU), XNNPACK, and the CPU-side
/// execution providers ONNX Runtime reports by name (DnnlExecutionProvider, oneDNN on the CPU;
/// ACLExecutionProvider and ArmNNExecutionProvider, the Arm CPU libraries). Every other
/// provider is a device or an accelerator (CUDA, TensorRT, ROCm, DirectML, CoreML, WebGPU,
/// Vulkan, a LiteRT accelerator, an ExecuTorch GPU or NPU delegate, a custom engine's device)
/// whose runtime moves host memory to it and reads the results back itself, per call: where
/// the bytes go is its device's memory kind's (provider_rule).
bool host_memory_provider(anira_provider provider, std::string_view provider_id) noexcept;

/// The provider rule: the edge of a slot an engine binds in place on `provider`, whose device
/// computes in `memory`, in one direction: an input (`is_input`), which the provider's runtime
/// takes from host memory to its device, or an output, whose results it brings back to host
/// memory. The one rule of the plan rows (Loaded::provider_edge, per slot's direction) and of
/// the capability rows (the context's and a pipeline's, capi::set_provider_edge, per row's
/// direction):
/// - a provider that runs over host memory (host_memory_provider): ANIRA_EDGE_ZERO_COPY, moved
///   by nobody, no reason, both ways;
/// - a device provider: moved by the engine (ANIRA_MOVER_ENGINE), its runtime moving the slot
///   itself, per call; ANIRA_EDGE_UNIFIED_TRANSFER on a device of unified memory (a copy and a
///   hand-over between the processors, no bus), ANIRA_EDGE_DEDICATED_TRANSFER on a dedicated one
///   (across the bus), and ANIRA_EDGE_UNKNOWN on one whose memory kind no probe established
///   ("memory kind not probed: <why>"), a class outside the cost scale that every limit of the
///   edge cost refuses. The class and the mover are the same both ways; the reason names the
///   kind, what the probe saw and the direction's move: the upload of an input (the slot handed
///   over to the device within unified memory, moved across the bus to dedicated memory), the
///   readback of an output (the results handed back, read back across the bus).
struct ProviderRule {
    anira_edge_class m_class = ANIRA_EDGE_ZERO_COPY;
    uint32_t m_moved_by = ANIRA_MOVER_NONE;  ///< anira_mover_flags bits
    std::string m_reason;                    ///< empty on a host-memory provider
};
ProviderRule provider_rule(bool is_input,
                           anira_provider provider,
                           std::string_view provider_id,
                           const DeviceMemory& memory);

/// The record of one loaded model: everything an engine reads at load, copied out of the
/// configuration it came from (a model entry and the validator's derived quantities), so that
/// a pooled model never aliases a session's
/// configuration (issue #76). Two records compare equal when they describe the same model for
/// the same engine on the same provider with the same tensors, shared slots, warm-up and
/// entry, and, for a custom engine, the same variant: the pool's key, beside the carrier of a
/// custom engine (two providers of one model load twice). The bytes
/// compare by identity, as the 2.x ModelData compares them; the bytes owner and the log level
/// are no part of the identity (the level is what the engine's environment is created with, and
/// the core reconciles one level for the process). Whether a session runs the model exclusively
/// is the session's property (PrepareRequest), not the record's: a stateful model is loaded once
/// for every session that runs it, with no shared slot.
struct Model {
    /// The built-in engine; ANIRA_ENGINE_CUSTOM with m_engine_id for a registered one (the
    /// shim's anira.v2.custom included), under the pair rule.
    anira_engine m_engine = ANIRA_ENGINE_NONE;
    /// A custom engine's id (m_engine ANIRA_ENGINE_CUSTOM), else empty: what the messages name
    /// the engine by. No part of the key: the carrier beside the record is, and the id is the
    /// carrier's own.
    std::string m_engine_id;
    std::string m_path;             ///< the model file; empty for bytes
    const void* m_bytes = nullptr;  ///< the model bytes; NULL for a path
    size_t m_num_bytes = 0;
    /// Keeps the bytes alive while the loaded model lives: an aliasing shared_ptr over the
    /// row's carrier.
    std::shared_ptr<const void> m_bytes_owner;
    /// The content hash of the bytes (anira::content_hash) for a bytes model, else 0: what the
    /// model's figure tells bytes models apart by. Not compared by operator==, which compares
    /// the bytes by address (a pooled loaded model is the one over these bytes).
    uint64_t m_bytes_hash = 0;
    std::string m_entry;  ///< the method or function of the file to run; empty for its default
    /// A custom engine's variant as canonical JSON text (anira::capi::model_config_json): its
    /// load may read the whole model config, so its loaded models are shared over an equal one
    /// only. Empty for a built-in engine, which reads the record alone.
    std::string m_variant;
    /// The provider the loaded model runs on: a provider of the enum, or ANIRA_PROVIDER_CUSTOM
    /// with m_provider_id for a custom one, in the engine's own vocabulary (what the plan's
    /// candidate named, or the entry's pin). Part of the key.
    anira_provider m_provider = ANIRA_PROVIDER_CPU;
    std::string m_provider_id;
    /// The options the engine's runtime takes for the provider, as string pairs in the
    /// runtime's own vocabulary (the "provider_options" context extension's set for this
    /// backend); part of the key: two option sets are two loaded models. Empty for none.
    std::vector<std::pair<std::string, std::string>> m_options;
    std::vector<TensorInfo> m_inputs;   ///< in slot order, State tensors included
    std::vector<TensorInfo> m_outputs;  ///< in slot order, State tensors included
    /// The shared call slots of the loaded model: the process calls that may run at once on
    /// them, each on its own instance below this count (the model's max_instances); 0 for a
    /// model whose sessions are exclusive (declared stateful, or with a declared State pair),
    /// which run on what their prepare builds and never on a shared slot.
    uint32_t m_instances = 1;
    /// The memory of the provider's device as the handler's context probed it: what the provider
    /// rule takes a device provider's class from. No part of the key: it is a fact of the
    /// machine, the same for every context that loads the record.
    DeviceMemory m_device_memory;

    bool operator==(const Model& other) const;

    /// Whether a call may carry another Time extent than the template's on any tensor of
    /// either side (TensorInfo::time_varies): a load whose calls vary in length.
    bool time_varies() const noexcept;

    /// Whether output slot `slot` has an axis whose extent the model decides
    /// (TensorInfo::data_dependent_axis); false for a slot the record does not have.
    bool output_is_data_dependent(size_t slot) const noexcept;
};

/// The tensors of a record whose calls vary in length (TensorInfo::time_varies), as a refusal
/// names them: "input slot 0 'in' (Time axis 2, 1 to 512)", in slot order, inputs first.
std::string varying_time_axes_text(const Model& model);

/// The warm-up of a built-in adapter's executor over scratch of its own (warm_up_scratch: zeros
/// in, the results discarded), one context over every slot of `model`: `at_template` calls at
/// the template's extents, then, for a record whose calls vary in length (Model::time_varies),
/// `at_smallest` calls at the smallest extents, so that from the executor's first call on no
/// length a call carries asks the runtime for more than a steady one (#322), and so that a
/// model that cannot run the smallest extents fails here, at load: a StatusError of that pass
/// is thrown again with that said, and an ANIRA_ERROR_ENGINE as ANIRA_ERROR_CONFIG naming the
/// tensors whose length varies: the template ran, so the model runs one length alone (a graph
/// of a fixed Time extent), which a record of varying calls, a flexible window, does not admit
/// (D31). `call(ctx, first)` runs one inference over the context; `first` is true for the first
/// call at the template.
template <typename Call>
void warm_up_over_scratch(const Model& model,
                          uint32_t at_template,
                          uint32_t at_smallest,
                          Call&& call) {
    std::vector<std::vector<std::byte>> input_scratch(model.m_inputs.size());
    std::vector<std::vector<std::byte>> output_scratch(model.m_outputs.size());
    std::vector<anira_tensor> inputs(model.m_inputs.size());
    std::vector<anira_tensor> outputs(model.m_outputs.size());
    const auto describe = [&](bool smallest) {
        for (size_t slot = 0; slot < inputs.size(); ++slot) {
            warm_up_scratch(model.m_inputs[slot], smallest, input_scratch[slot], inputs[slot]);
        }
        for (size_t slot = 0; slot < outputs.size(); ++slot) {
            warm_up_scratch(model.m_outputs[slot], smallest, output_scratch[slot], outputs[slot]);
        }
    };
    anira_engine_ctx ctx{};
    ctx.num_inputs = static_cast<uint32_t>(inputs.size());
    ctx.num_outputs = static_cast<uint32_t>(outputs.size());
    ctx.ticket = ANIRA_TICKET_INVALID;
    ctx.inputs = inputs.data();
    ctx.outputs = outputs.data();
    describe(false);
    for (uint32_t i = 0; i < at_template; ++i) { call(std::as_const(ctx), i == 0); }
    if (!model.time_varies()) { return; }
    describe(true);
    for (uint32_t i = 0; i < at_smallest; ++i) {
        try {
            call(std::as_const(ctx), false);
        } catch (const StatusError& error) {
            const bool fixed_length = error.status() == ANIRA_ERROR_ENGINE;
            throw StatusError(
                fixed_length ? ANIRA_ERROR_CONFIG : error.status(),
                std::string(error.what()) +
                    " (the warm-up at the smallest extents a call of this record carries: a "
                    "record whose calls vary in length needs a model that runs them" +
                    (fixed_length ? "; the model ran the template's extents and not these, along " +
                                        varying_time_axes_text(model) +
                                        ": a flexible window promises every legal length per "
                                        "call; declare a fixed window (window_min = window_max) "
                                        "for a model of one length)"
                                  : std::string(")")));
        }
    }
}

/// How load bound every slot of a loaded model to the engine's tensors
/// (anira_plan_slot.binding of the plan report): one anira_binding per slot of either side.
struct Bindings {
    std::vector<anira_binding> m_inputs;
    std::vector<anira_binding> m_outputs;
};

/// What a session asks of a loaded model at its prepare (Loaded::prepare): whether the session
/// is exclusive (ANIRA_PREPARE_EXCLUSIVE: its inferences run one at a time and in order under
/// the run list's hold, with a reset at every stream start), whether it runs on an executor of
/// its own beside the loaded model's shared slots (ANIRA_PREPARE_OWN_EXECUTOR: the calls that
/// carry ANIRA_ENGINE_CALL_OWN_EXECUTOR run on it and claim no shared slot; an exclusive
/// session always has one), and the C record of the prepare for a registered engine (NULL for
/// a built-in engine, which reads none; a registered engine reads ANIRA_PREPARE_OWN_EXECUTOR
/// in its flags, the same fact as m_own_executor).
struct PrepareRequest {
    bool m_exclusive = false;
    bool m_own_executor = false;
    const anira_prepare_info* m_info = nullptr;
};

/// Whether a call runs on its session's own executor (ANIRA_ENGINE_CALL_OWN_EXECUTOR in its
/// flags) rather than on the shared slot its instance names: the one test of the flag in the
/// engine room.
inline bool on_own_executor(const anira_engine_ctx& call) noexcept {
    return (call.flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U;
}

/// Whether the thread that runs a call is being stopped, asked by the claim loop of a shared
/// call (Loaded::claim_and_run) whenever no instance was free. The inference thread passes
/// its own stop flag (InferenceThread::should_exit), though it claims before it runs and never
/// reaches the loop for a pooled model; the default never stops.
struct StopSignal {
    bool (*m_stopping)(const void* context) noexcept = nullptr;
    const void* m_context = nullptr;

    /// True once the thread was told to stop; false without a query.
    [[nodiscard]] bool stopping() const noexcept {
        return m_stopping != nullptr && m_stopping(m_context);
    }
};

/// One call slot of a loaded model: the engine's executor, what one process call runs on, never
/// two at once. The built-in engines' file-local Instance classes implement it over the object
/// their loaded model shares (a session over ONNX Runtime's environment, an interpreter over
/// TFLite's model, a compiled model over LiteRT's, a Module over ExecuTorch's program, a
/// TorchScript module). Made on the control thread (ExecutorLoaded::make_executor), where it
/// may load, allocate and throw; process and reset run on an inference thread.
/// Whether a failing chunk's text is logged: the first failure since the last success is
/// (first_failure), the rest are not until a chunk succeeds (succeeded); the scheduler latches
/// the status itself and counts the rest. One per executor, on the inference thread, without
/// a lock.
class FailureLatch {
public:
    /// True for the first failure since the last success: the caller logs.
    bool first_failure() noexcept { return !m_failed.exchange(true, std::memory_order_relaxed); }
    /// A success: the next failure is logged again.
    void succeeded() noexcept { m_failed.store(false, std::memory_order_relaxed); }

private:
    std::atomic<bool> m_failed{false};
};

class Executor {
public:
    Executor() = default;
    virtual ~Executor() = default;
    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;
    Executor(Executor&&) = delete;
    Executor& operator=(Executor&&) = delete;

    /// One inference over the context's tensors; any status but ANIRA_OK fails the chunk in the
    /// scheduler, nothing is cleared or recorded here. The descriptor of an output whose extent
    /// the model decides (ANIRA_DATA_DEPENDENT; ONNX Runtime and LibTorch return one) is in/out:
    /// it carries the destination's capacity on that axis in, and after ANIRA_OK the produced
    /// extent out (CallSlot::deliver_data_dependent), with explicit strides rewritten for it. The
    /// caller reads the produced extent there and sets the capacity, shape and strides, again
    /// before every call: a descriptor reused as a call left it offers the last produced extent
    /// as the next capacity.
    virtual anira_status process(const anira_engine_ctx& ctx) noexcept = 0;
    /// Re-initialises the state the engine keeps inside this executor, right before the
    /// process of the first inference of a new stream (an exclusive session's executor alone
    /// is ever reset); nothing by default.
    virtual void reset(const anira_engine_ctx& ctx) noexcept { static_cast<void>(ctx); }
    /// Inferences over this executor's own scratch (zeros in, the results discarded), on the
    /// control thread right after it was made (`iterations` is ExecutorLoaded::k_creation_warm_up:
    /// no executor is handed out cold). `iterations` is the calls per point of the warm-up; a
    /// built-in adapter runs them at the template and, for a record whose calls vary in length,
    /// at the smallest extents (warm_up_over_scratch), and may run more where its runtime needs
    /// them (LibTorch's graph executor). Throws anira::StatusError(ANIRA_ERROR_ENGINE) with the
    /// engine's text for an inference that fails. Nothing by default. The contract's warm-up is
    /// not this: it runs at prepare, through the session (Core::warm_up_plan).
    virtual void warm_up(uint32_t iterations) { static_cast<void>(iterations); }

    /// The copies of a slot's memory this executor made since it was made, per side: an engine
    /// counts one per slot in its copy branches and nothing where it binds the memory in place,
    /// so the tests see what the plan report's edge class claims (warm-up calls included).
    uint64_t copies_in() const noexcept { return m_copies_in.load(std::memory_order_relaxed); }
    uint64_t copies_out() const noexcept { return m_copies_out.load(std::memory_order_relaxed); }

protected:
    /// One copy of an input slot's memory into the engine's own, or of an output out of it.
    void count_copy_in() const noexcept { m_copies_in.fetch_add(1, std::memory_order_relaxed); }
    void count_copy_out() const noexcept { m_copies_out.fetch_add(1, std::memory_order_relaxed); }

    /// The latch of this executor's process: the engine's text goes to the log for the first
    /// failing chunk since the last success, the scheduler's latch counts the rest.
    FailureLatch m_failures;

private:
    mutable std::atomic<uint64_t> m_copies_in{0};
    mutable std::atomic<uint64_t> m_copies_out{0};
};

/// One provider a built-in engine's runtime reports usable here: a provider of the enum, or
/// ANIRA_PROVIDER_CUSTOM with a name in the runtime's own words (an ONNX Runtime execution
/// provider by its registered name, a LiteRT accelerator by its hardware: "gpu", "npu",
/// "webnn"). What the context's capabilities list per (engine, provider).
struct ProviderInfo {
    anira_provider m_provider = ANIRA_PROVIDER_CPU;
    std::string m_provider_id;

    bool operator==(const ProviderInfo& other) const = default;
};

/// One built-in engine of this build as an object, the twin of a custom engine's carrier
/// (src/capi/engine.h): what the engine keeps per process rather than per loaded model, built
/// by its init once, with the facts of the core in effect, and kept for the object's life:
/// ONNX Runtime's environment (its logger at the level in effect), LiteRT's environment (its
/// logger likewise, and the accelerators it registers), ExecuTorch's runtime initialisation,
/// LibTorch's intra-op thread count and c10 log level; TensorFlow Lite keeps nothing. The
/// core hands out one per compiled-in engine (Core::builtin_engine), initialises it right
/// before the engine's first load, on the control thread under its lifecycle lock
/// (Loaded::init), and hands it to every loaded model of the engine (make_builtin_loaded),
/// which holds it: the object lives while a loaded model of its engine (or a probe) holds it,
/// the last holder frees it on its own thread, and the next load makes a new one whose init
/// runs again.
class BuiltinEngine {
public:
    explicit BuiltinEngine(anira_engine engine) noexcept : m_engine(engine) {}
    virtual ~BuiltinEngine() = default;
    BuiltinEngine(const BuiltinEngine&) = delete;
    BuiltinEngine& operator=(const BuiltinEngine&) = delete;
    BuiltinEngine(BuiltinEngine&&) = delete;
    BuiltinEngine& operator=(BuiltinEngine&&) = delete;

    /// The built-in engine this object is. (Not named engine(): a member named like its
    /// namespace, anira::engine, mangles to a back-reference on MSVC that hides the namespace
    /// from the export check.)
    anira_engine kind() const noexcept { return m_engine; }

    /// The engine's init, once per object: the first call runs do_init with the record and
    /// remembers a success, every later call returns at once; a throw leaves the object
    /// uninitialised, so the next call runs do_init again. Control thread, under the core's
    /// lifecycle lock (the core calls it through Loaded::init). Throws anira::StatusError
    /// with the message the caller reads.
    void ensure_init(const anira_init_info& info);

    /// Whether init ran and succeeded: false until then, and after a throw.
    bool initialised() const noexcept { return m_initialised; }

    /// The providers the engine serves here: the CPU path first, then what its
    /// runtime reports usable (runtime_providers), each once. What the context's capabilities
    /// list per (engine, provider), asked at every probe. Runs on any control thread, before
    /// or after init and any number of times, without a lock: it touches nothing init builds
    /// (the runtime is asked directly; LiteRT's query creates an environment of its own).
    std::vector<ProviderInfo> providers() const;

protected:
    /// What the engine builds once per process, with the facts of the record (the level in
    /// effect above all). Nothing by default. Throws anira::StatusError (ENGINE,
    /// NOT_SUPPORTED) with the message the caller reads.
    virtual void do_init(const anira_init_info& info) { static_cast<void>(info); }

    /// What the runtime reports usable here beyond the CPU path, which the caller
    /// lists first: ONNX Runtime's available execution providers, LiteRT's registered
    /// accelerators, ExecuTorch's registered backends; nothing for TFLite and LibTorch in this
    /// pre-release. Empty, with a warning logged, when the runtime cannot be asked.
    virtual std::vector<ProviderInfo> runtime_providers() const { return {}; }

private:
    anira_engine m_engine;
    bool m_initialised = false;
};

class Prepared;

/// One loaded model: the C lifecycle's loaded pointer as a class. load once on the control
/// thread under the core's lifecycle lock (the core pools loaded models by record and carrier),
/// prepare once per session that runs the model (the Prepared the session's plan slot holds),
/// the destructor frees what load loaded, when the pool lets the model go.
class Loaded {
public:
    Loaded() = default;
    virtual ~Loaded() = default;
    Loaded(const Loaded&) = delete;
    Loaded& operator=(const Loaded&) = delete;
    Loaded(Loaded&&) = delete;
    Loaded& operator=(Loaded&&) = delete;

    /// Control thread, under the core's lifecycle lock, right before load: the engine's init,
    /// once per engine object, with the facts of the core in effect (a built-in engine's
    /// object, ExecutorLoaded; a custom engine's init slot through its carrier,
    /// DescriptorLoaded; the object remembers, so a second loaded model of it calls nothing).
    /// Nothing by default. Throws anira::StatusError with the status a refused init returned,
    /// naming the engine.
    virtual void init(const anira_init_info& info) { static_cast<void>(info); }

    /// Control thread, once, under the core's lifecycle lock: keeps a copy of the record, loads
    /// the model (do_load) and sizes the shared slots' claims to the record's instances (0 for
    /// a model run by exclusive sessions alone). A throw leaves the model unloaded (prepare and
    /// run refuse), and the core drops it.
    void load(const Model& model);

    /// Control thread, once per session that runs this model, at the session's prepare: the
    /// session's Prepared (do_prepare), which the session's plan slot holds and its inference
    /// thread runs. For a session with an executor of its own the Prepared owns it (a built-in
    /// engine's, made and warmed up here) and what the session keeps per stream; its other
    /// calls, and every call of a session without one, run on a claimed shared slot. Throws
    /// anira::StatusError (ENGINE, CONFIG, INVALID_STATE on a model that was never loaded,
    /// INTERNAL for an exclusive request without an executor of its own) with the message the
    /// caller reads. Holds prepare_mutex() around do_prepare: the prepares of one loaded model
    /// never overlap (a custom engine's prepare runs on the handler's thread, outside the
    /// core's lifecycle lock, and a pooled loaded model is every equal handler's).
    std::unique_ptr<Prepared> prepare(const PrepareRequest& request);

    /// The lock of prepare and unprepare on this loaded model: prepare holds it around
    /// do_prepare and a custom engine's Prepared holds it around the engine's unprepare, so
    /// the prepares and unprepares of one loaded model never overlap (two handlers prepared on
    /// two threads reach the engine's loaded pointer one after the other) while those of
    /// different loaded models run at once. Taken after the core's lifecycle lock where both
    /// are held (create_session, release_session), never before it.
    std::mutex& prepare_mutex() noexcept { return m_prepare_mutex; }

    /// The engine's promises (ANIRA_ENGINE_FLAG_*); 0 promises nothing.
    virtual uint32_t flags() const noexcept { return 0; }

    /// The boundary, in bytes (a power of two), a chunk's slot buffer must start on for the
    /// engine to bind it in place: every session sizes its chunks to the largest any of its
    /// plans' engines asks for. 64 by default, what LiteRT and TFLite ask of the host memory
    /// they bind and more than the other runtimes need; an engine whose runtime maps memory on a
    /// coarser grain (a page, for a GPU that maps host memory) says so.
    virtual size_t buffer_alignment() const noexcept { return k_default_buffer_alignment; }
    /// The alignment every engine gets unless it asks for more.
    static constexpr size_t k_default_buffer_alignment = 64;

    /// How the engine passes one slot's chunk buffer to its runtime, as the plan report states
    /// it (anira_plan_slot.edge_class, moved_by and reason): ANIRA_EDGE_ZERO_COPY where it binds
    /// the buffer in place on a provider that runs over host memory; ANIRA_EDGE_COPY where
    /// the slot is copied inside host memory, by the adapter (ANIRA_MOVER_ANIRA, a copy the
    /// executor counts) or by the runtime's own API (ANIRA_MOVER_ENGINE);
    /// the class of its device's memory kind, ANIRA_MOVER_ENGINE, where a device provider's
    /// runtime uploads an input slot or reads an output slot back itself (host_memory_provider).
    /// The movers are bits: a slot both the adapter and the runtime move carries both, under the
    /// class of the worse move, so the slots with the ANIRA_MOVER_ANIRA bit are exactly the copies
    /// the executor counts per call. By default the slot is bound in place (a registered engine
    /// is handed the buffer itself), so the edge follows the record's provider in the slot's
    /// direction (provider_edge).
    struct SlotEdge {
        anira_edge_class m_class = ANIRA_EDGE_ZERO_COPY;
        uint32_t m_moved_by = ANIRA_MOVER_NONE;  ///< anira_mover_flags bits
        const char* m_reason = nullptr;          ///< why; static storage, NULL with nothing to say
    };
    virtual SlotEdge slot_edge(bool is_input, uint32_t slot) const noexcept {
        static_cast<void>(slot);
        return provider_edge(is_input);
    }
    /// The edge of a slot the adapter copies beside the provider's own move of it (an output
    /// whose extent the model decides, which the runtime allocates): ANIRA_EDGE_COPY, or the
    /// provider's class where it is worse, the provider's movers with ANIRA_MOVER_ANIRA, and
    /// `reason` (static or owned by the loaded model).
    static SlotEdge copied_by_adapter(SlotEdge provider, const char* reason) noexcept;
    /// The reason of such a slot, which the loaded model keeps: `own`, and the provider's beside
    /// it where the provider moves the slot too (its upload or readback off the host path).
    static std::string copy_reason(std::string own, const SlotEdge& provider);
    /// The edge of a slot bound in place on the record's provider in one direction (`is_input`:
    /// an input, else an output), the provider rule (provider_rule) for that direction over the
    /// record's device memory, both directions' kept from the load (no allocation per call):
    /// zero-copy where it runs over host memory, else moved by the engine, the provider's runtime
    /// uploading the input or reading the output back itself: ANIRA_EDGE_UNIFIED_TRANSFER on a
    /// unified-memory device, ANIRA_EDGE_DEDICATED_TRANSFER on a dedicated one,
    /// ANIRA_EDGE_UNKNOWN on one whose memory kind is unknown; the reason names the direction's
    /// move. The reason lives as long as this Loaded.
    SlotEdge provider_edge(bool is_input) const noexcept;

    /// Whether the engine serves a provider: the CPU path alone unless an adapter says
    /// otherwise (a built-in engine whose runtime takes one, the descriptor adapter, whose
    /// engine's load decides). load refuses a record on a provider the adapter does not serve
    /// with ANIRA_ERROR_NOT_SUPPORTED, before do_load.
    virtual bool serves(anira_provider provider, std::string_view provider_id) const noexcept {
        return provider == ANIRA_PROVIDER_CPU && provider_id.empty();
    }
    /// Why the adapter serves what it serves, for the refusal of a provider it does not: the
    /// runtime's own list where it has one, the pre-release's limit else. Named after the
    /// engine and the provider in load's ANIRA_ERROR_NOT_SUPPORTED.
    virtual std::string provider_reason() const {
        return "this engine serves the CPU path alone in this pre-release";
    }

    /// The record load kept.
    const Model& model() const noexcept { return m_model; }

    /// Whether load succeeded.
    bool loaded() const noexcept { return m_loaded; }

    /// The shared call slots: the record's instances after load, 0 before and for a model run
    /// by exclusive sessions alone.
    uint32_t num_instances() const noexcept { return m_num_instances; }

    /// Inference thread: claims the first shared slot whose busy flag is clear and writes its
    /// index into `instance`; false, and nothing claimed, when every slot is busy or the model
    /// has none. Never waits. A slot whose flag reads set is skipped without a write; every
    /// read and write is sequentially consistent, so a claim that failed and a release() that
    /// follows it are ordered for the run list (a chunk that waits on its ring for a slot is
    /// seen by the thread that releases one, scheduler::RunList::any_startable). The caller runs
    /// the call on the slot (Prepared::run_claimed) and gives it back with release().
    bool try_claim(uint32_t& instance) noexcept;

    /// Gives back a slot try_claim() claimed (sequentially consistent, after the call on it).
    void release(uint32_t instance) noexcept;

    /// How many shared slots read free now (sequentially consistent loads, the order of
    /// try_claim() and release()): what the run list counts as instances a chunk may claim
    /// (scheduler::RunList). Claims nothing; never waits.
    uint32_t free_instances() const noexcept;

    /// How load bound every slot: ANIRA_BINDING_POSITION for every slot of the record unless
    /// do_load said otherwise (set_bindings). Sized to the record after load, empty before.
    const Bindings& bindings() const noexcept { return m_bindings; }

    /// What the C descriptor's load handed back, the loaded pointer every call sees in
    /// anira_engine_ctx.loaded (DescriptorLoaded); NULL for every other engine.
    virtual void* engine_loaded() const noexcept { return nullptr; }

protected:
    /// Loads the model of the record: the engine's shared object, the binding, the shared
    /// executors and their warm-up. Throws anira::StatusError (MODEL_LOAD, NO_SUCH_FILE,
    /// ENGINE, CONFIG, NOT_SUPPORTED) with the message the caller reads.
    virtual void do_load(const Model& model) = 0;
    /// One session's Prepared over this loaded model, per the request.
    virtual std::unique_ptr<Prepared> do_prepare(const PrepareRequest& request) = 0;
    /// The first check of load: that the engine's init ran (ExecutorLoaded: its engine
    /// object's; DescriptorLoaded: its carrier's), since what load builds runs over what init
    /// built. Throws anira::StatusError(ANIRA_ERROR_INVALID_STATE) naming the engine when it
    /// has not; nothing by default.
    virtual void require_initialised() const {}
    /// What do_load reports for the slots it bound (bind_slots): one entry per slot of either
    /// side of the record.
    void set_bindings(Bindings bindings) noexcept { m_bindings = std::move(bindings); }

private:
    friend class Prepared;
    /// A shared call run directly (Prepared::run_shared): claims a free slot of the model
    /// (try_claim; the flag is released on every path out), writes its index into the call and
    /// runs the prepared's process on it. The inference thread never gets here for a pooled
    /// model: it claims before it takes a chunk (scheduler::RunList::take) and runs the call with
    /// Prepared::run_claimed; this loop serves the callers that run a shared call themselves
    /// (the engine room's tests drive it from several threads). While every slot is busy it waits
    /// with the backoff of the inference thread's loop (src/utils/Backoff.h: spins, pause
    /// hints, then a sleep per pass that grows to the schedule's cap), and gives up once `stop`
    /// says the thread is being stopped, so a pool's join never waits on a thread that waits for a
    /// slot another thread holds. ANIRA_ERROR_INVALID_STATE, and no engine call, on a model
    /// without a shared slot and when it gave up.
    anira_status claim_and_run(Prepared& prepared,
                               anira_engine_ctx& call,
                               StopSignal stop) noexcept;

    Model m_model;
    Bindings m_bindings;
    ProviderRule m_input_rule;   ///< the record's provider rule for an input, from load on
    ProviderRule m_output_rule;  ///< and for an output
    std::vector<std::atomic<bool>> m_busy;  ///< one busy flag per shared slot, sized at load
    uint32_t m_num_instances = 0;           ///< the shared slots; 0 before load
    bool m_loaded = false;
    std::mutex m_prepare_mutex;
};

/// One session's handle over a loaded model: the C lifecycle's prepared pointer as a class.
/// Made by Loaded::prepare on the control thread, run per inference on an inference thread, the
/// destructor gives back what the session kept (before the loaded model is released: the
/// session's plan slot holds the two in that order).
class Prepared {
public:
    virtual ~Prepared() = default;
    Prepared(const Prepared&) = delete;
    Prepared& operator=(const Prepared&) = delete;
    Prepared(Prepared&&) = delete;
    Prepared& operator=(Prepared&&) = delete;

    /// The caller says where a call runs, never the handle: the session's own executor
    /// (run_own) or a shared slot of the loaded model (run_shared, run_claimed). A handle with an
    /// executor of its own may be driven both ways at once (its own executor by one thread, its
    /// shared slots by others), so a thread that may not run on the own executor never reaches
    /// it: an inference thread takes it for a stateful session alone, whose hold on the run list
    /// makes it the one caller.
    ///
    /// One inference on the session's own executor: copies the context (the caller's stays as it
    /// is; its tensors are the caller's, a data-dependent output's descriptor in/out as
    /// Executor::process says), writes the loaded pointer, instance 0 and
    /// ANIRA_ENGINE_CALL_OWN_EXECUTOR into it, claims no slot, resets the executor first when
    /// `reset_first` (the caller's reset boundary, which only a stateful session has: the plan's
    /// first inference of a new stream) and runs process. One call at a time is the caller's to
    /// keep. Returns process's status; ANIRA_ERROR_INVALID_STATE, and no engine call, over a model
    /// that was never loaded; ANIRA_ERROR_INTERNAL, and no engine call, for a session without an
    /// own executor.
    anira_status run_own(const anira_engine_ctx& ctx, bool reset_first) noexcept;

    /// One shared call of this session through the loaded model's claim loop: copies the
    /// context, writes the loaded pointer into it, clears ANIRA_ENGINE_CALL_OWN_EXECUTOR, and
    /// runs on the first free shared slot, whose index the loop writes into the call; never on
    /// the session's own executor, and never reset. Gives up waiting for a slot once `stop`
    /// says the thread is being stopped. Returns process's status; ANIRA_ERROR_INVALID_STATE,
    /// and no engine call, over a model that was never loaded or has no shared slot, and for a
    /// call that gave up.
    anira_status run_shared(const anira_engine_ctx& ctx, StopSignal stop = {}) noexcept;

    /// Inference thread: one shared call of this session on a slot the caller claimed
    /// (Loaded::try_claim) and gives back (Loaded::release) itself: copies the context, writes
    /// the loaded pointer and `instance` into it, clears ANIRA_ENGINE_CALL_OWN_EXECUTOR and runs
    /// process on it, without the claim loop. For a session whose calls claim a slot
    /// (claims_instance()), whether it has an executor of its own beside or not. Returns
    /// process's status; ANIRA_ERROR_INVALID_STATE, and no engine call, over a model that was
    /// never loaded.
    anira_status run_claimed(const anira_engine_ctx& ctx, uint32_t instance) noexcept;

    /// Whether calls of this session can run on a claimed shared slot of the loaded model: a
    /// model with at least one, whether the session has an executor of its own beside or not.
    /// False over a model without a shared slot (an exclusive session's), whose calls run on
    /// the session's own executor.
    bool claims_instance() const noexcept { return m_loaded->num_instances() > 0; }

    /// Whether this session's calls run exclusively (ANIRA_PREPARE_EXCLUSIVE at its prepare):
    /// one at a time and in order, with a reset at every stream start.
    bool exclusive() const noexcept { return m_exclusive; }

    /// Whether this session has an executor of its own beside the loaded model's shared slots
    /// (ANIRA_PREPARE_OWN_EXECUTOR at its prepare), which run_own runs on.
    bool own_executor() const noexcept { return m_own_executor; }

    /// The loaded model this handle is over.
    Loaded& loaded() const noexcept { return *m_loaded; }

protected:
    Prepared(Loaded& loaded, const PrepareRequest& request) noexcept
        : m_loaded(&loaded)
        , m_exclusive(request.m_exclusive)
        , m_own_executor(request.m_own_executor) {}

    /// One inference of this session: under ANIRA_ENGINE_CALL_OWN_EXECUTOR on the session's own
    /// executor, else on the shared slot the call names (call.instance, claimed by the loaded
    /// model or by the caller). The flag arrives from run_own alone, which checks that the
    /// session has an own executor; a slot at or above the loaded model's count runs nothing
    /// (ANIRA_ERROR_INVALID_ARGUMENT). Any status but ANIRA_OK fails the chunk in the
    /// scheduler; nothing is cleared or recorded here.
    virtual anira_status process(const anira_engine_ctx& call) noexcept = 0;
    /// Re-initialises what this session keeps per stream on its own executor (the call carries
    /// ANIRA_ENGINE_CALL_OWN_EXECUTOR), right before the process of the first inference of a new
    /// stream (stateful sessions alone); a call it cannot place resets nothing. Nothing by
    /// default.
    virtual void reset(const anira_engine_ctx& call) noexcept { static_cast<void>(call); }

private:
    friend class Loaded;
    Loaded* m_loaded;
    bool m_exclusive;
    bool m_own_executor;
};

/// A loaded model whose call slots are executors of the engine (Executor): the shape of the
/// five built-in engines. do_load loads the engine's shared object, makes one executor over it
/// (the probe, whose view of the model the binding rule runs over), binds, and hands the probe
/// to adopt, which makes the executors of the shared slots with make_executor (the probe is
/// slot 0) or keeps the probe as the spare of the first session with an executor of its own
/// when the record has no shared slot, and warms every one of them up; make_executor makes one
/// more for a session with an executor of its own at its prepare. The Prepared of such a model
/// (ExecutorPrepared) runs a call that carries ANIRA_ENGINE_CALL_OWN_EXECUTOR on the session's
/// own executor and every other call on the executor of the claimed slot.
class ExecutorLoaded : public Loaded {
public:
    /// Over the engine object of the engine (the core's one per built-in engine,
    /// Core::builtin_engine), which the loaded model holds for its life: what load builds runs
    /// over what the object's init built.
    explicit ExecutorLoaded(std::shared_ptr<BuiltinEngine> engine) noexcept
        : m_engine(std::move(engine)) {}

    /// The built-in engine object; initialised by the time load ran.
    BuiltinEngine& builtin() const noexcept { return *m_engine; }

    /// The engine object's init, once per object (BuiltinEngine::ensure_init).
    void init(const anira_init_info& info) override { m_engine->ensure_init(info); }

    /// The adapter's promises on the record's provider (builtin_flags): before load, on the
    /// default record's (the CPU path).
    uint32_t flags() const noexcept override;

    /// The executor of a shared slot; the slot is below num_instances().
    Executor& executor(uint32_t instance) const noexcept { return *m_shared[instance]; }

    /// The inferences per warm-up point every executor runs over its own scratch when it is made
    /// (Executor::warm_up's `iterations`; an adapter may run more): its first-run cost
    /// (allocations, a runtime's first-call work) is paid at load or
    /// at the prepare of a session with an executor of its own, never by a stream's first
    /// chunk, and a record whose outputs the runtime cannot produce is refused there. A constant
    /// of the engine room, not the contract's warm-up.
    static constexpr uint32_t k_creation_warm_up = 1;

protected:
    /// ANIRA_ERROR_INVALID_STATE naming the engine when its object was never initialised.
    void require_initialised() const override;

    /// One more executor over the loaded object, bound as the shared ones are, not yet warmed
    /// up (the caller warms it, k_creation_warm_up): what the prepare of a session with an
    /// executor of its own takes when no spare is left. Control thread; throws
    /// anira::StatusError with the message the caller reads.
    virtual std::unique_ptr<Executor> make_executor() = 0;

    /// The end of every do_load: `probe`, the one executor do_load read the binding off (bound
    /// already), becomes the executor of shared slot 0, with one of make_executor's per further
    /// slot of the record, or, for a record without a shared slot, the spare the first session
    /// with an executor of its own takes; every one of them is warmed up here
    /// (k_creation_warm_up). Throws what make_executor and the warm-ups throw.
    void adopt(std::unique_ptr<Executor> probe);

    std::unique_ptr<Prepared> do_prepare(const PrepareRequest& request) override;

private:
    friend class ExecutorPrepared;
    std::shared_ptr<BuiltinEngine> m_engine;  ///< declared first: outlives the executors
    std::vector<std::unique_ptr<Executor>> m_shared;
    std::unique_ptr<Executor> m_spare;
};

/// The Prepared of an ExecutorLoaded: the session's own executor where it has one, which a call
/// that carries ANIRA_ENGINE_CALL_OWN_EXECUTOR runs on, and the routing of every other call to the
/// executor of the claimed slot.
class ExecutorPrepared final : public Prepared {
public:
    ExecutorPrepared(ExecutorLoaded& loaded,
                     const PrepareRequest& request,
                     std::unique_ptr<Executor> own) noexcept
        : Prepared(loaded, request), m_loaded(&loaded), m_own(std::move(own)) {}

    /// This session's own executor; NULL for a session without one.
    Executor* own() const noexcept { return m_own.get(); }

protected:
    anira_status process(const anira_engine_ctx& call) noexcept override;
    void reset(const anira_engine_ctx& call) noexcept override;

private:
    ExecutorLoaded* m_loaded;
    std::unique_ptr<Executor> m_own;
};

/// How one slot was bound to the engine's tensor on its side: the tensor's index in the
/// engine's order and the way (bind_slots).
struct SlotBinding {
    size_t m_index = 0;
    anira_binding m_binding = ANIRA_BINDING_POSITION;
};

/// The binding rule of every built-in engine, one side at a time. `export_names` are the
/// engine's tensors of the side in the engine's order (the graph order of ONNX Runtime, the
/// key order of the signature on LiteRT and TFLite, the method's argument order of LibTorch; all
/// empty strings for a side without names). A slot the entry's tensors record names
/// (TensorInfo::m_export_name) binds to the engine tensor of that name, which must exist; a
/// slot without a record binds to the engine tensor of its canonical name where the side has
/// one, else to the engine tensor at the slot's own position. Afterwards every engine tensor
/// below `required` is bound exactly once and none at or above it twice (`required` is the
/// engine's count, except where trailing engine tensors may stay unbound: a LibTorch argument
/// with a default value). Throws anira::StatusError(ANIRA_ERROR_CONFIG) naming `engine`, the
/// side, the slot and the engine's names for a record name the engine lacks, a slot whose
/// position the engine has no tensor at, a duplicate or an unbound engine tensor. Logs nothing.
std::vector<SlotBinding> bind_slots(const std::vector<TensorInfo>& slots,
                                    const std::vector<std::string>& export_names,
                                    size_t required,
                                    const char* engine,
                                    const char* side);

/// One tensor of the engine's side as the engine describes it: its name (empty for a side
/// without names), its extents with a negative extent for a dynamic one, its element type as an
/// anira_dtype (0 for one anira has no code for), the engine's own word for that type, and
/// whether its values are quantised (they mean scale * (q - zero point): TFLite and LiteRT
/// quantisation parameters, a quantised torch or ExecuTorch scalar type).
struct EngineTensor {
    std::string m_name;
    std::vector<int64_t> m_dims;
    anira_dtype m_dtype = 0;
    std::string m_type_word;
    bool m_quantised = false;
};

/// How check_engine_tensor reads the engine's extents.
enum class ExtentRule : uint8_t {
    /// A static extent must equal the record's; a dynamic (negative) one matches anything, and
    /// so does any extent on an axis the record declares data-dependent (the model decides it
    /// whatever its graph declares; ANIRA_DATA_DEPENDENT, D4).
    Exact,
    /// The engine reports the planned upper bound of every axis and marks no axis dynamic
    /// (ExecuTorch): a record extent at or below the bound matches, one above it does not.
    UpperBound,
};

/// The check of the binding rule, whichever way a slot was bound: the engine tensor's element
/// type must be the record's dtype, the ranks must agree, and every extent per `rule`. Throws
/// anira::StatusError(ANIRA_ERROR_CONFIG) naming `engine`, the side, the slot and the engine
/// tensor, with both shapes. A quantised engine tensor comes first: quantised I/O is not
/// supported (ANIRA_ERROR_NOT_SUPPORTED), refused rather than handed on as plain integers.
void check_engine_tensor(const TensorInfo& slot,
                         const EngineTensor& engine_tensor,
                         ExtentRule rule,
                         const char* engine,
                         const char* side);

/// The names of `engine_tensors`, in their order: what bind_slots takes.
std::vector<std::string> names_of(const std::vector<EngineTensor>& engine_tensors);

/// One side at load, as every built-in adapter does it: bind_slots over the names of
/// `engine_tensors`, then check_engine_tensor for every slot against the engine tensor it
/// bound. Throws what they throw.
std::vector<SlotBinding> bind_side(const std::vector<TensorInfo>& slots,
                                   const std::vector<EngineTensor>& engine_tensors,
                                   size_t required,
                                   ExtentRule rule,
                                   const char* engine,
                                   const char* side);

/// The report of two bound sides: what set_bindings takes.
Bindings bindings_of(const std::vector<SlotBinding>& inputs,
                     const std::vector<SlotBinding>& outputs);

/// The memory of a descriptor a built-in adapter can hand its engine as one packed block:
/// host memory (pageable or page-locked), of `dtype`, not planar, `expected` elements, and
/// packed row-major strides (all zero, or the row-major strides themselves; the stride of an
/// axis of extent 1 is never stepped and may be anything), at byte_offset from the base. NULL
/// for anything else, a NULL base included.
void* host_packed(const anira_tensor& tensor, anira_dtype dtype, size_t expected) noexcept;

/// Whether `data` starts on an `alignment` boundary (a power of two): what an engine that binds
/// memory in place checks per call, since no tensor is assumed to be anira's own buffer.
inline bool aligned_to(const void* data, size_t alignment) noexcept {
    return (reinterpret_cast<uintptr_t>(
                data) &  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            (alignment - 1)) == 0;
}

/// The dtype rule of a built-in adapter at load: throws anira::StatusError
/// (ANIRA_ERROR_NOT_SUPPORTED) naming `engine` and the first tensor of the record (inputs,
/// then outputs) whose dtype `carries` refuses, an engine's limit and no configuration error.
void require_dtypes(const Model& model, const char* engine, bool (*carries)(anira_dtype) noexcept);

/// The float32 rule of an adapter that binds float32 alone: require_dtypes over float32.
void require_f32(const Model& model, const char* engine);

/// The bound rule of a built-in adapter at load: a built-in adapter runs every call at or below
/// its template (CallSlot, the executor's blocks and buffers), so every extent of every template
/// must be positive. Throws anira::StatusError(ANIRA_ERROR_NOT_SUPPORTED) naming `engine` and
/// the first slot (inputs, then outputs) with an extent that is not (an unbounded Time extent,
/// D3's pass-through), its axis and the extent. An output's data-dependent axis is no template
/// extent: its capacity is each call's (call_extents).
void require_bounded(const Model& model, const char* engine);

/// The rule of an engine that takes no output whose extent the model decides (D4: every
/// built-in engine but ONNX Runtime and LibTorch, and a registered engine): throws
/// anira::StatusError(ANIRA_ERROR_NOT_SUPPORTED) naming `engine` and the first output with a
/// data-dependent axis (TensorInfo::data_dependent_axis), its axis. Run at load, before
/// require_bounded.
void require_no_data_dependent(const Model& model, const char* engine);

}  // namespace anira::engine

#endif  // ANIRA_ENGINES_ADAPTER_H
