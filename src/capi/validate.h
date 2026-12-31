/*
 * The validator of the 3.x configuration (section 2 of the v3 design): every rule a model
 * config, its contract and the pipeline's candidates must meet, in order (axes, roles,
 * windows, layouts, extensions, declared state, entries against candidates), and what it
 * derives from a configuration that passed: the resolved extents, channels, hops and anchor
 * of every tensor spec (DerivedSpec), the plan table (PlanKey, matching_plans: a model entry
 * on a provider per plan, and the default-set rule), and the per-slot facts it resolves from
 * the contract and the model (ring dtypes, host domains, declared state pairs). What the
 * pipeline's processor and engines mean to it arrives as ProcessorFacts and EngineFacts. It is what
 * anira_handler_create and anira_handler_prepare run before anything is loaded, once per
 * variant of the inference stage, each variant compared with the first (check_same_form: the
 * variants of a stage have one form); the C handler keeps what it derived at prepare (every
 * variant's derivation in anira_handler::m_variant_derived, the form they share in
 * anira_handler::m_derived), and the session reads the form for as long as it lives. Private
 * to src/capi (the scheduler's .cpp files and the tests reach it through the src/ include
 * directory).
 *
 * Every function here throws anira::StatusError (the status the C boundary returns, with the
 * message the caller reads); the exported entries catch at the boundary and say it once.
 * Nothing here logs.
 */
#ifndef ANIRA_CAPI_VALIDATE_H
#define ANIRA_CAPI_VALIDATE_H

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "handles.h"

namespace anira {
/// The ring dtype of every slot (src/scheduler/HardStream.h).
struct RingDtypes;
/// A latency per output tensor replacing the computed one (the same header).
struct CustomLatencies;
}  // namespace anira

namespace anira::capi {

/// ceil(a / b) for a >= 0, b > 0.
inline int64_t ceil_div(int64_t a, int64_t b) noexcept ANIRA_NONBLOCKING {
    return (a / b) + (a % b != 0 ? 1 : 0);
}

/// ceil(value * num / den) for value >= 0 and num, den > 0, without a product past int64 on the
/// way; -1 where the result passes int64. A count scaled by a time ratio and rounded up.
inline int64_t ceil_scaled(int64_t value, int64_t num, int64_t den) noexcept ANIRA_NONBLOCKING {
    const int64_t whole = value / den;
    const int64_t rest = value % den;
    if (whole > INT64_MAX / num || rest > INT64_MAX / num) { return -1; }
    const int64_t covered = whole * num;
    const int64_t more = ceil_div(rest * num, den);
    return covered > INT64_MAX - more ? -1 : covered + more;
}

/// a * b of non-negative operands; nothing where it passes int64.
inline std::optional<int64_t> checked_product(int64_t a, int64_t b) noexcept ANIRA_NONBLOCKING {
    if (a != 0 && b > INT64_MAX / a) { return std::nullopt; }
    return a * b;
}

/// What the validator derives for one tensor spec.
struct DerivedSpec {
    std::vector<int64_t> m_dims;            ///< the spec's extents, a dynamic Time extent resolved
    anira_dtype m_dtype = ANIRA_DTYPE_F32;  ///< the spec's dtype: the model tensor's, and the
                                            ///< element type of its chunk buffer
    int64_t m_channels = 1;                 ///< Streamed: the Channel axis extent, 1 without one;
                                            ///< Static and Buffer: 1 (the tag names an axis there)
    /// A Streamed tensor, and a Buffer tensor whose Time axis the job sets (it has one, not
    /// ANIRA_DATA_DEPENDENT): the window in effect, [m_window_min, m_window_max] and m_overlap
    /// (always 0 on a Buffer); 0, 0, 0 for every other tensor. The spec's when it declares one
    /// (window_min > 0); else derived (m_window_derived): from a fixed Time extent E the fixed
    /// window E, from a dynamic one the flexible window [1, ANIRA_UNBOUNDED], overlap 0 either
    /// way. The spec itself is never written, so a model config written back keeps whether it
    /// declared a window.
    int64_t m_window_min = 0;
    int64_t m_window_max = 0;
    int64_t m_overlap = 0;
    bool m_window_derived = false;
    /// The spec's window quantum on a tensor with a window: the legal windows are its multiples
    /// inside [m_window_min, m_window_max]; 0 for none, a declared 1 included (the one spelling
    /// every reader compares); check_spec refused a window that holds no multiple.
    int64_t m_window_quantum = 0;
    /// Streamed only: the window each inference runs at, a fixed one as it is, a flexible one at
    /// the smallest anchor hop the model allows (Derived::m_anchor_hops); 0 on a Buffer.
    int64_t m_window_used = 0;
    int64_t m_hop = 0;  ///< Streamed: window_used - overlap; Static, State and Buffer: 0
    /// A Streamed tensor whose hop follows the anchor hop (the anchor, a tensor with a declared
    /// time ratio, a flexible window): its hop is the anchor hop times m_follow_num / m_follow_den,
    /// the ratio reduced (1/1 for the anchor and for a flexible window without a ratio). 0 / 0 for
    /// a tensor that keeps its own hop (a fixed window without a declared ratio) and for every
    /// tensor of another role (window_at_anchor_hop).
    int64_t m_follow_num = 0;
    int64_t m_follow_den = 0;
    std::optional<size_t> m_time_axis;  ///< the Time axis, when the spec has one
};

/// The anchor hops a model allows (D31): every hop T with T = m_first + i * m_step up to m_last,
/// the joint grid of the time ratios' denominators and of the window quanta of every Streamed
/// tensor that follows the anchor hop, within each such tensor's window. A Hard session's calls
/// run legal anchor hops only. All 0 for a model without a Streamed anchor.
struct AnchorHops {
    int64_t m_first = 0;  ///< the smallest legal anchor hop
    int64_t m_step = 0;   ///< the distance between two legal ones; 0 where m_first is the only one
    int64_t m_last = 0;   ///< the largest; INT64_MAX where no window bounds it

    /// Whether more than one anchor hop is legal: the windows that follow it vary per call.
    bool varies() const noexcept ANIRA_NONBLOCKING { return m_last > m_first; }

    /// Whether no window bounds the hops (m_last INT64_MAX): under an Async contract a
    /// pass-through, every job one window at its own extent.
    bool unbounded() const noexcept ANIRA_NONBLOCKING { return m_last == INT64_MAX; }

    /// Whether `hop` is a legal anchor hop: on the grid, from m_first to m_last.
    bool legal(int64_t hop) const noexcept ANIRA_NONBLOCKING {
        if (m_first <= 0 || hop < m_first || hop > m_last) { return false; }
        return m_step <= 0 ? hop == m_first : (hop - m_first) % m_step == 0;
    }

    /// The largest legal anchor hop at or below `bound`; 0 below m_first.
    int64_t at_or_below(int64_t bound) const noexcept ANIRA_NONBLOCKING {
        if (m_first <= 0 || bound < m_first) { return 0; }
        if (m_step <= 0) { return m_first; }
        const int64_t top = bound < m_last ? bound : m_last;
        return m_first + ((top - m_first) / m_step * m_step);
    }

    /// The smallest legal anchor hop at or above `hop`; 0 where none is (above m_last).
    int64_t at_or_above(int64_t hop) const noexcept ANIRA_NONBLOCKING {
        if (m_first <= 0 || hop > m_last) { return 0; }
        if (hop <= m_first) { return m_first; }
        if (m_step <= 0) { return 0; }
        const int64_t steps = ceil_div(hop - m_first, m_step);
        if (steps > (INT64_MAX - m_first) / m_step) { return 0; }
        const int64_t next = m_first + (steps * m_step);
        return next > m_last ? 0 : next;
    }

    /// These hops under a cap of `cap`: the largest legal at or below it the last (an Async
    /// contract's window_max on the anchor's hop, D3's effective maximum); a cap below m_first
    /// leaves no hop (all 0).
    AnchorHops capped(int64_t cap) const noexcept ANIRA_NONBLOCKING {
        const int64_t last = at_or_below(cap);
        if (last == 0) { return {}; }
        return {.m_first = m_first, .m_step = last > m_first ? m_step : 0, .m_last = last};
    }

    bool operator==(const AnchorHops& other) const = default;
};

/// One plan of the table the validator derives: a model entry on a provider. A row is a plan
/// once per candidate that names its engine (a built-in one, or the custom id) and a provider
/// the entry accepts: any for a neutral entry, its pin alone for a pinned one (models[].engine
/// with a suffix, anira_model_config_set_model_provider); with no candidate list a row is one
/// plan, on its pin or on ANIRA_PROVIDER_CPU. The provider is the plan's, in the engine's
/// vocabulary: a value of the enum, or ANIRA_PROVIDER_CUSTOM with a custom name.
struct PlanKey {
    size_t m_row = 0;  ///< the models[] index
    anira_provider m_provider = ANIRA_PROVIDER_CPU;
    std::string m_provider_id;  ///< a custom provider's name; empty for one the enum names

    bool operator==(const PlanKey& other) const = default;
};

/// What the validator derives for one model config under one (optional) Hard contract.
struct Derived {
    std::vector<DerivedSpec> m_inputs;
    std::vector<DerivedSpec> m_outputs;
    std::vector<size_t> m_rows;    ///< the models[] indices that survived the candidate filter
                                   ///< (a plan of at least one candidate), in entry order
    std::vector<PlanKey> m_plans;  ///< the plan table: the plans of every surviving row, in
                                   ///< entry order and, within a row, candidate order; the
                                   ///< dense plan index of the handler is the position here
    /// Whether the model has an anchor: false for a model with neither a Streamed tensor nor a
    /// Buffer input whose Time axis the job sets (an image model), which only an Async contract
    /// runs; the two fields below then name input 0 and mean nothing.
    bool m_has_anchor = true;
    bool m_anchor_named = false;  ///< false: the first Streamed input, else the first Streamed
                                  ///< output (2.x k_first_streamable), else the first Buffer
                                  ///< input whose Time axis the job sets
    /// The anchor: a Streamed tensor, or (without a contract, and under Async) a Buffer tensor
    /// whose Time axis the job sets, which has no anchor hops (m_anchor_hops).
    bool m_anchor_is_input = true;
    size_t m_anchor_index = 0;
    /// The anchor hops the model allows (a Streamed anchor's; all 0 otherwise).
    AnchorHops m_anchor_hops;
    /// The model carries state from one inference to the next: a stateful model, or one with a
    /// declared State pair, whatever it says (the state of inference k is the input of
    /// inference k + 1, which also serialises the processor runner's feed, capture and
    /// re-initialisation of the state). So the handler's inferences run one at a time and in
    /// order on a loaded model with no shared call slot, its engine resets at every stream
    /// start (ANIRA_PREPARE_EXCLUSIVE), its session under worker execution has the dispatch
    /// gate, and its variants agree on it (the form rule).
    bool m_stateful = false;
};

/// What a pipeline's processor means to the validator (processor_facts() of processor.h builds it
/// from the carrier; no processor is the default everywhere).
struct ProcessorFacts {
    /// The processor fills pre_process: it pops the input rings itself, so the ring dtype of an
    /// input may differ from its spec's dtype (the processor takes the difference on itself).
    bool m_fills_pre = false;
    /// The processor fills post_process: the same for the ring dtype of an output.
    bool m_fills_post = false;
    /// The processor as a consumer when it declares consumed kinds, named after it (m_name points
    /// into the carrier, which outlives the facts); it joins the consumed-or-fail walk behind
    /// anira's own adapters. Empty otherwise.
    std::vector<ExtConsumer> m_consumers;
};

/// What a pipeline's custom engines mean to the validator (engine_facts() of engine.h
/// builds it from the pipeline's engines; NULL is the bridge's case, which has no pipeline:
/// anira.v2.custom is the one custom id then, served by the 2.x pass-through).
struct EngineFacts {
    /// The ids of the pipeline's engines: a custom row naming one is a plan on the 2.x CUSTOM
    /// backend, resolved by row like every plan; a custom row naming none of them,
    /// anira.v2.custom included, is refused at create.
    std::vector<std::string> m_ids;
    /// One consumer per registered engine that declares consumed kinds, keyed by its id
    /// (m_engine_id; m_name is the id too, pointing into the carrier, which outlives the
    /// facts): it joins the consumed-or-fail walk beside the processor's consumer, reading its
    /// "model:" kinds from its own entries and its other kinds from any host, while it is a
    /// candidate. Empty otherwise.
    std::vector<ExtConsumer> m_consumers;
    /// The providers list of each engine, beside m_ids (the descriptor's words, empty for an
    /// engine without a list): where a neutral entry of the engine runs under the default set
    /// (home_provider).
    std::vector<std::vector<std::string>> m_providers;
    /// The flags of each engine's descriptor, beside m_ids: ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL
    /// admits a model entry of the engine without a source.
    std::vector<uint32_t> m_flags;
};

/// The consumers a pipeline declares, in one vector: the processor's, then one per registered
/// engine that declares kinds (either may be NULL). What the extension walk of validate and
/// the plan report's consumer column read.
std::vector<ExtConsumer> pipeline_consumers(const ProcessorFacts* processors,
                                            const EngineFacts* engines);

/// Whether a candidate names an engine: a built-in engine by its value, a custom engine by its
/// id (ANIRA_ENGINE_CUSTOM with an engine_id keeps the custom rows of that name); NULL keeps
/// everything (the bridge's rule). The engine rule alone, what the extension walk keys a
/// consumer by; the provider is not read.
bool engine_is_candidate(anira_engine engine,
                         const std::string& engine_id,
                         const anira_backend_id* candidates,
                         uint32_t num_candidates) noexcept;

/// The plans of one model entry under the candidates (PlanKey): one per candidate naming its
/// engine whose provider the entry accepts, in candidate order, an equal provider once; with
/// a NULL list one plan, on the entry's pin or on ANIRA_PROVIDER_CPU. Under the default
/// set (default_set: the list anira_pipeline_add_inference built for a NULL one, every engine
/// on the CPU path and every pin) an entry whose engine is named is one plan too, on
/// its pin or on its engine's home provider (home_provider: the CPU path for a built-in
/// engine and for a custom engine that serves it, else the custom engine's first listed
/// provider), whatever else the list names. Empty for an entry no candidate runs.
std::vector<PlanKey> matching_plans(size_t row_index,
                                    const ModelEntry& row,
                                    const anira_backend_id* candidates,
                                    uint32_t num_candidates,
                                    bool default_set = false,
                                    const EngineFacts* engines = nullptr);

/// Where a neutral entry runs under the default set: ANIRA_PROVIDER_CPU for a built-in engine
/// and for a custom engine that serves it (no providers list, or "cpu" in it), else the
/// custom engine's first listed provider. `engines` NULL, or an id it lacks: the CPU path.
PlanKey home_provider(size_t row_index, const ModelEntry& row, const EngineFacts* engines);

/// Whether a model entry is a plan of the candidates (matching_plans is not empty): what the
/// extension walk keys an entry by.
bool row_is_candidate(const ModelEntry& row,
                      const anira_backend_id* candidates,
                      uint32_t num_candidates);

/// Whether this build carries an adapter for a built-in engine (enabled_engines() names it);
/// false for ANIRA_ENGINE_CUSTOM, whose rows are served by the pipeline's registered engines.
bool engine_enabled(anira_engine engine);

/// The engine's extents of one slot under one row: the spec's derived extents (its dynamic
/// Time extent resolved) reordered by the row's layout for the slot (layout.h engine_dims), or
/// those extents themselves for a row without a layout for it. What the row's engine is handed
/// for the slot.
std::vector<int64_t> engine_dims_of(const anira_tensor_spec& spec,
                                    const DerivedSpec& derived,
                                    const std::vector<uint32_t>& layout);

/// The index of a slot's Time axis among the engine's extents of engine_dims_of: the spec's own
/// index for a row without a layout for the slot, else the engine axis the layout takes it to.
/// None for a spec without a Time axis, and for a layout that leaves it out.
std::optional<size_t> engine_time_axis(const DerivedSpec& derived,
                                       const std::vector<uint32_t>& layout);

/// The hop a tensor that follows the anchor hop (DerivedSpec::m_follow_den above 0) advances under
/// the anchor hop `anchor_hop`: anchor_hop * m_follow_num / m_follow_den, saturated at INT64_MAX.
/// Its own hop (m_hop) for a tensor that keeps its own hop, and 0 for one without a stream.
int64_t hop_at_anchor_hop(const DerivedSpec& derived, int64_t anchor_hop) noexcept;

/// The anchor's derivation (Derived::m_anchor_is_input, m_anchor_index): the tensor whose Time
/// axis is the model's clock; none for a model without an anchor (Derived::m_has_anchor) or an
/// index its side does not hold. The one lookup of every reader of the anchor's facts.
const DerivedSpec* anchor_spec(const Derived& derived) noexcept;

/// The window a tensor that follows the anchor hop (DerivedSpec::m_follow_den above 0) runs at
/// under the anchor hop `anchor_hop`: its hop there (hop_at_anchor_hop) plus its overlap, saturated
/// at INT64_MAX. Its own window_used for a tensor that keeps its own hop.
int64_t window_at_anchor_hop(const DerivedSpec& derived, int64_t anchor_hop) noexcept;

/// The anchor's window at the anchor hop `anchor_hop` (window_at_anchor_hop of anchor_spec), the
/// length D34's estimate and the plan row's measured points count in; the hop itself for a model
/// without an anchor.
int64_t anchor_window_at(const Derived& derived, int64_t anchor_hop) noexcept;

/// The anchor hops the calls of a Hard session can run (D22): the smallest legal one
/// (Derived::m_anchor_hops), the step between two legal ones and the largest one a call can hold.
/// Before a call fewer anchor elements than the smallest wait (each call runs every window its
/// elements allow), and one call brings at most ceil(host_block_max) of them, so the largest is the
/// largest legal anchor hop at or below the smallest - 1 + ceil(host_block_max). A derivation
/// without anchor hops (a model without a Streamed anchor, or one a test built without the
/// validator) runs the anchor's own hop, 0 for an anchor without a stream; the smallest twice, and
/// no step, without host blocks or where only one hop is legal.
///
/// Each call runs the largest legal windows its elements allow (D22, the design document's window
/// semantics): the anchor elements accumulate until the smallest legal anchor hop, and every window
/// is then the largest legal one at or below what has accumulated, at most the largest a call
/// holds (next_hop), one after the other over what remains, until fewer than the smallest are
/// left. The three members are plain arithmetic over integers: no allocation, no lock, the driver
/// thread's.
struct CallAnchorHops {
    int64_t m_smallest = 0;
    int64_t m_step = 0;  ///< between two legal anchor hops; 0 where the calls run one
    int64_t m_largest = 0;

    /// Whether the calls of the session may run windows of more than one length.
    bool varies() const noexcept { return m_largest > m_smallest; }

    /// The anchor hop of the next window over `available` anchor elements: the largest legal one
    /// at or below them, at most m_largest; 0 (no window) below m_smallest.
    int64_t next_hop(int64_t available) const noexcept;

    /// The windows the calls form one after the other over `available` anchor elements (next_hop
    /// over what each leaves), counted up to `at_most`.
    int64_t windows_over(int64_t available, int64_t at_most) const noexcept;

    /// The most windows one call forms when it brings at most `brought` anchor elements beside the
    /// fewer than m_smallest that may wait, whatever waits: a bound over every count windows_over
    /// gives for at most m_smallest - 1 + `brought` elements. Several of the largest, one between,
    /// and, where the step passes the smallest, the smallest ones a remainder below the step
    /// still holds.
    int64_t most_windows(int64_t brought) const noexcept;

    /// The most anchor elements one call holds when it brings at most `brought`: fewer than
    /// m_smallest waiting beside them, m_smallest - 1 + `brought`, saturated at INT64_MAX. What
    /// most_windows() and the time of a call's windows (D34) count over.
    int64_t held(int64_t brought) const noexcept;

    /// The legal anchor hop nearest the middle of m_smallest and m_largest (the lower of two
    /// equally near), the middle length D34's warm-up measures; 0 where no legal anchor hop lies
    /// strictly between the two (the calls run one or two lengths).
    int64_t middle_hop() const noexcept;

    /// The Time axis (in the spec's order) of `derived` where its extent varies with the calls:
    /// they vary (varies()) and it is a Streamed tensor that follows the anchor hop, which is then
    /// a flexible window on a dynamic Time axis (every Streamed tensor follows where the calls
    /// vary); none otherwise. The one test of every place that sets such a tensor's extent at an
    /// anchor hop: the engine's load record, the chunks, the prepare record's templates.
    std::optional<size_t> varying_time_axis(const DerivedSpec& derived) const noexcept {
        if (!varies() || derived.m_follow_den <= 0) { return std::nullopt; }
        return derived.m_time_axis;
    }
};
CallAnchorHops call_anchor_hops(const Derived& derived, const HardContract& hard) noexcept;

/// A Streamed or a Buffer tensor of a model whose window is flexible (window_min below window_max,
/// declared or derived, on a dynamic Time axis): the promise that the model runs any legal length
/// per call (D31; a Buffer is an Async job's whole tensor, whose extent is the call's, D3). The
/// first one, inputs before outputs, or none. The pointers point into the model and the
/// derivation it was found in.
struct FlexibleWindow {
    bool m_is_input = true;
    size_t m_slot = 0;
    const anira_tensor_spec* m_spec = nullptr;
    const DerivedSpec* m_derived = nullptr;
};
std::optional<FlexibleWindow> first_flexible_window(const anira_model_config& model,
                                                    const Derived& derived);

/// A flexible window as a refusal names it: "input slot 0 'in' declares the flexible window
/// [1, unbounded] (derived: its Time axis is dynamic), the promise that the model runs any legal
/// length per call".
std::string flexible_window_text(const FlexibleWindow& flexible);

/// The lower-case engine name of the JSON vocabulary, or the custom id.
/// The row's engine in a message (words.h engine_label over its two fields).
std::string engine_label(const ModelEntry& row);

/// The engines this build carries an adapter for, in anira_engine order.
std::vector<anira_engine> enabled_engines();

/// Runs every section-2 rule the 2.x runtime can honour, in order, and derives the
/// per-tensor quantities; contract may be NULL (no contract rule runs, and the anchor rules are
/// the Async contract's, which admit a Buffer anchor and a model without one). The anchor hops
/// (Derived::m_anchor_hops) are the model's own, whatever the contract: no host block pins a
/// flexible window, whose window_used is the one at the smallest legal anchor hop. Under a Hard
/// contract a Streamed tensor that keeps its own hop (a fixed window without a declared time
/// ratio) is refused beside anchor hops that vary. The candidates narrow
/// the model entries and make the plan table
/// (Derived::m_plans): NULL keeps every row as one plan (the bridge's rule; the handler always
/// names its set), a built-in engine keeps its rows, ANIRA_ENGINE_CUSTOM with an engine_id
/// keeps the custom rows of that name, and a row is a
/// plan once per candidate whose provider it accepts (matching_plans; under the default set,
/// default_set, one plan per row on its pin or on the CPU path). Throws StatusError with
/// ANIRA_ERROR_CONFIG for a rule the configuration breaks (no surviving row among them)
/// and ANIRA_ERROR_NOT_SUPPORTED for what the 2.x runtime cannot do. `processors` is what the
/// pipeline's processor adds (NULL: no processor, the bridge's case): the ring dtype rule
/// relaxes for a side whose phase the processor fills, and the processor's consumed kinds join the
/// extension walk. `engines` are the pipeline's registered engines (NULL: none, the bridge's
/// case): a custom row naming one of their ids is a plan, and their consumed kinds join the
/// walk; a custom row naming no registered id is ANIRA_ERROR_NOT_SUPPORTED, anira.v2.custom
/// included (without engines, the bridge, that id alone is served). A registered row's path is
/// never opened here: the engine's prepare decides.
void validate(const anira_model_config& model,
              const anira_contract* contract,
              const anira_backend_id* candidates,
              uint32_t num_candidates,
              Derived& out,
              const ProcessorFacts* processors = nullptr,
              const EngineFacts* engines = nullptr,
              bool default_set = false);

/// The form rule of an inference stage: every variant derives the form of the first one, so
/// that nothing of the stream depends on which variant runs (one set of rings, one chunk pool,
/// one set of State buffers, one latency model). Compares what the validator derived for the
/// variant `other_variant` under the contract the first was derived under: the number of tensors
/// per side and, at every position, the role, the canonical name, the dtype, the resolved extents,
/// the channel count, the window in effect (its minimum, its maximum, the overlap, the window
/// quantum, 0 and 1 alike, and the window it runs at), the hop and the Time
/// axis; then the anchor (or that there is none), the range of anchor hops, the State
/// pairs (which output feeds which input) and whether the model is stateful; and, for a
/// stateless model, max_instances. The comparison is on the resolved quantities,
/// so two configs that spell a window differently (declared against derived from the Time
/// extent) and resolve to the same one are variants; max_instances alone is compared as
/// declared, before the pool resolves it: ANIRA_INSTANCES_AUTO equals ANIRA_INSTANCES_AUTO and
/// no count, since the latency is computed for one instance count and a variant with fewer
/// would run below it. A stateful model's handler runs one inference at a time whatever its
/// variants declare, so the value is not compared there. Never compared, free per variant: the
/// model entries (engines, providers, files or bytes), their layouts and binding names, the
/// extensions, default_engine and default_provider and the internal latency. Throws
/// StatusError with ANIRA_ERROR_CONFIG naming the variant, the property and both values, and
/// for a tensor's property the side, the slot and the tensor's canonical name.
/// `other_variant` and `first_variant` are the two variants' indices in the stage, which the
/// message names them by: the first one is variant 0 unless a handler removed that one.
void check_same_form(const anira_model_config& first,
                     const Derived& first_derived,
                     const anira_model_config& other,
                     const Derived& other_derived,
                     size_t other_variant,
                     size_t first_variant = 0);

/// The form of the stream alone: a derivation's tensors, anchor and statefulness without its
/// rows and plans, which are one variant's own. What a handler over several variants keeps
/// beside each variant's derivation and its session reads by reference.
Derived form_of(const Derived& derived);

/// The ring dtype of every slot: two vectors sized to the model's input and output lists,
/// each slot's spec's dtype, then each entry of the Hard contract's ring dtypes resolved
/// by tensor name into its slot. Run validate first: it refuses a name that matches no
/// tensor, a non-Streamed tensor, and a dtype other than the spec's (nothing converts) unless
/// a processor fills the phase that moves that ring.
anira::RingDtypes ring_dtypes_of(const anira_contract& contract, const anira_model_config& model);

/// The declared stream latency of every output slot (anira_contract_hard_set_latency), what the
/// C prepare hands the scheduler: one entry per tensor of the model's output list, -1 (the
/// computed figure) everywhere, then each entry of the Hard contract's latencies resolved by
/// tensor name into its slot; exact on every platform, since a figure is at most INT32_MAX.
/// Run validate first: it refuses a name that matches no tensor, an input, a non-Streamed
/// output and a figure below the spec's latency.
anira::CustomLatencies latencies_of(const anira_contract& contract,
                                    const anira_model_config& model);

/// The declared host-end domain of every slot (anira_contract_set_host_domain): two vectors
/// sized to the model's input and output lists, ANIRA_DOMAIN_HOST everywhere, then each entry
/// of the contract's host domains resolved by tensor name into its slot. What the plan report's
/// slot rows carry as from_domain of an input and to_domain of an output, against the engine's
/// domain on the other side. Run validate first: it refuses a name that matches no tensor and,
/// in this pre-release, any domain but ANIRA_DOMAIN_HOST.
struct HostDomains {
    std::vector<anira_domain> m_inputs;
    std::vector<anira_domain> m_outputs;
};
HostDomains host_domains_of(const anira_contract& contract, const anira_model_config& model);

/// One declared state pair (ANIRA_ROLE_STATE) as slots: the State input and the State output
/// it is fed from, each the tensor's position in the model config's list of its side.
struct StateLink {
    size_t m_input = 0;
    size_t m_output = 0;
};

/// The declared state pairs of a model, in the order of the State inputs: what the handler
/// pairs its two port vectors by at anira_handler_create (the two halves name each other).
/// Empty for a model without State specs. Run validate first: it refuses a State input without
/// a source, a source that names no State output, a State output named by no input or by two,
/// and two halves of unequal dtype or shape.
std::vector<StateLink> state_links(const anira_model_config& model);

/// The consumed-or-fail walk over a context config's extension bag alone (the model,
/// contract and spec bags are walked at anira_handler_create and prepare). Throws
/// StatusError with ANIRA_ERROR_EXTENSION_UNKNOWN / _UNCONSUMED naming the kind.
void check_context_extensions(const anira_context_config& config);

}  // namespace anira::capi

#endif  // ANIRA_CAPI_VALIDATE_H
