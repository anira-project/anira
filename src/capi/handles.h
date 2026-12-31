#ifndef ANIRA_CAPI_HANDLES_H
#define ANIRA_CAPI_HANDLES_H

/*
 * The bodies of the opaque configuration handles of anira/abi/config.h. Private to
 * src/capi (and the tests through the src/ include directory): the layouts never enter
 * the ABI, which is what lets them change in any release. Every C setter is a thin,
 * firewalled wrapper over a member here, so the JSON loaders and the validator share the
 * same code paths.
 */

#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/log.h>
#include <anira/abi/ticket.h>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "ext_registry.h"

namespace anira::capi {

/// The model config as the compact JSON text anira_model_config_to_json writes (json.cpp): the
/// whole variant, every entry, spec and extension, in a canonical order. What a custom engine's
/// loaded model is pooled by beside its record (engine::Model::m_variant), since its load may
/// read any of it.
std::string model_config_json(const anira_model_config& model);

/// Re-arms the once-per-process Warning of an upgraded version 2 document, so that the next
/// upgrade warns again: a test's hook (a test binary that runs as one process upgrades many).
void rearm_upgrade_warning() noexcept;

/// One axis of a tensor spec; written says whether set_axis touched the slot.
struct Axis {
    anira_axis_tag m_tag = ANIRA_AXIS_ANY;
    int64_t m_extent = 0;
    bool m_written = false;
};

/// Model bytes with their ownership: COPY holds a private copy, BORROW points at the
/// caller's memory and fires the release callback exactly once, when the last carrier
/// (the config, and every handler's copy of it) dies.
class BytesCarrier {
public:
    BytesCarrier(const void* bytes,
                 size_t size,
                 anira_bytes_ownership ownership,
                 anira_bytes_release_fn release,
                 void* ctx);
    ~BytesCarrier();
    BytesCarrier(const BytesCarrier&) = delete;
    BytesCarrier& operator=(const BytesCarrier&) = delete;

    const void* data() const noexcept { return m_bytes; }
    size_t size() const noexcept { return m_size; }
    anira_bytes_ownership ownership() const noexcept { return m_ownership; }
    /// The content hash of the bytes (anira::content_hash, XXH64), computed at the first call
    /// and kept: what the model's figure keys a bytes model by (FigureKey), so that identical
    /// bytes are one model whoever owns them. Thread-safe; it runs at prepare, never on a
    /// real-time path.
    uint64_t content_hash() const;

private:
    mutable std::once_flag m_hashed;
    mutable uint64_t m_hash = 0;
    std::vector<unsigned char> m_copy;
    const void* m_bytes = nullptr;
    size_t m_size = 0;
    anira_bytes_ownership m_ownership = ANIRA_BYTES_COPY;
    anira_bytes_release_fn m_release = nullptr;
    void* m_ctx = nullptr;
};

/// What one entry's file calls a tensor and how it holds its axes (section 5): the
/// JSON file's models[].tensors record, keyed by the spec's canonical name.
struct TensorBinding {
    std::string m_name;              ///< the export's name; empty = bind positionally
    std::vector<uint32_t> m_layout;  ///< engine axis k = spec axis m_layout[k]; empty = identity
};

/// One models[] entry: a built-in engine or a custom engine id, a path or bytes, the
/// canonical -> export tensor names, and its extensions (host "model"). Both pairs keep the
/// pair rule: an id if and only if the value is CUSTOM.
struct ModelEntry {
    anira_engine m_engine = ANIRA_ENGINE_NONE;
    std::string m_engine_id;  ///< non-empty for a custom engine, m_engine ANIRA_ENGINE_CUSTOM
    /// The provider the entry is pinned to (anira_model_config_set_model_provider): the enum's,
    /// or CUSTOM with m_provider_id for a custom one; NONE and empty for a neutral entry,
    /// which runs on any provider of its engine.
    anira_provider m_provider = ANIRA_PROVIDER_NONE;
    std::string m_provider_id;
    std::string m_path;  ///< kept for to_json even after set_model_bytes
    std::shared_ptr<BytesCarrier> m_bytes;
    std::map<std::string, TensorBinding> m_tensors;
    ExtBag m_ext;

    bool is_custom() const noexcept { return !m_engine_id.empty(); }
    bool has_bytes() const noexcept { return m_bytes != nullptr; }
    bool is_pinned() const noexcept {
        return m_provider != ANIRA_PROVIDER_NONE || !m_provider_id.empty();
    }
};

/// The platform's default wait strategy, of every wait: an idle inference thread's for work (its
/// thread group's idle wait, what a context config that sets none answers) and the driver thread's
/// for a result (driver_wait, anira_contract_create_hard stores it). BLOCKING natively (#302: the
/// backoff's spin, then a sleep on a semaphore); SPIN_BACKOFF on WebAssembly, where the driver
/// thread (the audio worklet, the page's main thread) may not block and an idle Wasm Worker parks
/// on the core's wake word under either.
#ifdef __EMSCRIPTEN__
inline constexpr anira_wait_strategy k_default_wait = ANIRA_WAIT_SPIN_BACKOFF;
#else
inline constexpr anira_wait_strategy k_default_wait = ANIRA_WAIT_BLOCKING;
#endif

/// The Hard (real-time) half of a contract: the host blocks, the budget, the warmup, the miss
/// policy, the driver ratio and the driver's wait, which the session reads by reference.
/// Namespace-level (not nested in anira_contract): clang parses a nested class's default
/// member initializers only once the enclosing class is complete, which would leave
/// std::variant without a default constructor.
struct HardContract {
    /// The host blocks, in elements of the anchor tensor: both 0 (unset) or both finite and > 0,
    /// fractional ones included (host_blocks_refusal).
    double m_host_block_min = 0.0;
    double m_host_block_max = 0.0;
    /// The quantum of the host block range, in elements of the anchor tensor
    /// (anira_contract_hard_set_host_block_quantum, the JSON key "host_block_quantum"): 0, the
    /// default, declares none: the quantum is one anchor element, or host_block_min where that is
    /// smaller. A range's blocks are its two ends and every multiple of the quantum between them
    /// (LatencyCalculator::block_grid). A fixed contract's one block is what it is, whatever the
    /// quantum (host_block_quantum_refusal).
    double m_host_block_quantum = 0.0;
    double m_host_rate = 0.0;
    anira_budget_kind m_budget = ANIRA_BUDGET_MEASURED;
    double m_budget_ms = 0.0;
    anira_warmup_mode m_warmup = ANIRA_WARMUP_UNTIL_STABLE;
    uint32_t m_warmup_iterations = 0;
    anira_miss_policy m_on_miss = ANIRA_MISS_BYPASS;
    /// The backup function of ANIRA_MISS_CALLBACK and its user_data: the host's pair, copied
    /// with the contract (the snapshot of prepare included) and never owned. A contract parsed
    /// from JSON has none; prepare refuses the policy without a function.
    anira_miss_fn m_miss_fn = nullptr;
    void* m_miss_user_data = nullptr;
    /// The share of each host block's period the driver thread may spend on inference, running
    /// it or waiting for it (anira_contract_hard_set_driver_ratio, the JSON key "driver_ratio"):
    /// ANIRA_DRIVER_RATIO_AUTO, the default, or 0 to 1 (valid_driver_ratio). The handler's
    /// snapshot holds it resolved (resolved_driver_ratio), so the session, the latency
    /// calculation and an added variant read a share from 0 to 1.
    double m_driver_ratio = ANIRA_DRIVER_RATIO_AUTO;
    /// Where the handler's inferences run (anira_contract_hard_set_execution, the JSON key
    /// "execution"): WORKER, INLINE, HYBRID or AUTO, the default (valid_execution). The handler's
    /// snapshot holds what its prepare resolved, WORKER, INLINE or HYBRID (a HYBRID that can gain
    /// nothing resolves to INLINE), which the session reads (SessionElement::execution) and an
    /// added variant keeps.
    anira_execution m_execution = ANIRA_EXECUTION_AUTO;
    /// The execution the host asked for, WORKER, INLINE, HYBRID or AUTO: what m_execution held
    /// before the handler's prepare resolved it (resolve_execution), kept beside the resolved one
    /// in the snapshot so that an add beside an inline stream knows whether ANIRA_EXECUTION_AUTO
    /// chose inline. Meaningful in a handler's snapshot alone; a contract's own is the default.
    anira_execution m_requested_execution = ANIRA_EXECUTION_AUTO;
    /// How the driver thread waits for a result (anira_contract_hard_set_driver_wait, the JSON
    /// key "driver_wait"): the platform's default (k_default_wait) until a setter or a
    /// contract file sets it. The handler's snapshot holds it resolved (resolved_driver_wait),
    /// which Core::wait_for_chunk reads through the session and the plan slots report.
    anira_wait_strategy m_driver_wait = k_default_wait;
    /// What the model's state is when the stream moves to a plan of another variant
    /// (anira_contract_hard_set_variant_state, the JSON key "variant_state"): FRESH, the
    /// default, re-initialises the declared State pairs and resets the plan's exclusive engine
    /// ahead of the first inference formed on the other variant (the session's state epoch);
    /// KEEP does nothing. A plan switch inside one variant never re-initialises.
    anira_variant_state m_variant_state = ANIRA_VARIANT_STATE_FRESH;
    /// Per-tensor ring dtype by canonical name: the element type the typed Hard entries
    /// carry across the ABI and anira_ring_dtype reports, held by the ring as is. Nothing in
    /// anira converts: the Hard entries copy between the host and the ring, and a ring dtype
    /// that differs from the spec's dtype (the model's) is ANIRA_ERROR_CONFIG at prepare unless
    /// the pipeline's processor fills the phase that moves that ring and converts. Absent = the
    /// spec's dtype.
    std::map<std::string, anira_dtype> m_ring_dtypes;
    /// The declared stream latency per Streamed output by canonical name, in samples of that
    /// output (anira_contract_hard_set_latency, the JSON key "latencies"): it replaces the
    /// figure the scheduler computes and primes the receive ring. Absent = the computed figure.
    /// Resolved at prepare (validate), where a name that is no Streamed output and a figure
    /// below the spec's latency are ANIRA_ERROR_CONFIG; at most INT32_MAX.
    std::map<std::string, uint32_t> m_latencies;

    /// Whether the contract's warm-up runs a pass at prepare (Core::warm_up_plan):
    /// UNTIL_STABLE, or FIXED with at least one inference. NONE and FIXED 0 run none, which a
    /// MEASURED budget refuses (validate): the pass is what measures it.
    bool warms_up() const noexcept {
        return m_warmup == ANIRA_WARMUP_UNTIL_STABLE ||
               (m_warmup == ANIRA_WARMUP_FIXED && m_warmup_iterations > 0);
    }
};

/// The host-block rules of anira_contract_create_hard, shared by the two C setters, the JSON
/// loader and the validator: the blocks both 0 (the host blocks unset) or both finite and > 0,
/// host_block_min <= host_block_max, a host_rate of 0 or more. The first broken rule as a message
/// naming the value (without a "contract: " prefix), or the empty string when the host blocks are
/// legal.
std::string host_blocks_refusal(double host_block_min, double host_block_max, double host_rate);

/// A host block, quantum or rate in a refusal's words: %g names NaN, inf and every fraction a host
/// can have meant (0.25, 0.333333, 1e+300).
std::string figure_text(double value);

/// The host_block_quantum rule of anira_contract_hard_set_host_block_quantum, shared by the C
/// setter and the JSON loader: 0 (no quantum declared), or finite and > 0, whatever the host
/// blocks (the ends need not be multiples, and a quantum at or above host_block_max leaves the two
/// ends alone). The broken rule as a message naming the value (without a "contract: " prefix), or
/// the empty string when the quantum is legal.
std::string host_block_quantum_refusal(double host_block_quantum);

/// The driver_ratio rule of anira_contract_hard_set_driver_ratio, shared by the C setter, the
/// JSON loader and the validator: ANIRA_DRIVER_RATIO_AUTO, or a share from 0 to 1 (NaN is
/// neither).
bool valid_driver_ratio(double ratio) noexcept;

/// The largest Async deadline in milliseconds: the range of a signed 64-bit count of nanoseconds
/// (std::chrono::nanoseconds, which anira::ContractHandle::async() reads a deadline back into),
/// about 292 years.
inline constexpr double k_max_async_deadline_ms = 9223372036854.0;

/// The deadline rule of anira_contract_async_set_deadline, shared by the C setter and the JSON
/// loader: a negative value (none) or a finite one up to k_max_async_deadline_ms; NaN and the
/// infinities are refused, since no read-back could mint them again.
bool valid_async_deadline(double deadline_ms) noexcept;

/// The largest Async window_max in anchor elements, 2^53 - 1: the largest integer a JavaScript
/// number holds exactly, so the TypeScript read-back (ContractHandle.async()) mints every stored
/// limit again, as the C++ one does (about 5900 years of a 48 kHz anchor).
inline constexpr int64_t k_max_async_window_max = (int64_t{1} << 53) - 1;

/// The window_max rule of anira_contract_async_set_window_max, shared by the C setter and the
/// JSON loader: a positive count of anchor elements up to k_max_async_window_max, or
/// ANIRA_UNBOUNDED for no limit.
constexpr bool valid_async_window_max(int64_t window_max) noexcept {
    return (window_max > 0 && window_max <= k_max_async_window_max) ||
           window_max == ANIRA_UNBOUNDED;
}

/// The host_block_max rule of anira_contract_async_set_host_block_max, shared by the C setter
/// and the JSON loader: a count of anchor elements up to k_max_async_window_max, 0 for none.
constexpr bool valid_async_host_block_max(int64_t host_block_max) noexcept {
    return host_block_max >= 0 && host_block_max <= k_max_async_window_max;
}

/// What a prepare resolves a contract's driver_ratio to under the execution it resolved, the
/// value its snapshot holds: an explicit share as it is; ANIRA_DRIVER_RATIO_AUTO 0 under worker
/// execution, where the ordinary entries then wait for nothing, and 0.5 under inline and hybrid
/// execution, the share of a block's period a plan's inferences may take for a comfortable
/// inline verdict, and hybrid's wait.
double resolved_driver_ratio(double ratio, anira_execution execution) noexcept;

/// The execution rule of anira_contract_hard_set_execution, shared by the C setter and the
/// validator: ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE, ANIRA_EXECUTION_HYBRID or
/// ANIRA_EXECUTION_AUTO.
bool valid_execution(anira_execution execution) noexcept;

/// The path of the two enumerators no resolved execution holds, in every switch over one (a
/// prepared handler's HardContract::m_execution, SessionElement::execution()):
/// ANIRA_EXECUTION_AUTO, which the handler's prepare resolves before anything reads the execution,
/// and ANIRA_EXECUTION_FORCE32, the enum's width, which the validator refuses (valid_execution). An
/// assertion in a debug build; in every other build the switch carries on as worker execution.
/// A plain read, safe on the driver thread.
inline void unresolved_execution() noexcept {
    assert(false && "an execution its handler's prepare did not resolve");
}

/// Whether a resolved execution runs its handler's inferences on the driver thread: inline
/// execution, all of them, and hybrid execution, a share (GLOSSARY.md). What the session's
/// on_driver_thread() and the handler's prepare read. A plain read, safe on the driver thread.
inline bool runs_on_driver_thread(anira_execution execution) noexcept {
    switch (execution) {
        case ANIRA_EXECUTION_WORKER: return false;
        case ANIRA_EXECUTION_INLINE:
        case ANIRA_EXECUTION_HYBRID: return true;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: break;
    }
    unresolved_execution();
    return false;
}

/// Whether a resolved execution runs its handler's inferences on the inference threads: worker
/// execution, all of them, and hybrid execution, the chunks of a call they take (GLOSSARY.md).
/// What the session's uses_inference_threads() and the handler's prepare read: such a session
/// is on the run list and starts the pool (Core::prepare_session), its latency is
/// sized for an inference time (a queue term), and a stateless one's plans' loaded models have
/// shared slots. An inline session has none of it: its call collects every chunk it forms. A
/// plain read, safe on the driver thread.
inline bool uses_inference_threads(anira_execution execution) noexcept {
    switch (execution) {
        case ANIRA_EXECUTION_WORKER:
        case ANIRA_EXECUTION_HYBRID: return true;
        case ANIRA_EXECUTION_INLINE: return false;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: break;
    }
    unresolved_execution();
    return true;
}

/// The rule of an anira_wait_strategy, shared by the setters that take one (the two thread
/// groups' idle waits, anira_context_config_set_realtime_idle_wait and
/// anira_context_config_set_normal_idle_wait, and anira_contract_hard_set_driver_wait) and the
/// validator: SPIN_BACKOFF or BLOCKING. The context and contract files spell the same two
/// strategies by word (json.cpp's k_waits), so a file holds nothing else.
bool valid_wait_strategy(anira_wait_strategy wait) noexcept;

/// Why a context config's two thread groups cannot run, or empty: both groups
/// ANIRA_THREADS_SHARED (no thread at all; 0 and 0 is how a host brings every thread), an idle
/// wait or a thread policy set for a group set to SHARED (no thread of its own waits or takes
/// it), on WebAssembly a realtime SHARED beside the normal group's ANIRA_THREADS_AUTO, which is
/// SHARED there, a thread policy out of its ranges (thread_policy_refusal), and a realtime
/// level not strictly above the normal level. What anira_context_create
/// and the context file's parser refuse with ANIRA_ERROR_CONFIG; the text names the settings.
std::string thread_groups_refusal(const anira_context_config& config);

/// What a prepare resolves a contract's driver_wait to, the value its snapshot holds: the
/// contract's strategy as it is natively; SPIN_BACKOFF on WebAssembly, where the driver thread
/// may not block (a BLOCKING there is always one the host set: the prepare logs it as Info).
anira_wait_strategy resolved_driver_wait(anira_wait_strategy wait) noexcept;

/// A handler's scheduling class and its value (anira_scheduling, anira_contract_set_scheduling):
/// the priority under REALTIME, the nice value under NORMAL, 0 under AUTO. Eight bytes, so that a
/// prepared handler publishes its resolved pair as one atomic word (anira_handler::m_scheduling).
struct Scheduling {
    anira_scheduling m_policy = ANIRA_SCHEDULING_AUTO;
    int32_t m_value = 0;
};

/// The priority AUTO resolves a Hard handler to (D15): REALTIME 80, above an Async handler with a
/// deadline (k_auto_async_deadline_priority), so that a host leaves room on either side.
inline constexpr int32_t k_auto_hard_priority = 80;
/// The priority AUTO resolves an Async handler with a deadline to: REALTIME 50 (D15).
inline constexpr int32_t k_auto_async_deadline_priority = 50;

/// Why a scheduling class and value are refused for a contract of the kind `hard` (true: a Hard
/// contract), the rule of anira_contract_set_scheduling, shared by the C setter and the contract
/// file's parser: the status (ANIRA_ERROR_CONFIG for NORMAL on a Hard contract, which is always
/// REALTIME; ANIRA_ERROR_INVALID_ARGUMENT for a policy anira_scheduling does not name or a value
/// outside the policy's range) and a message naming the value, or ANIRA_OK and an empty message.
struct SchedulingRefusal {
    anira_status m_status = ANIRA_OK;
    std::string m_why;
};
SchedulingRefusal scheduling_refusal(bool hard, Scheduling scheduling);

/// What a prepare resolves a contract's scheduling to (D15), from the contract alone: a set pair as
/// it is; AUTO to REALTIME 80 for a Hard contract, to REALTIME 50 for an Async one with a deadline
/// (AsyncContract::m_deadline_ms not negative) and to NORMAL 0 for one without. What the handler's
/// snapshot holds, its prepare's Info record names and anira_handler_get_scheduling answers.
Scheduling resolved_scheduling(const anira_contract& contract) noexcept;

/// The Async half of a contract (anira_contract_async_set_deadline and
/// anira_contract_async_set_policy, the contract file's "async" object); read back as stored.
struct AsyncContract {
    double m_deadline_ms = -1.0;  ///< relative, from submit; negative = none
    anira_late_policy m_on_late = ANIRA_LATE_FINISH;
    uint32_t m_parallel = 0;     ///< 0 = auto, resolved at prepare
    uint32_t m_max_tickets = 0;  ///< 0 = auto, resolved at prepare
    /// The host's limit on one inference, in anchor elements (anira_contract_async_set_window_max,
    /// the JSON key "window_max"): > 0, or ANIRA_UNBOUNDED for none.
    int64_t m_window_max = ANIRA_UNBOUNDED;
    /// The host's block maximum, the longest continued job, in anchor elements
    /// (anira_contract_async_set_host_block_max, the JSON key "host_block_max"): 0 for none.
    int64_t m_host_block_max = 0;
};

}  // namespace anira::capi

// The handle bodies carry the C tag names the header forward-declares.
// NOLINTBEGIN(readability-identifier-naming)

struct anira_tensor_spec {
    std::string m_name;
    anira_dtype m_dtype = 0;
    anira_role m_role = ANIRA_ROLE_STREAMED;
    std::array<anira::capi::Axis, ANIRA_MAX_RANK> m_axes{};
    uint32_t m_ndim = 0;
    /// The window as declared (anira_tensor_spec_set_window, the JSON key "window"); (0, 0) is
    /// no window, which the validator derives from the Time axis (window_declared()).
    int64_t m_window_min = 0;
    int64_t m_window_max = 0;
    int64_t m_overlap = 0;
    /// The legal windows are the multiples of it inside the window
    /// (anira_tensor_spec_set_window_quantum, the JSON key "window_quantum"); 0 declares none.
    int64_t m_window_quantum = 0;
    int64_t m_ratio_num = 0;
    int64_t m_ratio_den = 0;
    int64_t m_latency = 0;
    /// A State input only (anira_tensor_spec_set_state_source, the JSON key "state_source"):
    /// the canonical name of the state output it is fed from. Copied, resolved by validate.
    std::string m_state_source;
    anira::capi::ExtBag m_ext;

    /// Whether the spec declares a window: anything but (0, 0) as its bounds (a declared window
    /// has window_min > 0, the validator refuses another). A Streamed spec without one has its
    /// window derived at validation and written back to a model file without one.
    bool window_declared() const noexcept { return m_window_min != 0 || m_window_max != 0; }
};

struct anira_contract {
    std::variant<anira::capi::HardContract, anira::capi::AsyncContract> m_kind;
    /// The worst edge class a plan may take for any slot (anira_contract_set_edge_cost, the JSON
    /// key "edge_cost"), common to both kinds; prepare drops a plan above it. The default,
    /// ANIRA_EDGE_UNKNOWN, is no limit: every edge, an unknown one included.
    anira_edge_class m_edge_cost = ANIRA_EDGE_UNKNOWN;
    /// The handler's scheduling class and value (anira_contract_set_scheduling, the JSON key
    /// "scheduling"), common to both kinds: AUTO and 0, the default, or a pair the rule
    /// (scheduling_refusal) admits for the kind. The handler's snapshot holds it resolved
    /// (resolved_scheduling), which anira_handler_get_scheduling answers.
    anira::capi::Scheduling m_scheduling;
    /// The declared host-end domain per tensor, by canonical name, common to both kinds
    /// (anira_contract_set_host_domain, the JSON key "host_domains"): the domain the ring, the
    /// model tensor, the Static store and the state buffers of the slot live in and every processor
    /// phase works in. Absent = ANIRA_DOMAIN_HOST. Resolved at prepare, where a name that is no
    /// tensor is ANIRA_ERROR_CONFIG and, in this pre-release, any domain but host memory is
    /// ANIRA_ERROR_NOT_SUPPORTED.
    std::map<std::string, anira_domain> m_host_domains;
    anira::capi::ExtBag m_ext;
    bool m_legacy = false;  ///< produced by the version 2 JSON upgrade

    bool is_hard() const noexcept {
        return std::holds_alternative<anira::capi::HardContract>(m_kind);
    }
    anira::capi::HardContract* hard() noexcept {
        return std::get_if<anira::capi::HardContract>(&m_kind);
    }
    const anira::capi::HardContract* hard() const noexcept {
        return std::get_if<anira::capi::HardContract>(&m_kind);
    }
    anira::capi::AsyncContract* asynchronous() noexcept {
        return std::get_if<anira::capi::AsyncContract>(&m_kind);
    }
    const anira::capi::AsyncContract* asynchronous() const noexcept {
        return std::get_if<anira::capi::AsyncContract>(&m_kind);
    }
};

struct anira_model_config {
    std::vector<anira::capi::ModelEntry> m_models;
    std::vector<anira_tensor_spec> m_inputs;
    std::vector<anira_tensor_spec> m_outputs;
    /// The engine the handler starts on: NONE for none (plan 0), CUSTOM with the id for a
    /// custom one (anira_model_config_set_default_engine).
    anira_engine m_default_engine = ANIRA_ENGINE_NONE;
    std::string m_default_engine_id;
    /// The provider the handler starts on beside the default engine; NONE for none, CUSTOM
    /// with the id for a custom one (anira_model_config_set_default_provider).
    anira_provider m_default_provider = ANIRA_PROVIDER_NONE;
    std::string m_default_provider_id;
    anira_model_state m_state = ANIRA_MODEL_STATELESS;
    /// The shared instances of a stateless model: a count of at least 1, or
    /// ANIRA_INSTANCES_AUTO (the default), which Core::create_session resolves to the thread count
    /// of the group that runs the handler's work when the handler is prepared.
    uint32_t m_max_instances = ANIRA_INSTANCES_AUTO;
    std::string m_anchor;  ///< canonical name of the clock tensor; empty = the first streamed
    anira::capi::ExtBag m_ext;
    std::unique_ptr<anira_contract> m_legacy_contract;  ///< after a version 2 JSON upgrade
    bool m_upgraded = false;
};

struct anira_context_config {
    /// The two thread groups' counts as set (anira_context_config_set_realtime_threads,
    /// anira_context_config_set_normal_threads): a count, 0, ANIRA_THREADS_SHARED or
    /// ANIRA_THREADS_AUTO (the default), which the core resolves (Core::sanitize_config).
    uint32_t m_realtime_threads = ANIRA_THREADS_AUTO;
    uint32_t m_normal_threads = ANIRA_THREADS_AUTO;
    /// The two groups' idle waits as set (anira_context_config_set_realtime_idle_wait,
    /// anira_context_config_set_normal_idle_wait); empty = the platform's default
    /// (k_default_wait), which the getters answer and the core resolves. Kept apart from a set
    /// default: a group set to ANIRA_THREADS_SHARED refuses a set idle wait
    /// (thread_groups_refusal).
    std::optional<anira_wait_strategy> m_realtime_idle_wait;
    std::optional<anira_wait_strategy> m_normal_idle_wait;
    /// The two groups' OS policies as set (anira_context_config_set_realtime_thread_policy,
    /// anira_context_config_set_normal_thread_policy), AUTO fields unresolved; empty = never set,
    /// every field AUTO (ANIRA_THREAD_POLICY_INIT, which the getters answer). Kept apart from a
    /// set one, as the idle waits are: a group set to ANIRA_THREADS_SHARED refuses a set policy
    /// (thread_groups_refusal). The core resolves them (capi::resolved_policy).
    std::optional<anira_thread_policy> m_realtime_thread_policy;
    std::optional<anira_thread_policy> m_normal_thread_policy;
    anira_log_level m_log_level = ANIRA_LOG_WARNING;
    anira_log_drain m_log_drain = ANIRA_LOG_DRAIN_THREAD;
    uint32_t m_drain_interval_ms = 10;
    uint32_t m_queue_capacity = 512;
    uint32_t m_log_flags = 0;
    anira_log_fn m_sink = nullptr;
    void* m_sink_user_data = nullptr;
    std::optional<anira_cuda_desc> m_cuda;
    std::optional<anira_gl_desc> m_gl;
    std::optional<anira_vulkan_desc> m_vulkan;
    std::optional<anira_metal_desc> m_metal;
    std::optional<anira_d3d12_desc> m_d3d12;
    std::optional<anira_webgpu_desc> m_webgpu;
    anira::capi::ExtBag m_ext;
    bool m_upgraded = false;
#ifdef __EMSCRIPTEN__
    /// The ES module the inference Workers import (anira_em_context_config_set_worker_module).
    std::string m_em_worker_module;
#endif
};

namespace anira::capi {

/// A record anira_job_options_set_ext borrowed, beside its kind's name, copied: a later set of a
/// kind compares names and never reads a record the host may have let go since its submits
/// returned.
struct BorrowedExt {
    std::string m_kind;
    const anira_ext_header* m_header = nullptr;
};

}  // namespace anira::capi

struct anira_job_options {
    std::vector<int64_t> m_head_trim;
    /// set_tail_flush; unset, the job's stream decides: a NEW job flushes, a CONTINUE one not.
    std::optional<bool> m_tail_flush;
    anira_pad_policy m_pad = ANIRA_PAD_REJECT;
    anira_job_stream m_stream = ANIRA_JOB_STREAM_NEW;
    /// The wake of the end of every job submitted with these options (set_on_end).
    anira_job_end_fn m_on_end = nullptr;
    void* m_on_end_user_data = nullptr;
    /// set_ext: the records, borrowed until every submit that reads them has returned.
    std::vector<anira::capi::BorrowedExt> m_borrowed_ext;
    anira::capi::ExtBag m_json_ext;  ///< set_ext_json: owned
};

// NOLINTEND(readability-identifier-naming)

#endif  // ANIRA_CAPI_HANDLES_H
