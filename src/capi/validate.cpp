#include "validate.h"

#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../scheduler/HardStream.h"
#include "../scheduler/LatencyCalculator.h"
#include "../scheduler/TensorRun.h"
#include "../utils/StatusError.h"
#include "ext_registry.h"
#include "handles.h"
#include "layout.h"
#include "words.h"

namespace anira::capi {
namespace {

[[noreturn]] void refuse(anira_status status, const std::string& message) {
    throw StatusError(status, message);
}
[[noreturn]] void config_error(const std::string& message) {
    refuse(ANIRA_ERROR_CONFIG, message);
}
[[noreturn]] void not_supported(const std::string& message) {
    refuse(ANIRA_ERROR_NOT_SUPPORTED, message);
}

std::string at(const anira_tensor_spec& spec) {
    return "tensor '" + spec.m_name + "': ";
}
std::string at_row(size_t index) {
    return "models[" + std::to_string(index) + "]: ";
}

const char* role_word(anira_role role) {
    switch (role) {
        case ANIRA_ROLE_STREAMED: return "Streamed";
        case ANIRA_ROLE_BUFFER: return "Buffer";
        case ANIRA_ROLE_STATIC: return "Static";
        case ANIRA_ROLE_STATE: return "State";
        default: return "unknown";
    }
}

std::string engines_list(const std::vector<anira_engine>& engines) {
    std::string text;
    for (const anira_engine engine : engines) {
        if (!text.empty()) { text += ", "; }
        text += engine_word(engine);
    }
    return text.empty() ? "none" : text;
}

// The provider a candidate names, as its own words: the id where the record carries one, the
// enum's value else.
std::string_view candidate_provider_id(const anira_backend_id& id) noexcept {
    return id.provider_id != nullptr ? std::string_view(id.provider_id) : std::string_view();
}

// The candidate list as a message names it: the built-in engines by word, a custom engine
// by its id, a provider as the "engine" word's suffix.
std::string candidates_list(const anira_backend_id* candidates, uint32_t num_candidates) {
    std::string text;
    if (candidates == nullptr) { return "every engine"; }
    for (uint32_t i = 0; i < num_candidates; ++i) {
        if (!text.empty()) { text += ", "; }
        const anira_backend_id& id = candidates[i];
        text += engine_label(static_cast<anira_engine>(id.engine),
                             id.engine_id != nullptr ? id.engine_id : "");
        if ((id.provider != ANIRA_PROVIDER_CPU && id.provider != ANIRA_PROVIDER_NONE) ||
            !candidate_provider_id(id).empty()) {
            text += ":" + provider_label(static_cast<anira_provider>(id.provider),
                                         candidate_provider_id(id));
        }
    }
    return text.empty() ? "none" : text;
}

// The provider a pinned entry names, as a message names it.
std::string pin_label(const ModelEntry& row) {
    return provider_label(row.m_provider, row.m_provider_id);
}

const anira_tensor_spec* find_spec(const anira_model_config& model,
                                   const std::string& name,
                                   bool* is_input,
                                   size_t* index) {
    for (size_t i = 0; i < model.m_inputs.size(); ++i) {
        if (model.m_inputs[i].m_name == name) {
            if (is_input != nullptr) { *is_input = true; }
            if (index != nullptr) { *index = i; }
            return &model.m_inputs[i];
        }
    }
    for (size_t i = 0; i < model.m_outputs.size(); ++i) {
        if (model.m_outputs[i].m_name == name) {
            if (is_input != nullptr) { *is_input = false; }
            if (index != nullptr) { *index = i; }
            return &model.m_outputs[i];
        }
    }
    return nullptr;
}

// ---- the rules, one tensor at a time ------------------------------------------------------

// Whether a window [window_min, window_max] (window_max ANIRA_UNBOUNDED: no upper end) holds a
// multiple of quantum > 0 within int64_t (tensor_run::next_multiple).
bool holds_a_multiple(int64_t window_min, int64_t window_max, int64_t quantum) {
    const std::optional<int64_t> first = anira::tensor_run::next_multiple(window_min, quantum);
    return first.has_value() && (window_max == ANIRA_UNBOUNDED || *first <= window_max);
}

// A tensor that has no window, as a refusal of its window, quantum, time ratio or anchor names
// it: a Static or State tensor by its role, a Buffer tensor by what it lacks (a Time axis, or one
// the job sets: `data_dependent_time`, its Time axis the model's, ANIRA_DATA_DEPENDENT).
std::string windowless(anira_role role, bool data_dependent_time) {
    if (role != ANIRA_ROLE_BUFFER) { return std::string("a ") + role_word(role) + " tensor"; }
    return data_dependent_time ? "a Buffer output whose Time axis is data-dependent"
                               : "a Buffer tensor without a Time axis";
}

// A window as a message names it: "window 512", "window [1, unbounded]".
std::string window_text(int64_t window_min, int64_t window_max) {
    if (window_min == window_max) { return "window " + std::to_string(window_min); }
    return "window [" + std::to_string(window_min) + ", " +
           (window_max == ANIRA_UNBOUNDED ? std::string("unbounded") : std::to_string(window_max)) +
           "]";
}

void check_spec(const anira_tensor_spec& spec, bool is_input, DerivedSpec& out) {
    const std::string where = at(spec);
    if (spec.m_ndim == 0) { config_error(where + "no axis was set"); }
    const bool streamed = spec.m_role == ANIRA_ROLE_STREAMED;
    const bool buffer = spec.m_role == ANIRA_ROLE_BUFFER;

    std::optional<size_t> time_axis;
    std::optional<size_t> channel_axis;
    size_t time_count = 0;
    size_t channel_count = 0;
    out.m_dims.assign(spec.m_ndim, 0);
    out.m_dtype = spec.m_dtype;
    for (size_t i = 0; i < spec.m_ndim; ++i) {
        const Axis& axis = spec.m_axes[i];
        if (!axis.m_written) {
            config_error(where + "axis " + std::to_string(i) + " was never set (ndim is " +
                         std::to_string(spec.m_ndim) + ")");
        }
        if (axis.m_tag == ANIRA_AXIS_TIME) {
            ++time_count;
            time_axis = i;
        } else if (axis.m_tag == ANIRA_AXIS_CHANNEL) {
            ++channel_count;
            channel_axis = i;
        }
        out.m_dims[i] = axis.m_extent;
    }
    if (time_count > 1) {
        config_error(where + "has " + std::to_string(time_count) + " Time axes; at most one");
    }
    if (channel_count > 1) {
        config_error(where + "has " + std::to_string(channel_count) + " Channel axes; at most one");
    }
    if (streamed && !time_axis.has_value()) {
        config_error(where + "a Streamed tensor needs a Time axis");
    }
    if (spec.m_role == ANIRA_ROLE_STATIC && time_axis.has_value()) {
        config_error(where +
                     "a Static tensor has no Time axis (a whole-buffer tensor with "
                     "time semantics is the Buffer role)");
    }
    if (spec.m_role == ANIRA_ROLE_STATE && time_axis.has_value()) {
        config_error(where +
                     "a State tensor has no Time axis: it is fed back whole, once per "
                     "inference");
    }
    // The two markers: ANIRA_DYNAMIC, a Time extent the job sets (resolved from the window: by
    // resolve_anchor_hops for a Streamed tensor, the job's own extent for a Buffer one), and
    // ANIRA_DATA_DEPENDENT, an output's extent the model decides, on one axis of a Buffer output.
    std::optional<size_t> data_dependent;
    for (size_t i = 0; i < spec.m_ndim; ++i) {
        const int64_t extent = out.m_dims[i];
        if (extent == ANIRA_DYNAMIC) {
            if (time_axis.has_value() && i == *time_axis && (streamed || buffer)) { continue; }
            config_error(where + "axis " + std::to_string(i) +
                         " is dynamic; only the Time axis of a Streamed or Buffer tensor may be");
        }
        if (extent == ANIRA_DATA_DEPENDENT) {
            if (!buffer || is_input) {
                config_error(where + "axis " + std::to_string(i) +
                             " is data-dependent (ANIRA_DATA_DEPENDENT), which only an axis of a "
                             "Buffer output may be: the model decides that extent while it runs");
            }
            if (data_dependent.has_value()) {
                config_error(where + "axes " + std::to_string(*data_dependent) + " and " +
                             std::to_string(i) +
                             " are both data-dependent (ANIRA_DATA_DEPENDENT); an output has at "
                             "most one");
            }
            data_dependent = i;
            continue;
        }
        if (extent <= 0) {
            config_error(where + "axis " + std::to_string(i) + " has extent " +
                         std::to_string(extent) + "; extents are positive");
        }
    }

    // What has a window, the Time extents one inference accepts: a Streamed tensor, and a Buffer
    // tensor whose Time axis the job sets. A Buffer without a Time axis has no Time extent, and a
    // data-dependent one is the model's; a Static or State tensor is no part of the job's
    // stretch. What has none is named so in every refusal of a window, quantum or time ratio.
    const bool time_is_data_dependent =
        time_axis.has_value() && data_dependent.has_value() && *time_axis == *data_dependent;
    const bool windowed = streamed || (buffer && time_axis.has_value() && !time_is_data_dependent);
    const std::string unwindowed = windowless(spec.m_role, time_is_data_dependent);

    if (windowed) {
        // One object has no previous window, declared or derived.
        if (buffer && spec.m_overlap != 0) {
            config_error(where + "overlap " + std::to_string(spec.m_overlap) +
                         " on a Buffer tensor, whose overlap is 0: one inference takes the whole "
                         "tensor and has no previous window");
        }
        if (!spec.window_declared()) {
            // An omitted window is derived from the Time axis: its fixed extent is the window,
            // a dynamic one makes it flexible ([1, unbounded]), for a Streamed tensor one that
            // follows the anchor hop (resolve_anchor_hops).
            if (spec.m_overlap != 0) {
                config_error(where + "overlap " + std::to_string(spec.m_overlap) +
                             " without a window: declare the window it belongs to "
                             "(window_min, window_max)");
            }
            const int64_t extent = out.m_dims[*time_axis];
            out.m_window_derived = true;
            out.m_window_min = extent == ANIRA_DYNAMIC ? 1 : extent;
            out.m_window_max = extent == ANIRA_DYNAMIC ? ANIRA_UNBOUNDED : extent;
        } else {
            if (spec.m_window_min <= 0) {
                config_error(where + "window_min must be positive (got " +
                             std::to_string(spec.m_window_min) + ")");
            }
            if (spec.m_window_max != ANIRA_UNBOUNDED && spec.m_window_max < spec.m_window_min) {
                config_error(where + "window_max " + std::to_string(spec.m_window_max) +
                             " is below window_min " + std::to_string(spec.m_window_min));
            }
            if (spec.m_overlap >= spec.m_window_min) {
                config_error(where + "overlap " + std::to_string(spec.m_overlap) +
                             " must be below window_min " + std::to_string(spec.m_window_min));
            }
            // A flexible Streamed window promises any legal length per call (D31), which a model
            // of a fixed Time extent cannot take: its windows would differ from its extent.
            const int64_t extent = out.m_dims[*time_axis];
            if (streamed && spec.m_window_min != spec.m_window_max && extent != ANIRA_DYNAMIC) {
                config_error(where + window_text(spec.m_window_min, spec.m_window_max) +
                             " is flexible on the fixed Time extent " + std::to_string(extent) +
                             ": a flexible window runs any legal length per call, which a dynamic "
                             "Time axis (ANIRA_DYNAMIC) carries; declare one, or the fixed window");
            }
            out.m_window_min = spec.m_window_min;
            out.m_window_max = spec.m_window_max;
            out.m_overlap = spec.m_overlap;
        }
        // The legal windows are the multiples of the quantum inside the window, declared or
        // derived; the ends need not be multiples. 0 and 1 declare none, which the derivation
        // keeps as 0, its one spelling.
        out.m_window_quantum = spec.m_window_quantum > 1 ? spec.m_window_quantum : 0;
        if (out.m_window_quantum != 0 &&
            !holds_a_multiple(out.m_window_min, out.m_window_max, out.m_window_quantum)) {
            config_error(where + window_text(out.m_window_min, out.m_window_max) +
                         (out.m_window_derived ? " (derived from the Time extent)" : "") +
                         " holds no multiple of its window_quantum " +
                         std::to_string(spec.m_window_quantum) +
                         " within int64: no window would be legal");
        }
    } else {
        if (spec.m_window_min != 0 || spec.m_window_max != 0 || spec.m_overlap != 0) {
            config_error(where + unwindowed + " has no window");
        }
        // 0 and 1 declare none, here as on a tensor with a window.
        if (spec.m_window_quantum > 1) {
            config_error(where + unwindowed + " has no window quantum (got " +
                         std::to_string(spec.m_window_quantum) + ")");
        }
    }
    // A time ratio states a Time advance against the anchor: a Streamed tensor's hop, a Buffer
    // tensor's Time extent. An output whose extent the model decides follows no anchor.
    const bool has_ratio = spec.m_ratio_num != 0 || spec.m_ratio_den != 0;
    if (has_ratio && data_dependent.has_value()) {
        config_error(where + "an output with a data-dependent axis (ANIRA_DATA_DEPENDENT) has no " +
                     "time ratio: the model decides its extent, which follows no anchor");
    }
    if (has_ratio && !windowed) { config_error(where + unwindowed + " has no time ratio"); }
    if (spec.m_ratio_den != 0 && spec.m_ratio_num == 0) {
        config_error(where + "time ratio 0/" + std::to_string(spec.m_ratio_den) +
                     (streamed ? ": a Streamed tensor advances with the anchor"
                               : ": a Buffer tensor's Time extent follows the anchor's"));
    }

    // The Channel tag maps onto ring channels on a Streamed tensor only. A non-Streamed tensor
    // has the spec's shape, a Channel axis of any extent being one of its axes, and moves as the
    // product of its extents: the 2.x runtime carries it as one channel.
    out.m_channels = streamed && channel_axis.has_value() ? out.m_dims[*channel_axis] : 1;
    if (spec.m_role == ANIRA_ROLE_STATE && spec.m_latency != 0) {
        config_error(where + "a State tensor has no latency: it never reaches a stream");
    }
    if (is_input && spec.m_latency != 0) { config_error(where + "latency is an output property"); }
    if (spec.m_latency < 0) {
        config_error(where + "latency must not be negative (got " + std::to_string(spec.m_latency) +
                     ")");
    }
    // A model tensor travels in its spec's dtype end to end (its ring, its chunk buffer, its
    // Static store, its State pair): one of the ten dtypes anira names, each with a ring arm and
    // a word. Another (several lanes, an unsigned integer wider than 8 bits) has neither. What
    // an engine carries is the engine's to refuse, at load.
    if (!known_dtype(spec.m_dtype)) {
        not_supported(where + "dtype " + dtype_label(spec.m_dtype) +
                      ": anira carries float32, float64, float16, bfloat16, int8, uint8, int16, "
                      "int32, int64 and bool");
    }
    out.m_time_axis = time_axis;

    // A fixed window is used as it is; a flexible one follows the anchor hops of the whole model
    // (resolve_anchor_hops), which resolves its dynamic Time extent there. A Buffer tensor never
    // advances (hop 0) and has no anchor hop: each job's extent is its one inference's, so its
    // window_used stays 0 and a dynamic Time extent stays ANIRA_DYNAMIC in m_dims.
    if (streamed && out.m_window_min == out.m_window_max) {
        out.m_window_used = out.m_window_min;
        out.m_hop = out.m_window_min - out.m_overlap;
        if (out.m_dims[*time_axis] == ANIRA_DYNAMIC) { out.m_dims[*time_axis] = out.m_window_used; }
    }
}

// The Hard half's rules (check_contract): the host blocks, the budget and its warm-up, the
// driver ratio, the execution, the driver's wait, the ring dtypes and the declared latencies.
void check_hard_half(const HardContract* hard,
                     const anira_model_config& model,
                     const ProcessorFacts* processors) {
    const std::string refusal =
        host_blocks_refusal(hard->m_host_block_min, hard->m_host_block_max, hard->m_host_rate);
    if (!refusal.empty()) { config_error("contract: " + refusal); }
    // Before anything rationalises the blocks (LatencyCalculator::block_grid, call_anchor_hops):
    // every block in hops stays inside the integers the latency forms.
    if (hard->m_host_block_max > anira::LatencyCalculator::k_max_host_block) {
        config_error("contract: host_block_max " + figure_text(hard->m_host_block_max) +
                     " exceeds 2^48 anchor elements, the most the latency calculation counts");
    }
    if (hard->m_budget == ANIRA_BUDGET_EXPLICIT && !(hard->m_budget_ms > 0.0)) {
        config_error("contract: an explicit budget must be positive (got " +
                     std::to_string(hard->m_budget_ms) + " ms)");
    }
    // The warm-up pass is also the measurement: a measured budget is the maximum of its last
    // inferences, so it needs at least one (NONE and FIXED 0 run none).
    if (hard->m_budget == ANIRA_BUDGET_MEASURED && !hard->warms_up()) {
        config_error(
            "contract: a MEASURED budget needs at least one warm-up inference, which measures "
            "it; set the warmup to ANIRA_WARMUP_UNTIL_STABLE (the default) or ANIRA_WARMUP_FIXED "
            "with iterations > 0, or set an explicit budget (ANIRA_BUDGET_EXPLICIT)");
    }
    if (!valid_driver_ratio(hard->m_driver_ratio)) {
        config_error("contract: driver_ratio must be ANIRA_DRIVER_RATIO_AUTO or from 0 to 1 (got " +
                     std::to_string(hard->m_driver_ratio) + ")");
    }
    if (!valid_execution(hard->m_execution)) {
        config_error(
            "contract: execution must be ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE, "
            "ANIRA_EXECUTION_HYBRID or ANIRA_EXECUTION_AUTO (got " +
            std::to_string(static_cast<int>(hard->m_execution)) + ")");
    }
    if (!valid_wait_strategy(hard->m_driver_wait)) {
        config_error(
            "contract: driver_wait must be ANIRA_WAIT_SPIN_BACKOFF or ANIRA_WAIT_BLOCKING "
            "(got " +
            std::to_string(static_cast<int>(hard->m_driver_wait)) + ")");
    }
    // The ring dtype rules: a ring exists on a Streamed tensor only, and it holds the
    // spec's dtype as is (nothing in anira converts), unless a processor of the pipeline fills the
    // phase that moves that ring (pre_process pops the input rings, post_process pushes the
    // output rings) and so takes the difference on itself. The default bodies still refuse
    // such a slot at run time.
    for (const auto& [name, dtype] : hard->m_ring_dtypes) {
        bool is_input = true;
        const anira_tensor_spec* spec = find_spec(model, name, &is_input, nullptr);
        if (spec == nullptr) {
            config_error("contract: the ring dtype of '" + name + "' names no tensor");
        }
        if (spec->m_role != ANIRA_ROLE_STREAMED) {
            config_error("contract: the ring dtype of '" + name + "' is set on a " +
                         role_word(spec->m_role) + " tensor; only a Streamed tensor has a ring");
        }
        const bool processor_moves_ring =
            processors != nullptr &&
            (is_input ? processors->m_fills_pre : processors->m_fills_post);
        if (dtype != spec->m_dtype && !processor_moves_ring) {
            config_error("contract: the ring dtype of '" + name + "' is " + dtype_label(dtype) +
                         " but its spec's dtype is " + dtype_label(spec->m_dtype) +
                         "; nothing converts: add a processor that fills " +
                         phase_word(is_input ? ANIRA_PHASE_PRE_PROCESS : ANIRA_PHASE_POST_PROCESS) +
                         " and converts (anira_pipeline_add_processor), or drop the ring dtype "
                         "to stream the spec's");
        }
    }
    // The declared stream latency rules: the figure replaces the computed one for a stream,
    // which only a Streamed output has, and primes its receive ring with (figure - the model's
    // internal latency) zeros, so it cannot be below that internal latency. The 2.x scheduler
    // clamps such a figure up with a warning; here it is the host's error.
    for (const auto& [name, samples] : hard->m_latencies) {
        bool is_input = true;
        const anira_tensor_spec* spec = find_spec(model, name, &is_input, nullptr);
        if (spec == nullptr) {
            config_error("contract: the latency of '" + name + "' names no tensor");
        }
        if (is_input) {
            config_error("contract: the latency of '" + name +
                         "' is set on an input tensor; a stream latency belongs to an output");
        }
        if (spec->m_role != ANIRA_ROLE_STREAMED) {
            config_error("contract: the latency of '" + name + "' is set on a " +
                         role_word(spec->m_role) + " tensor; only a Streamed output has a stream");
        }
        if (std::cmp_less(samples, spec->m_latency)) {
            config_error("contract: the latency of '" + name + "' is " + std::to_string(samples) +
                         " but the model's internal latency is " + std::to_string(spec->m_latency) +
                         "; a stream cannot deliver before the model does");
        }
    }
}

void check_contract(const anira_contract& contract,
                    const anira_model_config& model,
                    const ProcessorFacts* processors) {
    // The Hard half's own rules; an Async half's are the prepare's, which reads them against the
    // derived windows (the effective window, parallel, max_tickets).
    if (const HardContract* hard = contract.hard()) { check_hard_half(hard, model, processors); }
    // The host-end domain rules: every tensor of either side, whatever its role, has one
    // declared host-end domain (anira_contract_set_host_domain, absent = host memory), the
    // domain anira allocates the ring, the model tensor, the Static store and the state buffers
    // of the slot in and every processor phase works in. The name must be a tensor's. The 2.x
    // runtime allocates in host memory only, so in this pre-release any other domain is refused
    // here, where the declaration meets the runtime; the declaration itself is data.
    for (const auto& [name, domain] : contract.m_host_domains) {
        if (find_spec(model, name, nullptr, nullptr) == nullptr) {
            config_error("contract: the host domain of '" + name + "' names no tensor");
        }
        if (domain != ANIRA_DOMAIN_HOST) {
            not_supported("contract: the host domain of '" + name + "' is domain " +
                          std::to_string(static_cast<unsigned int>(domain)) +
                          ", but every host end is host memory (ANIRA_DOMAIN_HOST) in this "
                          "pre-release");
        }
    }
}

// ---- declared state ------------------------------------------------------------------------

// The State output a State input names, with its index in the output list. CONFIG naming the
// input: no source, a source that names no output, or an output of another role.
const anira_tensor_spec& state_output_of(const anira_model_config& model,
                                         const anira_tensor_spec& input,
                                         size_t& index) {
    if (input.m_state_source.empty()) {
        config_error(at(input) +
                     "a State input needs a state_source: the canonical name of the State "
                     "output it is fed from (anira_tensor_spec_set_state_source, the JSON key "
                     "\"state_source\")");
    }
    bool is_input = true;
    const anira_tensor_spec* output = find_spec(model, input.m_state_source, &is_input, &index);
    if (output == nullptr || is_input) {
        config_error(at(input) + "state_source '" + input.m_state_source +
                     "' names no output tensor");
    }
    if (output->m_role != ANIRA_ROLE_STATE) {
        config_error(at(input) + "state_source '" + input.m_state_source + "' is a " +
                     role_word(output->m_role) +
                     " output; a State input is fed from a State output");
    }
    return *output;
}

// The pairing of declared state (ANIRA_ROLE_STATE): every State input names exactly one State
// output (state_source, stated once, on the input), every State output is named by exactly one
// State input, and the two halves have the same dtype, rank and extents, because the handler
// keeps one value per pair, on the input half's port, and copies it both ways. It runs on the
// raw specs, ahead of check_spec, so that an unequal pair is this rule's CONFIG, named as a
// pairing; what a State spec may not carry (a Time axis, a window, a time ratio, a latency) is
// check_spec's, a ring dtype or the anchor naming one is the rule of those two.
void check_state(const anira_model_config& model) {
    for (const anira_tensor_spec& spec : model.m_outputs) {
        if (!spec.m_state_source.empty()) {
            config_error(at(spec) +
                         "state_source is set on an output; the pairing is stated on the State "
                         "input, which names the State output it is fed from");
        }
    }
    std::vector<uint32_t> named(model.m_outputs.size(), 0);
    for (const anira_tensor_spec& input : model.m_inputs) {
        if (input.m_role != ANIRA_ROLE_STATE) {
            if (!input.m_state_source.empty()) {
                config_error(at(input) + "state_source is set on a " + role_word(input.m_role) +
                             " tensor; only a State input has one");
            }
            continue;
        }
        size_t index = 0;
        const anira_tensor_spec& output = state_output_of(model, input, index);
        if (++named[index] > 1) {
            config_error(at(output) +
                         "is the state_source of more than one State input (the second is '" +
                         input.m_name + "'); a State output feeds exactly one State input");
        }
        if (output.m_dtype != input.m_dtype) {
            config_error(at(input) + "dtype " + dtype_label(input.m_dtype) +
                         " differs from the dtype " + dtype_label(output.m_dtype) +
                         " of its state_source '" + output.m_name +
                         "'; the two halves of a state pair have one dtype");
        }
        bool same_shape = output.m_ndim == input.m_ndim;
        for (uint32_t axis = 0; same_shape && axis < input.m_ndim; ++axis) {
            same_shape = output.m_axes[axis].m_extent == input.m_axes[axis].m_extent;
        }
        if (!same_shape) {
            config_error(at(input) + "its shape differs from the shape of its state_source '" +
                         output.m_name + "'; the two halves of a state pair have one shape");
        }
    }
    for (size_t i = 0; i < model.m_outputs.size(); ++i) {
        if (model.m_outputs[i].m_role == ANIRA_ROLE_STATE && named[i] == 0) {
            config_error(at(model.m_outputs[i]) +
                         "a State output that no State input names as its state_source");
        }
    }
}

// Whether a tensor is a Buffer tensor whose Time axis the job sets: it has one, and the model
// does not decide its extent (ANIRA_DATA_DEPENDENT). Such a tensor has a window, and under an
// Async contract it may be the anchor. Reads what check_spec derived.
bool buffer_with_job_time(const anira_tensor_spec& spec, const DerivedSpec& derived) {
    // check_spec gave exactly such a Buffer a window, whose minimum is at least 1 (DerivedSpec).
    return spec.m_role == ANIRA_ROLE_BUFFER && derived.m_window_min > 0;
}

// The anchor, the tensor whose Time axis is the model's clock, after check_spec. Under a Hard
// contract (`hard`) a Streamed tensor, which the model must have. Without a contract (the
// structural pass of anira_handler_create) the rules of the contract that admits the most,
// Async's: a Streamed tensor or a Buffer tensor whose Time axis the job sets, and a model with
// neither (an image model) has no anchor. The default: the first Streamed input, else the first
// Streamed output (a generator), else the first such Buffer input.
void resolve_anchor(const anira_model_config& model, const HardContract* hard, Derived& out) {
    const auto derived_of = [&](bool is_input, size_t index) -> const DerivedSpec& {
        return is_input ? out.m_inputs[index] : out.m_outputs[index];
    };
    bool any_streamed = false;
    for (const anira_tensor_spec& spec : model.m_inputs) {
        any_streamed = any_streamed || spec.m_role == ANIRA_ROLE_STREAMED;
    }
    for (const anira_tensor_spec& spec : model.m_outputs) {
        any_streamed = any_streamed || spec.m_role == ANIRA_ROLE_STREAMED;
    }
    if (hard != nullptr && !any_streamed) {
        config_error(
            "no Streamed tensor: a Hard contract's reference stream needs one on either side (a "
            "model without one runs under an Async contract)");
    }
    out.m_has_anchor = true;
    if (model.m_anchor.empty()) {
        out.m_anchor_named = false;
        for (size_t i = 0; i < model.m_inputs.size(); ++i) {
            if (model.m_inputs[i].m_role == ANIRA_ROLE_STREAMED) {
                out.m_anchor_is_input = true;
                out.m_anchor_index = i;
                return;
            }
        }
        for (size_t i = 0; i < model.m_outputs.size(); ++i) {
            if (model.m_outputs[i].m_role == ANIRA_ROLE_STREAMED) {
                out.m_anchor_is_input = false;
                out.m_anchor_index = i;
                return;
            }
        }
        for (size_t i = 0; i < model.m_inputs.size(); ++i) {
            if (buffer_with_job_time(model.m_inputs[i], out.m_inputs[i])) {
                out.m_anchor_is_input = true;
                out.m_anchor_index = i;
                return;
            }
        }
        // No anchor: a time ratio has nothing to be stated against.
        out.m_has_anchor = false;
        out.m_anchor_is_input = true;
        out.m_anchor_index = 0;
        for (const std::vector<anira_tensor_spec>* side : {&model.m_inputs, &model.m_outputs}) {
            for (const anira_tensor_spec& spec : *side) {
                if (spec.m_ratio_num != 0 || spec.m_ratio_den != 0) {
                    config_error(at(spec) +
                                 "a time ratio is stated against the anchor, and the model has "
                                 "none (no Streamed tensor, no Buffer input with a Time axis): "
                                 "name a Buffer tensor with a Time axis as the anchor");
                }
            }
        }
        return;
    }
    bool is_input = true;
    size_t index = 0;
    const anira_tensor_spec* spec = find_spec(model, model.m_anchor, &is_input, &index);
    if (spec == nullptr) { config_error("anchor '" + model.m_anchor + "' names no tensor"); }
    const bool buffer_anchor = buffer_with_job_time(*spec, derived_of(is_input, index));
    if (spec->m_role != ANIRA_ROLE_STREAMED && !buffer_anchor) {
        // A Buffer whose Time axis the job does not set, yet which has one, has a data-dependent
        // one.
        const bool data_dependent_time = derived_of(is_input, index).m_time_axis.has_value();
        const std::string what = windowless(spec->m_role, data_dependent_time);
        config_error("anchor '" + model.m_anchor + "' is " + what +
                     "; the anchor is a Streamed tensor, or under an Async contract a Buffer "
                     "tensor whose Time axis the job sets");
    }
    if (hard != nullptr && buffer_anchor) {
        config_error("anchor '" + model.m_anchor +
                     "' is a Buffer tensor; under a Hard contract the anchor is a Streamed tensor "
                     "(a Buffer anchor runs under an Async contract)");
    }
    if (spec->m_ratio_den != 0 && spec->m_ratio_num != spec->m_ratio_den) {
        config_error(at(*spec) + "the anchor's time ratio is 1:1 by definition (got " +
                     std::to_string(spec->m_ratio_num) + "/" + std::to_string(spec->m_ratio_den) +
                     ")");
    }
    out.m_anchor_named = true;
    out.m_anchor_is_input = is_input;
    out.m_anchor_index = index;
}

// ---- the anchor hops ----------------------------------------------------------------------

constexpr int64_t k_open = std::numeric_limits<int64_t>::max();  // a range without an upper bound

// a * b and a + b of non-negative operands; a result past int64_t is a window no host runs.
int64_t product(int64_t a, int64_t b, const anira_tensor_spec& spec) {
    if (a != 0 && b > k_open / a) { config_error(at(spec) + "the window and time ratio overflow"); }
    return a * b;
}
int64_t sum(int64_t a, int64_t b, const anira_tensor_spec& spec) {
    if (b > k_open - a) { config_error(at(spec) + "the window and time ratio overflow"); }
    return a + b;
}
int64_t ceil_div(int64_t a, int64_t b) {
    return a / b + (a % b != 0 ? 1 : 0);
}

// a * b modulo m for 0 <= a, b < m, without a product past 64 bits (doubling: every partial sum
// stays below 2 m < 2^64).
int64_t mul_mod(int64_t a, int64_t b, int64_t m) {
    const auto modulus = static_cast<uint64_t>(m);
    uint64_t result = 0;
    auto addend = static_cast<uint64_t>(a);
    for (auto rest = static_cast<uint64_t>(b); rest > 0; rest >>= 1U) {
        if ((rest & 1U) != 0U) { result = (result + addend) % modulus; }
        addend = (addend + addend) % modulus;
    }
    return static_cast<int64_t>(result);
}

// The inverse of a modulo m, for gcd(a, m) = 1 and m >= 1 (extended Euclid; every coefficient
// stays within m).
int64_t inverse_mod(int64_t a, int64_t m) {
    int64_t old_r = a % m;
    int64_t r = m;
    int64_t old_s = 1;
    int64_t s = 0;
    while (r != 0) {
        const int64_t quotient = old_r / r;
        old_r = std::exchange(r, old_r - (quotient * r));
        old_s = std::exchange(s, old_s - (quotient * s));
    }
    return old_s < 0 ? old_s + m : old_s % m;
}

// The x in [0, m) with divisor * x = value modulo m, for 0 <= value < m and gcd(divisor, m) = 1:
// the one solve of a linear congruence the anchor hops make (a quantum's residue, two grids met).
int64_t divide_mod(int64_t value, int64_t divisor, int64_t m) {
    return mul_mod(value, inverse_mod(divisor % m, m), m);
}

// The anchor hops a set of tensors allows: every hop T in [m_low, m_high] with
// T mod m_period == m_offset, 0 <= m_offset < m_period. The period is the joint grid of the time
// ratios' denominators and of the window quanta, the offset what the quanta and the overlaps add.
struct HopRange {
    int64_t m_period = 1;
    int64_t m_offset = 0;
    int64_t m_low = 1;
    int64_t m_high = k_open;
};

// The smallest anchor hop of a range; 0, never a hop, when the range holds none.
int64_t first_hop(const HopRange& range) {
    if (range.m_low > range.m_high) { return 0; }
    int64_t distance = range.m_offset - (range.m_low % range.m_period);
    if (distance < 0) { distance += range.m_period; }
    if (distance > range.m_high - range.m_low) { return 0; }
    return range.m_low + distance;
}

// The largest anchor hop of a range that holds one (first_hop); k_open where it has no upper
// bound.
int64_t last_hop(const HopRange& range) {
    if (range.m_high == k_open) { return k_open; }
    int64_t distance = (range.m_high % range.m_period) - range.m_offset;
    if (distance < 0) { distance += range.m_period; }
    return range.m_high - distance;
}

std::string hops_text(const HopRange& range) {
    if (range.m_low == range.m_high) { return "of " + std::to_string(range.m_low); }
    std::string grid;
    if (range.m_period != 1) {
        grid = "that is " +
               (range.m_offset == 0 ? std::string() : std::to_string(range.m_offset) + " plus ") +
               "a multiple of " + std::to_string(range.m_period) + " ";
    }
    return grid + "in [" + std::to_string(range.m_low) + ", " +
           (range.m_high == k_open ? std::string("unbounded") : std::to_string(range.m_high)) + "]";
}

// The anchor hops both ranges allow (their meet), the two grids met by the Chinese remainder
// theorem; m_period 0 when no hop lies on both grids, and the subject's overflow refusal when
// their joint period passes int64_t.
HopRange meet(const HopRange& a, const HopRange& b, const anira_tensor_spec& spec) {
    HopRange both{.m_low = std::max(a.m_low, b.m_low), .m_high = std::min(a.m_high, b.m_high)};
    const int64_t common = std::gcd(a.m_period, b.m_period);
    if ((b.m_offset - a.m_offset) % common != 0) {
        both.m_period = 0;
        return both;
    }
    // T = a.offset + a.period * t, with a.period * t = b.offset - a.offset modulo b.period.
    const int64_t reduced = b.m_period / common;
    int64_t difference = ((b.m_offset - a.m_offset) / common) % reduced;
    if (difference < 0) { difference += reduced; }
    const int64_t t = divide_mod(difference, a.m_period / common, reduced);
    both.m_period = product(a.m_period, reduced, spec);
    both.m_offset = a.m_offset + (a.m_period * t);  // below a.period * reduced: no overflow
    return both;
}

// The legal anchor hops a model allows as a refusal or a record names them: "only 256",
// "192 to 236", "2048 to unbounded in steps of 2048".
std::string anchor_hops_text(const AnchorHops& hops) {
    if (!hops.varies()) { return "only " + std::to_string(hops.m_first); }
    return std::to_string(hops.m_first) + " to " +
           (hops.m_last == k_open ? std::string("unbounded") : std::to_string(hops.m_last)) +
           (hops.m_step == 1 ? std::string() : " in steps of " + std::to_string(hops.m_step));
}

// One tensor whose hop follows the anchor hop T: it advances T * num / den elements per inference
// (its time ratio, reduced), so T is a multiple of den, keeps the window, that advance plus the
// overlap, within [window_min, window_max] and, with a window quantum, on its multiples.
struct HopNeed {
    bool m_is_input = true;
    size_t m_index = 0;
    int64_t m_num = 1;
    int64_t m_den = 1;
    HopRange m_range;
};

// One inference consumes the same span of the stream on every tensor, so the hops follow one
// anchor hop: the anchor's hop, which the anchor, every tensor with a declared time ratio and
// every flexible window (time ratio 1/1 without one) follow. A fixed window with no declared ratio
// keeps its own hop, its ratio derived from it. The anchor hops every such tensor allows are the
// model's (Derived::m_anchor_hops; D31): no host block pins one, and each tensor that follows
// runs, inference by inference, the window of the smallest. Only a Streamed anchor has hops: a
// model without an anchor, or with a Buffer one, runs under an Async contract alone, whose windows
// are each job's (resolve_anchor refuses both under a Hard contract), and its flexible windows
// stay unresolved here.
void resolve_anchor_hops(const anira_model_config& model, Derived& out) {
    const auto spec_of = [&](bool is_input, size_t index) -> const anira_tensor_spec& {
        return is_input ? model.m_inputs[index] : model.m_outputs[index];
    };
    if (!out.m_has_anchor ||
        spec_of(out.m_anchor_is_input, out.m_anchor_index).m_role != ANIRA_ROLE_STREAMED) {
        return;
    }
    const auto derived_of = [&](bool is_input, size_t index) -> DerivedSpec& {
        return is_input ? out.m_inputs[index] : out.m_outputs[index];
    };

    std::vector<HopNeed> needs;
    std::vector<std::string> folded;  // the tensors the range stands for, for the refusal
    HopRange range;
    const auto fold = [&](bool is_input, size_t index) {
        const anira_tensor_spec& spec = spec_of(is_input, index);
        const DerivedSpec& resolved = derived_of(is_input, index);  // the window in effect
        const bool anchor = is_input == out.m_anchor_is_input && index == out.m_anchor_index;
        HopNeed need{.m_is_input = is_input, .m_index = index};
        if (!anchor && spec.m_ratio_den != 0) {
            const int64_t common = std::gcd(spec.m_ratio_num, spec.m_ratio_den);
            need.m_num = spec.m_ratio_num / common;
            need.m_den = spec.m_ratio_den / common;
        }
        need.m_range.m_period = need.m_den;
        need.m_range.m_low =
            ceil_div(product(resolved.m_window_min - resolved.m_overlap, need.m_den, spec),
                     need.m_num);
        if (resolved.m_window_max != ANIRA_UNBOUNDED) {
            need.m_range.m_high =
                product(resolved.m_window_max - resolved.m_overlap, need.m_den, spec) / need.m_num;
        }
        // A window quantum q: T = den * u, and the window u * num + overlap a multiple of q, which
        // holds for u on one residue modulo q / gcd(num, q), or for none.
        const int64_t quantum = resolved.m_window_quantum;  // 0: none
        bool on_quantum = true;
        if (quantum != 0) {
            const int64_t common = std::gcd(need.m_num, quantum);
            on_quantum = resolved.m_overlap % common == 0;
            if (on_quantum) {
                const int64_t modulus = quantum / common;
                int64_t wanted = (resolved.m_overlap / common) % modulus;  // u * num' = -overlap'
                wanted = wanted == 0 ? 0 : modulus - wanted;
                const int64_t u = divide_mod(wanted, need.m_num / common, modulus);
                need.m_range.m_period = product(need.m_den, modulus, spec);
                need.m_range.m_offset = need.m_den * u;  // below den * modulus: no overflow
            }
        }

        const bool fixed = resolved.m_window_min == resolved.m_window_max;
        std::string window = fixed ? "window " + std::to_string(resolved.m_window_min)
                                   : "window [" + std::to_string(resolved.m_window_min) + ", " +
                                         (resolved.m_window_max == ANIRA_UNBOUNDED
                                              ? std::string("unbounded")
                                              : std::to_string(resolved.m_window_max)) +
                                         "]";
        if (resolved.m_window_derived) {
            window +=
                fixed ? " (derived from the Time extent)" : " (derived: the Time axis is dynamic)";
        }
        if (quantum != 0) {
            window += " on window_quantum " + std::to_string(quantum);
            if (resolved.m_overlap != 0) {
                window += " with overlap " + std::to_string(resolved.m_overlap);
            }
        }
        const std::string ratio =
            spec.m_ratio_den == 0
                ? std::string("1/1 (a flexible window's default)")
                : std::to_string(spec.m_ratio_num) + "/" + std::to_string(spec.m_ratio_den);
        const std::string subject = anchor ? window : "time ratio " + ratio + " and " + window;
        if (!on_quantum || first_hop(need.m_range) == 0) {
            config_error(at(spec) + subject + (anchor ? " admits" : " admit") +
                         " no whole anchor hop");
        }

        const HopRange both = meet(range, need.m_range, spec);
        if (both.m_period == 0 || first_hop(both) == 0) {
            std::string names;
            for (const std::string& name : folded) {
                names += (names.empty() ? "'" : ", '") + name + "'";
            }
            const bool one = folded.size() == 1;
            config_error(at(spec) + subject + (anchor ? " needs" : " need") + " an anchor hop " +
                         hops_text(need.m_range) + ", but " + (one ? "tensor " : "tensors ") +
                         names +
                         (range.m_low == range.m_high
                              ? std::string(one ? " fixes" : " fix") + " the anchor hop at " +
                                    std::to_string(range.m_low)
                              : std::string(one ? " allows" : " allow") + " an anchor hop " +
                                    hops_text(range)));
        }
        range = both;
        folded.push_back(spec.m_name);
        needs.push_back(need);
    };

    fold(out.m_anchor_is_input, out.m_anchor_index);
    const auto fold_side = [&](bool is_input) {
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        for (size_t i = 0; i < specs.size(); ++i) {
            const anira_tensor_spec& spec = specs[i];
            const bool anchor = is_input == out.m_anchor_is_input && i == out.m_anchor_index;
            const DerivedSpec& resolved = derived_of(is_input, i);
            const bool follows =
                spec.m_ratio_den != 0 || resolved.m_window_min != resolved.m_window_max;
            if (spec.m_role == ANIRA_ROLE_STREAMED && !anchor && follows) { fold(is_input, i); }
        }
    };
    fold_side(true);
    fold_side(false);

    const int64_t first = first_hop(range);  // the fold kept one
    const int64_t last = last_hop(range);
    out.m_anchor_hops =
        AnchorHops{.m_first = first, .m_step = last > first ? range.m_period : 0, .m_last = last};

    for (const HopNeed& need : needs) {
        const anira_tensor_spec& spec = spec_of(need.m_is_input, need.m_index);
        DerivedSpec& derived = derived_of(need.m_is_input, need.m_index);
        derived.m_follow_num = need.m_num;
        derived.m_follow_den = need.m_den;
        // A fixed window is check_spec's, kept by the range.
        if (derived.m_window_min == derived.m_window_max) { continue; }
        derived.m_hop = product(first / need.m_den, need.m_num, spec);
        derived.m_window_used = sum(derived.m_hop, derived.m_overlap, spec);
        const std::optional<size_t> time_axis = derived.m_time_axis;  // a Streamed tensor's
        if (time_axis.has_value() && derived.m_dims[*time_axis] == ANIRA_DYNAMIC) {
            derived.m_dims[*time_axis] = derived.m_window_used;
        }
    }
}

// Under a Hard contract every call runs a legal anchor hop, and where several are legal each
// call's own (D22): a tensor that keeps its own hop (a fixed window without a declared time ratio)
// then has no ratio to the anchor, which a stream needs. Refused, naming the tensor and the
// anchor hops: a declared time ratio makes such a window follow the anchor hop (and fixes it), a
// fixed window on the anchor fixes the anchor hop.
void check_own_hops(const anira_model_config& model, const Derived& out) {
    const AnchorHops& hops = out.m_anchor_hops;
    if (!hops.varies()) { return; }
    const auto check_side = [&hops](const std::vector<anira_tensor_spec>& specs,
                                    const std::vector<DerivedSpec>& side) {
        for (size_t i = 0; i < specs.size(); ++i) {
            const DerivedSpec& derived = side[i];
            if (specs[i].m_role != ANIRA_ROLE_STREAMED || derived.m_follow_den != 0) { continue; }
            config_error(at(specs[i]) + window_text(derived.m_window_min, derived.m_window_max) +
                         " without a time ratio keeps a hop of its own, but each call runs an "
                         "anchor hop of its own (" +
                         anchor_hops_text(hops) +
                         "), which a hop of its own does not follow: declare its time ratio, or a "
                         "fixed window on the anchor");
        }
    };
    check_side(model.m_inputs, out.m_inputs);
    check_side(model.m_outputs, out.m_outputs);
}

// Whether a custom row's id is served: on the C path by an engine registered on the pipeline
// (anira.v2.custom included); on the bridge, which has no pipeline, the id anira.v2.custom
// alone, by the 2.x pass-through, until the cut-over.
bool serves_custom_id(const std::string& id, const EngineFacts* engines) {
    if (engines == nullptr) { return id == k_v2_custom_engine; }
    return std::ranges::find(engines->m_ids, id) != engines->m_ids.end();
}

// Whether the registered engine of a custom row declares ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, which
// admits an entry without a source (neither a path nor bytes).
bool needs_no_model(const std::string& id, const EngineFacts* engines) {
    if (engines == nullptr) { return false; }
    const auto found = std::ranges::find(engines->m_ids, id);
    if (found == engines->m_ids.end()) { return false; }
    const auto at = static_cast<size_t>(found - engines->m_ids.begin());
    return at < engines->m_flags.size() &&
           (engines->m_flags[at] & ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL) != 0;
}

void check_rows(const anira_model_config& model,
                const anira_backend_id* candidates,
                uint32_t num_candidates,
                const EngineFacts* engines,
                Derived& out,
                bool default_set) {
    if (model.m_models.empty()) {
        config_error("no model entry: add a model by path or bytes at least once");
    }
    // The rows kept so far, keyed by (engine, id, pin): every custom row maps to the 2.x CUSTOM
    // backend, and the plans are resolved by row, so two registered engines on two rows are
    // two plans, and so are two rows of one engine pinned to two providers (an export per
    // backend); two rows naming one engine (or one id) with the same pin, or both without one,
    // are one plan too many.
    struct Taken {
        anira_engine m_engine;
        std::string m_engine_id;
        anira_provider m_provider;
        std::string m_provider_id;
        size_t m_row;
    };
    std::vector<Taken> taken;
    for (size_t i = 0; i < model.m_models.size(); ++i) {
        const ModelEntry& row = model.m_models[i];
        std::vector<PlanKey> plans =
            matching_plans(i, row, candidates, num_candidates, default_set, engines);
        if (plans.empty()) { continue; }
        if (row.is_custom()) {
            if (!serves_custom_id(row.m_engine_id, engines)) {
                not_supported(at_row(i) + "custom engine '" + row.m_engine_id +
                              "' is not added to this pipeline "
                              "(anira_pipeline_add_engine)");
            }
        } else if (!engine_enabled(row.m_engine)) {
            not_supported(
                at_row(i) + "engine '" + engine_word(row.m_engine) +
                "' is not in this build (its engines: " + engines_list(enabled_engines()) +
                "); name the candidates to skip the entries this build cannot load");
        }
        if (row.m_path.empty() && !row.has_bytes() &&
            !(row.is_custom() && needs_no_model(row.m_engine_id, engines))) {
            config_error(at_row(i) + "neither a path nor bytes (an entry without a source is " +
                         "legal for a custom engine that declares " +
                         "ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL alone)");
        }
        for (const Taken& other : taken) {
            if (other.m_engine == row.m_engine && other.m_engine_id == row.m_engine_id &&
                other.m_provider == row.m_provider && other.m_provider_id == row.m_provider_id) {
                config_error(at_row(other.m_row) + "and models[" + std::to_string(i) +
                             "] both name engine '" + engine_label(row) + "'" +
                             (row.is_pinned() ? " pinned to provider '" + pin_label(row) + "'"
                                              : " without a provider pin") +
                             "; one entry per engine and provider");
            }
        }
        taken.push_back(Taken{.m_engine = row.m_engine,
                              .m_engine_id = row.m_engine_id,
                              .m_provider = row.m_provider,
                              .m_provider_id = row.m_provider_id,
                              .m_row = i});
        out.m_rows.push_back(i);
        out.m_plans.insert(out.m_plans.end(),
                           std::make_move_iterator(plans.begin()),
                           std::make_move_iterator(plans.end()));
    }
    if (out.m_rows.empty()) {
        // Zero plans is a configuration the caller can fix, not a limit of this build.
        config_error("none of the " + std::to_string(model.m_models.size()) +
                     " model entries runs on a candidate backend (candidates: " +
                     candidates_list(candidates, num_candidates) + ")");
    }
    if (model.m_default_engine != ANIRA_ENGINE_NONE || !model.m_default_engine_id.empty()) {
        bool found = false;
        for (const ModelEntry& row : model.m_models) {
            found = found || (model.m_default_engine_id.empty()
                                  ? (row.m_engine == model.m_default_engine && !row.is_custom())
                                  : row.m_engine_id == model.m_default_engine_id);
        }
        if (!found) {
            config_error("default_engine '" +
                         engine_label(model.m_default_engine, model.m_default_engine_id) +
                         "' names no model entry");
        }
    }
    // The default provider, what the configuration alone decides: an entry of the default
    // engine (any entry without one) that may run on it, a neutral entry or one pinned to it.
    // Whether a plan runs on it here is the candidates' and the context's, and falls back at
    // prepare as the default engine's does.
    if (model.m_default_provider != ANIRA_PROVIDER_NONE || !model.m_default_provider_id.empty()) {
        const bool any_engine =
            model.m_default_engine == ANIRA_ENGINE_NONE && model.m_default_engine_id.empty();
        bool found = false;
        for (const ModelEntry& row : model.m_models) {
            const bool of_engine =
                any_engine || (model.m_default_engine_id.empty()
                                   ? (row.m_engine == model.m_default_engine && !row.is_custom())
                                   : row.m_engine_id == model.m_default_engine_id);
            const bool neutral = !row.is_pinned();
            const bool pinned_to_it = row.m_provider == model.m_default_provider &&
                                      row.m_provider_id == model.m_default_provider_id;
            found = found || (of_engine && (neutral || pinned_to_it));
        }
        if (!found) {
            config_error(
                "default_provider '" +
                provider_label(model.m_default_provider, model.m_default_provider_id) +
                "' runs no model entry" +
                (any_engine
                     ? std::string()
                     : " of default_engine '" +
                           engine_label(model.m_default_engine, model.m_default_engine_id) + "'") +
                ": each is pinned to another provider");
        }
    }
}

// A spec with its dynamic Time extent resolved, for the layout helpers.
anira_tensor_spec resolved_spec(const anira_tensor_spec& spec, const DerivedSpec& derived) {
    anira_tensor_spec copy = spec;
    for (size_t i = 0; i < copy.m_ndim; ++i) { copy.m_axes[i].m_extent = derived.m_dims[i]; }
    return copy;
}

// Whether an engine binds one side of its tensors by position alone, with no name to bind
// to: ExecuTorch on both sides (its method meta carries no tensor names), LibTorch on the
// output side (a method's return is a tuple of unnamed tensors); the other engines and the
// other sides have names (the graph's, the signature's, the method's arguments).
bool binds_by_position(anira_engine engine, bool is_input) noexcept {
    switch (engine) {
        case ANIRA_ENGINE_EXECUTORCH: return true;
        case ANIRA_ENGINE_LIBTORCH: return !is_input;
        default: return false;
    }
}

// The tensor records of every surviving row: a record must name a tensor of the spec; a name
// on a side its engine binds by position is refused (the name would bind nothing, and a
// silently ignored name is what the rule replaces); a layout must fit the spec and move
// axes of extent 1 alone.
void check_layouts(const anira_model_config& model, const Derived& derived) {
    for (const size_t index : derived.m_rows) {
        const ModelEntry& row = model.m_models[index];
        for (const auto& [canonical, binding] : row.m_tensors) {
            bool is_input = true;
            size_t spec_index = 0;
            const anira_tensor_spec* spec = find_spec(model, canonical, &is_input, &spec_index);
            if (spec == nullptr) {
                config_error(at_row(index) + "the tensor record names no tensor '" + canonical +
                             "'");
            }
            if (!binding.m_name.empty() && !row.is_custom() &&
                binds_by_position(row.m_engine, is_input)) {
                not_supported(at_row(index) + at(*spec) + std::string(engine_word(row.m_engine)) +
                              " binds its " + (is_input ? "inputs" : "outputs") +
                              " by position; drop the name, keep the layout");
            }
            if (binding.m_layout.empty()) { continue; }  // a name alone binds by that name
            const DerivedSpec& d =
                is_input ? derived.m_inputs[spec_index] : derived.m_outputs[spec_index];
            std::string why;
            switch (classify_layout(resolved_spec(*spec, d), binding.m_layout, &why)) {
                case LayoutKind::Identity:
                case LayoutKind::View: break;
                case LayoutKind::Transpose:
                    not_supported(at_row(index) + at(*spec) +
                                  "the layout moves an axis of extent above 1 (a transpose); "
                                  "the 2.x runtime binds the spec's axis order and can only "
                                  "re-view unit axes");
                case LayoutKind::Invalid:
                default: config_error(at_row(index) + at(*spec) + "layout " + why);
            }
        }
    }
}

void check_extensions(const anira_model_config& model,
                      const anira_context_config* config,
                      const anira_contract* contract,
                      const anira_backend_id* candidates,
                      uint32_t num_candidates,
                      const std::vector<ExtConsumer>* pipeline = nullptr) {
    anira_error local = ANIRA_ERROR_INIT;
    const anira_status status =
        ext_check_consumed(model, config, contract, candidates, num_candidates, &local, pipeline);
    if (ANIRA_FAILED(status)) { refuse(status, local.message); }
}

}  // namespace

// ---- the public pieces ----------------------------------------------------------------------

bool engine_is_candidate(anira_engine engine,
                         const std::string& engine_id,
                         const anira_backend_id* candidates,
                         uint32_t num_candidates) noexcept {
    if (candidates == nullptr) { return true; }
    for (uint32_t i = 0; i < num_candidates; ++i) {
        const anira_backend_id& id = candidates[i];
        if (id.engine_id != nullptr) {
            if (!engine_id.empty() && engine_id == id.engine_id) { return true; }
            continue;
        }
        if (id.engine == static_cast<uint32_t>(engine)) { return true; }
    }
    return false;
}

PlanKey home_provider(size_t row_index, const ModelEntry& row, const EngineFacts* engines) {
    PlanKey cpu{.m_row = row_index, .m_provider = ANIRA_PROVIDER_CPU, .m_provider_id = {}};
    if (!row.is_custom() || engines == nullptr) { return cpu; }
    for (size_t i = 0; i < engines->m_ids.size() && i < engines->m_providers.size(); ++i) {
        if (engines->m_ids[i] != row.m_engine_id) { continue; }
        const std::vector<std::string>& listed = engines->m_providers[i];
        if (listed.empty() || std::ranges::find(listed, "cpu") != listed.end()) { return cpu; }
        const anira_provider provider = provider_of_name(listed.front());
        return PlanKey{
            .m_row = row_index,
            .m_provider = provider,
            .m_provider_id = provider == ANIRA_PROVIDER_CUSTOM ? listed.front() : std::string()};
    }
    return cpu;
}

std::vector<PlanKey> matching_plans(size_t row_index,
                                    const ModelEntry& row,
                                    const anira_backend_id* candidates,
                                    uint32_t num_candidates,
                                    bool default_set,
                                    const EngineFacts* engines) {
    std::vector<PlanKey> plans;
    if (candidates == nullptr ||
        (default_set &&
         engine_is_candidate(row.m_engine, row.m_engine_id, candidates, num_candidates))) {
        // The bridge's rule, and the default set's for an engine it names: one plan per row,
        // on its pin or on its engine's home provider (the CPU path, or a custom engine's first
        // listed provider when it does not serve the CPU path).
        plans.push_back(row.is_pinned() ? PlanKey{.m_row = row_index,
                                                  .m_provider = row.m_provider,
                                                  .m_provider_id = row.m_provider_id}
                                        : home_provider(row_index, row, engines));
        return plans;
    }
    if (default_set) { return plans; }
    for (uint32_t i = 0; i < num_candidates; ++i) {
        const anira_backend_id& id = candidates[i];
        if (!engine_is_candidate(row.m_engine, row.m_engine_id, &id, 1)) { continue; }
        PlanKey plan{.m_row = row_index,
                     .m_provider = static_cast<anira_provider>(id.provider),
                     .m_provider_id = std::string(candidate_provider_id(id))};
        // A pinned entry accepts its pin alone; a neutral one whatever the candidate names.
        if (row.is_pinned() &&
            (plan.m_provider != row.m_provider || plan.m_provider_id != row.m_provider_id)) {
            continue;
        }
        if (std::ranges::find(plans, plan) == plans.end()) { plans.push_back(std::move(plan)); }
    }
    return plans;
}

bool row_is_candidate(const ModelEntry& row,
                      const anira_backend_id* candidates,
                      uint32_t num_candidates) {
    return !matching_plans(0, row, candidates, num_candidates).empty();
}

std::vector<ExtConsumer> pipeline_consumers(const ProcessorFacts* processors,
                                            const EngineFacts* engines) {
    std::vector<ExtConsumer> consumers;
    if (processors != nullptr) {
        consumers.insert(consumers.end(),
                         processors->m_consumers.begin(),
                         processors->m_consumers.end());
    }
    if (engines != nullptr) {
        consumers.insert(consumers.end(), engines->m_consumers.begin(), engines->m_consumers.end());
    }
    return consumers;
}

std::vector<int64_t> engine_dims_of(const anira_tensor_spec& spec,
                                    const DerivedSpec& derived,
                                    const std::vector<uint32_t>& layout) {
    if (layout.empty()) { return derived.m_dims; }
    return engine_dims(resolved_spec(spec, derived), layout);
}

std::optional<size_t> engine_time_axis(const DerivedSpec& derived,
                                       const std::vector<uint32_t>& layout) {
    if (!derived.m_time_axis.has_value() || layout.empty()) { return derived.m_time_axis; }
    for (size_t engine_axis = 0; engine_axis < layout.size(); ++engine_axis) {
        if (layout[engine_axis] == *derived.m_time_axis) { return engine_axis; }
    }
    return std::nullopt;
}

int64_t hop_at_anchor_hop(const DerivedSpec& derived, int64_t anchor_hop) noexcept {
    if (derived.m_follow_den <= 0) { return derived.m_hop; }
    // Saturated where it passes int64_t (a ratio's numerator over an unbounded window): no load
    // takes such a template.
    const int64_t steps = anchor_hop / derived.m_follow_den;
    if (derived.m_follow_num != 0 && steps > k_open / derived.m_follow_num) { return k_open; }
    return steps * derived.m_follow_num;
}

const DerivedSpec* anchor_spec(const Derived& derived) noexcept {
    if (!derived.m_has_anchor) { return nullptr; }
    const std::vector<DerivedSpec>& side =
        derived.m_anchor_is_input ? derived.m_inputs : derived.m_outputs;
    return derived.m_anchor_index < side.size() ? &side[derived.m_anchor_index] : nullptr;
}

int64_t window_at_anchor_hop(const DerivedSpec& derived, int64_t anchor_hop) noexcept {
    if (derived.m_follow_den <= 0) { return derived.m_window_used; }
    const int64_t hop = hop_at_anchor_hop(derived, anchor_hop);
    return hop > k_open - derived.m_overlap ? k_open : hop + derived.m_overlap;
}

int64_t anchor_window_at(const Derived& derived, int64_t anchor_hop) noexcept {
    const DerivedSpec* anchor = anchor_spec(derived);
    return anchor != nullptr ? window_at_anchor_hop(*anchor, anchor_hop) : anchor_hop;
}

namespace {

// What a call may hold of the anchor's elements: fewer than the smallest anchor hop waiting, and
// what its block brings; saturated at INT64_MAX.
int64_t held_by_call(int64_t smallest, int64_t brought) noexcept {
    return brought > k_open - smallest ? k_open : smallest - 1 + brought;
}

}  // namespace

CallAnchorHops call_anchor_hops(const Derived& derived, const HardContract& hard) noexcept {
    const AnchorHops& hops = derived.m_anchor_hops;
    int64_t smallest = hops.m_first;
    if (const DerivedSpec* anchor = anchor_spec(derived); smallest == 0 && anchor != nullptr) {
        // No anchor hops: the anchor's own hop, 0 without a stream.
        smallest = anchor->m_hop;
    }
    CallAnchorHops calls{.m_smallest = smallest, .m_largest = smallest};
    if (!hops.varies() || !(hard.m_host_block_max > 0.0)) { return calls; }
    // The most anchor elements one call brings: the host moves whole elements, at most the ceiling
    // of its largest block (check_contract bounded the block to 2^48 elements).
    const anira::LatencyCalculator::Rational block =
        anira::LatencyCalculator::rationalize(hard.m_host_block_max);
    const int64_t brought = (block.m_numerator / block.m_denominator) +
                            (block.m_numerator % block.m_denominator != 0 ? 1 : 0);
    const int64_t bound = std::min(hops.m_last, held_by_call(hops.m_first, brought));
    calls.m_largest = hops.m_first + ((bound - hops.m_first) / hops.m_step * hops.m_step);
    calls.m_step = calls.varies() ? hops.m_step : 0;
    return calls;
}

int64_t CallAnchorHops::next_hop(int64_t available) const noexcept {
    if (m_smallest <= 0 || available < m_smallest) { return 0; }
    if (!varies()) { return m_smallest; }
    // The legal anchor hops are m_smallest + i * m_step: the largest of them at or below both.
    const int64_t bound = std::min(available, m_largest);
    return m_smallest + ((bound - m_smallest) / m_step * m_step);
}

int64_t CallAnchorHops::windows_over(int64_t available, int64_t at_most) const noexcept {
    int64_t windows = 0;
    while (windows < at_most) {
        const int64_t hop = next_hop(available);
        if (hop == 0) { break; }
        available -= hop;
        ++windows;
    }
    return windows;
}

int64_t CallAnchorHops::held(int64_t brought) const noexcept {
    return held_by_call(m_smallest, brought);
}

int64_t CallAnchorHops::most_windows(int64_t brought) const noexcept {
    if (m_smallest <= 0 || brought <= 0) { return 0; }
    const int64_t elements = held(brought);
    const int64_t of_the_smallest = elements / m_smallest;
    if (!varies()) { return of_the_smallest; }
    // Over `elements` the windows are the largest as often as it fits (K), then, over the
    // rest R when R reaches the smallest, the largest legal hop at or below R and, from what that
    // leaves below the step, the smallest as often as it fits: at most (step - 1) / smallest of
    // those (the tail; none while the step is at most the smallest). So every count over at most
    // `elements` is at most K + 1 + tail where its own rest reaches the smallest, and K +
    // tail otherwise (fewer elements fill one largest fewer, and their rest's windows no more).
    const int64_t largest = elements / m_largest;
    const int64_t tail = m_step > m_smallest ? (m_step - 1) / m_smallest : 0;
    const int64_t rest_windows =
        elements % m_largest >= m_smallest ? 1 + tail : (largest >= 1 ? tail : 0);
    return std::min(of_the_smallest, largest + rest_windows);
}

int64_t CallAnchorHops::middle_hop() const noexcept {
    if (!varies() || m_step <= 0) { return 0; }
    // m_largest is legal, so the range is a whole number of steps; the middle step of at least two.
    const int64_t steps = (m_largest - m_smallest) / m_step;
    if (steps < 2) { return 0; }
    return m_smallest + (steps / 2 * m_step);
}

std::optional<FlexibleWindow> first_flexible_window(const anira_model_config& model,
                                                    const Derived& derived) {
    for (const bool is_input : {true, false}) {
        const std::vector<anira_tensor_spec>& specs = is_input ? model.m_inputs : model.m_outputs;
        const std::vector<DerivedSpec>& side = is_input ? derived.m_inputs : derived.m_outputs;
        for (size_t slot = 0; slot < specs.size() && slot < side.size(); ++slot) {
            const anira_tensor_spec& spec = specs[slot];
            const std::optional<size_t> time = side[slot].m_time_axis;
            // A Streamed window, or a Buffer one (an Async job's whole tensor, D3): the job's
            // extent is the call's.
            const bool windowed =
                spec.m_role == ANIRA_ROLE_STREAMED || spec.m_role == ANIRA_ROLE_BUFFER;
            if (windowed && side[slot].m_window_min != side[slot].m_window_max &&
                time.has_value() && *time < spec.m_ndim &&
                spec.m_axes[*time].m_extent == ANIRA_DYNAMIC) {
                return FlexibleWindow{.m_is_input = is_input,
                                      .m_slot = slot,
                                      .m_spec = &spec,
                                      .m_derived = &side[slot]};
            }
        }
    }
    return std::nullopt;
}

std::string engine_label(const ModelEntry& row) {
    return engine_label(row.m_engine, row.m_engine_id);
}

std::vector<anira_engine> enabled_engines() {
    std::vector<anira_engine> engines;
#ifdef USE_ONNXRUNTIME
    engines.push_back(ANIRA_ENGINE_ONNXRUNTIME);
#endif
#ifdef USE_EXECUTORCH
    engines.push_back(ANIRA_ENGINE_EXECUTORCH);
#endif
#ifdef USE_LITERT
    engines.push_back(ANIRA_ENGINE_LITERT);
#endif
#ifdef USE_LIBTORCH
    engines.push_back(ANIRA_ENGINE_LIBTORCH);
#endif
#ifdef USE_TFLITE
    engines.push_back(ANIRA_ENGINE_TFLITE);
#endif
    return engines;
}

bool engine_enabled(anira_engine engine) {
    const std::vector<anira_engine> engines = enabled_engines();
    return std::ranges::find(engines, engine) != engines.end();
}

void validate(const anira_model_config& model,
              const anira_contract* contract,
              const anira_backend_id* candidates,
              uint32_t num_candidates,
              Derived& out,
              const ProcessorFacts* processors,
              const EngineFacts* engines,
              bool default_set) {
    out = Derived{};
    if (model.m_inputs.empty()) { config_error("no input tensor"); }
    if (model.m_outputs.empty()) { config_error("no output tensor"); }
    if (contract != nullptr) { check_contract(*contract, model, processors); }
    const HardContract* hard = contract != nullptr ? contract->hard() : nullptr;
    check_state(model);
    out.m_inputs.resize(model.m_inputs.size());
    out.m_outputs.resize(model.m_outputs.size());
    for (size_t i = 0; i < model.m_inputs.size(); ++i) {
        check_spec(model.m_inputs[i], true, out.m_inputs[i]);
    }
    for (size_t i = 0; i < model.m_outputs.size(); ++i) {
        check_spec(model.m_outputs[i], false, out.m_outputs[i]);
    }
    resolve_anchor(model, hard, out);
    resolve_anchor_hops(model, out);
    if (hard != nullptr) { check_own_hops(model, out); }
    // A range's blocks in hops of the anchor, under the declared quantum or the default one, need a
    // common denominator the latency can count on (LatencyCalculator::block_grid). Unset host
    // blocks have none to count: prepare refuses them by name (check_host_blocks).
    if (hard != nullptr && hard->m_host_block_max > 0.0) {
        try {
            static_cast<void>(anira::LatencyCalculator::block_grid(out, *hard));
        } catch (const std::invalid_argument& error) { config_error(error.what()); }
    }
    out.m_stateful = model.m_state == ANIRA_MODEL_STATEFUL ||
                     std::ranges::any_of(model.m_inputs, [](const anira_tensor_spec& spec) {
                         return spec.m_role == ANIRA_ROLE_STATE;
                     });
    check_rows(model, candidates, num_candidates, engines, out, default_set);
    check_layouts(model, out);
    const std::vector<ExtConsumer> consumers = pipeline_consumers(processors, engines);
    check_extensions(model,
                     nullptr,
                     contract,
                     candidates,
                     num_candidates,
                     consumers.empty() ? nullptr : &consumers);
}

namespace {

// The extents of a tensor as a message names them: "[1, 1, 512]".
std::string extents_text(const std::vector<int64_t>& dims) {
    std::string text = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        text += (i == 0 ? "" : ", ") + std::to_string(dims[i]);
    }
    return text + "]";
}

// A slot as a message of the form rule names it: the side, the slot and the canonical name.
std::string slot_text(bool is_input, size_t slot, const std::string& name) {
    return std::string(is_input ? "input" : "output") + " slot " + std::to_string(slot) + " '" +
           name + "'";
}

// The two variants of one comparison of the form rule, by their indices in the stage: the one
// that is checked and the first one, whose form it must have.
struct ComparedVariants {
    size_t m_other = 0;
    size_t m_first = 0;
};

// The refusal of the form rule: the variant, where (a slot, or nothing for a property of the
// whole model), the property and both values.
[[noreturn]] void form_error(const ComparedVariants& variant,
                             const std::string& where,
                             const std::string& property,
                             const std::string& value,
                             const std::string& first_value) {
    config_error("variants[" + std::to_string(variant.m_other) +
                 "]: " + (where.empty() ? std::string() : where + ": ") + "the " + property +
                 " is " + value + ", but " + first_value + " in variants[" +
                 std::to_string(variant.m_first) +
                 "]; every variant of an inference stage has the form of the " +
                 "first one (a model of another form is another handler)");
}

// One side of the form rule, position by position.
void check_same_side(const std::vector<anira_tensor_spec>& first_specs,
                     const std::vector<DerivedSpec>& first,
                     const std::vector<anira_tensor_spec>& other_specs,
                     const std::vector<DerivedSpec>& other,
                     bool is_input,
                     const ComparedVariants& variant) {
    if (other.size() != first.size()) {
        form_error(variant,
                   {},
                   std::string("number of ") + (is_input ? "input" : "output") + " tensors",
                   std::to_string(other.size()),
                   std::to_string(first.size()));
    }
    const auto window_max_text = [](int64_t window_max) {
        return window_max == ANIRA_UNBOUNDED ? std::string("unbounded")
                                             : std::to_string(window_max);
    };
    const auto time_axis_text = [](const std::optional<size_t>& axis) {
        return axis.has_value() ? "axis " + std::to_string(*axis) : std::string("none");
    };
    for (size_t slot = 0; slot < first.size(); ++slot) {
        const anira_tensor_spec& spec = other_specs[slot];
        const anira_tensor_spec& first_spec = first_specs[slot];
        const DerivedSpec& derived = other[slot];
        const DerivedSpec& first_derived = first[slot];
        // The slot is named as the first variant names it: the name itself is a property.
        const std::string where = slot_text(is_input, slot, first_spec.m_name);
        const auto differs = [&](const std::string& property,
                                 const std::string& value,
                                 const std::string& first_value) {
            form_error(variant, where, property, value, first_value);
        };
        if (spec.m_role != first_spec.m_role) {
            differs("role", role_word(spec.m_role), role_word(first_spec.m_role));
        }
        if (spec.m_name != first_spec.m_name) {
            differs("canonical name", "'" + spec.m_name + "'", "'" + first_spec.m_name + "'");
        }
        if (derived.m_dtype != first_derived.m_dtype) {
            differs("dtype", dtype_label(derived.m_dtype), dtype_label(first_derived.m_dtype));
        }
        if (derived.m_dims != first_derived.m_dims) {
            differs("shape", extents_text(derived.m_dims), extents_text(first_derived.m_dims));
        }
        if (derived.m_channels != first_derived.m_channels) {
            differs("channel count",
                    std::to_string(derived.m_channels),
                    std::to_string(first_derived.m_channels));
        }
        if (derived.m_window_min != first_derived.m_window_min) {
            differs("window minimum",
                    std::to_string(derived.m_window_min),
                    std::to_string(first_derived.m_window_min));
        }
        if (derived.m_window_max != first_derived.m_window_max) {
            differs("window maximum",
                    window_max_text(derived.m_window_max),
                    window_max_text(first_derived.m_window_max));
        }
        if (derived.m_overlap != first_derived.m_overlap) {
            differs("overlap",
                    std::to_string(derived.m_overlap),
                    std::to_string(first_derived.m_overlap));
        }
        // The legal windows are the multiples of the quantum (none is 0, a declared 1 too).
        if (derived.m_window_quantum != first_derived.m_window_quantum) {
            differs("window quantum",
                    std::to_string(derived.m_window_quantum),
                    std::to_string(first_derived.m_window_quantum));
        }
        // The hop ahead of the window an inference runs at (a flexible one's at the smallest
        // anchor hop): with equal overlaps the two differ together (the window is the hop plus the
        // overlap), and the hop is what the stream advances by.
        if (derived.m_hop != first_derived.m_hop) {
            differs("hop", std::to_string(derived.m_hop), std::to_string(first_derived.m_hop));
        }
        if (derived.m_window_used != first_derived.m_window_used) {
            differs("window",
                    std::to_string(derived.m_window_used),
                    std::to_string(first_derived.m_window_used));
        }
        if (derived.m_time_axis != first_derived.m_time_axis) {
            differs("Time axis",
                    time_axis_text(derived.m_time_axis),
                    time_axis_text(first_derived.m_time_axis));
        }
    }
}

}  // namespace

void check_same_form(const anira_model_config& first,
                     const Derived& first_derived,
                     const anira_model_config& other,
                     const Derived& other_derived,
                     size_t other_variant,
                     size_t first_variant) {
    const ComparedVariants variant{.m_other = other_variant, .m_first = first_variant};
    check_same_side(first.m_inputs,
                    first_derived.m_inputs,
                    other.m_inputs,
                    other_derived.m_inputs,
                    /*is_input=*/true,
                    variant);
    check_same_side(first.m_outputs,
                    first_derived.m_outputs,
                    other.m_outputs,
                    other_derived.m_outputs,
                    /*is_input=*/false,
                    variant);
    // The names and the roles are equal at every position from here on: a slot is named once.
    const auto anchor_text = [](const anira_model_config& model, const Derived& derived) {
        if (!derived.m_has_anchor) { return std::string("none"); }
        const std::vector<anira_tensor_spec>& specs =
            derived.m_anchor_is_input ? model.m_inputs : model.m_outputs;
        return slot_text(derived.m_anchor_is_input,
                         derived.m_anchor_index,
                         specs[derived.m_anchor_index].m_name);
    };
    if (other_derived.m_has_anchor != first_derived.m_has_anchor ||
        other_derived.m_anchor_is_input != first_derived.m_anchor_is_input ||
        other_derived.m_anchor_index != first_derived.m_anchor_index) {
        form_error(variant,
                   {},
                   "anchor",
                   anchor_text(other, other_derived),
                   anchor_text(first, first_derived));
    }
    // The anchor hops a call may run (D31), which the windows and the time ratios give together.
    if (other_derived.m_anchor_hops != first_derived.m_anchor_hops) {
        form_error(variant,
                   {},
                   "range of anchor hops",
                   anchor_hops_text(other_derived.m_anchor_hops),
                   anchor_hops_text(first_derived.m_anchor_hops));
    }
    // The State pairs, in the order of the State inputs, which the equal roles make the same
    // slots on both sides: the output each one is fed from.
    const std::vector<StateLink> links = state_links(other);
    const std::vector<StateLink> first_links = state_links(first);
    for (size_t i = 0; i < links.size() && i < first_links.size(); ++i) {
        if (links[i].m_output == first_links[i].m_output) { continue; }
        form_error(variant,
                   slot_text(true, links[i].m_input, other.m_inputs[links[i].m_input].m_name),
                   "state source",
                   slot_text(false, links[i].m_output, other.m_outputs[links[i].m_output].m_name),
                   slot_text(false,
                             first_links[i].m_output,
                             first.m_outputs[first_links[i].m_output].m_name));
    }
    if (other_derived.m_stateful != first_derived.m_stateful) {
        // The roles are equal, so the State pairs are: what differs is the model's own state.
        const auto state_text = [](bool stateful) {
            return stateful ? std::string("stateful (an exclusive handler)")
                            : std::string("stateless (a shared handler)");
        };
        form_error(variant,
                   {},
                   "model state",
                   state_text(other_derived.m_stateful),
                   state_text(first_derived.m_stateful));
    }
    // The shared instances, as declared: the latency is computed for one count, so a stateless
    // model's handler has one (ANIRA_INSTANCES_AUTO equals itself alone, whatever count the pool
    // would resolve it to). A stateful model's handler runs one inference at a time whatever its
    // variants declare, and both are of one kind here.
    if (!first_derived.m_stateful && other.m_max_instances != first.m_max_instances) {
        const auto instances_text = [](uint32_t max_instances) {
            return max_instances == ANIRA_INSTANCES_AUTO ? std::string("ANIRA_INSTANCES_AUTO")
                                                         : std::to_string(max_instances);
        };
        form_error(variant,
                   {},
                   "max_instances",
                   instances_text(other.m_max_instances),
                   instances_text(first.m_max_instances));
    }
}

std::string flexible_window_text(const FlexibleWindow& flexible) {
    const DerivedSpec& derived = *flexible.m_derived;
    return slot_text(flexible.m_is_input, flexible.m_slot, flexible.m_spec->m_name) +
           " declares the flexible " + window_text(derived.m_window_min, derived.m_window_max) +
           (derived.m_window_derived ? " (derived: its Time axis is dynamic)" : "") +
           ", the promise that the model runs any legal length per call";
}

Derived form_of(const Derived& derived) {
    Derived form = derived;
    form.m_rows.clear();
    form.m_plans.clear();
    return form;
}

anira::RingDtypes ring_dtypes_of(const anira_contract& contract, const anira_model_config& model) {
    // A tensor the contract names no ring dtype for streams its spec's dtype.
    anira::RingDtypes dtypes;
    for (const anira_tensor_spec& spec : model.m_inputs) {
        dtypes.m_inputs.push_back(spec.m_dtype);
    }
    for (const anira_tensor_spec& spec : model.m_outputs) {
        dtypes.m_outputs.push_back(spec.m_dtype);
    }
    const HardContract* hard = contract.hard();
    if (hard == nullptr) { return dtypes; }
    for (const auto& [name, dtype] : hard->m_ring_dtypes) {
        bool is_input = true;
        size_t index = 0;
        if (find_spec(model, name, &is_input, &index) == nullptr) { continue; }  // validate ran
        if (is_input) {
            dtypes.m_inputs[index] = dtype;
        } else {
            dtypes.m_outputs[index] = dtype;
        }
    }
    return dtypes;
}

anira::CustomLatencies latencies_of(const anira_contract& contract,
                                    const anira_model_config& model) {
    anira::CustomLatencies latencies;
    latencies.m_outputs.assign(model.m_outputs.size(), -1);
    const HardContract* hard = contract.hard();
    if (hard == nullptr) { return latencies; }
    for (const auto& [name, samples] : hard->m_latencies) {
        bool is_input = true;
        size_t index = 0;
        if (find_spec(model, name, &is_input, &index) == nullptr || is_input) {
            continue;  // validate ran
        }
        latencies.m_outputs[index] = static_cast<long>(samples);
    }
    return latencies;
}

HostDomains host_domains_of(const anira_contract& contract, const anira_model_config& model) {
    HostDomains domains;
    domains.m_inputs.assign(model.m_inputs.size(), ANIRA_DOMAIN_HOST);
    domains.m_outputs.assign(model.m_outputs.size(), ANIRA_DOMAIN_HOST);
    for (const auto& [name, domain] : contract.m_host_domains) {
        bool is_input = true;
        size_t index = 0;
        if (find_spec(model, name, &is_input, &index) == nullptr) { continue; }  // validate ran
        if (is_input) {
            domains.m_inputs[index] = domain;
        } else {
            domains.m_outputs[index] = domain;
        }
    }
    return domains;
}

std::vector<StateLink> state_links(const anira_model_config& model) {
    std::vector<StateLink> links;
    for (size_t i = 0; i < model.m_inputs.size(); ++i) {
        if (model.m_inputs[i].m_role != ANIRA_ROLE_STATE) { continue; }
        bool is_input = true;
        size_t output = 0;
        // validate ran: the source names a State output.
        if (find_spec(model, model.m_inputs[i].m_state_source, &is_input, &output) == nullptr) {
            continue;
        }
        links.push_back({.m_input = i, .m_output = output});
    }
    return links;
}

void check_context_extensions(const anira_context_config& config) {
    const anira_model_config no_model;
    check_extensions(no_model, &config, nullptr, nullptr, 0);
}

}  // namespace anira::capi
