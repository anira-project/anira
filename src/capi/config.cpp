#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>
#include <anira/abi/version.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../scheduler/Core.h"
#include "../scheduler/ThreadGroup.h"
#include "capi_internal.h"
#include "ext_registry.h"
#include "handles.h"
#include "layout.h"
#include "thread_policy.h"
#include "words.h"

using anira::capi::report_void_failure;
using anira::capi::translate_exception;

namespace {

// ---- value checks -----------------------------------------------------------------------

bool valid_role(anira_role role) {
    return role == ANIRA_ROLE_STREAMED || role == ANIRA_ROLE_BUFFER || role == ANIRA_ROLE_STATIC ||
           role == ANIRA_ROLE_STATE;
}
bool valid_axis_tag(anira_axis_tag tag) {
    return tag >= ANIRA_AXIS_BATCH && tag <= ANIRA_AXIS_ANY;
}
bool builtin_engine(anira_engine engine) {
    return anira::capi::known_engine(engine);
}
bool valid_bytes_ownership(anira_bytes_ownership ownership) {
    return ownership == ANIRA_BYTES_COPY || ownership == ANIRA_BYTES_BORROW;
}
bool valid_budget_kind(anira_budget_kind kind) {
    return kind == ANIRA_BUDGET_MEASURED || kind == ANIRA_BUDGET_EXPLICIT;
}
bool valid_warmup_mode(anira_warmup_mode mode) {
    return mode >= ANIRA_WARMUP_NONE && mode <= ANIRA_WARMUP_UNTIL_STABLE;
}
bool valid_miss_policy(anira_miss_policy policy) {
    return policy >= ANIRA_MISS_BYPASS && policy <= ANIRA_MISS_CALLBACK;
}
bool valid_variant_state(anira_variant_state state) {
    return state == ANIRA_VARIANT_STATE_FRESH || state == ANIRA_VARIANT_STATE_KEEP;
}
bool valid_late_policy(anira_late_policy policy) {
    return policy == ANIRA_LATE_FINISH || policy == ANIRA_LATE_DROP;
}
bool valid_domain(anira_domain domain) {
    return domain >= ANIRA_DOMAIN_HOST && domain <= ANIRA_DOMAIN_FRAME;
}
bool valid_log_level(anira_log_level level) {
    return level >= ANIRA_LOG_DEBUG && level <= ANIRA_LOG_ERROR;
}
bool valid_log_drain(anira_log_drain drain) {
    return drain == ANIRA_LOG_DRAIN_THREAD || drain == ANIRA_LOG_DRAIN_MANUAL;
}
bool valid_model_state(anira_model_state state) {
    return state == ANIRA_MODEL_STATELESS || state == ANIRA_MODEL_STATEFUL;
}
bool valid_pad_policy(anira_pad_policy policy) {
    return policy == ANIRA_PAD_REJECT || policy == ANIRA_PAD_ZEROS;
}
bool non_empty(const char* text) {
    return text != nullptr && text[0] != '\0';
}
// The id half of a stored pair as the getters hand it out: NULL where the value is not CUSTOM
// (the id is empty then, the pair rule), the object's own string else.
const char* id_of(const std::string& id) noexcept {
    return id.empty() ? nullptr : id.c_str();
}

// Canonical names are unique across both sides: the per-entry tensor records and the anchor
// refer to a tensor by bare name.
bool name_taken(const anira_model_config& config, const std::string& name) {
    for (const anira_tensor_spec& spec : config.m_inputs) {
        if (spec.m_name == name) { return true; }
    }
    for (const anira_tensor_spec& spec : config.m_outputs) {
        if (spec.m_name == name) { return true; }
    }
    return false;
}

// A Tier-2 descriptor handed once to a setter: NULL clears the block, a short one is
// refused, a longer one (a newer header) is read within this build's size.
template <class T>
anira_status copy_desc(std::optional<T>& slot, const T* desc, const T& defaults) {
    if (desc == nullptr) {
        slot.reset();
        return ANIRA_OK;
    }
    if (desc->struct_size < sizeof(uint32_t)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    T value = defaults;
    const size_t readable = std::min<size_t>(desc->struct_size, sizeof(T));
    std::memcpy(&value, desc, readable);
    value.struct_size = sizeof(T);
    slot = value;
    return ANIRA_OK;
}

anira_status set_ext_json(anira::capi::ExtBag& bag,
                          const char* kind,
                          const char* utf8,
                          size_t len,
                          anira_error* err) {
    ANIRA_CAPI_REQUIRE(utf8 != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension: NULL JSON text");
    return bag.set_json(kind, std::string_view(utf8, len), err);
}

std::shared_ptr<anira::capi::BytesCarrier> make_carrier(const void* bytes,
                                                        size_t size,
                                                        anira_bytes_ownership ownership,
                                                        anira_bytes_release_fn release,
                                                        void* ctx) {
    return std::make_shared<anira::capi::BytesCarrier>(bytes, size, ownership, release, ctx);
}

}  // namespace

namespace anira::capi {

std::string figure_text(double value) {
    std::array<char, 32> text{};
    static_cast<void>(std::snprintf(text.data(), text.size(), "%g", value));
    return {text.data()};
}

std::string host_blocks_refusal(double host_block_min, double host_block_max, double host_rate) {
    const bool unset = host_block_min == 0.0 && host_block_max == 0.0;
    if (!unset) {
        if (!(std::isfinite(host_block_min) && host_block_min > 0.0)) {
            return "host_block_min " + figure_text(host_block_min) +
                   " must be finite and > 0 (host_block_max " + figure_text(host_block_max) +
                   "; both 0 leave the host blocks unset)";
        }
        if (!(std::isfinite(host_block_max) && host_block_max > 0.0)) {
            return "host_block_max " + figure_text(host_block_max) +
                   " must be finite and > 0 (host_block_min " + figure_text(host_block_min) +
                   "; both 0 leave the host blocks unset)";
        }
        if (host_block_min > host_block_max) {
            return "host_block_min " + figure_text(host_block_min) + " exceeds host_block_max " +
                   figure_text(host_block_max);
        }
    }
    if (!(host_rate >= 0.0)) {
        return "host_rate " + figure_text(host_rate) + " must not be negative";
    }
    return {};
}

std::string host_block_quantum_refusal(double host_block_quantum) {
    if (host_block_quantum == 0.0) { return {}; }  // no quantum declared
    if (!(std::isfinite(host_block_quantum) && host_block_quantum > 0.0)) {
        return "host_block_quantum " + figure_text(host_block_quantum) +
               " must be finite and > 0 (0 declares no quantum)";
    }
    return {};
}

bool valid_driver_ratio(double ratio) noexcept {
    return ratio == ANIRA_DRIVER_RATIO_AUTO || (ratio >= 0.0 && ratio <= 1.0);
}

bool valid_async_deadline(double deadline_ms) noexcept {
    // Any finite negative deadline is none, whatever its size; -infinity is refused with NaN.
    return std::isfinite(deadline_ms) && deadline_ms <= k_max_async_deadline_ms;
}

double resolved_driver_ratio(double ratio, anira_execution execution) noexcept {
    if (ratio != ANIRA_DRIVER_RATIO_AUTO) { return ratio; }
    // The share left to the execution: none under worker (its ordinary entries never wait),
    // half a block's period under inline and hybrid (Fares, 2026-09-21: the host's to tweak).
    return runs_on_driver_thread(execution) ? 0.5 : 0.0;
}

bool valid_execution(anira_execution execution) noexcept {
    return execution == ANIRA_EXECUTION_WORKER || execution == ANIRA_EXECUTION_INLINE ||
           execution == ANIRA_EXECUTION_HYBRID || execution == ANIRA_EXECUTION_AUTO;
}

bool valid_wait_strategy(anira_wait_strategy wait) noexcept {
    return wait == ANIRA_WAIT_SPIN_BACKOFF || wait == ANIRA_WAIT_BLOCKING;
}

std::string thread_groups_refusal(const anira_context_config& config) {
    // No group with threads of its own: the counts as the core resolves them, since
    // ANIRA_THREADS_AUTO is SHARED for the normal threads on WebAssembly (Core::resolved_count).
    const bool realtime_shared =
        anira::Core::resolved_count(config, anira::scheduler::ThreadGroup::Realtime) ==
        ANIRA_THREADS_SHARED;
    const bool normal_shared =
        anira::Core::resolved_count(config, anira::scheduler::ThreadGroup::Normal) ==
        ANIRA_THREADS_SHARED;
    if (realtime_shared && normal_shared) {
        // The note of a normal group that is SHARED by its ANIRA_THREADS_AUTO (WebAssembly).
        const char* const normal_auto = config.m_normal_threads == ANIRA_THREADS_AUTO
                                            ? " (normal_threads ANIRA_THREADS_AUTO is "
                                              "ANIRA_THREADS_SHARED on WebAssembly)"
                                            : "";
        return std::string("realtime_threads and normal_threads are both ANIRA_THREADS_SHARED") +
               normal_auto +
               ": one group must have threads of its own (a count, or 0 for the host's threads)";
    }
    // An idle wait for a group the config sets SHARED. One for the normal threads SHARED by their
    // ANIRA_THREADS_AUTO (WebAssembly) is accepted and without effect, so that one context file
    // serves both targets.
    if (config.m_realtime_threads == ANIRA_THREADS_SHARED &&
        config.m_realtime_idle_wait.has_value()) {
        return "realtime_idle_wait is set for realtime_threads ANIRA_THREADS_SHARED: the group has "
               "no thread of its own to wait (the normal threads' normal_idle_wait applies)";
    }
    if (config.m_normal_threads == ANIRA_THREADS_SHARED && config.m_normal_idle_wait.has_value()) {
        return "normal_idle_wait is set for normal_threads ANIRA_THREADS_SHARED: the group has no "
               "thread of its own to wait (the realtime threads' realtime_idle_wait applies)";
    }
    // A thread policy as an idle wait: refused for a group the config sets SHARED once set (an
    // explicit default included), accepted and without effect for the normal threads SHARED by
    // their AUTO (WebAssembly).
    if (config.m_realtime_threads == ANIRA_THREADS_SHARED &&
        config.m_realtime_thread_policy.has_value()) {
        return "realtime_thread_policy is set for realtime_threads ANIRA_THREADS_SHARED: the group "
               "has no thread of its own to take it (the normal threads' normal_thread_policy "
               "applies)";
    }
    if (config.m_normal_threads == ANIRA_THREADS_SHARED &&
        config.m_normal_thread_policy.has_value()) {
        return "normal_thread_policy is set for normal_threads ANIRA_THREADS_SHARED: the group has "
               "no thread of its own to take it (the realtime threads' realtime_thread_policy "
               "applies)";
    }
    // Each policy's own ranges, on every platform alike (a context file fails the same
    // everywhere, whether or not its group has threads there).
    const anira_thread_policy realtime =
        config.m_realtime_thread_policy.value_or(ANIRA_THREAD_POLICY_INIT);
    const anira_thread_policy normal =
        config.m_normal_thread_policy.value_or(ANIRA_THREAD_POLICY_INIT);
    for (const auto& [group, policy] :
         {std::pair{anira::scheduler::ThreadGroup::Realtime, &realtime},
          std::pair{anira::scheduler::ThreadGroup::Normal, &normal}}) {
        if (std::string refusal = thread_policy_refusal(*policy, group); !refusal.empty()) {
            return refusal;
        }
    }
    // Realtime work keeps its precedence (SCHED_FIFO over the rest) or the larger share of a core
    // (a lower nice) over background work only while the realtime level stays above the normal
    // level. Checked unless the config sets a group SHARED (then one
    // group's threads run both), so a context file fails the same on every platform.
    if (config.m_realtime_threads != ANIRA_THREADS_SHARED &&
        config.m_normal_threads != ANIRA_THREADS_SHARED) {
        return thread_policies_order_refusal(realtime, normal);
    }
    return {};
}

anira_wait_strategy resolved_driver_wait(anira_wait_strategy wait) noexcept {
#ifdef __EMSCRIPTEN__
    static_cast<void>(wait);
    return ANIRA_WAIT_SPIN_BACKOFF;
#else
    return wait;
#endif
}

SchedulingRefusal scheduling_refusal(bool hard, Scheduling scheduling) {
    const std::string value = std::to_string(scheduling.m_value);
    switch (scheduling.m_policy) {
        case ANIRA_SCHEDULING_AUTO:
            if (scheduling.m_value == 0) { return {}; }
            return {.m_status = ANIRA_ERROR_INVALID_ARGUMENT,
                    .m_why = "scheduling auto takes the value 0, got " + value};
        case ANIRA_SCHEDULING_REALTIME:
            if (scheduling.m_value >= 1 && scheduling.m_value <= 99) { return {}; }
            return {.m_status = ANIRA_ERROR_INVALID_ARGUMENT,
                    .m_why = "scheduling realtime takes a priority from 1 to 99, got " + value};
        case ANIRA_SCHEDULING_NORMAL:
            // A Hard handler is always REALTIME (D15): every chunk of a handler runs in one class,
            // and Hard's in the realtime threads' order.
            if (hard) {
                return {.m_status = ANIRA_ERROR_CONFIG,
                        .m_why =
                            "scheduling normal is refused for a Hard contract: a Hard handler "
                            "is always realtime (ANIRA_SCHEDULING_REALTIME, priority 1 to 99)"};
            }
            if (scheduling.m_value >= -20 && scheduling.m_value <= 19) { return {}; }
            return {.m_status = ANIRA_ERROR_INVALID_ARGUMENT,
                    .m_why = "scheduling normal takes a nice value from -20 to 19, got " + value};
        case ANIRA_SCHEDULING_FORCE32: break;
    }
    return {.m_status = ANIRA_ERROR_INVALID_ARGUMENT,
            .m_why = "scheduling " + std::to_string(static_cast<int64_t>(scheduling.m_policy)) +
                     " is no anira_scheduling value"};
}

Scheduling resolved_scheduling(const anira_contract& contract) noexcept {
    if (contract.m_scheduling.m_policy != ANIRA_SCHEDULING_AUTO) { return contract.m_scheduling; }
    if (contract.is_hard()) {
        return {.m_policy = ANIRA_SCHEDULING_REALTIME, .m_value = k_auto_hard_priority};
    }
    const AsyncContract* async_part = contract.asynchronous();
    if (async_part != nullptr && async_part->m_deadline_ms >= 0.0) {
        return {.m_policy = ANIRA_SCHEDULING_REALTIME, .m_value = k_auto_async_deadline_priority};
    }
    return {.m_policy = ANIRA_SCHEDULING_NORMAL, .m_value = 0};
}

}  // namespace anira::capi

// ==== registry ==============================================================================

anira_status ANIRA_CALL anira_registered_ext_kinds(uint32_t* count, const char** out) ANIRA_NOEXCEPT
    try {
    if (count == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const std::vector<const char*>& kinds = anira::capi::ext_kinds();
    const auto total = static_cast<uint32_t>(kinds.size());
    if (out == nullptr) {
        *count = total;
        return ANIRA_OK;
    }
    const uint32_t capacity = *count;
    const uint32_t written = std::min(capacity, total);
    for (uint32_t i = 0; i < written; ++i) { out[i] = kinds[i]; }
    *count = total;
    return capacity < total ? ANIRA_INCOMPLETE : ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// ==== tensor spec ===========================================================================

anira_status ANIRA_CALL anira_tensor_spec_create(const char* name,
                                                 anira_dtype dtype,
                                                 anira_role role,
                                                 anira_tensor_spec** out,
                                                 anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "tensor spec: NULL out");
    ANIRA_CAPI_REQUIRE(non_empty(name),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "tensor spec: NULL or empty name");
    ANIRA_CAPI_REQUIRE(valid_role(role),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "tensor '%s': unknown role %d",
                       name,
                       static_cast<int>(role));
    ANIRA_CAPI_REQUIRE(dtype != 0, err, ANIRA_ERROR_INVALID_ARGUMENT, "tensor '%s': dtype 0", name);
    auto spec = std::make_unique<anira_tensor_spec>();
    spec->m_name = name;
    spec->m_dtype = dtype;
    spec->m_role = role;
    *out = spec.release();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_axis(anira_tensor_spec* spec,
                                                   uint32_t i,
                                                   anira_axis_tag tag,
                                                   int64_t extent) ANIRA_NOEXCEPT try {
    if (spec == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (i >= ANIRA_MAX_RANK || !valid_axis_tag(tag)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    // Which axis and role a marker may stand on is validate's question (check_spec): the spec
    // does not know its side here.
    if (extent <= 0 && extent != ANIRA_DYNAMIC && extent != ANIRA_DATA_DEPENDENT) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    spec->m_axes[i] = anira::capi::Axis{.m_tag = tag, .m_extent = extent, .m_written = true};
    spec->m_ndim = std::max(spec->m_ndim, i + 1);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_window(anira_tensor_spec* spec,
                                                     int64_t window_min,
                                                     int64_t window_max,
                                                     int64_t overlap) ANIRA_NOEXCEPT try {
    if (spec == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (window_min < 0 || overlap < 0) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (window_max < 0 && window_max != ANIRA_UNBOUNDED) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    spec->m_window_min = window_min;
    spec->m_window_max = window_max;
    spec->m_overlap = overlap;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// Whether the role has a window and whether the window holds a multiple is validate's question
// (check_spec): the spec's window may be set after its quantum.
anira_status ANIRA_CALL anira_tensor_spec_set_window_quantum(anira_tensor_spec* spec,
                                                             int64_t quantum) ANIRA_NOEXCEPT try {
    if (spec == nullptr || quantum < 0) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    spec->m_window_quantum = quantum;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_time_ratio(anira_tensor_spec* spec,
                                                         int64_t num,
                                                         int64_t den) ANIRA_NOEXCEPT try {
    if (spec == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (num < 0 || den < 0 || (den == 0 && num != 0)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    spec->m_ratio_num = num;
    spec->m_ratio_den = den;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_latency(anira_tensor_spec* spec,
                                                      int64_t latency) ANIRA_NOEXCEPT try {
    if (spec == nullptr || latency < 0) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    spec->m_latency = latency;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// The pairing of declared state, stated once, on the input. Whether the spec is an input, and
// whether the name resolves to a State output of equal dtype and shape, is validate's question
// (capi::validate, check_state): a spec does not know its side or its model here.
anira_status ANIRA_CALL anira_tensor_spec_set_state_source(anira_tensor_spec* spec,
                                                           const char* output_canonical)
    ANIRA_NOEXCEPT try {
    if (spec == nullptr || output_canonical == nullptr || output_canonical[0] == '\0' ||
        spec->m_role != ANIRA_ROLE_STATE) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    spec->m_state_source = output_canonical;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_ext(anira_tensor_spec* spec,
                                                  const anira_ext_header* ext,
                                                  anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(spec != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "tensor spec: NULL handle");
    return spec->m_ext.set(ext, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_set_ext_json(anira_tensor_spec* spec,
                                                       const char* kind,
                                                       const char* utf8,
                                                       size_t len,
                                                       anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(spec != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "tensor spec: NULL handle");
    return set_ext_json(spec->m_ext, kind, utf8, len, err);
} catch (...) { return translate_exception(err, __func__); }

void ANIRA_CALL anira_tensor_spec_destroy(anira_tensor_spec* spec) ANIRA_NOEXCEPT try {
    delete spec;
} catch (...) { report_void_failure(__func__); }

// ==== contract ==============================================================================

anira_status ANIRA_CALL anira_contract_create_hard(double host_block_min,
                                                   double host_block_max,
                                                   double host_rate,
                                                   anira_contract** out,
                                                   anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "contract: NULL out");
    const std::string refusal =
        anira::capi::host_blocks_refusal(host_block_min, host_block_max, host_rate);
    ANIRA_CAPI_REQUIRE(refusal.empty(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "contract: %s",
                       refusal.c_str());
    auto contract = std::make_unique<anira_contract>();
    anira::capi::HardContract hard;
    hard.m_host_block_min = host_block_min;
    hard.m_host_block_max = host_block_max;
    hard.m_host_rate = host_rate;
    contract->m_kind = hard;
    *out = contract.release();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_contract_create_async(anira_contract** out,
                                                    anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "contract: NULL out");
    auto contract = std::make_unique<anira_contract>();
    contract->m_kind = anira::capi::AsyncContract{};
    *out = contract.release();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_host_blocks(anira_contract* contract,
                                                            double host_block_min,
                                                            double host_block_max,
                                                            double host_rate) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    // No anira_error to fill: the message reaches the boundary trace only.
    const std::string refusal =
        anira::capi::host_blocks_refusal(host_block_min, host_block_max, host_rate);
    ANIRA_CAPI_REQUIRE(refusal.empty(),
                       nullptr,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "contract: %s",
                       refusal.c_str());
    hard->m_host_block_min = host_block_min;
    hard->m_host_block_max = host_block_max;
    hard->m_host_rate = host_rate;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// The quantum alone decides: its multiples between whatever ends the contract has, now or after a
// later set_host_blocks, are the range's blocks.
anira_status ANIRA_CALL anira_contract_hard_set_host_block_quantum(anira_contract* contract,
                                                                   double host_block_quantum)
    ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    // No anira_error to fill: the message reaches the boundary trace only.
    const std::string refusal = anira::capi::host_block_quantum_refusal(host_block_quantum);
    ANIRA_CAPI_REQUIRE(refusal.empty(),
                       nullptr,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "contract: %s",
                       refusal.c_str());
    hard->m_host_block_quantum = host_block_quantum;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_budget(anira_contract* contract,
                                                       anira_budget_kind kind,
                                                       double explicit_ms) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!valid_budget_kind(kind)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (kind == ANIRA_BUDGET_EXPLICIT && !(explicit_ms > 0.0)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    hard->m_budget = kind;
    hard->m_budget_ms = kind == ANIRA_BUDGET_EXPLICIT ? explicit_ms : 0.0;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_warmup(anira_contract* contract,
                                                       anira_warmup_mode mode,
                                                       uint32_t iterations) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!valid_warmup_mode(mode)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_warmup = mode;
    hard->m_warmup_iterations = mode == ANIRA_WARMUP_FIXED ? iterations : 0;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_on_miss(anira_contract* contract,
                                                        anira_miss_policy policy) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!valid_miss_policy(policy)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_on_miss = policy;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_variant_state(anira_contract* contract,
                                                              anira_variant_state state)
    ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!valid_variant_state(state)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_variant_state = state;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_execution(anira_contract* contract,
                                                          anira_execution execution) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_execution(execution)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_execution = execution;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// The pair is stored as it is: whether the policy needs it is prepare's question, so the two
// setters work in either order. A NULL fn clears the pair.
anira_status ANIRA_CALL anira_contract_hard_set_miss_fn(anira_contract* contract,
                                                        anira_miss_fn fn,
                                                        void* user_data) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    hard->m_miss_fn = fn;
    hard->m_miss_user_data = fn != nullptr ? user_data : nullptr;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_driver_ratio(anira_contract* contract,
                                                             double ratio) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_driver_ratio(ratio)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_driver_ratio = ratio;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_driver_wait(anira_contract* contract,
                                                            anira_wait_strategy wait) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_wait_strategy(wait)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    hard->m_driver_wait = wait;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_set_ring_dtype(anira_contract* contract,
                                                           const char* canonical,
                                                           anira_dtype dtype) ANIRA_NOEXCEPT try {
    if (contract == nullptr || !non_empty(canonical) || dtype == 0) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    hard->m_ring_dtypes[canonical] = dtype;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// Whether the name is a Streamed output, and whether the figure covers the model's internal
// latency, is validate's question at prepare: the contract does not know the model here.
anira_status ANIRA_CALL anira_contract_hard_set_latency(anira_contract* contract,
                                                        const char* canonical,
                                                        uint32_t samples) ANIRA_NOEXCEPT try {
    if (contract == nullptr || !non_empty(canonical) ||
        samples > static_cast<uint32_t>(INT32_MAX)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    hard->m_latencies[canonical] = samples;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_set_deadline(anira_contract* contract,
                                                          double deadline_ms) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_async_deadline(deadline_ms)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    async_part->m_deadline_ms = deadline_ms;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_set_policy(anira_contract* contract,
                                                        anira_late_policy on_late,
                                                        uint32_t parallel,
                                                        uint32_t max_tickets) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!valid_late_policy(on_late)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    async_part->m_on_late = on_late;
    async_part->m_parallel = parallel;
    async_part->m_max_tickets = max_tickets;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_set_window_max(anira_contract* contract,
                                                            int64_t window_max) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_async_window_max(window_max)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    async_part->m_window_max = window_max;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_set_host_block_max(anira_contract* contract,
                                                                int64_t host_block_max)
    ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!anira::capi::valid_async_host_block_max(host_block_max)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    async_part->m_host_block_max = host_block_max;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_set_edge_cost(anira_contract* contract,
                                                     anira_edge_class worst_allowed) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr || !anira::capi::known_edge_class(worst_allowed)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    contract->m_edge_cost = worst_allowed;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// Common to both kinds, like the edge cost; the kind decides whether NORMAL is legal.
anira_status ANIRA_CALL anira_contract_set_scheduling(anira_contract* contract,
                                                      anira_scheduling policy,
                                                      int32_t value) ANIRA_NOEXCEPT try {
    if (contract == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::Scheduling scheduling{.m_policy = policy, .m_value = value};
    // No anira_error to fill: the message reaches the boundary trace only.
    const anira::capi::SchedulingRefusal refusal =
        anira::capi::scheduling_refusal(contract->is_hard(), scheduling);
    ANIRA_CAPI_REQUIRE(refusal.m_status == ANIRA_OK,
                       nullptr,
                       refusal.m_status,
                       "contract: %s",
                       refusal.m_why.c_str());
    contract->m_scheduling = scheduling;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_set_host_domain(anira_contract* contract,
                                                       const char* canonical,
                                                       anira_domain domain) ANIRA_NOEXCEPT try {
    if (contract == nullptr || !non_empty(canonical) || !valid_domain(domain)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    // Common to both kinds, like the edge cost; the name resolves at prepare.
    contract->m_host_domains[canonical] = domain;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_set_ext(anira_contract* contract,
                                               const anira_ext_header* ext,
                                               anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(contract != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "contract: NULL handle");
    return contract->m_ext.set(ext, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_contract_set_ext_json(anira_contract* contract,
                                                    const char* kind,
                                                    const char* utf8,
                                                    size_t len,
                                                    anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(contract != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "contract: NULL handle");
    return set_ext_json(contract->m_ext, kind, utf8, len, err);
} catch (...) { return translate_exception(err, __func__); }

anira_contract_kind ANIRA_CALL anira_contract_get_kind(const anira_contract* contract)
    ANIRA_NOEXCEPT {
    if (contract == nullptr) { return ANIRA_CONTRACT_HARD; }
    return contract->is_hard() ? ANIRA_CONTRACT_HARD : ANIRA_CONTRACT_ASYNC;
}

void ANIRA_CALL anira_contract_destroy(anira_contract* contract) ANIRA_NOEXCEPT try {
    delete contract;
} catch (...) { report_void_failure(__func__); }

// ==== context config ========================================================================

namespace {
/// The ANIRA_LOG_FLAG_* bits a context config accepts; the context applies both while it
/// lives (the platform sink off, the boundary trace on).
constexpr uint32_t k_known_log_flags =
    ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK | ANIRA_LOG_FLAG_TRACE_FAILURES;
}  // namespace

anira_status ANIRA_CALL anira_context_config_create(anira_context_config** out,
                                                    anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "context config: NULL out");
    *out = new anira_context_config();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

// The two thread groups: a setter per fact, order-free; what cannot run together (both groups
// SHARED, an idle wait for a SHARED group) is anira_context_create's refusal
// (thread_groups_refusal).
anira_status ANIRA_CALL anira_context_config_set_realtime_threads(anira_context_config* config,
                                                                  uint32_t count) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_realtime_threads = count;
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_context_config_set_realtime_idle_wait(anira_context_config* config,
                                                                    anira_wait_strategy wait)
    ANIRA_NOEXCEPT {
    if (config == nullptr || !anira::capi::valid_wait_strategy(wait)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    config->m_realtime_idle_wait = wait;
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_context_config_set_normal_threads(anira_context_config* config,
                                                                uint32_t count) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_normal_threads = count;
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_context_config_set_normal_idle_wait(anira_context_config* config,
                                                                  anira_wait_strategy wait)
    ANIRA_NOEXCEPT {
    if (config == nullptr || !anira::capi::valid_wait_strategy(wait)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    config->m_normal_idle_wait = wait;
    return ANIRA_OK;
}

namespace {

// A thread group's policy, read within the caller's struct_size: NULL unsets it (every field
// AUTO, nothing set); the ranges are anira_context_create's to refuse (thread_groups_refusal),
// as the context file's.
anira_status set_thread_policy(std::optional<anira_thread_policy>& slot,
                               const anira_thread_policy* policy) {
    if (policy == nullptr) {
        slot.reset();
        return ANIRA_OK;
    }
    if (policy->struct_size < anira::capi::k_thread_policy_head) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_thread_policy value = ANIRA_THREAD_POLICY_INIT;
    std::memcpy(&value, policy, std::min<size_t>(policy->struct_size, sizeof(anira_thread_policy)));
    value.struct_size = sizeof(anira_thread_policy);
    slot = value;
    return ANIRA_OK;
}

}  // namespace

anira_status ANIRA_CALL anira_context_config_set_realtime_thread_policy(
    anira_context_config* config,
    const anira_thread_policy* policy) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return set_thread_policy(config->m_realtime_thread_policy, policy);
}

anira_status ANIRA_CALL anira_context_config_set_normal_thread_policy(
    anira_context_config* config,
    const anira_thread_policy* policy) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return set_thread_policy(config->m_normal_thread_policy, policy);
}

anira_status ANIRA_CALL anira_context_config_set_log_level(anira_context_config* config,
                                                           anira_log_level level) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || !valid_log_level(level)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_log_level = level;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_log_drain(anira_context_config* config,
                                                           anira_log_drain drain,
                                                           uint32_t interval_ms) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || !valid_log_drain(drain)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_log_drain = drain;
    config->m_drain_interval_ms = interval_ms == 0 ? 10 : interval_ms;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_log_queue_capacity(anira_context_config* config,
                                                                    uint32_t capacity)
    ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_queue_capacity = std::clamp<uint32_t>(capacity, 64, 65536);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_log_flags(anira_context_config* config,
                                                           uint32_t flags) ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if ((flags & ~k_known_log_flags) != 0) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_log_flags = flags;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_log_sink(anira_context_config* config,
                                                          anira_log_fn callback,
                                                          void* user_data) ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_sink = callback;
    config->m_sink_user_data = callback != nullptr ? user_data : nullptr;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_log(anira_context_config* config,
                                                     const anira_log_desc* desc) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || desc == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    // The three leading slots {struct_size, abi_version, user_data} are the minimum.
    if (desc->struct_size < offsetof(anira_log_desc, callback)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_log_desc value = ANIRA_LOG_DESC_INIT;
    std::memcpy(&value, desc, std::min<size_t>(desc->struct_size, sizeof(anira_log_desc)));
    if (ANIRA_FAILED(anira_check_abi(value.abi_version))) { return ANIRA_ERROR_ABI_VERSION; }
    if (!valid_log_level(static_cast<anira_log_level>(value.level)) ||
        !valid_log_drain(static_cast<anira_log_drain>(value.drain)) ||
        (value.flags & ~k_known_log_flags) != 0) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    config->m_log_level = static_cast<anira_log_level>(value.level);
    config->m_log_drain = static_cast<anira_log_drain>(value.drain);
    config->m_queue_capacity = std::clamp<uint32_t>(value.queue_capacity, 64, 65536);
    config->m_drain_interval_ms = value.drain_interval_ms == 0 ? 10 : value.drain_interval_ms;
    config->m_log_flags = value.flags;
    config->m_sink = value.callback;
    config->m_sink_user_data = value.callback != nullptr ? value.user_data : nullptr;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_cuda(anira_context_config* config,
                                                      const anira_cuda_desc* desc) ANIRA_NOEXCEPT
    try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    static const anira_cuda_desc k_defaults = ANIRA_CUDA_DESC_INIT;
    return copy_desc(config->m_cuda, desc, k_defaults);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_gl(anira_context_config* config,
                                                    const anira_gl_desc* desc) ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    static const anira_gl_desc k_defaults = ANIRA_GL_DESC_INIT;
    return copy_desc(config->m_gl, desc, k_defaults);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_vulkan(anira_context_config* config,
                                                        const anira_vulkan_desc* desc)
    ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    static const anira_vulkan_desc k_defaults = ANIRA_VULKAN_DESC_INIT;
    return copy_desc(config->m_vulkan, desc, k_defaults);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_metal(anira_context_config* config,
                                                       const anira_metal_desc* desc) ANIRA_NOEXCEPT
    try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    static const anira_metal_desc k_defaults = ANIRA_METAL_DESC_INIT;
    return copy_desc(config->m_metal, desc, k_defaults);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_d3d12(anira_context_config* config,
                                                       const anira_d3d12_desc* desc) ANIRA_NOEXCEPT
    try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    static const anira_d3d12_desc k_defaults = ANIRA_D3D12_DESC_INIT;
    return copy_desc(config->m_d3d12, desc, k_defaults);
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_webgpu(anira_context_config* config,
                                                        const anira_webgpu_desc* desc)
    ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
#if defined(__EMSCRIPTEN__)
    static_cast<void>(desc);
    return ANIRA_ERROR_NOT_SUPPORTED;
#else
    static const anira_webgpu_desc k_defaults = ANIRA_WEBGPU_DESC_INIT;
    return copy_desc(config->m_webgpu, desc, k_defaults);
#endif
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_context_config_set_ext(anira_context_config* config,
                                                     const anira_ext_header* ext,
                                                     anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "context config: NULL handle");
    return config->m_ext.set(ext, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_context_config_set_ext_json(anira_context_config* config,
                                                          const char* kind,
                                                          const char* utf8,
                                                          size_t len,
                                                          anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "context config: NULL handle");
    return set_ext_json(config->m_ext, kind, utf8, len, err);
} catch (...) { return translate_exception(err, __func__); }

void ANIRA_CALL anira_context_config_destroy(anira_context_config* config) ANIRA_NOEXCEPT try {
    delete config;
} catch (...) { report_void_failure(__func__); }

// ==== model config ==========================================================================

anira_status ANIRA_CALL anira_model_config_create(anira_model_config** out,
                                                  anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "model config: NULL out");
    *out = new anira_model_config();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

namespace {

anira_status add_entry(anira_model_config* config,
                       anira::capi::ModelEntry entry,
                       uint32_t* out_index,
                       anira_error* err) {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    config->m_models.push_back(std::move(entry));
    if (out_index != nullptr) { *out_index = static_cast<uint32_t>(config->m_models.size() - 1); }
    return ANIRA_OK;
}

// The engine of a model entry under the pair rule: a built-in engine with a NULL id, or
// ANIRA_ENGINE_CUSTOM with a reverse-URI id; ANIRA_ENGINE_NONE names no engine for an entry.
anira_status check_entry_engine(const char* entry_name,
                                anira_engine engine,
                                const char* engine_id,
                                anira_error* err) {
    ANIRA_CAPI_REQUIRE_AT(entry_name,
                          builtin_engine(engine) || engine == ANIRA_ENGINE_CUSTOM,
                          err,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          "model entry: engine %d is neither a built-in engine nor "
                          "ANIRA_ENGINE_CUSTOM",
                          static_cast<int>(engine));
    ANIRA_CAPI_REQUIRE_AT(entry_name,
                          anira::capi::engine_pair_ok(engine, engine_id),
                          err,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          "model entry: the engine_id is set if and only if the engine is "
                          "ANIRA_ENGINE_CUSTOM, and a custom engine id is reverse-URI (contains "
                          "a '.')");
    return ANIRA_OK;
}

}  // namespace

anira_status ANIRA_CALL anira_model_config_add_model_path(anira_model_config* config,
                                                          anira_engine engine,
                                                          const char* engine_id,
                                                          const char* utf8_path,
                                                          uint32_t* out_index,
                                                          anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    if (const anira_status status = check_entry_engine(__func__, engine, engine_id, err);
        status != ANIRA_OK) {
        return status;
    }
    // NULL: an entry without a source (ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, checked at create).
    ANIRA_CAPI_REQUIRE(utf8_path == nullptr || non_empty(utf8_path),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: an empty path (NULL for an entry without a source)");
    anira::capi::ModelEntry entry;
    entry.m_engine = engine;
    entry.m_engine_id = engine_id != nullptr ? engine_id : "";
    entry.m_path = utf8_path != nullptr ? utf8_path : "";
    return add_entry(config, std::move(entry), out_index, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_add_model_bytes(anira_model_config* config,
                                                           anira_engine engine,
                                                           const char* engine_id,
                                                           const void* bytes,
                                                           size_t size,
                                                           anira_bytes_ownership ownership,
                                                           anira_bytes_release_fn release,
                                                           void* ctx,
                                                           uint32_t* out_index,
                                                           anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    if (const anira_status status = check_entry_engine(__func__, engine, engine_id, err);
        status != ANIRA_OK) {
        return status;
    }
    ANIRA_CAPI_REQUIRE(bytes != nullptr && size > 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: NULL bytes or zero size");
    ANIRA_CAPI_REQUIRE(valid_bytes_ownership(ownership),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: unknown ownership %d",
                       static_cast<int>(ownership));
    anira::capi::ModelEntry entry;
    entry.m_engine = engine;
    entry.m_engine_id = engine_id != nullptr ? engine_id : "";
    entry.m_bytes = make_carrier(bytes, size, ownership, release, ctx);
    return add_entry(config, std::move(entry), out_index, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_set_model_bytes(anira_model_config* config,
                                                           uint32_t model_index,
                                                           const void* bytes,
                                                           size_t size,
                                                           anira_bytes_ownership ownership,
                                                           anira_bytes_release_fn release,
                                                           void* ctx,
                                                           anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    ANIRA_CAPI_REQUIRE(model_index < config->m_models.size(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model index %u out of range (%u entries)",
                       static_cast<unsigned>(model_index),
                       static_cast<unsigned>(config->m_models.size()));
    ANIRA_CAPI_REQUIRE(bytes != nullptr && size > 0,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: NULL bytes or zero size");
    ANIRA_CAPI_REQUIRE(valid_bytes_ownership(ownership),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: unknown ownership %d",
                       static_cast<int>(ownership));
    config->m_models[model_index].m_bytes = make_carrier(bytes, size, ownership, release, ctx);
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

uint32_t ANIRA_CALL anira_model_config_model_count(const anira_model_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? 0u : static_cast<uint32_t>(config->m_models.size());
}

anira_status ANIRA_CALL anira_model_config_model_engine(const anira_model_config* config,
                                                        uint32_t model_index,
                                                        anira_engine* engine,
                                                        const char** engine_id) ANIRA_NOEXCEPT try {
    if (config == nullptr || engine == nullptr || model_index >= config->m_models.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::ModelEntry& entry = config->m_models[model_index];
    *engine = entry.m_engine;
    if (engine_id != nullptr) { *engine_id = id_of(entry.m_engine_id); }
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_model_provider(anira_model_config* config,
                                                              uint32_t model_index,
                                                              anira_provider provider,
                                                              const char* provider_id,
                                                              anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    ANIRA_CAPI_REQUIRE(model_index < config->m_models.size(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: index %u is out of range (%zu entries)",
                       model_index,
                       config->m_models.size());
    // ANIRA_PROVIDER_NONE unpins the entry.
    ANIRA_CAPI_REQUIRE(provider == ANIRA_PROVIDER_NONE || anira::capi::known_provider(provider),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: provider %d is not a provider this header names",
                       static_cast<int>(provider));
    ANIRA_CAPI_REQUIRE(anira::capi::provider_pair_ok(provider, provider_id),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model entry: the provider_id is set if and only if the provider is "
                       "ANIRA_PROVIDER_CUSTOM, and never empty");
    anira::capi::ModelEntry& entry = config->m_models[model_index];
    entry.m_provider = provider;
    entry.m_provider_id = provider_id != nullptr ? provider_id : "";
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_model_provider(const anira_model_config* config,
                                                          uint32_t model_index,
                                                          anira_provider* provider,
                                                          const char** provider_id) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || provider == nullptr || model_index >= config->m_models.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::ModelEntry& entry = config->m_models[model_index];
    *provider = entry.m_provider;
    if (provider_id != nullptr) { *provider_id = id_of(entry.m_provider_id); }
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

const char* ANIRA_CALL anira_model_config_model_path(const anira_model_config* config,
                                                     uint32_t model_index) ANIRA_NOEXCEPT {
    if (config == nullptr || model_index >= config->m_models.size()) { return nullptr; }
    const anira::capi::ModelEntry& entry = config->m_models[model_index];
    return entry.has_bytes() || entry.m_path.empty() ? nullptr : entry.m_path.c_str();
}

anira_status ANIRA_CALL anira_model_config_model_bytes(const anira_model_config* config,
                                                       uint32_t model_index,
                                                       const void** bytes,
                                                       size_t* size) ANIRA_NOEXCEPT try {
    if (config == nullptr || bytes == nullptr || size == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (model_index >= config->m_models.size()) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::ModelEntry& entry = config->m_models[model_index];
    if (!entry.has_bytes()) { return ANIRA_ERROR_INVALID_STATE; }
    *bytes = entry.m_bytes->data();
    *size = entry.m_bytes->size();
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_tensor_name(anira_model_config* config,
                                                           uint32_t model_index,
                                                           const char* canonical,
                                                           const char* export_name) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || model_index >= config->m_models.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (!non_empty(canonical) || !non_empty(export_name)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_models[model_index].m_tensors[canonical].m_name = export_name;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_tensor_layout(anira_model_config* config,
                                                             uint32_t model_index,
                                                             const char* canonical,
                                                             const uint32_t* axes,
                                                             uint32_t ndim) ANIRA_NOEXCEPT try {
    if (config == nullptr || model_index >= config->m_models.size()) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (!non_empty(canonical)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::ModelEntry& entry = config->m_models[model_index];
    if (ndim == 0) {
        if (axes != nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        const auto record = entry.m_tensors.find(canonical);
        if (record != entry.m_tensors.end()) {
            record->second.m_layout.clear();
            if (record->second.m_name.empty()) { entry.m_tensors.erase(record); }
        }
        return ANIRA_OK;
    }
    if (axes == nullptr || ndim > ANIRA_MAX_RANK) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const std::vector<uint32_t> layout(axes, axes + ndim);
    if (!anira::capi::valid_layout_shape(layout, nullptr)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    entry.m_tensors[canonical].m_layout = layout;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_model_ext(anira_model_config* config,
                                                         uint32_t model_index,
                                                         const anira_ext_header* ext,
                                                         anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    ANIRA_CAPI_REQUIRE(model_index < config->m_models.size(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model index %u out of range (%u entries)",
                       static_cast<unsigned>(model_index),
                       static_cast<unsigned>(config->m_models.size()));
    return config->m_models[model_index].m_ext.set(ext, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_set_model_ext_json(anira_model_config* config,
                                                              uint32_t model_index,
                                                              const char* kind,
                                                              const char* utf8,
                                                              size_t len,
                                                              anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    ANIRA_CAPI_REQUIRE(model_index < config->m_models.size(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model index %u out of range (%u entries)",
                       static_cast<unsigned>(model_index),
                       static_cast<unsigned>(config->m_models.size()));
    return set_ext_json(config->m_models[model_index].m_ext, kind, utf8, len, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_add_input(anira_model_config* config,
                                                     const anira_tensor_spec* spec) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || spec == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (name_taken(*config, spec->m_name)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_inputs.push_back(*spec);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_add_output(anira_model_config* config,
                                                      const anira_tensor_spec* spec) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || spec == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (name_taken(*config, spec->m_name)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_outputs.push_back(*spec);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_default_engine(anira_model_config* config,
                                                              anira_engine engine,
                                                              const char* engine_id,
                                                              anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    // NONE (plan 0) is a default engine's value too; every other value is an entry's.
    if (engine != ANIRA_ENGINE_NONE || engine_id != nullptr) {
        if (const anira_status status = check_entry_engine(__func__, engine, engine_id, err);
            status != ANIRA_OK) {
            return status;
        }
    }
    config->m_default_engine = engine;
    config->m_default_engine_id = engine_id != nullptr ? engine_id : "";
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_set_default_provider(anira_model_config* config,
                                                                anira_provider provider,
                                                                const char* provider_id)
    ANIRA_NOEXCEPT try {
    // ANIRA_PROVIDER_NONE clears the default provider.
    if (config == nullptr ||
        (provider != ANIRA_PROVIDER_NONE && !anira::capi::known_provider(provider)) ||
        !anira::capi::provider_pair_ok(provider, provider_id)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    config->m_default_provider = provider;
    config->m_default_provider_id = provider_id != nullptr ? provider_id : "";
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_state(anira_model_config* config,
                                                     anira_model_state state) ANIRA_NOEXCEPT try {
    if (config == nullptr || !valid_model_state(state)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_state = state;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_max_instances(anira_model_config* config,
                                                             uint32_t max_instances) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || max_instances == 0) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_max_instances = max_instances;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_anchor(anira_model_config* config,
                                                      const char* canonical) ANIRA_NOEXCEPT try {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    config->m_anchor = non_empty(canonical) ? canonical : "";
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_set_ext(anira_model_config* config,
                                                   const anira_ext_header* ext,
                                                   anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    return config->m_ext.set(ext, err);
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_model_config_set_ext_json(anira_model_config* config,
                                                        const char* kind,
                                                        const char* utf8,
                                                        size_t len,
                                                        anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(config != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "model config: NULL handle");
    return set_ext_json(config->m_ext, kind, utf8, len, err);
} catch (...) { return translate_exception(err, __func__); }

void ANIRA_CALL anira_model_config_destroy(anira_model_config* config) ANIRA_NOEXCEPT try {
    delete config;
} catch (...) { report_void_failure(__func__); }

// ==== job options ===========================================================================

anira_status ANIRA_CALL anira_job_options_create(anira_job_options** out,
                                                 anira_error* err) ANIRA_NOEXCEPT try {
    ANIRA_CAPI_REQUIRE(out != nullptr, err, ANIRA_ERROR_INVALID_ARGUMENT, "job options: NULL out");
    *out = new anira_job_options();
    return ANIRA_OK;
} catch (...) { return translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_job_options_set_head_trim(anira_job_options* options,
                                                        uint32_t count,
                                                        const int64_t* trims) ANIRA_NOEXCEPT try {
    if (options == nullptr || (count > 0 && trims == nullptr)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    for (uint32_t i = 0; i < count; ++i) {
        if (trims[i] < -1) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    }
    options->m_head_trim.assign(trims, trims + count);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_tail_flush(anira_job_options* options,
                                                         anira_bool tail_flush) ANIRA_NOEXCEPT try {
    if (options == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    options->m_tail_flush = tail_flush != 0;  // set, whichever the job's stream
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_pad(anira_job_options* options,
                                                  anira_pad_policy policy) ANIRA_NOEXCEPT try {
    if (options == nullptr || !valid_pad_policy(policy)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    options->m_pad = policy;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_stream(anira_job_options* options,
                                                     anira_job_stream stream) ANIRA_NOEXCEPT try {
    if (options == nullptr ||
        (stream != ANIRA_JOB_STREAM_NEW && stream != ANIRA_JOB_STREAM_CONTINUE)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    options->m_stream = stream;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_on_end(anira_job_options* options,
                                                     anira_job_end_fn fn,
                                                     void* user_data) ANIRA_NOEXCEPT try {
    if (options == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
#ifdef __EMSCRIPTEN__
    // No thread of the page may run a host's function at a job's end (a Worker's realm is not the
    // host's): a host there looks with anira_handler_ended.
    if (fn != nullptr) { return ANIRA_ERROR_NOT_SUPPORTED; }
#endif
    options->m_on_end = fn;
    options->m_on_end_user_data = fn != nullptr ? user_data : nullptr;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_ext(anira_job_options* options,
                                                  const anira_ext_header* ext) ANIRA_NOEXCEPT try {
    if (options == nullptr || ext == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (ext->struct_size < sizeof(anira_ext_header) || !non_empty(ext->kind)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    // Borrowed: one slot per kind, a second set of the same kind replaces the pointer, and the
    // kind's JSON form if one was set.
    bool replaced = false;
    for (anira::capi::BorrowedExt& borrowed : options->m_borrowed_ext) {
        if (borrowed.m_kind == ext->kind) {
            borrowed.m_header = ext;
            replaced = true;
            break;
        }
    }
    if (!replaced) {
        options->m_borrowed_ext.push_back(
            anira::capi::BorrowedExt{.m_kind = ext->kind, .m_header = ext});
    }
    options->m_json_ext.erase(ext->kind);
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_job_options_set_ext_json(anira_job_options* options,
                                                       const char* kind,
                                                       const char* utf8,
                                                       size_t len) ANIRA_NOEXCEPT try {
    if (options == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira_status status = set_ext_json(options->m_json_ext, kind, utf8, len, nullptr);
    // One slot per kind: the parsed form replaces the kind's borrowed record, if one was set.
    if (status == ANIRA_OK) {
        std::erase_if(options->m_borrowed_ext, [kind](const anira::capi::BorrowedExt& borrowed) {
            return borrowed.m_kind == kind;
        });
    }
    return status;
} catch (...) { return translate_exception(nullptr, __func__); }

void ANIRA_CALL anira_job_options_destroy(anira_job_options* options) ANIRA_NOEXCEPT try {
    delete options;
} catch (...) { report_void_failure(__func__); }

// ==== read-back =============================================================================
// What the setters and the loaders stored. A value getter answers a count, a pointer or an
// enum whose no-value answer no live handle stores, without a status and without a handler
// (nothing in it allocates); a status getter writes its out-parameters on success only, after
// the checks in the order NULL handle, NULL out-parameter, contract kind, index.

namespace {

// The entry's tensor record of a canonical name, found without building a key string.
const anira::capi::TensorBinding* tensor_record(const anira::capi::ModelEntry& entry,
                                                const char* canonical) noexcept {
    for (const auto& [name, record] : entry.m_tensors) {
        if (name == canonical) { return &record; }
    }
    return nullptr;
}

}  // namespace

// ---- tensor spec ----

const char* ANIRA_CALL anira_tensor_spec_name(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? nullptr : spec->m_name.c_str();
}

anira_dtype ANIRA_CALL anira_tensor_spec_dtype(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? 0 : spec->m_dtype;
}

anira_role ANIRA_CALL anira_tensor_spec_role(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? ANIRA_ROLE_FORCE32 : spec->m_role;
}

uint32_t ANIRA_CALL anira_tensor_spec_ndim(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? 0u : spec->m_ndim;
}

// A hole below the rank reads the stored default of an unset Axis, {ANY, 0}: no special case.
anira_status ANIRA_CALL anira_tensor_spec_axis(const anira_tensor_spec* spec,
                                               uint32_t i,
                                               anira_axis_tag* tag,
                                               int64_t* extent) ANIRA_NOEXCEPT try {
    if (spec == nullptr || tag == nullptr || extent == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (i >= spec->m_ndim) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    *tag = spec->m_axes[i].m_tag;
    *extent = spec->m_axes[i].m_extent;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_tensor_spec_window(const anira_tensor_spec* spec,
                                                 int64_t* window_min,
                                                 int64_t* window_max,
                                                 int64_t* overlap) ANIRA_NOEXCEPT try {
    if (spec == nullptr || window_min == nullptr || window_max == nullptr || overlap == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    *window_min = spec->m_window_min;
    *window_max = spec->m_window_max;
    *overlap = spec->m_overlap;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

int64_t ANIRA_CALL anira_tensor_spec_window_quantum(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? 0 : spec->m_window_quantum;
}

anira_status ANIRA_CALL anira_tensor_spec_time_ratio(const anira_tensor_spec* spec,
                                                     int64_t* num,
                                                     int64_t* den) ANIRA_NOEXCEPT try {
    if (spec == nullptr || num == nullptr || den == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    *num = spec->m_ratio_num;
    *den = spec->m_ratio_den;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

int64_t ANIRA_CALL anira_tensor_spec_latency(const anira_tensor_spec* spec) ANIRA_NOEXCEPT {
    return spec == nullptr ? 0 : spec->m_latency;
}

const char* ANIRA_CALL anira_tensor_spec_state_source(const anira_tensor_spec* spec)
    ANIRA_NOEXCEPT {
    return spec == nullptr || spec->m_state_source.empty() ? nullptr : spec->m_state_source.c_str();
}

// ---- model config ----

uint32_t ANIRA_CALL anira_model_config_num_inputs(const anira_model_config* config) ANIRA_NOEXCEPT {
    return config == nullptr ? 0u : static_cast<uint32_t>(config->m_inputs.size());
}

uint32_t ANIRA_CALL anira_model_config_num_outputs(const anira_model_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? 0u : static_cast<uint32_t>(config->m_outputs.size());
}

// The config's own copy, an element of a vector: the next add_input or add_output may move it.
const anira_tensor_spec* ANIRA_CALL anira_model_config_input(const anira_model_config* config,
                                                             uint32_t index) ANIRA_NOEXCEPT {
    if (config == nullptr || index >= config->m_inputs.size()) { return nullptr; }
    return &config->m_inputs[index];
}

const anira_tensor_spec* ANIRA_CALL anira_model_config_output(const anira_model_config* config,
                                                              uint32_t index) ANIRA_NOEXCEPT {
    if (config == nullptr || index >= config->m_outputs.size()) { return nullptr; }
    return &config->m_outputs[index];
}

anira_status ANIRA_CALL anira_model_config_default_engine(const anira_model_config* config,
                                                          anira_engine* engine,
                                                          const char** engine_id) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || engine == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    *engine = config->m_default_engine;
    if (engine_id != nullptr) { *engine_id = id_of(config->m_default_engine_id); }
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_model_config_default_provider(const anira_model_config* config,
                                                            anira_provider* provider,
                                                            const char** provider_id) ANIRA_NOEXCEPT
    try {
    if (config == nullptr || provider == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    *provider = config->m_default_provider;
    if (provider_id != nullptr) { *provider_id = id_of(config->m_default_provider_id); }
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_model_state ANIRA_CALL anira_model_config_state(const anira_model_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? ANIRA_MODEL_STATE_FORCE32 : config->m_state;
}

uint32_t ANIRA_CALL anira_model_config_max_instances(const anira_model_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? 0u : config->m_max_instances;
}

const char* ANIRA_CALL anira_model_config_anchor(const anira_model_config* config) ANIRA_NOEXCEPT {
    return config == nullptr || config->m_anchor.empty() ? nullptr : config->m_anchor.c_str();
}

const char* ANIRA_CALL anira_model_config_tensor_name(const anira_model_config* config,
                                                      uint32_t model_index,
                                                      const char* canonical) ANIRA_NOEXCEPT {
    if (config == nullptr || model_index >= config->m_models.size() || canonical == nullptr) {
        return nullptr;
    }
    const anira::capi::TensorBinding* record =
        tensor_record(config->m_models[model_index], canonical);
    return record == nullptr || record->m_name.empty() ? nullptr : record->m_name.c_str();
}

// The count protocol of anira_handler_get_latencies; a tensor without a record, or with a
// name record alone, holds the spec's order: count 0.
anira_status ANIRA_CALL anira_model_config_tensor_layout(const anira_model_config* config,
                                                         uint32_t model_index,
                                                         const char* canonical,
                                                         uint32_t* count,
                                                         uint32_t* axes) ANIRA_NOEXCEPT try {
    if (config == nullptr || count == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (model_index >= config->m_models.size() || !non_empty(canonical)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::TensorBinding* record =
        tensor_record(config->m_models[model_index], canonical);
    const uint32_t total = record == nullptr ? 0u : static_cast<uint32_t>(record->m_layout.size());
    if (axes == nullptr) {
        *count = total;
        return ANIRA_OK;
    }
    const uint32_t capacity = *count;
    const uint32_t written = std::min(capacity, total);
    for (uint32_t k = 0; k < written; ++k) { axes[k] = record->m_layout[k]; }
    *count = total;
    return capacity < total ? ANIRA_INCOMPLETE : ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// Both set paths of a known kind end in a typed payload whose first member is the header
// (ext_registry.h, ExtRow::m_clone and m_from_json); an unknown kind holds raw bytes or text.
const anira_ext_header* ANIRA_CALL anira_model_config_model_ext(const anira_model_config* config,
                                                                uint32_t model_index,
                                                                const char* kind) ANIRA_NOEXCEPT {
    if (config == nullptr || model_index >= config->m_models.size() || kind == nullptr) {
        return nullptr;
    }
    const anira::capi::ExtSlot* slot = config->m_models[model_index].m_ext.find(kind);
    return slot == nullptr || !slot->known() ? nullptr : slot->payload_as<anira_ext_header>();
}

// ---- contract ----

anira_status ANIRA_CALL anira_contract_hard_host_blocks(const anira_contract* contract,
                                                        double* host_block_min,
                                                        double* host_block_max,
                                                        double* host_rate) ANIRA_NOEXCEPT try {
    if (contract == nullptr || host_block_min == nullptr || host_block_max == nullptr ||
        host_rate == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *host_block_min = hard->m_host_block_min;
    *host_block_max = hard->m_host_block_max;
    *host_rate = hard->m_host_rate;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_host_block_quantum(const anira_contract* contract,
                                                               double* host_block_quantum)
    ANIRA_NOEXCEPT try {
    if (contract == nullptr || host_block_quantum == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *host_block_quantum = hard->m_host_block_quantum;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_budget(const anira_contract* contract,
                                                   anira_budget_kind* kind,
                                                   double* explicit_ms) ANIRA_NOEXCEPT try {
    if (contract == nullptr || kind == nullptr || explicit_ms == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *kind = hard->m_budget;
    *explicit_ms = hard->m_budget_ms;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_warmup(const anira_contract* contract,
                                                   anira_warmup_mode* mode,
                                                   uint32_t* iterations) ANIRA_NOEXCEPT try {
    if (contract == nullptr || mode == nullptr || iterations == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *mode = hard->m_warmup;
    *iterations = hard->m_warmup_iterations;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_on_miss(const anira_contract* contract,
                                                    anira_miss_policy* policy) ANIRA_NOEXCEPT try {
    if (contract == nullptr || policy == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *policy = hard->m_on_miss;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_variant_state(const anira_contract* contract,
                                                          anira_variant_state* state) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr || state == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *state = hard->m_variant_state;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_execution(const anira_contract* contract,
                                                      anira_execution* execution) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr || execution == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *execution = hard->m_execution;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_miss_fn(const anira_contract* contract,
                                                    anira_miss_fn* fn,
                                                    void** user_data) ANIRA_NOEXCEPT try {
    if (contract == nullptr || fn == nullptr || user_data == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *fn = hard->m_miss_fn;
    *user_data = hard->m_miss_user_data;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_driver_ratio(const anira_contract* contract,
                                                         double* ratio) ANIRA_NOEXCEPT try {
    if (contract == nullptr || ratio == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *ratio = hard->m_driver_ratio;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_hard_driver_wait(const anira_contract* contract,
                                                        anira_wait_strategy* wait) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr || wait == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *wait = hard->m_driver_wait;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

uint32_t ANIRA_CALL anira_contract_hard_num_ring_dtypes(const anira_contract* contract)
    ANIRA_NOEXCEPT {
    const anira::capi::HardContract* hard = contract == nullptr ? nullptr : contract->hard();
    return hard == nullptr ? 0u : static_cast<uint32_t>(hard->m_ring_dtypes.size());
}

// The map orders its keys by std::string's operator<, bytewise: the enumeration's order.
anira_status ANIRA_CALL anira_contract_hard_ring_dtype(const anira_contract* contract,
                                                       uint32_t index,
                                                       const char** canonical,
                                                       anira_dtype* dtype) ANIRA_NOEXCEPT try {
    if (contract == nullptr || canonical == nullptr || dtype == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (index >= hard->m_ring_dtypes.size()) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const auto entry = std::next(hard->m_ring_dtypes.begin(), index);
    *canonical = entry->first.c_str();
    *dtype = entry->second;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

uint32_t ANIRA_CALL anira_contract_hard_num_latencies(const anira_contract* contract)
    ANIRA_NOEXCEPT {
    const anira::capi::HardContract* hard = contract == nullptr ? nullptr : contract->hard();
    return hard == nullptr ? 0u : static_cast<uint32_t>(hard->m_latencies.size());
}

// The enumeration of anira_contract_hard_ring_dtype, over the declared stream latencies.
anira_status ANIRA_CALL anira_contract_hard_latency(const anira_contract* contract,
                                                    uint32_t index,
                                                    const char** canonical,
                                                    uint32_t* samples) ANIRA_NOEXCEPT try {
    if (contract == nullptr || canonical == nullptr || samples == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::HardContract* hard = contract->hard();
    if (hard == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (index >= hard->m_latencies.size()) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const auto entry = std::next(hard->m_latencies.begin(), index);
    *canonical = entry->first.c_str();
    *samples = entry->second;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// The Async read-back: what the setters or the contract file's async object stored.
anira_status ANIRA_CALL anira_contract_async_deadline(const anira_contract* contract,
                                                      double* deadline_ms) ANIRA_NOEXCEPT try {
    if (contract == nullptr || deadline_ms == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *deadline_ms = async_part->m_deadline_ms;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_policy(const anira_contract* contract,
                                                    anira_late_policy* on_late,
                                                    uint32_t* parallel,
                                                    uint32_t* max_tickets) ANIRA_NOEXCEPT try {
    if (contract == nullptr || on_late == nullptr || parallel == nullptr ||
        max_tickets == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *on_late = async_part->m_on_late;
    *parallel = async_part->m_parallel;
    *max_tickets = async_part->m_max_tickets;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_host_block_max(const anira_contract* contract,
                                                            int64_t* host_block_max) ANIRA_NOEXCEPT
    try {
    if (contract == nullptr || host_block_max == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *host_block_max = async_part->m_host_block_max;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_status ANIRA_CALL anira_contract_async_window_max(const anira_contract* contract,
                                                        int64_t* window_max) ANIRA_NOEXCEPT try {
    if (contract == nullptr || window_max == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::AsyncContract* async_part = contract->asynchronous();
    if (async_part == nullptr) { return ANIRA_ERROR_WRONG_CONTRACT; }
    *window_max = async_part->m_window_max;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

anira_edge_class ANIRA_CALL anira_contract_edge_cost(const anira_contract* contract)
    ANIRA_NOEXCEPT {
    return contract == nullptr ? ANIRA_EDGE_UNKNOWN : contract->m_edge_cost;
}

anira_status ANIRA_CALL anira_contract_scheduling(const anira_contract* contract,
                                                  anira_scheduling* policy,
                                                  int32_t* value) ANIRA_NOEXCEPT try {
    if (contract == nullptr || policy == nullptr || value == nullptr) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    *policy = contract->m_scheduling.m_policy;
    *value = contract->m_scheduling.m_value;
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }

// ---- context config ----

// The thread groups' getters return the value (the getter rule): 0 and ANIRA_WAIT_STRATEGY_FORCE32
// for a NULL config.
uint32_t ANIRA_CALL anira_context_config_realtime_threads(const anira_context_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? 0U : config->m_realtime_threads;
}

anira_wait_strategy ANIRA_CALL
    anira_context_config_realtime_idle_wait(const anira_context_config* config) ANIRA_NOEXCEPT {
    return config == nullptr ? ANIRA_WAIT_STRATEGY_FORCE32
                             : config->m_realtime_idle_wait.value_or(anira::capi::k_default_wait);
}

uint32_t ANIRA_CALL anira_context_config_normal_threads(const anira_context_config* config)
    ANIRA_NOEXCEPT {
    return config == nullptr ? 0U : config->m_normal_threads;
}

anira_wait_strategy ANIRA_CALL
    anira_context_config_normal_idle_wait(const anira_context_config* config) ANIRA_NOEXCEPT {
    return config == nullptr ? ANIRA_WAIT_STRATEGY_FORCE32
                             : config->m_normal_idle_wait.value_or(anira::capi::k_default_wait);
}

namespace {

// A thread group's policy as stored, written within the caller's struct_size, which stays.
anira_status get_thread_policy(const std::optional<anira_thread_policy>& slot,
                               anira_thread_policy* out) {
    if (out == nullptr || out->struct_size < anira::capi::k_thread_policy_head) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_thread_policy value = slot.value_or(ANIRA_THREAD_POLICY_INIT);
    value.struct_size = out->struct_size;
    std::memcpy(out, &value, std::min<size_t>(out->struct_size, sizeof(anira_thread_policy)));
    return ANIRA_OK;
}

}  // namespace

anira_status ANIRA_CALL
    anira_context_config_realtime_thread_policy(const anira_context_config* config,
                                                anira_thread_policy* out) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return get_thread_policy(config->m_realtime_thread_policy, out);
}

anira_status ANIRA_CALL
    anira_context_config_normal_thread_policy(const anira_context_config* config,
                                              anira_thread_policy* out) ANIRA_NOEXCEPT {
    if (config == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return get_thread_policy(config->m_normal_thread_policy, out);
}

// The record anira_context_config_set_log takes, written within the caller's struct_size (the
// anira_capabilities_edge precedent), which stays; the minimum is the setter's.
anira_status ANIRA_CALL anira_context_config_log(const anira_context_config* config,
                                                 anira_log_desc* out) ANIRA_NOEXCEPT try {
    if (config == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (out->struct_size < offsetof(anira_log_desc, callback)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_log_desc value = ANIRA_LOG_DESC_INIT;
    value.struct_size = out->struct_size;
    value.user_data = config->m_sink_user_data;
    value.callback = config->m_sink;
    value.level = static_cast<uint32_t>(config->m_log_level);
    value.drain = static_cast<uint32_t>(config->m_log_drain);
    value.queue_capacity = config->m_queue_capacity;
    value.drain_interval_ms = config->m_drain_interval_ms;
    value.flags = config->m_log_flags;
    std::memcpy(out, &value, std::min<size_t>(out->struct_size, sizeof(anira_log_desc)));
    return ANIRA_OK;
} catch (...) { return translate_exception(nullptr, __func__); }
