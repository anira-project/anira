/*
 * The words anira spells its enums with, one table each, for every place the word appears.
 * The providers: the "provider" key of a model entry in JSON, the strings of an engine
 * descriptor's providers list, the words of the plan report's log lines; any other word is a
 * custom provider's name in the engine's own vocabulary. The built-in engines: the "engine"
 * word of a model entry, the adapters' message prefix and every message that names one. The
 * domains: the "host_domains" words of a contract file and the plan report's log lines. The
 * edge classes: the "edge_cost" word of a contract file and the plan report's log lines. The
 * phases: how every message about a slot names its phase. The labels (engine_label,
 * provider_label, backend_label) are the one spelling of a value or a custom name in a
 * message.
 */
#pragma once

#include <anira/abi/enums.h>
#include <anira/abi/export.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace anira::capi {

/// The id of a 2.x custom backend, ANIRA_ENGINE_CUSTOM's name for the 2.x CUSTOM backend: what
/// the version-2 upgrade names every "CUSTOM" row, the engine of the 2.x runtime's CUSTOM
/// plans, and the one id with anira's prefix "anira." a host may create an engine under
/// (anira/compat/v2.hpp does). On the C path it needs an engine on the pipeline like every
/// custom id; the bridge, which has no pipeline, serves it with the 2.x pass-through until the
/// cut-over.
inline constexpr const char* k_v2_custom_engine = "anira.v2.custom";

inline constexpr std::array<std::pair<const char*, anira_provider>, 7> k_provider_words{{
    {"cpu", ANIRA_PROVIDER_CPU},
    {"cuda", ANIRA_PROVIDER_CUDA},
    {"webgpu", ANIRA_PROVIDER_WEBGPU},
    {"vulkan", ANIRA_PROVIDER_VULKAN},
    {"directml", ANIRA_PROVIDER_DIRECTML},
    {"coreml", ANIRA_PROVIDER_COREML},
    {"xnnpack", ANIRA_PROVIDER_XNNPACK},
}};

/// The levels of a thread group's OS policy: the "priority" word of a context file's
/// "realtime_thread_policy" and "normal_thread_policy" (ANIRA_THREAD_PRIORITY_AUTO is the key
/// left out) and every message that names a level.
inline constexpr std::array<std::pair<const char*, anira_thread_priority>, 6>
    k_thread_priority_words{{
        {"background", ANIRA_THREAD_PRIORITY_BACKGROUND},
        {"low", ANIRA_THREAD_PRIORITY_LOW},
        {"normal", ANIRA_THREAD_PRIORITY_NORMAL},
        {"high", ANIRA_THREAD_PRIORITY_HIGH},
        {"very_high", ANIRA_THREAD_PRIORITY_VERY_HIGH},
        {"realtime", ANIRA_THREAD_PRIORITY_REALTIME},
    }};

/// The provider a word spells; nothing for a word the enum does not name (a custom provider).
inline std::optional<anira_provider> provider_of_word(std::string_view word) noexcept {
    for (const auto& [name, value] : k_provider_words) {
        if (word == name) { return value; }
    }
    return std::nullopt;
}

/// The words no provider is named by: "none" spells no provider and "default" the removed
/// default provider, so neither may name a custom one. Refused where a name is read (a
/// model entry's "provider" and "default_provider" keys, a provider option set's "provider",
/// an entry of a descriptor's providers list).
inline bool reserved_provider_word(std::string_view word) noexcept {
    return word == "none" || word == "default";
}

/// Why a reserved word names no provider, for the refusal's message.
inline constexpr const char* k_reserved_provider_reason =
    "is no provider's name (\"cpu\" names the CPU path, and no provider is spelled by leaving "
    "it out)";

/// The word of a provider of the enum; "custom" for ANIRA_PROVIDER_CUSTOM (whose name is its
/// provider_id, never this word), "none" for ANIRA_PROVIDER_NONE, "unknown" for a value the
/// enum does not name.
inline constexpr const char* provider_word(anira_provider provider) noexcept {
    for (const auto& [name, value] : k_provider_words) {
        if (value == provider) { return name; }
    }
    if (provider == ANIRA_PROVIDER_NONE) { return "none"; }
    return provider == ANIRA_PROVIDER_CUSTOM ? "custom" : "unknown";
}

/// Whether a value names a provider: one of the enum's, ANIRA_PROVIDER_CUSTOM included, never
/// ANIRA_PROVIDER_NONE (which names none: a candidate or an option set refuses it, and the
/// pin and default setters accept it on their own).
inline bool known_provider(anira_provider provider) noexcept {
    if (provider == ANIRA_PROVIDER_CUSTOM) { return true; }
    for (const auto& [name, value] : k_provider_words) {
        if (value == provider) { return true; }
    }
    return false;
}

/// The pair rule of anira_provider: a name if and only if the provider is
/// ANIRA_PROVIDER_CUSTOM, and never an empty one. The value itself is known_provider's question.
inline bool provider_pair_ok(anira_provider provider, const char* provider_id) noexcept {
    if (provider != ANIRA_PROVIDER_CUSTOM) { return provider_id == nullptr; }
    return provider_id != nullptr && provider_id[0] != '\0';
}

/// The provider a word names where the word is the whole of it (a model entry's "provider"
/// key, an entry of a descriptor's providers list, a provider option set's key): the enum's
/// value for one of its words, ANIRA_PROVIDER_CUSTOM for any other, the word then its name.
inline anira_provider provider_of_name(std::string_view word) noexcept {
    return provider_of_word(word).value_or(ANIRA_PROVIDER_CUSTOM);
}

/// The name of a provider in a message: a custom provider's own name where there is one, the
/// enum's word else ("cpu" for the CPU path, "none" for no provider).
inline std::string provider_label(anira_provider provider, std::string_view provider_id) {
    return provider_id.empty() ? std::string(provider_word(provider)) : std::string(provider_id);
}

/// The spellings of the built-in engines: the "engine" word of a model entry in JSON, the
/// words of every message that names an engine.
inline constexpr std::array<std::pair<const char*, anira_engine>, 5> k_engine_words{{
    {"onnxruntime", ANIRA_ENGINE_ONNXRUNTIME},
    {"executorch", ANIRA_ENGINE_EXECUTORCH},
    {"litert", ANIRA_ENGINE_LITERT},
    {"libtorch", ANIRA_ENGINE_LIBTORCH},
    {"tflite", ANIRA_ENGINE_TFLITE},
}};

/// The built-in engine a word spells; nothing for a word the enum does not name (a custom
/// engine's id).
inline std::optional<anira_engine> engine_of_word(std::string_view word) noexcept {
    for (const auto& [name, value] : k_engine_words) {
        if (word == name) { return value; }
    }
    return std::nullopt;
}

/// The word of a built-in engine; "custom" for ANIRA_ENGINE_CUSTOM (whose name is its
/// engine_id, never this word), "none" for ANIRA_ENGINE_NONE and any other value.
inline constexpr const char* engine_word(anira_engine engine) noexcept {
    for (const auto& [name, value] : k_engine_words) {
        if (value == engine) { return name; }
    }
    return engine == ANIRA_ENGINE_CUSTOM ? "custom" : "none";
}

/// Whether a value is an engine the enum names (ANIRA_ENGINE_NONE names none).
inline bool known_engine(anira_engine engine) noexcept {
    for (const auto& [name, value] : k_engine_words) {
        if (value == engine) { return true; }
    }
    return false;
}

/// The pair rule of anira_engine: an id if and only if the engine is ANIRA_ENGINE_CUSTOM, a
/// reverse-URI one (it contains a '.'); a built-in engine and ANIRA_ENGINE_NONE take none.
/// Whether NONE is legal is the caller's question, the value known_engine's.
inline bool engine_pair_ok(anira_engine engine, const char* engine_id) noexcept {
    if (engine != ANIRA_ENGINE_CUSTOM) { return engine_id == nullptr; }
    return engine_id != nullptr && std::string_view(engine_id).find('.') != std::string_view::npos;
}

/// The name of an engine in a message: a custom engine's id where there is one, the enum's
/// word else. The engine half of backend_label, provider_label's twin.
inline std::string engine_label(anira_engine engine, std::string_view engine_id) {
    return engine_id.empty() ? std::string(engine_word(engine)) : std::string(engine_id);
}

/// The spellings of the domains: the "host_domains" words of a contract file and the words
/// of the plan report's log lines, every arm of anira_domain by its lower-case suffix.
inline constexpr std::array<std::pair<const char*, anira_domain>, 13> k_domain_words{{
    {"host", ANIRA_DOMAIN_HOST},
    {"host_pinned", ANIRA_DOMAIN_HOST_PINNED},
    {"cuda", ANIRA_DOMAIN_CUDA},
    {"gl_buffer", ANIRA_DOMAIN_GL_BUFFER},
    {"vulkan_buffer", ANIRA_DOMAIN_VULKAN_BUFFER},
    {"opaque_fd", ANIRA_DOMAIN_OPAQUE_FD},
    {"metal_buffer", ANIRA_DOMAIN_METAL_BUFFER},
    {"wgpu_buffer", ANIRA_DOMAIN_WGPU_BUFFER},
    {"dmabuf", ANIRA_DOMAIN_DMABUF},
    {"iosurface", ANIRA_DOMAIN_IOSURFACE},
    {"ahardwarebuffer", ANIRA_DOMAIN_AHARDWAREBUFFER},
    {"d3d12", ANIRA_DOMAIN_D3D12},
    {"frame", ANIRA_DOMAIN_FRAME},
}};

/// The word of a domain; "unknown" for a value the enum does not name.
inline constexpr const char* domain_word(anira_domain domain) noexcept {
    for (const auto& [name, value] : k_domain_words) {
        if (value == domain) { return name; }
    }
    return "unknown";
}

/// The label of a backend in a message or a log line: the engine's word (a custom engine's
/// id) and, beyond the CPU path (and no provider), the provider's label after a ':'
/// ("onnxruntime:cuda", "com.example.gain:com.example.npu"). A label for humans only: JSON
/// spells the pair as its two keys, "engine" and "provider", as the C records spell it as two
/// fields.
inline std::string backend_label(anira_engine engine,
                                 std::string_view engine_id,
                                 anira_provider provider,
                                 std::string_view provider_id) {
    std::string label =
        engine_id.empty() ? std::string(engine_word(engine)) : std::string(engine_id);
    if ((provider != ANIRA_PROVIDER_CPU && provider != ANIRA_PROVIDER_NONE) ||
        !provider_id.empty()) {
        label += ':';
        label += provider_label(provider, provider_id);
    }
    return label;
}

/// The words of the four classes of the cost scale, ordered by cost as the enum is: the
/// "edge_cost" word of a contract file (the worst class a plan may take; a file without the key
/// sets no limit, so ANIRA_EDGE_UNKNOWN has no word here), the plan report's log lines, and the
/// messages about a plan dropped for its edges.
inline constexpr std::array<std::pair<const char*, anira_edge_class>, 4> k_edge_class_words{{
    {"zero_copy", ANIRA_EDGE_ZERO_COPY},
    {"copy", ANIRA_EDGE_COPY},
    {"unified_transfer", ANIRA_EDGE_UNIFIED_TRANSFER},
    {"dedicated_transfer", ANIRA_EDGE_DEDICATED_TRANSFER},
}};

/// The word of an edge class in a log line or a message: a scale class's word, "unknown" for
/// ANIRA_EDGE_UNKNOWN, "unnamed" for a value the enum does not name.
inline constexpr const char* edge_class_word(anira_edge_class edge_class) noexcept {
    if (edge_class == ANIRA_EDGE_UNKNOWN) { return "unknown"; }
    for (const auto& [name, value] : k_edge_class_words) {
        if (value == edge_class) { return name; }
    }
    return "unnamed";
}

/// Whether a value is an edge class the enum names: a class of the cost scale or
/// ANIRA_EDGE_UNKNOWN.
inline constexpr bool known_edge_class(anira_edge_class edge_class) noexcept {
    if (edge_class == ANIRA_EDGE_UNKNOWN) { return true; }
    for (const auto& [name, value] : k_edge_class_words) {
        if (value == edge_class) { return true; }
    }
    return false;
}

/// anira_execution, as the contract file spells it ("execution") and the plan line of a
/// prepare's log prints it (a prepared handler's is never "auto": its prepare resolved it).
inline constexpr std::array<std::pair<const char*, anira_execution>, 4> k_execution_words{{
    {"worker", ANIRA_EXECUTION_WORKER},
    {"inline", ANIRA_EXECUTION_INLINE},
    {"hybrid", ANIRA_EXECUTION_HYBRID},
    {"auto", ANIRA_EXECUTION_AUTO},
}};

/// The word of an execution in a log line; "unnamed" for a value the enum does not name.
inline constexpr const char* execution_word(anira_execution execution) noexcept {
    for (const auto& [name, value] : k_execution_words) {
        if (value == execution) { return name; }
    }
    return "unnamed";
}

/// anira_scheduling, as the contract file spells it (the "policy" of "scheduling") and the
/// prepare's record prints it (a prepared handler's is never "auto": its prepare resolved it).
inline constexpr std::array<std::pair<const char*, anira_scheduling>, 3> k_scheduling_words{{
    {"realtime", ANIRA_SCHEDULING_REALTIME},
    {"normal", ANIRA_SCHEDULING_NORMAL},
    {"auto", ANIRA_SCHEDULING_AUTO},
}};

/// The word of a scheduling class in a log line; "unnamed" for a value the enum does not name.
inline constexpr const char* scheduling_word(anira_scheduling policy) noexcept {
    for (const auto& [name, value] : k_scheduling_words) {
        if (value == policy) { return name; }
    }
    return "unnamed";
}

/// The word of a scheduling class's value, the key of the contract file's "scheduling" that
/// carries it and the word a log line prints it under: "priority" under REALTIME, "nice" under
/// NORMAL; NULL under AUTO, which takes none, and for a value the enum does not name.
inline constexpr const char* scheduling_value_word(anira_scheduling policy) noexcept {
    switch (policy) {
        case ANIRA_SCHEDULING_REALTIME: return "priority";
        case ANIRA_SCHEDULING_NORMAL: return "nice";
        case ANIRA_SCHEDULING_AUTO:
        case ANIRA_SCHEDULING_FORCE32: break;
    }
    return nullptr;
}

/// Who moves an edge's bytes, an OR of anira_mover_flags bits, as the plan report's log lines and
/// the messages about a dropped plan say it ("moved by the engine"); "unknown" for a bit
/// anira_mover_flags does not name.
inline constexpr const char* movers_word(uint32_t moved_by) noexcept {
    switch (moved_by) {
        case ANIRA_MOVER_NONE: return "none";
        case ANIRA_MOVER_ANIRA: return "anira";
        case ANIRA_MOVER_ENGINE: return "the engine";
        case ANIRA_MOVER_ANIRA | ANIRA_MOVER_ENGINE: return "anira and the engine";
        default: return "unknown";
    }
}

/// The ten dtypes anira names (each has an ANIRA_DTYPE_* constant and a ring arm): the "dtype"
/// and "ring_dtypes" words of a model and a contract file, and how every message names one.
inline constexpr std::array<std::pair<const char*, anira_dtype>, 10> k_dtype_words{{
    {"float32", ANIRA_DTYPE_F32},
    {"float64", ANIRA_DTYPE_F64},
    {"float16", ANIRA_DTYPE_F16},
    {"bfloat16", ANIRA_DTYPE_BF16},
    {"int8", ANIRA_DTYPE_I8},
    {"uint8", ANIRA_DTYPE_U8},
    {"int16", ANIRA_DTYPE_I16},
    {"int32", ANIRA_DTYPE_I32},
    {"int64", ANIRA_DTYPE_I64},
    {"bool", ANIRA_DTYPE_BOOL8},
}};

/// The word of a dtype anira names; "an unnamed dtype" for any other (a real-time message
/// spells no number).
inline const char* dtype_word(anira_dtype dtype) noexcept ANIRA_NONBLOCKING {
    for (const auto& [name, value] : k_dtype_words) {
        if (value == dtype) { return name; }
    }
    return "an unnamed dtype";
}

/// Whether anira names the dtype (k_dtype_words).
inline bool known_dtype(anira_dtype dtype) noexcept {
    for (const auto& [name, value] : k_dtype_words) {
        if (value == dtype) { return true; }
    }
    return false;
}

/// A dtype in a message: its word, or its hexadecimal code for one anira does not name.
inline std::string dtype_label(anira_dtype dtype) {
    if (known_dtype(dtype)) { return dtype_word(dtype); }
    constexpr std::string_view k_digits = "0123456789abcdef";
    std::string text = "0x";
    for (int shift = 28; shift >= 0; shift -= 4) {
        text += k_digits[(dtype >> static_cast<unsigned>(shift)) & 0xfU];
    }
    return text;
}

/// The words of anira_phase, the lower-case names of its values: how every message anira writes
/// about a slot names the phase (a processor phase that fails or that an accessor refuses, a
/// refused init, load or prepare of a processor or an engine, a failed engine call).
inline constexpr std::array<std::pair<const char*, anira_phase>, 13> k_phase_words{{
    {"pre_process", ANIRA_PHASE_PRE_PROCESS},
    {"post_process", ANIRA_PHASE_POST_PROCESS},
    {"before_inference", ANIRA_PHASE_BEFORE_INFERENCE},
    {"inference", ANIRA_PHASE_INFERENCE},
    {"after_inference", ANIRA_PHASE_AFTER_INFERENCE},
    {"prepare", ANIRA_PHASE_PREPARE},
    {"release", ANIRA_PHASE_RELEASE},
    {"reset", ANIRA_PHASE_RESET},
    {"unprepare", ANIRA_PHASE_UNPREPARE},
    {"init", ANIRA_PHASE_INIT},
    {"load", ANIRA_PHASE_LOAD},
    {"unload", ANIRA_PHASE_UNLOAD},
    {"query", ANIRA_PHASE_QUERY},
}};

/// The word of a phase; "unknown phase" for a value the enum does not name. Real-time safe: the
/// processor's failure records and the engine call's failure record call it on the driving and the
/// inference thread.
inline const char* phase_word(anira_phase phase) noexcept ANIRA_NONBLOCKING {
    for (const auto& [name, value] : k_phase_words) {
        if (value == phase) { return name; }
    }
    return "unknown phase";
}

}  // namespace anira::capi
