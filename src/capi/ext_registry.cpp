#include "ext_registry.h"

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <nlohmann/json_fwd.hpp>  // IWYU pragma: keep - declares the nlohmann::json type name
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../utils/ContentHash.h"
#include "backend_id.h"
#include "capi_internal.h"
#include "handles.h"
#include "validate.h"
#include "words.h"

namespace anira::capi {

namespace {

// ---- the "entry" row (version 1) -------------------------------------------------------

void entry_fix_header(EntryPayload& payload) {
    payload.m_hdr.header.struct_size = sizeof(anira_ext_entry);
    payload.m_hdr.header.version = 1;
    payload.m_hdr.header.kind = "entry";
    payload.m_hdr.name = payload.m_name.c_str();
}

void* entry_clone(const anira_ext_header* header) {
    anira_ext_entry entry = ANIRA_EXT_ENTRY_INIT;
    const size_t readable = header->struct_size < sizeof(anira_ext_entry) ? header->struct_size
                                                                          : sizeof(anira_ext_entry);
    std::memcpy(&entry, header, readable);
    auto* payload = new EntryPayload();
    payload->m_name = entry.name != nullptr ? entry.name : "";
    entry_fix_header(*payload);
    return payload;
}

void entry_destroy(void* payload) {
    delete static_cast<EntryPayload*>(payload);
}

void* entry_from_json(std::string_view utf8, std::string& error) {
    const nlohmann::json object = nlohmann::json::parse(utf8, nullptr, false);
    if (object.is_discarded() || !object.is_object()) {
        error = "entry: not a JSON object";
        return nullptr;
    }
    const auto name = object.find("name");
    if (name == object.end() || !name->is_string()) {
        error = "entry.name: a string is required";
        return nullptr;
    }
    auto* payload = new EntryPayload();
    payload->m_name = name->get<std::string>();
    entry_fix_header(*payload);
    return payload;
}

std::string entry_to_json(const void* payload) {
    const auto* entry = static_cast<const EntryPayload*>(payload);
    return nlohmann::json{{"name", entry->m_name}}.dump();
}

// ---- the "provider_options" row (version 1) ----------------------------------------------

constexpr const char* k_provider_options = "provider_options";
// The fixed head of anira_provider_option_set: struct_size, engine, provider, num_options.
constexpr uint32_t k_option_set_head = 4 * sizeof(uint32_t);

// The options of a set are kept in key order: two sets with the same pairs are one set, and
// one key of the pool, whatever the caller's or the file's order.
void sort_options(ProviderOptionSet& set) {
    std::ranges::stable_sort(set.m_options,
                             [](const auto& a, const auto& b) { return a.first < b.first; });
}

void provider_options_fix_header(ProviderOptionsPayload& payload) {
    payload.fix_header();
}

void* provider_options_clone(const anira_ext_header* header) {
    anira_ext_provider_options record = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
    const size_t readable = header->struct_size < sizeof(anira_ext_provider_options)
                                ? header->struct_size
                                : sizeof(anira_ext_provider_options);
    std::memcpy(&record, header, readable);
    auto* payload = new ProviderOptionsPayload();
    if (record.sets != nullptr && record.num_sets > 0) {
        // The records at the caller's stride, the first record's struct_size (an array has
        // one; provider_options_check refused anything else before this clone).
        const uint32_t stride = record.sets[0].struct_size;
        for (uint32_t i = 0; i < record.num_sets; ++i) {
            const anira_provider_option_set* given = record_at(record.sets, i, stride);
            if (given->struct_size < k_option_set_head) { continue; }
            anira_provider_option_set set = ANIRA_PROVIDER_OPTION_SET_INIT;
            const size_t bytes = given->struct_size < sizeof(anira_provider_option_set)
                                     ? given->struct_size
                                     : sizeof(anira_provider_option_set);
            std::memcpy(&set, given, bytes);
            ProviderOptionSet copy;
            copy.m_engine = static_cast<anira_engine>(set.engine);
            copy.m_engine_id = set.engine_id != nullptr ? set.engine_id : "";
            copy.m_provider = static_cast<anira_provider>(set.provider);
            copy.m_provider_id = set.provider_id != nullptr ? set.provider_id : "";
            if (set.keys != nullptr && set.values != nullptr) {
                for (uint32_t k = 0; k < set.num_options; ++k) {
                    if (set.keys[k] == nullptr || set.values[k] == nullptr) { continue; }
                    copy.m_options.emplace_back(set.keys[k], set.values[k]);
                }
            }
            sort_options(copy);
            payload->m_sets.push_back(std::move(copy));
        }
    }
    provider_options_fix_header(*payload);
    return payload;
}

// The C record of the kind, before it is cloned: every set names an engine (a built-in value,
// or ANIRA_ENGINE_CUSTOM with a custom engine's reverse-URI id) and a provider (a value of the
// enum, or ANIRA_PROVIDER_CUSTOM with a custom name; never ANIRA_PROVIDER_NONE, which names
// none, nor the CPU path, which takes no options), both under the pair rule, its options come with
// both arrays and no NULL entry, and every record has the array's one stride. A fault is
// ANIRA_ERROR_INVALID_ARGUMENT naming the set, where the JSON form refuses the same at parse:
// nothing is dropped or ignored on the quiet.
anira_status provider_options_check(const anira_ext_header* header, anira_error* err) {
    anira_ext_provider_options record = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
    const size_t readable = header->struct_size < sizeof(anira_ext_provider_options)
                                ? header->struct_size
                                : sizeof(anira_ext_provider_options);
    std::memcpy(&record, header, readable);
    if (record.num_sets == 0) { return ANIRA_OK; }
    ANIRA_CAPI_REQUIRE(record.sets != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "provider_options: sets is NULL with num_sets %u",
                       record.num_sets);
    const uint32_t stride = record.sets[0].struct_size;
    ANIRA_CAPI_REQUIRE(stride >= k_option_set_head,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "provider_options: sets[0].struct_size %u is below the record's head (%u)",
                       stride,
                       k_option_set_head);
    for (uint32_t i = 0; i < record.num_sets; ++i) {
        const anira_provider_option_set* given = record_at(record.sets, i, stride);
        ANIRA_CAPI_REQUIRE(given->struct_size == stride,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u].struct_size %u differs from sets[0]'s %u; "
                           "an array has one stride",
                           i,
                           given->struct_size,
                           stride);
        anira_provider_option_set set = ANIRA_PROVIDER_OPTION_SET_INIT;
        std::memcpy(&set,
                    given,
                    stride < sizeof(anira_provider_option_set) ? stride
                                                               : sizeof(anira_provider_option_set));
        const auto engine = static_cast<anira_engine>(set.engine);
        ANIRA_CAPI_REQUIRE(engine == ANIRA_ENGINE_CUSTOM || known_engine(engine),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u].engine %u is neither a built-in engine "
                           "nor ANIRA_ENGINE_CUSTOM",
                           i,
                           set.engine);
        ANIRA_CAPI_REQUIRE(engine_pair_ok(engine, set.engine_id),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u]: the engine_id is set if and only if the "
                           "engine is ANIRA_ENGINE_CUSTOM, and a custom engine id is reverse-URI "
                           "(contains a '.')",
                           i);
        const auto provider = static_cast<anira_provider>(set.provider);
        ANIRA_CAPI_REQUIRE(provider != ANIRA_PROVIDER_NONE,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u] names no provider (ANIRA_PROVIDER_NONE)",
                           i);
        ANIRA_CAPI_REQUIRE(known_provider(provider),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u].provider %u is not a provider this header "
                           "names",
                           i,
                           set.provider);
        ANIRA_CAPI_REQUIRE(provider_pair_ok(provider, set.provider_id),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u]: the provider_id is set if and only if "
                           "the provider is ANIRA_PROVIDER_CUSTOM, and never empty",
                           i);
        ANIRA_CAPI_REQUIRE(provider != ANIRA_PROVIDER_CPU,
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u] names the CPU path, which takes no options",
                           i);
        ANIRA_CAPI_REQUIRE(set.num_options == 0 || (set.keys != nullptr && set.values != nullptr),
                           err,
                           ANIRA_ERROR_INVALID_ARGUMENT,
                           "provider_options: sets[%u] counts %u options without both arrays",
                           i,
                           set.num_options);
        for (uint32_t k = 0; k < set.num_options; ++k) {
            ANIRA_CAPI_REQUIRE(set.keys[k] != nullptr && set.values[k] != nullptr,
                               err,
                               ANIRA_ERROR_INVALID_ARGUMENT,
                               "provider_options: sets[%u].keys[%u] or values[%u] is NULL",
                               i,
                               k,
                               k);
        }
    }
    return ANIRA_OK;
}

void provider_options_destroy(void* payload) {
    delete static_cast<ProviderOptionsPayload*>(payload);
}

// An "engine" key, spelled as JSON spells every pair: a built-in engine's word or a custom
// engine's reverse-URI id (ANIRA_ENGINE_CUSTOM with the id). `at` names the key in an error.
bool parse_engine_word(const nlohmann::json& node,
                       const std::string& at,
                       anira_engine& engine,
                       std::string& engine_id,
                       std::string& error) {
    if (!node.is_string()) {
        error = at + ": a string is required";
        return false;
    }
    const std::string given = node.get<std::string>();
    if (const std::optional<anira_engine> known = engine_of_word(given)) {
        engine = *known;
        engine_id.clear();
        return true;
    }
    if (given.find('.') != std::string::npos && given.find(':') == std::string::npos) {
        engine = ANIRA_ENGINE_CUSTOM;
        engine_id = given;
        return true;
    }
    error = at + ": '" + given +
            "' is neither a built-in engine's word nor a custom engine's reverse-URI id "
            "(the provider is spelled under \"provider\")";
    return false;
}

// A "provider" key, spelled as JSON spells every pair: the enum's spelling or a custom
// provider's name in the engine's vocabulary (ANIRA_PROVIDER_CUSTOM with the name); never the
// reserved "none" and "default". `at` names the key in an error.
bool parse_provider_word(const nlohmann::json& node,
                         const std::string& at,
                         anira_provider& provider,
                         std::string& provider_id,
                         std::string& error) {
    if (!node.is_string()) {
        error = at + ": a string is required";
        return false;
    }
    const std::string given = node.get<std::string>();
    if (given.empty()) {
        error = at + ": must not be empty";
        return false;
    }
    if (reserved_provider_word(given)) {
        error = at + ": '" + given + "' " + k_reserved_provider_reason;
        return false;
    }
    provider = provider_of_name(given);
    provider_id = provider == ANIRA_PROVIDER_CUSTOM ? given : std::string();
    return true;
}

// A set's backend: its "engine" and its "provider" (parse_engine_word, parse_provider_word),
// both required; never "cpu", the CPU path, which takes no options. `at` names the set in an
// error.
bool parse_set_backend(const nlohmann::json& node,
                       const std::string& at,
                       ProviderOptionSet& set,
                       std::string& error) {
    const auto engine = node.find("engine");
    if (engine == node.end()) {
        error = at + ".engine: a string is required";
        return false;
    }
    if (!parse_engine_word(*engine, at + ".engine", set.m_engine, set.m_engine_id, error)) {
        return false;
    }
    const auto provider = node.find("provider");
    if (provider == node.end() || !provider->is_string()) {
        error = at +
                ".provider: a string is required (a set names the provider its options "
                "are for)";
        return false;
    }
    if (!parse_provider_word(*provider,
                             at + ".provider",
                             set.m_provider,
                             set.m_provider_id,
                             error)) {
        return false;
    }
    if (set.m_provider == ANIRA_PROVIDER_CPU) {
        error = at + ".provider: the CPU path takes no options";
        return false;
    }
    return true;
}

// ---- the "job_variant" row (version 1) ---------------------------------------------------
// A job's own variant, consumed by anira_handler_submit (ticket.cpp, job_choice).

void job_variant_fix_header(JobVariantPayload& payload) {
    payload.m_hdr.header.struct_size = sizeof(anira_ext_job_variant);
    payload.m_hdr.header.version = 1;
    payload.m_hdr.header.kind = k_job_variant;
    payload.m_hdr.reserved = 0;
}

anira_status job_variant_check(const anira_ext_header* header, anira_error* err) {
    ANIRA_CAPI_REQUIRE(job_variant_of(*header).has_value(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "job_variant: struct_size %u ends before the variant",
                       static_cast<unsigned>(header->struct_size));
    return ANIRA_OK;
}

void* job_variant_clone(const anira_ext_header* header) {
    auto* payload = new JobVariantPayload();
    payload->m_hdr.variant = job_variant_of(*header).value_or(0U);
    job_variant_fix_header(*payload);
    return payload;
}

void job_variant_destroy(void* payload) {
    delete static_cast<JobVariantPayload*>(payload);
}

void* job_variant_from_json(std::string_view utf8, std::string& error) {
    const nlohmann::json object = nlohmann::json::parse(utf8, nullptr, false);
    if (object.is_discarded() || !object.is_object()) {
        error = "job_variant: not a JSON object";
        return nullptr;
    }
    for (const auto& [key, value] : object.items()) {
        if (key != "variant") {
            error = "job_variant." + key + R"(: unknown key; the kind has "variant")";
            return nullptr;
        }
    }
    const auto variant = object.find("variant");
    if (variant == object.end() || !variant->is_number_unsigned() ||
        variant->get<uint64_t>() >= ANIRA_VARIANT_ANY) {
        error =
            "job_variant.variant: a variant's index is required (an unsigned integer below "
            "4294967295)";
        return nullptr;
    }
    auto* payload = new JobVariantPayload();
    payload->m_hdr.variant = variant->get<uint32_t>();
    job_variant_fix_header(*payload);
    return payload;
}

std::string job_variant_to_json(const void* payload) {
    const auto* variant = static_cast<const JobVariantPayload*>(payload);
    return nlohmann::json{{"variant", variant->m_hdr.variant}}.dump();
}

// ---- the "job_backend" row (version 1) ---------------------------------------------------
// A job's own backend, consumed by anira_handler_submit (ticket.cpp, job_choice).

void* job_backend_clone(const anira_ext_header* header) {
    auto* payload = new JobBackendPayload();
    const anira_backend_id backend = job_backend_of(*header).value_or(anira_backend_id{});
    payload->m_hdr.backend.engine = backend.engine;
    payload->m_hdr.backend.provider = backend.provider;
    payload->m_engine_id = backend.engine_id != nullptr ? backend.engine_id : "";
    payload->m_provider_id = backend.provider_id != nullptr ? backend.provider_id : "";
    payload->fix_header();
    return payload;
}

anira_status job_backend_check(const anira_ext_header* header, anira_error* err) {
    ANIRA_CAPI_REQUIRE(job_backend_of(*header).has_value(),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "job_backend: the record ends before the backend's engine and provider "
                       "(struct_size %u), or the backend breaks the pair rule (an id exactly "
                       "beside its CUSTOM value)",
                       static_cast<unsigned>(header->struct_size));
    return ANIRA_OK;
}

void job_backend_destroy(void* payload) {
    delete static_cast<JobBackendPayload*>(payload);
}

void* job_backend_from_json(std::string_view utf8, std::string& error) {
    const nlohmann::json object = nlohmann::json::parse(utf8, nullptr, false);
    if (object.is_discarded() || !object.is_object()) {
        error = "job_backend: not a JSON object";
        return nullptr;
    }
    auto payload = std::make_unique<JobBackendPayload>();
    anira_engine engine = ANIRA_ENGINE_NONE;
    anira_provider provider = ANIRA_PROVIDER_NONE;
    for (const auto& [key, value] : object.items()) {
        if (key == "engine") {
            if (!parse_engine_word(value,
                                   "job_backend.engine",
                                   engine,
                                   payload->m_engine_id,
                                   error)) {
                return nullptr;
            }
        } else if (key == "provider") {
            if (!parse_provider_word(value,
                                     "job_backend.provider",
                                     provider,
                                     payload->m_provider_id,
                                     error)) {
                return nullptr;
            }
        } else {
            error = "job_backend." + key + R"(: unknown key; the kind has "engine" and "provider")";
            return nullptr;
        }
    }
    payload->m_hdr.backend.engine = static_cast<uint32_t>(engine);
    payload->m_hdr.backend.provider = static_cast<uint32_t>(provider);
    payload->fix_header();
    return payload.release();
}

std::string job_backend_to_json(const void* payload) {
    const auto* backend = static_cast<const JobBackendPayload*>(payload);
    nlohmann::ordered_json object = nlohmann::ordered_json::object();
    const auto engine = static_cast<anira_engine>(backend->m_hdr.backend.engine);
    const auto provider = static_cast<anira_provider>(backend->m_hdr.backend.provider);
    if (engine != ANIRA_ENGINE_NONE) {
        object["engine"] = engine_label(engine, backend->m_engine_id);
    }
    if (provider != ANIRA_PROVIDER_NONE) {
        object["provider"] = provider_label(provider, backend->m_provider_id);
    }
    return object.dump();
}

void* provider_options_from_json(std::string_view utf8, std::string& error) {
    const nlohmann::json object = nlohmann::json::parse(utf8, nullptr, false);
    if (object.is_discarded() || !object.is_object()) {
        error = "provider_options: not a JSON object";
        return nullptr;
    }
    const auto sets = object.find("sets");
    if (sets == object.end() || !sets->is_array()) {
        error = "provider_options.sets: an array is required";
        return nullptr;
    }
    auto payload = std::make_unique<ProviderOptionsPayload>();
    size_t index = 0;
    for (const nlohmann::json& node : *sets) {
        const std::string at = "provider_options.sets[" + std::to_string(index++) + "]";
        if (!node.is_object()) {
            error = at + ": not a JSON object";
            return nullptr;
        }
        ProviderOptionSet set;
        if (!parse_set_backend(node, at, set, error)) { return nullptr; }
        const auto options = node.find("options");
        if (options != node.end()) {
            if (!options->is_object()) {
                error = at + ".options: a JSON object of strings is required";
                return nullptr;
            }
            for (const auto& [key, value] : options->items()) {
                if (!value.is_string()) {
                    error = at;
                    error += ".options.";
                    error += key;
                    error += ": a string is required";
                    return nullptr;
                }
                set.m_options.emplace_back(key, value.get<std::string>());
            }
        }
        sort_options(set);
        payload->m_sets.push_back(std::move(set));
    }
    provider_options_fix_header(*payload);
    return payload.release();
}

std::string provider_options_to_json(const void* payload) {
    const auto* options = static_cast<const ProviderOptionsPayload*>(payload);
    // The keys in the order a reader expects: the pair, then the options in key order.
    nlohmann::ordered_json sets = nlohmann::ordered_json::array();
    for (const ProviderOptionSet& set : options->m_sets) {
        nlohmann::ordered_json pairs = nlohmann::ordered_json::object();
        for (const auto& [key, value] : set.m_options) { pairs[key] = value; }
        nlohmann::ordered_json object = nlohmann::ordered_json::object();
        object["engine"] =
            set.m_engine_id.empty() ? std::string(engine_word(set.m_engine)) : set.m_engine_id;
        object["provider"] = provider_label(set.m_provider, set.m_provider_id);
        object["options"] = pairs;
        sets.push_back(object);
    }
    nlohmann::ordered_json root = nlohmann::ordered_json::object();
    root["sets"] = sets;
    return root.dump();
}

const char* host_name(std::string_view host) {
    return host == "tensor_spec" ? "tensor" : host == "model" ? "model" : host.data();
}

}  // namespace

bool ProviderOptionSet::names(anira_engine engine,
                              std::string_view engine_id,
                              anira_provider provider,
                              std::string_view provider_id) const noexcept {
    const bool same_engine =
        m_engine_id.empty() ? (engine_id.empty() && m_engine == engine) : m_engine_id == engine_id;
    return same_engine && m_provider == provider && m_provider_id == provider_id;
}

void ProviderOptionsPayload::fix_header() {
    m_records.clear();
    m_keys.clear();
    m_values.clear();
    m_records.reserve(m_sets.size());
    m_keys.reserve(m_sets.size());
    m_values.reserve(m_sets.size());
    for (const ProviderOptionSet& set : m_sets) {
        std::vector<const char*> keys;
        std::vector<const char*> values;
        keys.reserve(set.m_options.size());
        values.reserve(set.m_options.size());
        for (const auto& [key, value] : set.m_options) {
            keys.push_back(key.c_str());
            values.push_back(value.c_str());
        }
        m_keys.push_back(std::move(keys));
        m_values.push_back(std::move(values));
        anira_provider_option_set record = ANIRA_PROVIDER_OPTION_SET_INIT;
        record.engine = static_cast<uint32_t>(set.m_engine);
        record.provider = static_cast<uint32_t>(set.m_provider);
        record.num_options = static_cast<uint32_t>(set.m_options.size());
        record.engine_id = set.m_engine_id.empty() ? nullptr : set.m_engine_id.c_str();
        record.provider_id = set.m_provider_id.empty() ? nullptr : set.m_provider_id.c_str();
        record.keys = m_keys.back().empty() ? nullptr : m_keys.back().data();
        record.values = m_values.back().empty() ? nullptr : m_values.back().data();
        m_records.push_back(record);
    }
    m_hdr.header.struct_size = sizeof(anira_ext_provider_options);
    m_hdr.header.version = 1;
    m_hdr.header.kind = k_provider_options;
    m_hdr.sets = m_records.empty() ? nullptr : m_records.data();
    m_hdr.num_sets = static_cast<uint32_t>(m_records.size());
    m_hdr.reserved = 0;
}

void JobBackendPayload::fix_header() noexcept {
    m_hdr.header.struct_size = sizeof(anira_ext_job_backend);
    m_hdr.header.version = 1;
    m_hdr.header.kind = k_job_backend;
    m_hdr.backend.struct_size = sizeof(anira_backend_id);
    m_hdr.backend.engine_id = m_engine_id.empty() ? nullptr : m_engine_id.c_str();
    m_hdr.backend.provider_id = m_provider_id.empty() ? nullptr : m_provider_id.c_str();
}

bool is_job_kind(const anira_ext_header& header, const char* kind) noexcept ANIRA_NONBLOCKING {
    return header.version == 1 && header.kind != nullptr && std::strcmp(header.kind, kind) == 0;
}

std::optional<uint32_t> job_variant_of(const anira_ext_header& header) noexcept ANIRA_NONBLOCKING {
    if (header.struct_size < offsetof(anira_ext_job_variant, variant) + sizeof(uint32_t)) {
        return std::nullopt;
    }
    // The record is the caller's (or a parsed payload's), at least as long as the header says.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the header heads its record
    return reinterpret_cast<const anira_ext_job_variant&>(header).variant;
}

std::optional<anira_backend_id> job_backend_of(const anira_ext_header& header) noexcept
    ANIRA_NONBLOCKING {
    const size_t backend_at = offsetof(anira_ext_job_backend, backend);
    if (header.struct_size < backend_at + k_backend_id_head) { return std::nullopt; }
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the header heads its record
    const anira_backend_id& backend =
        reinterpret_cast<const anira_ext_job_backend&>(header).backend;
    // What both the record's and the backend's own sizes cover, as a plan query's backend.
    return accepted_backend(backend,
                            std::min<size_t>(header.struct_size - backend_at, backend.struct_size));
}

const ProviderOptionSet* ProviderOptionsPayload::find(anira_engine engine,
                                                      std::string_view engine_id,
                                                      anira_provider provider,
                                                      std::string_view provider_id) const noexcept {
    for (const ProviderOptionSet& set : m_sets) {
        if (set.names(engine, engine_id, provider, provider_id)) { return &set; }
    }
    return nullptr;
}

const std::vector<ExtRow>& ext_rows() {
    static const std::vector<ExtRow> k_rows = {
        {.m_kind = "entry",
         .m_version = 1,
         .m_struct_size = sizeof(anira_ext_entry),
         .m_clone = entry_clone,
         .m_destroy = entry_destroy,
         .m_from_json = entry_from_json,
         .m_to_json = entry_to_json},
        {.m_kind = k_provider_options,
         .m_version = 1,
         .m_struct_size = sizeof(anira_ext_provider_options),
         .m_clone = provider_options_clone,
         .m_destroy = provider_options_destroy,
         .m_from_json = provider_options_from_json,
         .m_to_json = provider_options_to_json,
         .m_check = provider_options_check},
        {.m_kind = k_job_variant,
         .m_version = 1,
         .m_struct_size = sizeof(anira_ext_job_variant),
         .m_clone = job_variant_clone,
         .m_destroy = job_variant_destroy,
         .m_from_json = job_variant_from_json,
         .m_to_json = job_variant_to_json,
         .m_check = job_variant_check},
        {.m_kind = k_job_backend,
         .m_version = 1,
         .m_struct_size = sizeof(anira_ext_job_backend),
         .m_clone = job_backend_clone,
         .m_destroy = job_backend_destroy,
         .m_from_json = job_backend_from_json,
         .m_to_json = job_backend_to_json,
         .m_check = job_backend_check},
    };
    return k_rows;
}

const std::vector<ExtConsumer>& ext_consumers() {
    static const std::vector<ExtConsumer> k_consumers = {
#ifdef USE_ONNXRUNTIME
        {.m_name = "onnxruntime",
         .m_engine = ANIRA_ENGINE_ONNXRUNTIME,
         .m_consumed = {"context:provider_options"}},
#endif
#ifdef USE_EXECUTORCH
        {.m_name = "executorch",
         .m_engine = ANIRA_ENGINE_EXECUTORCH,
         .m_consumed = {"model:entry"}},
#endif
#ifdef USE_LIBTORCH
        {.m_name = "libtorch", .m_engine = ANIRA_ENGINE_LIBTORCH, .m_consumed = {"model:entry"}},
#endif
    };
    return k_consumers;
}

const std::vector<const char*>& ext_kinds() {
    static const std::vector<const char*> k_kinds = [] {
        std::vector<const char*> kinds;
        for (const ExtRow& row : ext_rows()) {
            bool seen = false;
            for (const char* kind : kinds) {
                if (std::strcmp(kind, row.m_kind) == 0) { seen = true; }
            }
            if (!seen) { kinds.push_back(row.m_kind); }
        }
        return kinds;
    }();
    return k_kinds;
}

namespace {

const ExtRow* find_row(std::string_view kind, uint32_t version, bool& kind_known) {
    kind_known = false;
    for (const ExtRow& row : ext_rows()) {
        if (kind == row.m_kind) {
            kind_known = true;
            if (row.m_version == version) { return &row; }
        }
    }
    return nullptr;
}

}  // namespace

// ---- ExtSlot -----------------------------------------------------------------------------

ExtSlot::ExtSlot(const ExtSlot& other)
    : m_kind(other.m_kind)
    , m_version(other.m_version)
    , m_row(other.m_row)
    , m_raw_json(other.m_raw_json)
    , m_raw_header(other.m_raw_header) {
    if (other.m_row != nullptr && other.m_payload != nullptr) {
        m_payload = other.m_row->m_clone(static_cast<const anira_ext_header*>(other.m_payload));
    }
}

ExtSlot& ExtSlot::operator=(const ExtSlot& other) {
    if (this != &other) {
        ExtSlot copy(other);
        *this = std::move(copy);
    }
    return *this;
}

ExtSlot::ExtSlot(ExtSlot&& other) noexcept
    : m_kind(std::move(other.m_kind))
    , m_version(other.m_version)
    , m_row(other.m_row)
    , m_payload(other.m_payload)
    , m_raw_json(std::move(other.m_raw_json))
    , m_raw_header(std::move(other.m_raw_header)) {
    other.m_payload = nullptr;
    other.m_row = nullptr;
}

ExtSlot& ExtSlot::operator=(ExtSlot&& other) noexcept {
    if (this != &other) {
        reset();
        m_kind = std::move(other.m_kind);
        m_version = other.m_version;
        m_row = other.m_row;
        m_payload = other.m_payload;
        m_raw_json = std::move(other.m_raw_json);
        m_raw_header = std::move(other.m_raw_header);
        other.m_payload = nullptr;
        other.m_row = nullptr;
    }
    return *this;
}

ExtSlot::~ExtSlot() {
    reset();
}

void ExtSlot::reset() noexcept {
    if (m_row != nullptr && m_payload != nullptr) { m_row->m_destroy(m_payload); }
    m_payload = nullptr;
    m_row = nullptr;
    m_raw_json.clear();
    m_raw_header.clear();
}

std::string ExtSlot::to_json() const {
    if (m_row != nullptr && m_payload != nullptr) { return m_row->m_to_json(m_payload); }
    return m_raw_json;
}

// ---- ExtBag ------------------------------------------------------------------------------

ExtSlot& ExtBag::slot_for(std::string_view kind) {
    for (ExtSlot& slot : m_slots) {
        if (slot.m_kind == kind) {
            slot.reset();
            return slot;
        }
    }
    m_slots.emplace_back();
    m_slots.back().m_kind = std::string(kind);
    return m_slots.back();
}

void ExtBag::erase(std::string_view kind) noexcept {
    std::erase_if(m_slots, [kind](const ExtSlot& slot) { return slot.m_kind == kind; });
}

const ExtSlot* ExtBag::find(std::string_view kind) const noexcept {
    for (const ExtSlot& slot : m_slots) {
        if (slot.m_kind == kind) { return &slot; }
    }
    return nullptr;
}

anira_status ExtBag::set(const anira_ext_header* header, anira_error* err) {
    ANIRA_CAPI_REQUIRE(header != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension: NULL header");
    ANIRA_CAPI_REQUIRE(header->struct_size >= sizeof(anira_ext_header),
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension: struct_size %u is smaller than the header (%u)",
                       static_cast<unsigned>(header->struct_size),
                       static_cast<unsigned>(sizeof(anira_ext_header)));
    ANIRA_CAPI_REQUIRE(header->kind != nullptr && header->kind[0] != '\0',
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension: NULL or empty kind");
    bool kind_known = false;
    const ExtRow* row = find_row(header->kind, header->version, kind_known);
    if (kind_known && row == nullptr) {
        fail(err,
             ANIRA_ERROR_EXTENSION_VERSION,
             nullptr,
             "extension '%s': version %u is not registered in this build",
             header->kind,
             static_cast<unsigned>(header->version));
        return ANIRA_ERROR_EXTENSION_VERSION;
    }
    if (row != nullptr && row->m_check != nullptr) {
        const anira_status checked = row->m_check(header, err);
        if (ANIRA_FAILED(checked)) { return checked; }
    }
    ExtSlot& slot = slot_for(header->kind);
    slot.m_version = header->version;
    if (row != nullptr) {
        slot.m_row = row;
        slot.m_payload = row->m_clone(header);
    } else {
        // Unknown kind: keep the header bytes so the walk can name it; nothing behind the
        // pointers it may hold is interpretable here.
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the header is a byte image
        // here
        const auto* bytes = reinterpret_cast<const unsigned char*>(header);
        slot.m_raw_header.assign(bytes, bytes + header->struct_size);
    }
    return ANIRA_OK;
}

anira_status ExtBag::set_json(const char* kind, std::string_view utf8, anira_error* err) {
    ANIRA_CAPI_REQUIRE(kind != nullptr && kind[0] != '\0',
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension: NULL or empty kind");
    ANIRA_CAPI_REQUIRE(utf8.data() != nullptr,
                       err,
                       ANIRA_ERROR_INVALID_ARGUMENT,
                       "extension '%s': NULL JSON text",
                       kind);
    const nlohmann::json object = nlohmann::json::parse(utf8, nullptr, false);
    if (object.is_discarded() || !object.is_object()) {
        fail(err, ANIRA_ERROR_JSON, nullptr, "extension '%s': not a JSON object", kind);
        return ANIRA_ERROR_JSON;
    }
    uint32_t version = 1;
    if (const auto it = object.find("version"); it != object.end()) {
        if (!it->is_number_unsigned()) {
            fail(err,
                 ANIRA_ERROR_JSON,
                 nullptr,
                 "extension '%s': \"version\" must be a positive integer",
                 kind);
            return ANIRA_ERROR_JSON;
        }
        version = it->get<uint32_t>();
    }
    bool kind_known = false;
    const ExtRow* row = find_row(kind, version, kind_known);
    if (kind_known && row == nullptr) {
        fail(err,
             ANIRA_ERROR_EXTENSION_VERSION,
             nullptr,
             "extension '%s': version %u is not registered in this build",
             kind,
             static_cast<unsigned>(version));
        return ANIRA_ERROR_EXTENSION_VERSION;
    }
    if (row != nullptr && row->m_from_json == nullptr) {
        fail(err,
             ANIRA_ERROR_JSON,
             nullptr,
             "extension '%s': a code-only kind has no JSON form",
             kind);
        return ANIRA_ERROR_JSON;
    }
    void* payload = nullptr;
    if (row != nullptr) {
        nlohmann::json body = object;
        body.erase("version");
        std::string error;
        payload = row->m_from_json(body.dump(), error);
        if (payload == nullptr) {
            fail(err, ANIRA_ERROR_JSON, nullptr, "extension '%s': %s", kind, error.c_str());
            return ANIRA_ERROR_JSON;
        }
    }
    ExtSlot& slot = slot_for(kind);
    slot.m_version = version;
    if (row != nullptr) {
        slot.m_row = row;
        slot.m_payload = payload;
    } else {
        slot.m_raw_json = std::string(utf8);
    }
    return ANIRA_OK;
}

// ---- the consumed-or-fail walk -----------------------------------------------------------

namespace {

// The validator's candidate rule (validate.h engine_is_candidate) for a consumer: NULL =
// every engine; ANIRA_ENGINE_CUSTOM with an engine_id keeps the custom engine of that name; a
// built-in engine keeps its rows. The provider is not read for a consumer: an engine reads its
// extensions on every provider.
bool candidate(anira_engine engine,
               const std::string& engine_id,
               const anira_backend_id* candidates,
               uint32_t num_candidates) {
    return engine_is_candidate(engine, engine_id, candidates, num_candidates);
}

const char* consumer_of(std::string_view host,
                        std::string_view kind,
                        anira_engine entry_engine,
                        const anira_backend_id* candidates,
                        uint32_t num_candidates) {
    const std::string wanted = std::string(host) + ":" + std::string(kind);
    for (const ExtConsumer& consumer : ext_consumers()) {
        if (consumer.m_engine != ANIRA_ENGINE_NONE) {
            if (!candidate(consumer.m_engine, "", candidates, num_candidates)) { continue; }
            // An adapter reads the entries of its own engine only.
            if (host == "model" && entry_engine != consumer.m_engine) { continue; }
        }
        for (const std::string& consumed : consumer.m_consumed) {
            if (consumed == wanted) { return consumer.m_name; }
        }
    }
    return nullptr;
}

// The consumers of a pipeline that read "<host>:<kind>", in the vector's order. Its processor
// (neither engine key) reads a slot wherever it sits: no candidate filter. A registered
// engine (m_engine_id) reads only while it is a candidate, and a "model" host only when the
// entry is its own (entry_engine_id): the rule of the build's adapters, keyed by the id.
std::vector<const char*> pipeline_consumers_of(std::string_view host,
                                               std::string_view kind,
                                               const std::string& entry_engine_id,
                                               const anira_backend_id* candidates,
                                               uint32_t num_candidates,
                                               const std::vector<ExtConsumer>* pipeline) {
    std::vector<const char*> names;
    if (pipeline == nullptr) { return names; }
    const std::string wanted = std::string(host) + ":" + std::string(kind);
    for (const ExtConsumer& consumer : *pipeline) {
        if (!consumer.m_engine_id.empty()) {
            if (!candidate(ANIRA_ENGINE_CUSTOM, consumer.m_engine_id, candidates, num_candidates)) {
                continue;
            }
            if (host == "model" && entry_engine_id != consumer.m_engine_id) { continue; }
        }
        if (std::ranges::find(consumer.m_consumed, wanted) != consumer.m_consumed.end()) {
            names.push_back(consumer.m_name);
        }
    }
    return names;
}

// Whether an adapter of this build reads "<host>:<kind>" for a built-in engine.
bool adapter_consumes(anira_engine engine, std::string_view wanted) {
    for (const ExtConsumer& consumer : ext_consumers()) {
        if (consumer.m_engine != engine) { continue; }
        if (std::ranges::find(consumer.m_consumed, wanted) != consumer.m_consumed.end()) {
            return true;
        }
    }
    return false;
}

// The "provider_options" kind is consumed set by set, since a set names the engine it is for:
// a set for a built-in engine needs an adapter of this build that reads the kind for THAT
// engine (the ONNX Runtime adapter's, in this pre-release), else it would ride into the
// plans' keys and be ignored; a set for a custom engine is the pipeline's question, answered
// at anira_handler_create (the engine's descriptor must list the kind). With at least one set
// the sets are the consumers: the generic rule of the kind is not asked. ANIRA_OK, or the
// refusal naming the set's backend.
anira_status check_provider_option_sets(const ExtBag& bag,
                                        std::string_view host,
                                        std::string_view kind,
                                        anira_error* err,
                                        bool& decided) {
    decided = false;
    const auto* payload = bag.payload<ProviderOptionsPayload>(kind);
    if (payload == nullptr || payload->m_sets.empty()) { return ANIRA_OK; }
    decided = true;
    const std::string wanted = std::string(host) + ":" + std::string(kind);
    for (const ProviderOptionSet& set : payload->m_sets) {
        if (!set.m_engine_id.empty()) { continue; }  // a custom engine's: the pipeline's question
        if (adapter_consumes(set.m_engine, wanted)) { continue; }
        const std::string backend =
            backend_label(set.m_engine, set.m_engine_id, set.m_provider, set.m_provider_id);
        fail(err,
             ANIRA_ERROR_EXTENSION_UNCONSUMED,
             nullptr,
             "extension '%s' on %s: the set for backend '%s' is not consumed: no adapter of this "
             "build reads provider options for engine '%s'",
             std::string(kind).c_str(),
             host_name(host),
             backend.c_str(),
             engine_word(set.m_engine));
        return ANIRA_ERROR_EXTENSION_UNCONSUMED;
    }
    return ANIRA_OK;
}

// One host's bag: every slot known and consumed, else the failure names it. With rows, each
// consumed slot is recorded as one plan row per consumer: anira's own adapter, then the
// pipeline's consumers.
anira_status check_bag(const ExtBag& bag,
                       std::string_view host,
                       const std::string& where,
                       anira_engine entry_engine,
                       const std::string& entry_engine_id,
                       const anira_backend_id* candidates,
                       uint32_t num_candidates,
                       anira_error* err,
                       std::vector<ExtPlanRow>* rows,
                       const std::vector<ExtConsumer>* pipeline) {
    for (const ExtSlot& slot : bag.slots()) {
        if (!slot.known()) {
            fail(err,
                 ANIRA_ERROR_EXTENSION_UNKNOWN,
                 nullptr,
                 "extension '%s' on %s %s is not known to this build",
                 slot.kind().c_str(),
                 host_name(host),
                 where.c_str());
            return ANIRA_ERROR_EXTENSION_UNKNOWN;
        }
        if (host == "context" && slot.kind() == k_provider_options) {
            bool decided = false;
            const anira_status sets =
                check_provider_option_sets(bag, host, slot.kind(), err, decided);
            if (ANIRA_FAILED(sets)) { return sets; }
            if (decided) { continue; }
        }
        const char* consumer =
            consumer_of(host, slot.kind(), entry_engine, candidates, num_candidates);
        const std::vector<const char*> pipeline_consumers = pipeline_consumers_of(host,
                                                                                  slot.kind(),
                                                                                  entry_engine_id,
                                                                                  candidates,
                                                                                  num_candidates,
                                                                                  pipeline);
        if (consumer == nullptr && pipeline_consumers.empty()) {
            fail(err,
                 ANIRA_ERROR_EXTENSION_UNCONSUMED,
                 nullptr,
                 "extension '%s' on %s %s is consumed by no engine or processor of this pipeline",
                 slot.kind().c_str(),
                 host_name(host),
                 where.c_str());
            return ANIRA_ERROR_EXTENSION_UNCONSUMED;
        }
        if (rows != nullptr) {
            std::string at = host_name(host);
            if (!where.empty()) { at += " " + where; }
            if (consumer != nullptr) {
                rows->push_back(
                    ExtPlanRow{.m_host = at, .m_kind = slot.kind(), .m_consumer = consumer});
            }
            for (const char* name : pipeline_consumers) {
                rows->push_back(
                    ExtPlanRow{.m_host = at, .m_kind = slot.kind(), .m_consumer = name});
            }
        }
    }
    return ANIRA_OK;
}

// The walk both public entries share: the specs, the candidate entries, the model config,
// then the context config and the contract when given.
anira_status walk_bags(const anira_model_config& model,
                       const anira_context_config* config,
                       const anira_contract* contract,
                       const anira_backend_id* candidates,
                       uint32_t num_candidates,
                       anira_error* err,
                       std::vector<ExtPlanRow>* rows,
                       const std::vector<ExtConsumer>* pipeline) {
    // A host that is no model entry has no engine: nothing is filtered by one there.
    const std::string no_engine_id;
    for (const anira_tensor_spec& spec : model.m_inputs) {
        const anira_status status = check_bag(spec.m_ext,
                                              "tensor_spec",
                                              "'" + spec.m_name + "'",
                                              ANIRA_ENGINE_NONE,
                                              no_engine_id,
                                              candidates,
                                              num_candidates,
                                              err,
                                              rows,
                                              pipeline);
        if (ANIRA_FAILED(status)) { return status; }
    }
    for (const anira_tensor_spec& spec : model.m_outputs) {
        const anira_status status = check_bag(spec.m_ext,
                                              "tensor_spec",
                                              "'" + spec.m_name + "'",
                                              ANIRA_ENGINE_NONE,
                                              no_engine_id,
                                              candidates,
                                              num_candidates,
                                              err,
                                              rows,
                                              pipeline);
        if (ANIRA_FAILED(status)) { return status; }
    }
    for (size_t i = 0; i < model.m_models.size(); ++i) {
        const ModelEntry& entry = model.m_models[i];
        if (!row_is_candidate(entry, candidates, num_candidates)) {
            continue;  // filtered out: no candidate runs the entry (its engine, or its pin)
        }
        const anira_status status = check_bag(entry.m_ext,
                                              "model",
                                              std::to_string(i),
                                              entry.m_engine,
                                              entry.m_engine_id,
                                              candidates,
                                              num_candidates,
                                              err,
                                              rows,
                                              pipeline);
        if (ANIRA_FAILED(status)) { return status; }
    }
    const anira_status status = check_bag(model.m_ext,
                                          "model_config",
                                          "",
                                          ANIRA_ENGINE_NONE,
                                          no_engine_id,
                                          candidates,
                                          num_candidates,
                                          err,
                                          rows,
                                          pipeline);
    if (ANIRA_FAILED(status)) { return status; }
    if (config != nullptr) {
        const anira_status context_status = check_bag(config->m_ext,
                                                      "context",
                                                      "",
                                                      ANIRA_ENGINE_NONE,
                                                      no_engine_id,
                                                      candidates,
                                                      num_candidates,
                                                      err,
                                                      rows,
                                                      pipeline);
        if (ANIRA_FAILED(context_status)) { return context_status; }
    }
    if (contract != nullptr) {
        const anira_status contract_status = check_bag(contract->m_ext,
                                                       "contract",
                                                       "",
                                                       ANIRA_ENGINE_NONE,
                                                       no_engine_id,
                                                       candidates,
                                                       num_candidates,
                                                       err,
                                                       rows,
                                                       pipeline);
        if (ANIRA_FAILED(contract_status)) { return contract_status; }
    }
    return ANIRA_OK;
}

}  // namespace

anira_status ext_check_consumed(const anira_model_config& model,
                                const anira_context_config* config,
                                const anira_contract* contract,
                                const anira_backend_id* candidates,
                                uint32_t num_candidates,
                                anira_error* err,
                                const std::vector<ExtConsumer>* pipeline) {
    return walk_bags(model, config, contract, candidates, num_candidates, err, nullptr, pipeline);
}

std::vector<ExtPlanRow> ext_consumed_rows(const anira_model_config& model,
                                          const anira_contract* contract,
                                          const anira_backend_id* candidates,
                                          uint32_t num_candidates,
                                          const std::vector<ExtConsumer>* pipeline) {
    std::vector<ExtPlanRow> rows;
    anira_error ignored = ANIRA_ERROR_INIT;
    static_cast<void>(
        walk_bags(model, nullptr, contract, candidates, num_candidates, &ignored, &rows, pipeline));
    return rows;
}

// ---- BytesCarrier (handles.h) ------------------------------------------------------------

BytesCarrier::BytesCarrier(const void* bytes,
                           size_t size,
                           anira_bytes_ownership ownership,
                           anira_bytes_release_fn release,
                           void* ctx)
    : m_size(size), m_ownership(ownership), m_release(release), m_ctx(ctx) {
    if (ownership == ANIRA_BYTES_COPY) {
        const auto* src = static_cast<const unsigned char*>(bytes);
        m_copy.assign(src, src + size);
        m_bytes = m_copy.data();
        m_release = nullptr;  // a copy owes the caller nothing
        m_ctx = nullptr;
    } else {
        m_bytes = bytes;
    }
}

BytesCarrier::~BytesCarrier() {
    if (m_release != nullptr) { m_release(m_bytes, m_ctx); }
}

uint64_t BytesCarrier::content_hash() const {
    std::call_once(m_hashed, [this] { m_hash = anira::content_hash(m_bytes, m_size); });
    return m_hash;
}

}  // namespace anira::capi
