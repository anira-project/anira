/**
 * @file anira.hpp
 * @brief The C++20 face of the anira 3 configuration ABI: RAII handles and builders over the
 * C entries of anira/abi/config.h, one C call per method, every failure an anira::Error.
 *
 * Header-only and not ABI-stable: it is compiled into the user's binary, so the promise it
 * carries is the C ABI's. Nothing here is exported from libanira, and libanira defines no
 * class of namespace anira that this header declares (the library's own scheduler thread is
 * anira::scheduler::InferenceThread, a private class). It includes no private or third-party
 * header (anira's C++ core lives under src/ and is not installed), and it can be included beside
 * <anira/anira.h>, the C umbrella.
 *
 * Scope at this pre-release: the configuration half (tensor specs, model, context and
 * contract configuration, job options) with their read-back (SpecView, the ModelConfig
 * getters, ContractHandle::hard() and ContractHandle::async()), the Context over the core, the
 * pipeline half of section 6 (Pipeline: add_inference, add_processor, add_engine; PlanReport), the
 * handler half of section 6 (InferenceHandler over anira/abi/handler.h: prepare returning the
 * PlanReport, the Hard entries and their _wait twins over Tensor, the Static pair, the latencies,
 * reset, rt_error, set_plan / get_plan, set_variant / set_backend, add_variant / remove_variant;
 * InferenceThread over anira/abi/thread.h; log_rt), the processors and the custom engines of
 * section 7 (Processor, Processor::Prepared, ProcessorContext and RingView over
 * anira/abi/processor.h; Engine, Engine::Loaded, Engine::Prepared, EngineLoadInfo and
 * EngineContext over anira/abi/engine.h, added through Pipeline::add_engine; InitInfo and
 * PrepareInfo, the records both share, over
 * anira/abi/lifecycle.h), the runtime tensor of section 1: Tensor and SyncToken, the C
 * structs of anira/abi/tensor.h with factories on them, and the jobs of an Async handler over
 * anira/abi/ticket.h: InferenceHandler::submit, Ticket, ended, wait_ended, for_each_ended,
 * job_counts and anira's own tensors (allocate_input, allocate_output, free_tensor).
 *
 * Deviations from the architecture document, section 6 (stated here and on the docs page):
 * anira::JsonConfigLoader is not declared (use ModelConfig::from_file,
 * ContextConfig::from_file, ContractHandle::from_file; anira::v2::JsonConfigLoader of
 * anira/compat/v2.hpp is the 2.x loader over them);
 * ModelConfig::take_legacy_contract returns std::optional<ContractHandle>: a handle without
 * host blocks, patched with hard_host_blocks, which hard() reads back into a Hard;
 * ContextConfig::log_sink takes the raw (anira_log_fn, void*) pair; ModelConfig::anchor takes
 * the tensor's canonical name;
 * ContractHandle, JobOptionsHandle and the upgraded() queries are additions; set_model_bytes
 * chains (the document's returns void); add_model_bytes and set_model_bytes carry the
 * (release, ctx) pair of the C entry and have custom-engine twins; JobOptions::on_end is the C
 * wake's (anira_job_end_fn, user data) pair, as Hard::miss_fn is the miss callback's, not a
 * std::function (it runs as real-time code on an inference thread); InferenceHandler::submit
 * returns the C status and writes the Ticket into its third parameter, ahead of the defaulted
 * options, deadline and user data, and the Ticket's accessors return the C status and fill an
 * out-parameter, as ProcessorContext's do; a contract file loads into a ContractHandle,
 * patched with hard_host_blocks and the other setters, which hard() reads back into a Hard
 * and async() into an Async;
 * Tensor has data(DType) beside data_f32, and from_host_planar / plane<T> for planar host
 * memory (typed by the element, which the document does not have); from_metal, from_iosurface,
 * from_ahardwarebuffer and from_d3d12 are not declared and there is no anira_all.hpp (the draft
 * factories have no C++ spelling while unmeasured: call anira_tensor_init_metal(&tensor, ...)
 * on a Tensor); Processor is the registration and Processor::Prepared what its prepare returns per
 * handler, the C lifecycle's prepared pointer as a class on which the phases and reset run and
 * which anira deletes at unprepare; Processor::init takes an InitInfo and Processor::prepare a
 * PrepareInfo, the C records as views, whose handler is the anira_handler* (a processor of a
 * handler created through C has no InferenceHandler object); a Processor states the phases
 * it fills in phases(), because the C descriptor tells a filled phase from a NULL one, and its
 * real-time promise per phase in realtime_phases() (anira_processor_desc::realtime_phases);
 * ProcessorContext has input_tensor / output_tensor filling a Tensor, the C accessors, in place
 * of model_input / model_output references, every accessor returning the C status and filling an
 * out-parameter (asking for what a slot does not have in a phase is the processor's bug, and is
 * recorded), and entry() for the chunk's entry; the RingView calls take a std::span; the document's
 * custom stage is the Processor, which takes no domains and has no single-callable form (a
 * processor works at the host end of every slot and never crosses a domain), and a Pipeline holds
 * at most one; the Pipeline has one member per C entry (add_inference, add_processor, add_engine)
 * in place of the document's stage objects; a custom engine is anira::Engine, added to the pipeline
 * under its id and shaped like Processor with one level more, with Engine::Loaded what its load
 * returns per loaded model (EngineLoadInfo the record), Engine::Prepared what the Loaded's
 * prepare returns per handler (PrepareInfo the record, the processor's) and EngineContext the
 * per-call context, and the enum alias of anira_engine is EngineKind, so that the class may
 * carry the name; InferenceHandler's Hard entries take Tensor descriptors only, as the C entries
 * do (the document's float*** spelling is not declared: a float host builds its planar tensors
 * once with Tensor::from_host_planar), the forms return the C status (the multi forms write one
 * delivered count per output slot), the latency vector is get_latencies(), the C entry's name,
 * the 2.x survivors (the static thread count, a member drain_log) are the free functions
 * num_realtime_threads(), num_normal_threads() and drain_log(), and set_variant / set_backend take
 * the variant's index and a PlanQuery::Backend and return the C status: each moves one axis of the
 * selection and keeps the other, where set_plan sets both by a plan's index of the PlanReport.
 * add_variant and remove_variant, which change the variants of a handler while its stream plays,
 * throw like prepare (add_variant returns the new variant's index).
 *
 * Requirements: C++20 with exceptions; std::filesystem, which on Apple platforms means a
 * deployment target of macOS 10.15 / iOS 13 or later.
 *
 * Every entry is [main-thread] and may allocate, except the Tensor factories and accessors,
 * which are the [thread-safe] [callback-safe] real-time field fills and reads of
 * anira/abi/tensor.h (noexcept; only Tensor::from_dlpack is [main-thread] and throws), the
 * Ticket's accessors, cancel and InferenceHandler::ended and job_counts, which are [thread-safe]
 * and nonblocking as their C entries (all but job_counts [callback-safe] too), the waits
 * ([any-thread, blocking]),
 * SyncToken::reset / dup, which are [thread-safe, !audio-thread], and everything a phase
 * callback of a Processor reaches: RingView and ProcessorContext are [callback-safe] and
 * nonblocking (noexcept, no allocation; a status or a count is returned, never thrown), and
 * EngineContext, what an Engine's process reaches on an inference thread, is noexcept field reads.
 * The ABI is checked once per process on the first handle created (anira_check_abi against
 * ANIRA_ABI_VERSION); a Tensor, a RingView, a ProcessorContext and an EngineContext are no handles
 * and check nothing.
 */
#ifndef ANIRA_HPP
#define ANIRA_HPP

#if !defined(__cplusplus) || \
    (__cplusplus < 202002L && !(defined(_MSVC_LANG) && _MSVC_LANG >= 202002L))
#error "anira.hpp requires C++20; the C headers under anira/abi/ are C11"
#endif

#if !defined(__cpp_exceptions) && !defined(_CPPUNWIND)
#error \
    "anira.hpp throws anira::Error; build with exceptions (ANIRA_CXX_NO_EXCEPTIONS is not available yet)"
#endif

#if defined(ANIRA_CXX_NO_EXCEPTIONS)
#error "ANIRA_CXX_NO_EXCEPTIONS (the Result<T> mode) is not available in this pre-release"
#endif
#if defined(ANIRA_CXX_MANUAL_INIT) || defined(ANIRA_NO_PROTOTYPES)
#error \
    "ANIRA_CXX_MANUAL_INIT and ANIRA_NO_PROTOTYPES do not exist: anira links its entry points (no anira_get_proc_address)"
#endif

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>  // IWYU pragma: keep - the umbrella of the C headers
#include <anira/abi/handler.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/abi/ticket.h>
#include <anira/abi/version.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <ios>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <ratio>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace anira {

// ---- aliases -------------------------------------------------------------------------------

using DType = anira_dtype;
/// The engines of anira_engine (ANIRA_ENGINE_CUSTOM with an id for a registered one, the pair
/// rule); the class of a custom engine is anira::Engine.
using EngineKind = anira_engine;
using Provider = anira_provider;
using Domain = anira_domain;
using SyncKind = anira_sync_kind;
using Role = anira_role;
using AxisTag = anira_axis_tag;
using BackendId = anira_backend_id;

// NOLINTBEGIN(readability-identifier-naming) the aggregates spell the pair's two halves
/// An engine as the pair names it (the pair rule of anira_engine): the value, and the custom
/// engine's id beside ANIRA_ENGINE_CUSTOM, empty for every other value. What every engine getter
/// returns; the view is owned by what it was read from (the config, the record of a call).
struct EngineRef {
    EngineKind kind = ANIRA_ENGINE_NONE;
    std::string_view id;
};

/// A provider as the pair names it (the pair rule of anira_provider): the value, and the custom
/// provider's name beside ANIRA_PROVIDER_CUSTOM, empty for every other value. What every
/// provider getter returns; the view is owned by what it was read from.
struct ProviderRef {
    Provider kind = ANIRA_PROVIDER_NONE;
    std::string_view id;
};
// NOLINTEND(readability-identifier-naming)

namespace detail {

/// ANIRA_FAILED / ANIRA_SUCCEEDED without the C macros (no C-style cast in the wrapper).
constexpr bool failed(anira_status status) noexcept {
    return static_cast<int32_t>(status) < 0;
}
constexpr bool succeeded(anira_status status) noexcept {
    return !failed(status);
}

/// A pair read through a status getter with two out-parameters: the value and its id, the
/// default EngineRef / ProviderRef when the getter refuses.
template <class Read>
EngineRef engine_ref(Read read) noexcept {
    anira_engine engine = ANIRA_ENGINE_NONE;
    const char* id = nullptr;
    if (failed(read(&engine, &id))) { return EngineRef{}; }
    return EngineRef{.kind = engine,
                     .id = id != nullptr ? std::string_view(id) : std::string_view()};
}
template <class Read>
ProviderRef provider_ref(Read read) noexcept {
    anira_provider provider = ANIRA_PROVIDER_NONE;
    const char* id = nullptr;
    if (failed(read(&provider, &id))) { return ProviderRef{}; }
    return ProviderRef{.kind = provider,
                       .id = id != nullptr ? std::string_view(id) : std::string_view()};
}
/// ANIRA_ABI_VERSION, spelled with static_casts.
inline constexpr uint32_t k_abi_version =
    (static_cast<uint32_t>(ANIRA_ABI_MAJOR) << 16U) | static_cast<uint32_t>(ANIRA_ABI_MINOR);
/// A string_view as C text: an empty view has a null data(), the C entries want a pointer.
inline const char* text_of(std::string_view text) noexcept {
    return text.data() != nullptr ? text.data() : "";
}

}  // namespace detail

// ---- errors --------------------------------------------------------------------------------

// NOLINTBEGIN(readability-identifier-naming) public fields spell the document's names

/**
 * @brief A failed C entry: the status and the message anira wrote into its anira_error, or
 * the entry's name when the entry carries no error record.
 */
struct Error : std::runtime_error {
    anira_status status;

    explicit Error(const anira_error& err)
        : std::runtime_error(err.message[0] != '\0' ? std::string(err.message)
                                                    : std::string(anira_status_string(
                                                          static_cast<anira_status>(err.status))))
        , status(static_cast<anira_status>(err.status)) {}

    Error(anira_status status_value, std::string_view entry_name)
        : std::runtime_error(std::string(entry_name) + ": " + anira_status_string(status_value))
        , status(status_value) {}

    /// The status a C entry returned and the message it wrote (or the status's text).
    Error(anira_status status_value, const anira_error& err)
        : std::runtime_error(err.message[0] != '\0'
                                 ? std::string(err.message)
                                 : std::string(anira_status_string(status_value)))
        , status(status_value) {}
};

/**
 * @brief The value-or-error return the exception-free mode will use
 * (ANIRA_CXX_NO_EXCEPTIONS, a later pre-release); declared now so that signatures can name it.
 */
template <class T>
struct Result {
    T value{};
    anira_error error{};  // status ANIRA_OK, empty message: what ANIRA_ERROR_INIT spells

    bool ok() const noexcept { return detail::succeeded(static_cast<anira_status>(error.status)); }
};

// ---- extensions (section 1b) ---------------------------------------------------------------

namespace ext {

/// The "entry" kind: the entry point of a LibTorch or ExecuTorch file.
struct Entry {
    std::string name;
};

/// The "provider_options" kind, on the context config: the options an engine's runtime takes
/// for a provider, one set per backend, as string pairs in the runtime's own vocabulary
/// (ONNX Runtime's execution provider option keys; an Engine's own words). Each set is checked
/// against its backend: the engine must consume the kind (the ONNX Runtime adapter, which reads
/// the set at load into the execution provider's options; an Engine whose consumed_kinds()
/// lists "context:provider_options", which reads it through EngineLoadInfo::option_keys()),
/// else the set is refused as unconsumed naming the backend, and the provider must be one the
/// engine serves here, else ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create; a set for a
/// backend no plan runs on is not an error. The options are part of the loaded model.
struct ProviderOptions {
    struct Set {
        EngineKind engine = ANIRA_ENGINE_NONE;  ///< ANIRA_ENGINE_CUSTOM with engine_id for a
                                                ///< custom engine
        std::string engine_id;
        Provider provider = ANIRA_PROVIDER_NONE;  ///< ANIRA_PROVIDER_CUSTOM with provider_id
        std::string provider_id;
        std::vector<std::pair<std::string, std::string>> options;
    };
    std::vector<Set> sets;
};

}  // namespace ext

// NOLINTEND(readability-identifier-naming)

namespace detail {

/**
 * @brief Maps an extension value type onto its C record. A specialisation provides
 * `using Native = anira_ext_<kind>;` and `static Native mint(const Ext&)`, where the record's
 * first member is its anira_ext_header. The minted record must outlive the C call it feeds;
 * set_ext copies, so a temporary suffices there. A kind that is read back
 * (ModelConfig::model_ext<Ext>(index)) also provides `static constexpr const char* k_kind`,
 * the kind's id, and `static Ext read(const anira_ext_header*)`, the value copied out of the typed
 * record a getter hands out (read within its struct_size; no pointer into it is kept).
 */
template <class Ext>
struct ExtTraits;

template <>
struct ExtTraits<ext::Entry> {
    using Native = anira_ext_entry;
    static constexpr const char* k_kind = "entry";

    static Native mint(const ext::Entry& entry) {
        Native native = ANIRA_EXT_ENTRY_INIT;
        native.name = entry.name.c_str();
        return native;
    }
    static ext::Entry read(const anira_ext_header* header) {
        Native native = ANIRA_EXT_ENTRY_INIT;
        std::memcpy(&native, header, std::min<std::size_t>(header->struct_size, sizeof(Native)));
        return ext::Entry{.name = native.name != nullptr ? native.name : ""};
    }
};

/// The C record of ext::ProviderOptions with the storage its pointers reach into: the sets,
/// their key and value arrays and copies of every string, so that the minted record stands on
/// its own for as long as it lives (the set call copies it; a job options handle keeps it).
struct ProviderOptionsNative : anira_ext_provider_options {
    std::vector<anira_provider_option_set> m_sets;
    std::vector<std::vector<const char*>> m_keys;
    std::vector<std::vector<const char*>> m_values;
    std::vector<std::string> m_strings;  ///< every string, at a stable address (reserved once)
};

template <>
struct ExtTraits<ext::ProviderOptions> {
    using Native = ProviderOptionsNative;

    static Native mint(const ext::ProviderOptions& value) {
        Native native;
        static_cast<anira_ext_provider_options&>(native) = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
        std::size_t strings = 0;
        for (const ext::ProviderOptions::Set& set : value.sets) {
            strings += 2 + 2 * set.options.size();
        }
        native.m_strings.reserve(strings);  // never grown afterwards: the pointers stay put
        const auto keep = [&native](const std::string& text) -> const char* {
            if (text.empty()) { return nullptr; }
            native.m_strings.push_back(text);
            return native.m_strings.back().c_str();
        };
        native.m_sets.reserve(value.sets.size());
        native.m_keys.reserve(value.sets.size());
        native.m_values.reserve(value.sets.size());
        for (const ext::ProviderOptions::Set& set : value.sets) {
            std::vector<const char*> keys;
            std::vector<const char*> values;
            for (const auto& [key, option] : set.options) {
                keys.push_back(keep(key));
                values.push_back(keep(option));
            }
            native.m_keys.push_back(std::move(keys));
            native.m_values.push_back(std::move(values));
            anira_provider_option_set record = ANIRA_PROVIDER_OPTION_SET_INIT;
            record.engine = static_cast<uint32_t>(set.engine);
            record.provider = static_cast<uint32_t>(set.provider);
            record.num_options = static_cast<uint32_t>(set.options.size());
            record.engine_id = keep(set.engine_id);
            record.provider_id = keep(set.provider_id);
            record.keys = native.m_keys.back().empty() ? nullptr : native.m_keys.back().data();
            record.values =
                native.m_values.back().empty() ? nullptr : native.m_values.back().data();
            native.m_sets.push_back(record);
        }
        native.sets = native.m_sets.empty() ? nullptr : native.m_sets.data();
        native.num_sets = static_cast<uint32_t>(native.m_sets.size());
        return native;
    }
};

/// Runs anira_check_abi once per process, on the first handle created.
inline void abi_check_once() {
    static const anira_status k_status = anira_check_abi(k_abi_version);
    if (failed(k_status)) { throw Error(k_status, "anira_check_abi"); }
}

/// Throws for a failed status of an entry that carries an anira_error.
inline void check(anira_status status, const anira_error& err) {
    if (failed(status)) { throw Error(status, err); }
}

/// Throws for a failed status of an entry without an anira_error.
inline void check(anira_status status, const char* entry) {
    if (failed(status)) { throw Error(status, entry); }
}

/// The path as UTF-8, which is what every C entry taking a path expects.
inline std::string utf8(const std::filesystem::path& path) {
    const auto text = path.u8string();  // std::u8string, or std::string under -fno-char8_t
    return {text.begin(), text.end()};
}

/// Reads a whole file as text; ANIRA_ERROR_NO_SUCH_FILE when it is not a readable file.
inline std::string read_text(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        throw Error(ANIRA_ERROR_NO_SUCH_FILE, utf8(path));
    }
    try {
        std::ifstream file(path, std::ios::binary);
        if (!file) { throw Error(ANIRA_ERROR_NO_SUCH_FILE, utf8(path)); }
        return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    } catch (const std::ios_base::failure& failure) {
        throw Error(ANIRA_ERROR_NO_SUCH_FILE, utf8(path) + ": " + failure.what());
    }
}

/// The two-call protocol of the to_json writers: size with a NULL buffer, then fill.
template <class Writer>
std::string write_json(const char* entry, Writer&& writer) {
    std::size_t len = 0;
    const anira_status sized = writer(nullptr, 0, &len);
    if (failed(sized) && sized != ANIRA_ERROR_BUFFER_TOO_SMALL) { throw Error(sized, entry); }
    std::string text(len + 1, '\0');
    check(writer(text.data(), text.size(), &len), entry);
    text.resize(len);
    return text;
}

/// An extension value kept beside its C record, so that pointers the record holds into
/// the value (ext::Entry::name) stay valid as long as the record does.
template <class Ext>
struct KeptExt {
    Ext m_value;
    typename ExtTraits<Ext>::Native m_native;

    explicit KeptExt(Ext kept)
        : m_value(std::move(kept)), m_native(ExtTraits<Ext>::mint(m_value)) {}
    KeptExt(const KeptExt&) = delete;
    KeptExt& operator=(const KeptExt&) = delete;
    KeptExt(KeptExt&&) = delete;
    KeptExt& operator=(KeptExt&&) = delete;
    ~KeptExt() = default;
};

}  // namespace detail

// ---- runtime tensors (section 1) -----------------------------------------------------------

namespace detail {

/// The rank the C factories take for a shape; a span longer than ANIRA_MAX_RANK maps onto a
/// rank they refuse, so no size is ever truncated into a legal one.
constexpr uint32_t rank_of(std::span<const int64_t> shape) noexcept {
    constexpr std::size_t k_max_rank = ANIRA_MAX_RANK;
    return static_cast<uint32_t>(shape.size() > k_max_rank ? k_max_rank + 1 : shape.size());
}

/// The plane count the C factory takes; a span too long for uint32_t maps onto a count no
/// shape[0] of a real tensor equals, so the factory refuses it.
constexpr uint32_t plane_count_of(std::size_t planes) noexcept {
    constexpr std::size_t k_max_count = 0xffffffffU;
    return static_cast<uint32_t>(planes > k_max_count ? k_max_count : planes);
}

/// The anira_dtype of a C++ element type, one lane: what the typed spellings
/// (Tensor::from_host_planar, Tensor::plane) derive the dtype from. A closed list: the
/// fixed-width integers, float, double and bool; const is ignored.
template <class T>
constexpr DType dtype_of() noexcept {
    using Element = std::remove_cv_t<T>;
    if constexpr (std::is_same_v<Element, float>) {
        return ANIRA_DTYPE_F32;
    } else if constexpr (std::is_same_v<Element, double>) {
        return ANIRA_DTYPE_F64;
    } else if constexpr (std::is_same_v<Element, bool>) {
        static_assert(sizeof(bool) == 1, "ANIRA_DTYPE_BOOL8 is one byte");
        return ANIRA_DTYPE_BOOL8;
    } else if constexpr (std::is_same_v<Element, int8_t> || std::is_same_v<Element, int16_t> ||
                         std::is_same_v<Element, int32_t> || std::is_same_v<Element, int64_t>) {
        return ANIRA_MAKE_DTYPE(ANIRA_DTYPE_INT, sizeof(Element) * 8, 1);
    } else if constexpr (std::is_same_v<Element, uint8_t> || std::is_same_v<Element, uint16_t> ||
                         std::is_same_v<Element, uint32_t> || std::is_same_v<Element, uint64_t>) {
        return ANIRA_MAKE_DTYPE(ANIRA_DTYPE_UINT, sizeof(Element) * 8, 1);
    } else {
        static_assert(sizeof(Element) == 0,
                      "no anira_dtype for this element type: use the fixed-width integers, "
                      "float, double or bool, or the untyped C entries");
        return 0;
    }
}

}  // namespace detail

/**
 * @brief anira_sync_token with its two calls on it: the same 24-byte C struct, no member added,
 * so a SyncToken* is an anira_sync_token*.
 *
 * Not an RAII type: the token travels inside a trivially copyable anira_tensor and every
 * hand-off is a transfer, so reset() is explicit. Both calls are [thread-safe, !audio-thread]:
 * close and dup are system calls.
 */
struct SyncToken : anira_sync_token {
    /// Closes the fd of an owning kind and zeroes the token (anira_sync_token_reset).
    void reset() noexcept { anira_sync_token_reset(this); }

    /// A duplicate that outlives its source (anira_sync_token_dup): dup() for the two owning fd
    /// kinds, a plain copy otherwise. Throws anira::Error when the fd cannot be duplicated.
    SyncToken dup() const {
        SyncToken out{};
        detail::check(anira_sync_token_dup(this, &out), "anira_sync_token_dup");
        return out;
    }
};

/**
 * @brief anira_tensor with names and factories on it: the C struct itself (216 bytes, trivially
 * copyable, no member added), so a Tensor* is an anira_tensor*.
 *
 * The from_* factories are the anira_tensor_init_* field fills over a std::span shape:
 * [thread-safe] [callback-safe], real-time, noexcept. They refuse like the C entries: dtype 0,
 * more than ANIRA_MAX_RANK extents or a negative extent give the all-zero record (dtype 0).
 * Only from_dlpack can fail with a message and throws. The factories of the draft platform
 * arms (anira/abi/draft/tensor_platform.h) have no C++ spelling while they are unmeasured:
 * call anira_tensor_init_metal(&tensor, ...) and its siblings on a Tensor.
 */
struct Tensor : anira_tensor {
    /// anira_tensor_init_host: pageable host memory, borrowed.
    static Tensor from_host(void* data,
                            DType element_dtype,
                            std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_host(&tensor,
                               data,
                               element_dtype,
                               detail::rank_of(extents),
                               extents.data());
        return tensor;
    }

    /// anira_tensor_init_pinned: page-locked host memory, borrowed.
    static Tensor from_pinned(void* data,
                              DType element_dtype,
                              std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_pinned(&tensor,
                                 data,
                                 element_dtype,
                                 detail::rank_of(extents),
                                 extents.data());
        return tensor;
    }

    /// anira_tensor_init_host_planar: planar host memory, one pointer per plane of axis 0 (the
    /// channel pointers of an audio host), borrowed like the memory. The element type names the
    /// dtype and is spelled at the call, Tensor::from_host_planar<float>(channels, shape); the
    /// span's size must equal shape[0], else the all-zero record comes back, as in C. A const
    /// element type sets ANIRA_TENSOR_READ_ONLY. Only an entry that says so accepts a planar
    /// tensor.
    template <class T>
    static Tensor from_host_planar(std::span<T* const> planes,
                                   std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        // The one cast of the typed spelling: T* const* to the const void* the C entry takes.
        anira_tensor_init_host_planar(&tensor,
                                      static_cast<const void*>(planes.data()),
                                      detail::plane_count_of(planes.size()),
                                      detail::dtype_of<T>(),
                                      detail::rank_of(extents),
                                      extents.data());
        if constexpr (std::is_const_v<T>) {
            if (tensor.dtype != 0) {
                tensor.flags |= static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY);
            }
        }
        return tensor;
    }

    /// anira_tensor_init_cuda: a device pointer; event is a cudaEvent_t or nullptr (visible).
    static Tensor from_cuda(void* ptr,
                            int32_t device,
                            void* event,
                            DType element_dtype,
                            std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_cuda(&tensor,
                               ptr,
                               device,
                               event,
                               element_dtype,
                               detail::rank_of(extents),
                               extents.data());
        return tensor;
    }

    /// anira_tensor_init_gl_buffer: a GL buffer object; glsync is a GLsync or nullptr (visible).
    static Tensor from_gl_buffer(uint32_t id,
                                 uint32_t target,
                                 void* glsync,
                                 DType element_dtype,
                                 std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_gl_buffer(&tensor,
                                    id,
                                    target,
                                    glsync,
                                    element_dtype,
                                    detail::rank_of(extents),
                                    extents.data());
        return tensor;
    }

    /// anira_tensor_init_vulkan: VkBuffer, VkDeviceMemory and offset at their wire width; a
    /// timeline semaphore of 0 means visible.
    static Tensor from_vulkan(uint64_t buffer,
                              uint64_t memory,
                              uint64_t offset,
                              uint64_t timeline,
                              uint64_t value,
                              DType element_dtype,
                              std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_vulkan(&tensor,
                                 buffer,
                                 memory,
                                 offset,
                                 timeline,
                                 value,
                                 element_dtype,
                                 detail::rank_of(extents),
                                 extents.data());
        return tensor;
    }

    /// anira_tensor_init_opaque_fd: exported opaque memory; no fence.
    static Tensor from_opaque_fd(int32_t fd,
                                 uint64_t size,
                                 DType element_dtype,
                                 std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_opaque_fd(&tensor,
                                    fd,
                                    size,
                                    element_dtype,
                                    detail::rank_of(extents),
                                    extents.data());
        return tensor;
    }

    /// anira_tensor_init_wgpu_buffer: the fence is copied into acquire and that copy is the
    /// hand-off (the caller does not reset its source); nullptr means visible.
    static Tensor from_wgpu_buffer(void* buffer,
                                   uint64_t offset,
                                   const SyncToken* fence,
                                   DType element_dtype,
                                   std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_wgpu_buffer(&tensor,
                                      buffer,
                                      offset,
                                      fence,
                                      element_dtype,
                                      detail::rank_of(extents),
                                      extents.data());
        return tensor;
    }

    /// anira_tensor_init_dmabuf: exported buffer memory; a sync_fd of 0 or more is owned by the
    /// tensor's acquire token from here on, a negative one means visible.
    static Tensor from_dmabuf(int32_t fd,
                              uint64_t size,
                              uint64_t offset,
                              int32_t sync_fd,
                              DType element_dtype,
                              std::span<const int64_t> extents) noexcept {
        Tensor tensor{};
        anira_tensor_init_dmabuf(&tensor,
                                 fd,
                                 size,
                                 offset,
                                 sync_fd,
                                 element_dtype,
                                 detail::rank_of(extents),
                                 extents.data());
        return tensor;
    }

    /// anira_tensor_init_dlpack over a DLManagedTensorVersioned* of DLPack major 1 ([main-thread]).
    /// On success the managed tensor belongs to the record and release calls its deleter once;
    /// on failure this throws anira::Error and the caller keeps the managed tensor.
    static Tensor from_dlpack(void* dl_managed_tensor_versioned) {
        Tensor tensor{};
        anira_error err{};
        detail::check(anira_tensor_init_dlpack(&tensor, dl_managed_tensor_versioned, &err), err);
        return tensor;
    }

    /// anira_tensor_data_f32: the first element of a one-block host float32 tensor, nullptr
    /// otherwise (a device tensor, another dtype, a planar tensor).
    float* data_f32() const noexcept { return anira_tensor_data_f32(this); }

    /// anira_tensor_data: the first element of a host tensor whose dtype equals the argument,
    /// nullptr otherwise; never converts.
    void* data(DType element_dtype) const noexcept {
        return anira_tensor_data(this, element_dtype);
    }

    /// anira_tensor_plane: the first element of one plane of a planar host tensor whose dtype is
    /// T's, nullptr otherwise (a one-block tensor, a plane out of range, another dtype).
    template <class T>
    T* plane(uint32_t index) const noexcept {
        return static_cast<T*>(anira_tensor_plane(this, index, detail::dtype_of<T>()));
    }

    /// anira_tensor_num_elements: the product of the extents, 1 at rank 0, 0 for the all-zero
    /// record of a refused factory.
    std::size_t num_elements() const noexcept { return anira_tensor_num_elements(this); }

    /// anira_tensor_extent: one extent, 0 for an axis at or above ndim.
    std::size_t extent(uint32_t axis) const noexcept { return anira_tensor_extent(this, axis); }
};

static_assert(sizeof(SyncToken) == sizeof(anira_sync_token) &&
              std::is_trivially_copyable_v<SyncToken> && std::is_standard_layout_v<SyncToken>);
static_assert(sizeof(Tensor) == sizeof(anira_tensor) && std::is_trivially_copyable_v<Tensor> &&
              std::is_standard_layout_v<Tensor>);

// ---- tensor spec (section 2) ---------------------------------------------------------------

/**
 * @brief A read-only view of a tensor spec over the anira_tensor_spec getters: what
 * ModelConfig::input_spec / output_spec hand out (the config's own copy, valid until the config
 * is mutated, moved or destroyed) and what TensorSpec::view() answers over a spec being built.
 * Every read is noexcept; an axis at or beyond ndim() reads {ANIRA_AXIS_ANY, 0}, an extent no
 * set axis has (the rule of Tensor::extent). Trivially copyable.
 */
class SpecView {
public:
    // NOLINTBEGIN(readability-identifier-naming) the aggregates spell the setters' parameters
    struct Axis {
        AxisTag tag = ANIRA_AXIS_ANY;
        int64_t extent = 0;  ///< ANIRA_DYNAMIC or ANIRA_DATA_DEPENDENT where it was set so
    };
    struct Window {
        int64_t min = 0;
        int64_t max = 0;  ///< ANIRA_UNBOUNDED where it was set so
        int64_t overlap = 0;
    };
    struct TimeRatio {
        int64_t num = 0;  ///< (0, 0) = derive
        int64_t den = 0;
    };
    // NOLINTEND(readability-identifier-naming)

    explicit SpecView(const anira_tensor_spec* spec) noexcept : m_spec(spec) {}

    /// The canonical name, owned by the spec.
    std::string_view name() const noexcept {
        const char* text = anira_tensor_spec_name(m_spec);
        return text != nullptr ? std::string_view(text) : std::string_view();
    }
    DType dtype() const noexcept { return anira_tensor_spec_dtype(m_spec); }
    Role role() const noexcept { return anira_tensor_spec_role(m_spec); }
    /// One more than the highest axis set; a hole below it reads {ANIRA_AXIS_ANY, 0}.
    uint32_t ndim() const noexcept { return anira_tensor_spec_ndim(m_spec); }
    Axis axis(uint32_t i) const noexcept {
        Axis out;
        if (anira_tensor_spec_axis(m_spec, i, &out.tag, &out.extent) != ANIRA_OK) { return {}; }
        return out;
    }
    /// 0, 0, 0 until TensorSpec::window ran; never the window a validation derives for a spec
    /// without one, Streamed or Buffer (PlanReport::slots carries the window in use).
    Window window() const noexcept {
        Window out;
        if (anira_tensor_spec_window(m_spec, &out.min, &out.max, &out.overlap) != ANIRA_OK) {
            return {};
        }
        return out;
    }
    /// The window quantum as set (TensorSpec::window_quantum); 0, none, until then.
    int64_t window_quantum() const noexcept { return anira_tensor_spec_window_quantum(m_spec); }
    TimeRatio time_ratio() const noexcept {
        TimeRatio out;
        if (anira_tensor_spec_time_ratio(m_spec, &out.num, &out.den) != ANIRA_OK) { return {}; }
        return out;
    }
    /// The model's internal latency along the Time axis.
    int64_t latency() const noexcept { return anira_tensor_spec_latency(m_spec); }
    /// A State input's source, the canonical name of its State output; empty without one.
    std::string_view state_source() const noexcept {
        const char* text = anira_tensor_spec_state_source(m_spec);
        return text != nullptr ? std::string_view(text) : std::string_view();
    }
    const anira_tensor_spec* native() const noexcept { return m_spec; }

private:
    const anira_tensor_spec* m_spec = nullptr;
};

/**
 * @brief One input or output of the model: your canonical name, the data type, the role, the
 * tagged axes in the model's memory order, and, for a Streamed tensor or a Buffer tensor with a
 * Time axis, the window one inference accepts, its quantum and the overlap. Move-only; copied
 * into a ModelConfig by input()/output().
 */
class TensorSpec {
public:
    /// = anira_tensor_spec_create. @throws Error when the C entry refuses the arguments.
    TensorSpec(std::string_view name, DType dtype, Role role) {
        detail::abi_check_once();
        anira_error err{};
        detail::check(
            anira_tensor_spec_create(std::string(name).c_str(), dtype, role, &m_spec, &err),
            err);
    }
    ~TensorSpec() { anira_tensor_spec_destroy(m_spec); }
    TensorSpec(const TensorSpec&) = delete;
    TensorSpec& operator=(const TensorSpec&) = delete;
    TensorSpec(TensorSpec&& other) noexcept : m_spec(std::exchange(other.m_spec, nullptr)) {}
    TensorSpec& operator=(TensorSpec&& other) noexcept {
        if (this != &other) {
            anira_tensor_spec_destroy(m_spec);
            m_spec = std::exchange(other.m_spec, nullptr);
        }
        return *this;
    }

    /// Axis i (model memory order) with its tag and extent: ANIRA_DYNAMIC on the Time axis of a
    /// Streamed or Buffer spec (set by the job), ANIRA_DATA_DEPENDENT on one axis of a Buffer
    /// output (decided by the model). @throws Error{ANIRA_ERROR_INVALID_ARGUMENT}
    TensorSpec& axis(uint32_t i, AxisTag tag, int64_t extent) {
        detail::check(anira_tensor_spec_set_axis(m_spec, i, tag, extent),
                      "anira_tensor_spec_set_axis");
        return *this;
    }
    /// Streamed, or Buffer with a Time axis: the Time extents one inference accepts, and the
    /// overlap kept (a Buffer's is 0). Beyond window_max a Streamed job is cut into windows, a
    /// Buffer job refused. Optional: without it the window is derived at validation (the fixed
    /// Time extent, or [1, ANIRA_UNBOUNDED] on a dynamic Time axis); an overlap needs a window.
    /// A flexible window on a Streamed tensor's dynamic Time axis (ANIRA_ERROR_CONFIG on a fixed
    /// Time extent) promises that the model runs any legal length per
    /// call: its plans need an engine with ANIRA_ENGINE_FLAG_DYNAMIC_TIME (prepare drops or
    /// refuses the others), and each call runs the largest legal windows its elements allow (they
    /// accumulate until the smallest, a large block runs as several, each at its own length); a
    /// model of one length declares a fixed window (window_min == window_max).
    TensorSpec& window(int64_t window_min, int64_t window_max, int64_t overlap) {
        detail::check(anira_tensor_spec_set_window(m_spec, window_min, window_max, overlap),
                      "anira_tensor_spec_set_window");
        return *this;
    }
    /// Streamed, or Buffer with a Time axis: the legal windows are the multiples of `quantum`
    /// inside the window, its ends need not be (anira_tensor_spec_set_window_quantum); 0, the
    /// default, declares none, and 1 means the same. A window without a multiple, and a quantum
    /// above 1 on a tensor without a window, are ANIRA_ERROR_CONFIG when the model is validated;
    /// so are windows whose quanta and time ratios leave no anchor hop. @throws
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT} for a negative quantum.
    TensorSpec& window_quantum(int64_t quantum) {
        detail::check(anira_tensor_spec_set_window_quantum(m_spec, quantum),
                      "anira_tensor_spec_set_window_quantum");
        return *this;
    }
    /// Time advance against the anchor: num elements per den anchor elements.
    TensorSpec& time_ratio(int64_t num, int64_t den) {
        detail::check(anira_tensor_spec_set_time_ratio(m_spec, num, den),
                      "anira_tensor_spec_set_time_ratio");
        return *this;
    }
    /// Outputs only: the model's internal delay along the Time axis.
    TensorSpec& latency(int64_t latency_elements) {
        detail::check(anira_tensor_spec_set_latency(m_spec, latency_elements),
                      "anira_tensor_spec_set_latency");
        return *this;
    }
    /// State inputs only (role ANIRA_ROLE_STATE): the canonical name of the state output this
    /// input is fed from on the next inference (anira_tensor_spec_set_state_source). Both
    /// halves of the pair carry the role, the pairing is stated here, once; the name is
    /// resolved when the model is validated. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for
    /// an empty name or a spec of another role.
    TensorSpec& state_source(std::string_view output_canonical) {
        detail::check(
            anira_tensor_spec_set_state_source(m_spec, std::string(output_canonical).c_str()),
            "anira_tensor_spec_set_state_source");
        return *this;
    }
    /// An extension record (section 1b); copied.
    template <class Ext>
    TensorSpec& ext(const Ext& value) {
        const auto native = detail::ExtTraits<Ext>::mint(value);
        anira_error err{};
        detail::check(anira_tensor_spec_set_ext(m_spec, &native.header, &err), err);
        return *this;
    }
    /// The JSON twin of ext(): a kind and its JSON text.
    TensorSpec& ext_json(std::string_view kind, std::string_view utf8) {
        anira_error err{};
        detail::check(anira_tensor_spec_set_ext_json(m_spec,
                                                     std::string(kind).c_str(),
                                                     detail::text_of(utf8),
                                                     utf8.size(),
                                                     &err),
                      err);
        return *this;
    }

    /// What the spec holds so far, through the one read path of SpecView; valid while this
    /// object lives.
    SpecView view() const noexcept { return SpecView(m_spec); }

    const anira_tensor_spec* native() const noexcept { return m_spec; }
    anira_tensor_spec* native() noexcept { return m_spec; }

private:
    anira_tensor_spec* m_spec = nullptr;
};

// ---- contracts (section 3) -----------------------------------------------------------------

// NOLINTBEGIN(readability-identifier-naming) the aggregates spell the document's field names

/**
 * @brief The inference budget of a Hard contract: measured by default, as the C contract's
 * (`Hard{.host_block_min = 512, .host_block_max = 512, .host_rate = 48000}` prepares with the
 * budget the warm-up pass measures), explicit from a duration (`.budget = 5ms`), as the web
 * package's budgetMs. A std::chrono duration converts to an explicit budget
 * (ANIRA_BUDGET_EXPLICIT with that figure, anira_contract_hard_set_budget); a default-constructed
 * Budget, Budget::measured(), is the budget the warm-up pass measures at prepare
 * (ANIRA_BUDGET_MEASURED). The warm-up pass also measures the inference time; a measured budget
 * is the maximum of its last four inferences; under an explicit budget the timings are only
 * reported. An explicit budget gives a reproducible latency, a measured one a latency that
 * depends on the machine.
 */
class Budget {
public:
    /// The measured budget, the C contract's default (Budget::measured()).
    Budget() noexcept : m_kind(ANIRA_BUDGET_MEASURED), m_value{} {}
    /// An explicit budget of `value` per inference.
    template <class Rep, class Period>
    // NOLINTNEXTLINE(google-explicit-constructor) a duration is a budget: `.budget = 5ms`
    Budget(std::chrono::duration<Rep, Period> value) noexcept
        : m_kind(ANIRA_BUDGET_EXPLICIT)
        , m_value(std::chrono::duration_cast<std::chrono::nanoseconds>(value)) {}
    /// The budget the warm-up pass measures at prepare: the slowest plan's figure (where the calls
    /// vary in length, an estimate at or above every plan's at each window).
    static Budget measured() noexcept {
        return {ANIRA_BUDGET_MEASURED, std::chrono::nanoseconds{}};
    }
    anira_budget_kind kind() const noexcept { return m_kind; }
    /// The explicit figure; 0 for a measured budget.
    std::chrono::nanoseconds value() const noexcept { return m_value; }
    bool operator==(const Budget& other) const noexcept = default;

private:
    Budget(anira_budget_kind kind_value, std::chrono::nanoseconds value) noexcept
        : m_kind(kind_value), m_value(value) {}

    anira_budget_kind m_kind;
    std::chrono::nanoseconds m_value;
};

/// A handler's scheduling class and its value (anira_contract_set_scheduling, the contract file's
/// "scheduling"): the order in which the inference threads take the chunks of the handlers of the
/// process, never an OS priority (the threads' OS priority is ContextConfig's thread policy).
/// ANIRA_SCHEDULING_REALTIME with a priority from 1 to 99 (the higher first; within one priority
/// the chunk whose deadline comes first), ANIRA_SCHEDULING_NORMAL with a nice value from -20 to 19
/// (an Async contract's only: a Hard contract refuses it, Error{ANIRA_ERROR_CONFIG}; on the normal
/// threads, a weighted fair share of their time by nice as the kernel weighs it), or
/// ANIRA_SCHEDULING_AUTO with 0, the default, which prepare resolves (a Hard handler: REALTIME 80;
/// InferenceHandler::get_scheduling answers the pair).
struct Scheduling {
    anira_scheduling policy = ANIRA_SCHEDULING_AUTO;
    int32_t value = 0;
    bool operator==(const Scheduling& other) const noexcept = default;
};

/// The real-time stream: host blocks, budget, warmup, miss policy, driver ratio.
struct Hard {
    /// The host blocks: the smallest and largest block the host passes per call, in elements of
    /// the model's anchor tensor (ModelConfig::anchor), both 0 (unset) or both finite and > 0,
    /// a fractional block included (0.25: one element every fourth call; the rules of
    /// anira_contract_create_hard). An integer converts: `.host_block_max = 512`. The contract
    /// file's keys of the same names. What the host must provide carries the host_ prefix.
    double host_block_min = 0;
    double host_block_max = 0;
    /// The quantum of the range, in elements of the anchor tensor
    /// (anira_contract_hard_set_host_block_quantum, the contract file's "host_block_quantum"):
    /// the range's blocks are its two ends and every multiple of host_block_quantum between them,
    /// and the worker latency, the inline load and verdict, hybrid's figures and auto's time rule
    /// count exactly those. The ends need not be multiples (a quantum of 64 over 32 to 64 is the
    /// blocks 32 and 64). For a range of fractional blocks: audio blocks of 1 to 512 samples over
    /// a control-rate anchor at 1/2048 of the audio rate are `.host_block_min = 1 / 2048.0,
    /// .host_block_max = 512 / 2048.0, .host_block_quantum = 1 / 2048.0`. 0, the default,
    /// declares none: one anchor element, or host_block_min where that is smaller (prepare logs a
    /// Warning then; a host with finer blocks declares them). A fixed block ignores it.
    double host_block_quantum = 0;
    /// The anchor's elements per second the host runs at: the sample rate for an audio anchor,
    /// sample_rate / 2048.0 for a control-rate one. The contract file's "host_rate".
    double host_rate = 0;
    /// The per-inference budget: measured by the warm-up pass by default, explicit from a
    /// duration (`.budget = 5ms`).
    Budget budget;
    anira_warmup_mode warmup = ANIRA_WARMUP_UNTIL_STABLE;
    uint32_t warmup_iterations = 0;  ///< Fixed only
    anira_miss_policy on_miss = ANIRA_MISS_BYPASS;
    /// ANIRA_MISS_CALLBACK only: the backup function that fills a missed block, and the pointer
    /// it is handed. A raw function pointer, called on the driver thread; it and what
    /// miss_user_data points at must outlive the prepared handler. Under clang the function
    /// must be declared ANIRA_NONBLOCKING.
    anira_miss_fn miss_fn = nullptr;
    void* miss_user_data = nullptr;
    /// Where the handler's inferences run (anira_contract_hard_set_execution, the contract
    /// file's "execution"): ANIRA_EXECUTION_WORKER on the inference threads;
    /// ANIRA_EXECUTION_INLINE on the driver thread, inside the process or pop call that completes
    /// the hop, on an executor of the handler's own, without the latency's queue term;
    /// ANIRA_EXECUTION_HYBRID as inline, a call of several inferences (several hops, or where the
    /// calls vary in length several windows) sharing them with the inference threads, its latency
    /// sized as a worker's (natively only; never chosen by auto);
    /// ANIRA_EXECUTION_AUTO, the default, inline where every plan's engine and every filled
    /// inference hook promise real-time safety and every plan's inline load is below the driver
    /// ratio, worker otherwise. The handler's for every plan, read at prepare
    /// (InferenceHandler::get_execution).
    anira_execution execution = ANIRA_EXECUTION_AUTO;
    /// The share of each host block's period the driver thread may spend on inference, running
    /// it or waiting for it (anira_contract_hard_set_driver_ratio, the contract file's
    /// "driver_ratio"): ANIRA_DRIVER_RATIO_AUTO, the default, resolved when the handler is
    /// prepared (0 under worker execution, 0.5 under inline execution;
    /// InferenceHandler::get_driver_ratio answers it), or a share from 0 to 1. Under worker
    /// execution above 0 the process and pop entries wait for a requested Streamed block (over a
    /// range whose calls collect what they submit, for the inferences in flight too) up to that
    /// share of the call's own block's period (a call that does not carry the anchored slot: of
    /// the block the last one that did moved), and the latency is sized for that wait;
    /// under inline execution a plan is comfortable while its inferences take less than that
    /// share of a block's period. The 2.x blocking_ratio.
    double driver_ratio = ANIRA_DRIVER_RATIO_AUTO;
    /// How the driver thread waits for a result (anira_contract_hard_set_driver_wait, the
    /// contract file's "driver_wait"): under a driver_ratio above 0, in the _wait entries, the
    /// non-real-time mode and the warm-up passes of prepare and add_variant (on the thread that
    /// calls them). ANIRA_WAIT_BLOCKING the backoff schedule's immediate and paused looks at the
    /// inference's completion word (no sleep), then asleep on its semaphore (a completion ends
    /// it at once; a timed wait ends as late as the kernel's timer allows on Linux, Android and
    /// Apple platforms, and on Windows on the system timer's tick past its deadline; the usage
    /// guide lists the limits), and
    /// ANIRA_WAIT_SPIN_BACKOFF polling with the backoff, never past the deadline.
    /// std::nullopt, the default, leaves the platform's default: BLOCKING natively,
    /// SPIN_BACKOFF on WebAssembly, where a BLOCKING that is set resolves to SPIN_BACKOFF at
    /// prepare with an Info record. The inference threads' wait for work is their thread group's
    /// idle wait (ContextConfig::realtime_idle_wait). ContractHandle::hard() reads the stored
    /// strategy back.
    std::optional<anira_wait_strategy> driver_wait{};
    /// The ring dtype per Streamed tensor by canonical name (anira_contract_hard_set_ring_dtype;
    /// the spec's dtype for every tensor not named): the element type of the host's samples, set
    /// only where it differs from the model's and a converting processor goes with it.
    std::map<std::string, DType> ring_dtypes{};
    /// The declared stream latency per Streamed output by canonical name, in samples of that
    /// output (anira_contract_hard_set_latency): it replaces the computed figure and primes the
    /// receive ring; every output not named keeps the computed one.
    std::map<std::string, uint32_t> latencies{};
    /// The state of a variant switch (anira_contract_hard_set_variant_state, the contract file's
    /// "variant_state"): what the model's state is when set_plan moves the stream to a plan of
    /// another variant of the inference stage. ANIRA_VARIANT_STATE_FRESH, the default: the new
    /// variant starts from its initial state (the declared State pairs at zeros, its engine
    /// reset, ahead of the first inference formed on it). ANIRA_VARIANT_STATE_KEEP: it continues
    /// from the state the stream holds. A plan switch inside one variant always keeps the state.
    anira_variant_state variant_state = ANIRA_VARIANT_STATE_FRESH;
    /// The worst edge class a plan may take for any slot (anira_contract_set_edge_cost, the
    /// contract file's "edge_cost"): prepare drops a plan above it. A class of the cost scale is
    /// a limit: ANIRA_EDGE_DEDICATED_TRANSFER admits every known edge,
    /// ANIRA_EDGE_UNIFIED_TRANSFER crossings between the CPU and a device within unified memory
    /// only (no bus), ANIRA_EDGE_COPY no crossing between domains, ANIRA_EDGE_ZERO_COPY no copy at
    /// all, and every limit refuses an ANIRA_EDGE_UNKNOWN edge. std::nullopt, the default, is no
    /// limit: every edge, an unknown one included (the C value ANIRA_EDGE_UNKNOWN).
    std::optional<anira_edge_class> edge_cost{};
    /// The handler's scheduling class and value (anira_contract_set_scheduling, the contract
    /// file's "scheduling"; see Scheduling): AUTO, the default, which prepare resolves to
    /// ANIRA_SCHEDULING_REALTIME at priority 80, or REALTIME with a priority from 1 to 99, so that
    /// two Hard handlers may differ (a main effect at 80, a meter at 60). A Hard handler is always
    /// REALTIME: ANIRA_SCHEDULING_NORMAL is Error{ANIRA_ERROR_CONFIG}.
    Scheduling scheduling{};
};

/// Jobs without a real-time deadline: the offline posture. A handler prepares under an Async
/// contract and takes jobs (InferenceHandler::submit, a Ticket each); ContractHandle::async()
/// reads one back.
struct Async {
    /// The per-job deadline, the clock starting at submit (anira_contract_async_set_deadline,
    /// the contract file's "deadline_ms"); std::nullopt, the default, is none. At most
    /// 9223372036854 ms (about 292 years), a little below std::chrono::nanoseconds::max(): a
    /// longer one makes the ContractHandle throw Error{ANIRA_ERROR_INVALID_ARGUMENT}. A deadline
    /// also warms the handler's fixed-shape plans up at prepare (each plan row then reports one
    /// window's figure and its verdict against this deadline; the prepare never fails for
    /// slowness).
    std::optional<std::chrono::nanoseconds> deadline;
    /// What a job past its deadline does (the contract file's "on_late"), under either scheduling
    /// class: ANIRA_LATE_FINISH, the default, runs it to its end, which judges it DONE or LATE;
    /// ANIRA_LATE_DROP cancels it at its first chunk boundary past the deadline (CANCELLED with
    /// ANIRA_ERROR_DEADLINE; a job whose last window ends past it is LATE), and at admission: a
    /// job whose plan has a figure (the warm-up's under a contract deadline) is cancelled before
    /// its first window when now + figure * ceil(windows / parallel) lies past its deadline.
    anira_late_policy on_late = ANIRA_LATE_FINISH;
    /// The most inferences of the handler that run at once (anira_contract_async_set_policy, the
    /// contract file's "parallel"): 0, the default, is auto, the instance count of the load the
    /// handler runs on; a stateful handler runs one at a time. On the threads that serve REALTIME
    /// work the Hard reserve bounds every Async handler's inferences together as well: those
    /// threads minus the parallel inferences of the prepared Hard handlers that use them, at
    /// least one (a Warning when that leaves none).
    uint32_t parallel = 0;
    /// The most tickets the handler holds open, from submit to close
    /// (anira_contract_async_set_policy, the contract file's "max_tickets"): 0, the default, is
    /// auto, parallel + 1 under a deadline and 64 without.
    uint32_t max_tickets = 0;
    /// The host's limit on one inference of a job, in Time-axis elements of the model's anchor
    /// tensor (anira_contract_async_set_window_max, the contract file's "window_max"), from 1 to
    /// 2^53 - 1 (the bound every read-back, TypeScript's included, holds exactly): a Streamed
    /// job is cut into windows of at most min(the spec's window_max, this), a Buffer job above it
    /// refused. std::nullopt, the default, is no limit (the C value ANIRA_UNBOUNDED, which as a
    /// value is refused like 0 and like a value past the bound:
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT}).
    std::optional<int64_t> window_max{};
    /// The host's block maximum (anira_contract_async_set_host_block_max, the contract file's
    /// "host_block_max"): the longest continued job (ANIRA_JOB_STREAM_CONTINUE) the host feeds
    /// its stream with, in Time-axis elements of the model's anchor tensor, from 1 to 2^53 - 1.
    /// The stream's ring holds it beside 2 * parallel + 2 of the anchor's largest hops; a
    /// continued job holds up to 2 * parallel + 1 hops and this. std::nullopt, the default,
    /// declares none (the C value 0; a value not above 0 is refused:
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT}). Prepare refuses one where the handler has no ring
    /// (no Streamed input anchor, an unbounded effective window, the edge cost
    /// ANIRA_EDGE_ZERO_COPY).
    std::optional<int64_t> host_block_max{};
    /// The worst edge class a plan may take for any slot, as Hard::edge_cost (std::nullopt: no
    /// limit).
    std::optional<anira_edge_class> edge_cost{};
    /// The handler's scheduling class and value (see Scheduling): AUTO, the default, which
    /// prepare resolves to ANIRA_SCHEDULING_REALTIME at priority 50 under a deadline and to
    /// ANIRA_SCHEDULING_NORMAL at nice 0 without one; or a class with its value.
    Scheduling scheduling{};
};

using Contract = std::variant<Hard, Async>;

/// The frame-invariant half of an Async job's options (section 6), minted into an
/// anira_job_options by JobOptionsHandle.
struct JobOptions {
    std::vector<int64_t> head_trim;
    /// anira_job_options_set_tail_flush; std::nullopt (the default) leaves it to the job's
    /// stream: a NEW job flushes, a CONTINUE job does not (the stream's last asks for it).
    std::optional<bool> tail_flush{};
    /// What a job whose extent is no legal window does (anira_job_options_set_pad):
    /// ANIRA_PAD_REJECT, the default, refuses it at submit; ANIRA_PAD_ZEROS pads it with zeros.
    anira_pad_policy pad = ANIRA_PAD_REJECT;
    /// Where the job's declared state starts (anira_job_options_set_stream): ANIRA_JOB_STREAM_NEW,
    /// the default, from zeros (a stateful model's State pairs, its engine's own state, the
    /// processor's reset); ANIRA_JOB_STREAM_CONTINUE with the state the handler's stream's
    /// previous job left, a stateful model's jobs starting one at a time in submit order. A
    /// CONTINUE job of a model whose Streamed anchor is an input carries the Streamed history too:
    /// its Streamed inputs are copied into the stream's ring at submit, its windows span jobs.
    anira_job_stream stream = ANIRA_JOB_STREAM_NEW;
    /// The wake of every job's end (anira_job_options_set_on_end): called once per job, behind
    /// its end, on the inference thread that ended it, with the handler, the ticket, the status
    /// and on_end_user_data. Real-time code (declare the function ANIRA_NONBLOCKING): the
    /// callback-safe entries alone, a control entry of the handler and the waits are refused from
    /// inside it. A job a prepare, a destroy or a removal of its variant (remove_variant) cancels
    /// with no window in flight (queued, or a Streamed job between two of its windows) gets no
    /// wake; one with a window in flight gets it behind the last of them, before that call
    /// returns. nullptr, the default, is none; a function on WebAssembly
    /// makes the JobOptionsHandle throw Error{ANIRA_ERROR_NOT_SUPPORTED}. The function and what
    /// on_end_user_data points to stay valid until the handler's next prepare or its destroy
    /// returns.
    anira_job_end_fn on_end = nullptr;
    void* on_end_user_data = nullptr;
};

// NOLINTEND(readability-identifier-naming)

namespace detail {

template <class Duration>
double milliseconds_of(const Duration& value) {
    return std::chrono::duration<double, std::milli>(value).count();
}

/// The inverse of milliseconds_of for a figure a contract stores as double milliseconds (a
/// budget, a deadline): rounded to the nanosecond, since a duration_cast truncates whenever the
/// product of the double and 1e6 falls just below the integer.
inline std::chrono::nanoseconds nanoseconds_of(double milliseconds) {
    return std::chrono::round<std::chrono::nanoseconds>(
        std::chrono::duration<double, std::milli>(milliseconds));
}

/// A contract's edge cost as the aggregates hold it: std::nullopt for no limit
/// (ANIRA_EDGE_UNKNOWN).
inline std::optional<anira_edge_class> edge_cost_of(const anira_contract* contract) noexcept {
    const anira_edge_class limit = anira_contract_edge_cost(contract);
    return limit == ANIRA_EDGE_UNKNOWN ? std::nullopt : std::optional<anira_edge_class>(limit);
}

/// An Async window_max as anira_contract_async_set_window_max takes it: ANIRA_UNBOUNDED for
/// std::nullopt, the limit otherwise, and 0, which the setter refuses, for a limit not above 0:
/// no limit has one spelling, std::nullopt, so ANIRA_UNBOUNDED (-1) as a value is refused too.
inline int64_t window_max_of(std::optional<int64_t> window_max) noexcept {
    if (!window_max.has_value()) { return ANIRA_UNBOUNDED; }
    return *window_max > 0 ? *window_max : 0;
}

/// An Async host_block_max as anira_contract_async_set_host_block_max takes it: 0 for
/// std::nullopt, the maximum otherwise, and -1, which the setter refuses, for one not above 0: no
/// maximum has one spelling, std::nullopt.
inline int64_t host_block_max_of(std::optional<int64_t> host_block_max) noexcept {
    if (!host_block_max.has_value()) { return 0; }
    return *host_block_max > 0 ? *host_block_max : -1;
}

/// A Hard aggregate as a handle; the handle is destroyed before a throw.
inline anira_contract* mint(const Hard& hard) {
    anira_error err{};
    anira_contract* contract = nullptr;
    check(anira_contract_create_hard(hard.host_block_min,
                                     hard.host_block_max,
                                     hard.host_rate,
                                     &contract,
                                     &err),
          err);
    try {
        check(anira_contract_hard_set_host_block_quantum(contract, hard.host_block_quantum),
              "anira_contract_hard_set_host_block_quantum");
        check(anira_contract_hard_set_budget(contract,
                                             hard.budget.kind(),
                                             milliseconds_of(hard.budget.value())),
              "anira_contract_hard_set_budget");
        check(anira_contract_hard_set_warmup(contract, hard.warmup, hard.warmup_iterations),
              "anira_contract_hard_set_warmup");
        check(anira_contract_hard_set_on_miss(contract, hard.on_miss),
              "anira_contract_hard_set_on_miss");
        check(anira_contract_hard_set_miss_fn(contract, hard.miss_fn, hard.miss_user_data),
              "anira_contract_hard_set_miss_fn");
        check(anira_contract_hard_set_execution(contract, hard.execution),
              "anira_contract_hard_set_execution");
        check(anira_contract_hard_set_driver_ratio(contract, hard.driver_ratio),
              "anira_contract_hard_set_driver_ratio");
        // Unset keeps the platform's default, which the header does not name: no setter call.
        if (hard.driver_wait) {
            check(anira_contract_hard_set_driver_wait(contract, *hard.driver_wait),
                  "anira_contract_hard_set_driver_wait");
        }
        for (const auto& [name, dtype] : hard.ring_dtypes) {
            check(anira_contract_hard_set_ring_dtype(contract, name.c_str(), dtype),
                  "anira_contract_hard_set_ring_dtype");
        }
        for (const auto& [name, samples] : hard.latencies) {
            check(anira_contract_hard_set_latency(contract, name.c_str(), samples),
                  "anira_contract_hard_set_latency");
        }
        check(anira_contract_hard_set_variant_state(contract, hard.variant_state),
              "anira_contract_hard_set_variant_state");
        check(anira_contract_set_edge_cost(contract, hard.edge_cost.value_or(ANIRA_EDGE_UNKNOWN)),
              "anira_contract_set_edge_cost");
        check(
            anira_contract_set_scheduling(contract, hard.scheduling.policy, hard.scheduling.value),
            "anira_contract_set_scheduling");
    } catch (...) {
        anira_contract_destroy(contract);
        throw;
    }
    return contract;
}

/// An Async aggregate as a handle.
inline anira_contract* mint(const Async& async) {
    anira_error err{};
    anira_contract* contract = nullptr;
    check(anira_contract_create_async(&contract, &err), err);
    try {
        check(anira_contract_async_set_deadline(
                  contract,
                  async.deadline.has_value() ? milliseconds_of(*async.deadline) : -1.0),
              "anira_contract_async_set_deadline");
        check(anira_contract_async_set_policy(contract,
                                              async.on_late,
                                              async.parallel,
                                              async.max_tickets),
              "anira_contract_async_set_policy");
        check(anira_contract_async_set_window_max(contract, window_max_of(async.window_max)),
              "anira_contract_async_set_window_max");
        check(anira_contract_async_set_host_block_max(contract,
                                                      host_block_max_of(async.host_block_max)),
              "anira_contract_async_set_host_block_max");
        check(anira_contract_set_edge_cost(contract, async.edge_cost.value_or(ANIRA_EDGE_UNKNOWN)),
              "anira_contract_set_edge_cost");
        check(anira_contract_set_scheduling(contract,
                                            async.scheduling.policy,
                                            async.scheduling.value),
              "anira_contract_set_scheduling");
    } catch (...) {
        anira_contract_destroy(contract);
        throw;
    }
    return contract;
}

inline anira_contract* mint(const Contract& contract) {
    return std::visit([](const auto& value) { return mint(value); }, contract);
}

}  // namespace detail

/**
 * @brief An anira_contract with its lifetime: minted from a Hard or Async aggregate, loaded
 * from a contract file, or adopted from a C entry (take_legacy_contract). Move-only.
 */
class ContractHandle {
public:
    /// @throws Error when the C entry refuses the call; the status says why.
    explicit ContractHandle(const Hard& hard)
        : m_contract((detail::abi_check_once(), detail::mint(hard))) {}
    explicit ContractHandle(const Async& async)
        : m_contract((detail::abi_check_once(), detail::mint(async))) {}
    explicit ContractHandle(const Contract& contract)
        : m_contract((detail::abi_check_once(), detail::mint(contract))) {}
    /// Takes ownership of a handle a C entry handed out (never NULL: an empty handle is what
    /// a moved-from object is, and every query on it throws).
    explicit ContractHandle(anira_contract* adopt) noexcept : m_contract(adopt) {}

    /// A contract file (section 8.3); a 2.x document yields its Hard contract and upgraded().
    static ContractHandle from_json(std::string_view utf8) {
        detail::abi_check_once();
        anira_error err{};
        anira_contract* contract = nullptr;
        const anira_status status =
            anira_contract_from_json(detail::text_of(utf8), utf8.size(), &contract, &err);
        detail::check(status, err);
        ContractHandle handle(contract);
        handle.m_upgraded = status == ANIRA_SUCCESS_UPGRADED;
        return handle;
    }
    static ContractHandle from_file(const std::filesystem::path& path) {
        return from_json(detail::read_text(path));
    }

    ~ContractHandle() { anira_contract_destroy(m_contract); }
    ContractHandle(const ContractHandle&) = delete;
    ContractHandle& operator=(const ContractHandle&) = delete;
    ContractHandle(ContractHandle&& other) noexcept
        : m_contract(std::exchange(other.m_contract, nullptr)), m_upgraded(other.m_upgraded) {}
    ContractHandle& operator=(ContractHandle&& other) noexcept {
        if (this != &other) {
            anira_contract_destroy(m_contract);
            m_contract = std::exchange(other.m_contract, nullptr);
            m_upgraded = other.m_upgraded;
        }
        return *this;
    }

    /// Whether this object holds a contract (false after a move).
    bool empty() const noexcept { return m_contract == nullptr; }
    /// Hard or Async. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} on an empty handle.
    anira_contract_kind kind() const {
        if (m_contract == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT, "anira_contract_get_kind");
        }
        return anira_contract_get_kind(m_contract);
    }

    // -- the setters, for a contract that exists only as a handle (loaded, legacy) --

    /// Patches a Hard contract's host blocks, e.g. of one loaded from a file: the smallest and
    /// largest block in elements of the model's anchor tensor (ModelConfig::anchor) and the
    /// host rate, the anchor's elements per second; a block may be fractional
    /// (anira_contract_create_hard). @throws Error{ANIRA_ERROR_INVALID_ARGUMENT}
    /// for host blocks the rules refuse, Error{ANIRA_ERROR_WRONG_CONTRACT} on an Async handle.
    ContractHandle& hard_host_blocks(double host_block_min,
                                     double host_block_max,
                                     double host_rate) {
        detail::check(anira_contract_hard_set_host_blocks(m_contract,
                                                          host_block_min,
                                                          host_block_max,
                                                          host_rate),
                      "anira_contract_hard_set_host_blocks");
        return *this;
    }
    /// hard_host_blocks() with the quantum of the range (Hard::host_block_quantum); a refusal of
    /// either leaves the host blocks and the quantum as they were. For the fractional blocks of a
    /// control-rate anchor, `hard_host_blocks(1 / 2048.0, block / 2048.0, rate / 2048.0,
    /// 1 / 2048.0)`.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for host blocks the rules refuse or a quantum
    /// that is not finite and above 0 (0 declares none), Error{ANIRA_ERROR_WRONG_CONTRACT} on an
    /// Async handle.
    ContractHandle& hard_host_blocks(double host_block_min,
                                     double host_block_max,
                                     double host_rate,
                                     double host_block_quantum) {
        // Store the new blocks, and put the old ones back where the quantum is refused.
        double old_min = 0.0;
        double old_max = 0.0;
        double old_rate = 0.0;
        detail::check(anira_contract_hard_host_blocks(m_contract, &old_min, &old_max, &old_rate),
                      "anira_contract_hard_host_blocks");
        hard_host_blocks(host_block_min, host_block_max, host_rate);
        const anira_status status =
            anira_contract_hard_set_host_block_quantum(m_contract, host_block_quantum);
        if (status != ANIRA_OK) {
            static_cast<void>(
                anira_contract_hard_set_host_blocks(m_contract, old_min, old_max, old_rate));
            detail::check(status, "anira_contract_hard_set_host_block_quantum");
        }
        return *this;
    }
    /// The quantum of the range (anira_contract_hard_set_host_block_quantum; see
    /// Hard::host_block_quantum), whatever the host blocks; 0 declares none.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for a quantum that is not finite and above 0,
    /// Error{ANIRA_ERROR_WRONG_CONTRACT} on an Async handle.
    ContractHandle& hard_host_block_quantum(double host_block_quantum) {
        detail::check(anira_contract_hard_set_host_block_quantum(m_contract, host_block_quantum),
                      "anira_contract_hard_set_host_block_quantum");
        return *this;
    }
    /// The ring dtype of one tensor under this Hard contract, by canonical name: the element
    /// type the tensor forms of the Hard entries carry across the ABI and the ring holds as is;
    /// the spec's dtype for every tensor never set. Nothing converts: a name that is not a
    /// Streamed tensor is ANIRA_ERROR_CONFIG at anira_handler_prepare, and so is a ring dtype that
    /// differs from the spec's dtype unless a processor of the pipeline fills the phase that
    /// moves that ring and converts (anira_pipeline_add_processor).
    ContractHandle& hard_ring_dtype(std::string_view canonical, DType dtype) {
        const std::string name(canonical);
        detail::check(anira_contract_hard_set_ring_dtype(m_contract, name.c_str(), dtype),
                      "anira_contract_hard_set_ring_dtype");
        return *this;
    }
    /// The declared stream latency of one output under this Hard contract, by canonical name,
    /// in samples of that output (anira_contract_hard_set_latency): what the handler reports
    /// for the slot and primes its receive ring with, replacing the computed figure. A name
    /// that is no Streamed output, or a figure below the model's internal latency, is
    /// ANIRA_ERROR_CONFIG at anira_handler_prepare. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT}
    /// for an empty name or a figure above INT32_MAX.
    ContractHandle& hard_latency(std::string_view canonical, uint32_t samples) {
        const std::string name(canonical);
        detail::check(anira_contract_hard_set_latency(m_contract, name.c_str(), samples),
                      "anira_contract_hard_set_latency");
        return *this;
    }
    /// The per-inference budget: MEASURED, or EXPLICIT with the value.
    template <class Rep, class Period>
    ContractHandle& hard_budget(anira_budget_kind kind_value,
                                std::chrono::duration<Rep, Period> value = {}) {
        detail::check(
            anira_contract_hard_set_budget(m_contract, kind_value, detail::milliseconds_of(value)),
            "anira_contract_hard_set_budget");
        return *this;
    }
    ContractHandle& hard_budget(anira_budget_kind kind_value) {
        return hard_budget(kind_value, std::chrono::nanoseconds{});
    }
    ContractHandle& hard_warmup(anira_warmup_mode mode, uint32_t iterations = 0) {
        detail::check(anira_contract_hard_set_warmup(m_contract, mode, iterations),
                      "anira_contract_hard_set_warmup");
        return *this;
    }
    ContractHandle& hard_on_miss(anira_miss_policy policy) {
        detail::check(anira_contract_hard_set_on_miss(m_contract, policy),
                      "anira_contract_hard_set_on_miss");
        return *this;
    }
    /// The backup function of ANIRA_MISS_CALLBACK (NULL clears it); see Hard::miss_fn.
    ContractHandle& hard_miss_fn(anira_miss_fn fn, void* user_data) {
        detail::check(anira_contract_hard_set_miss_fn(m_contract, fn, user_data),
                      "anira_contract_hard_set_miss_fn");
        return *this;
    }
    /// Where the handler's inferences run (anira_contract_hard_set_execution); see
    /// Hard::execution.
    ContractHandle& hard_execution(anira_execution execution) {
        detail::check(anira_contract_hard_set_execution(m_contract, execution),
                      "anira_contract_hard_set_execution");
        return *this;
    }
    /// The driver ratio (anira_contract_hard_set_driver_ratio): ANIRA_DRIVER_RATIO_AUTO or a
    /// share from 0 to 1; see Hard::driver_ratio.
    ContractHandle& hard_driver_ratio(double ratio) {
        detail::check(anira_contract_hard_set_driver_ratio(m_contract, ratio),
                      "anira_contract_hard_set_driver_ratio");
        return *this;
    }
    /// How the driver thread waits (anira_contract_hard_set_driver_wait):
    /// ANIRA_WAIT_BLOCKING or ANIRA_WAIT_SPIN_BACKOFF; see Hard::driver_wait.
    ContractHandle& hard_driver_wait(anira_wait_strategy wait) {
        detail::check(anira_contract_hard_set_driver_wait(m_contract, wait),
                      "anira_contract_hard_set_driver_wait");
        return *this;
    }
    /// The state of a variant switch (anira_contract_hard_set_variant_state); see
    /// Hard::variant_state.
    ContractHandle& hard_variant_state(anira_variant_state state) {
        detail::check(anira_contract_hard_set_variant_state(m_contract, state),
                      "anira_contract_hard_set_variant_state");
        return *this;
    }
    /// The per-job deadline of an Async contract (anira_contract_async_set_deadline; see
    /// Async::deadline); std::nullopt = none. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for a
    /// deadline above 9223372036854 ms, Error{ANIRA_ERROR_WRONG_CONTRACT} on a Hard handle.
    ContractHandle& async_deadline(std::optional<std::chrono::nanoseconds> deadline) {
        detail::check(
            anira_contract_async_set_deadline(m_contract,
                                              deadline ? detail::milliseconds_of(*deadline) : -1.0),
            "anira_contract_async_set_deadline");
        return *this;
    }
    /// The scheduling policy of an Async contract (anira_contract_async_set_policy): the late
    /// policy, parallel and max_tickets, 0 for auto (see Async::parallel and
    /// Async::max_tickets). @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for an on_late
    /// anira_late_policy does not name, Error{ANIRA_ERROR_WRONG_CONTRACT} on a Hard handle.
    ContractHandle& async_policy(anira_late_policy on_late,
                                 uint32_t parallel,
                                 uint32_t max_tickets) {
        detail::check(anira_contract_async_set_policy(m_contract, on_late, parallel, max_tickets),
                      "anira_contract_async_set_policy");
        return *this;
    }
    /// The host's limit on one inference of a job (anira_contract_async_set_window_max; see
    /// Async::window_max), in anchor elements; std::nullopt = no limit.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for a limit not above 0 or above 2^53 - 1,
    /// Error{ANIRA_ERROR_WRONG_CONTRACT} on a Hard handle.
    ContractHandle& async_window_max(std::optional<int64_t> window_max) {
        detail::check(
            anira_contract_async_set_window_max(m_contract, detail::window_max_of(window_max)),
            "anira_contract_async_set_window_max");
        return *this;
    }
    /// The host's block maximum, the longest continued job, in anchor elements
    /// (anira_contract_async_set_host_block_max; see Async::host_block_max); std::nullopt = none.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for a maximum not above 0 or above 2^53 - 1,
    /// Error{ANIRA_ERROR_WRONG_CONTRACT} on a Hard handle.
    ContractHandle& async_host_block_max(std::optional<int64_t> host_block_max) {
        detail::check(
            anira_contract_async_set_host_block_max(m_contract,
                                                    detail::host_block_max_of(host_block_max)),
            "anira_contract_async_set_host_block_max");
        return *this;
    }
    /// The worst edge class a plan may take for any slot, on either contract kind
    /// (anira_contract_set_edge_cost, Hard::edge_cost): prepare drops a plan above it, and any
    /// limit drops a plan with an ANIRA_EDGE_UNKNOWN edge; std::nullopt restores no limit.
    ContractHandle& edge_cost(std::optional<anira_edge_class> worst_allowed) {
        detail::check(
            anira_contract_set_edge_cost(m_contract, worst_allowed.value_or(ANIRA_EDGE_UNKNOWN)),
            "anira_contract_set_edge_cost");
        return *this;
    }
    /// The handler's scheduling class and value, on either contract kind
    /// (anira_contract_set_scheduling; see Scheduling, Hard::scheduling): Scheduling{} restores
    /// AUTO. In a contract file: the top-level "scheduling". A refusal leaves the pair as it was.
    /// @throws Error{ANIRA_ERROR_CONFIG} for ANIRA_SCHEDULING_NORMAL on a Hard handle,
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT} for a value outside the policy's range.
    ContractHandle& scheduling(const Scheduling& scheduling_value) {
        detail::check(anira_contract_set_scheduling(m_contract,
                                                    scheduling_value.policy,
                                                    scheduling_value.value),
                      "anira_contract_set_scheduling");
        return *this;
    }
    /// The host-end domain of one tensor, by canonical name, on either contract kind
    /// (anira_contract_set_host_domain): the domain anira allocates the ring, the model
    /// tensor, the Static store and the state buffers of the slot in, and the domain every
    /// processor phase works in; ANIRA_DOMAIN_HOST for every tensor never set. Any tensor of
    /// either side, State and Static included. A name that is no tensor is ANIRA_ERROR_CONFIG
    /// at anira_handler_prepare, and in this pre-release any domain but ANIRA_DOMAIN_HOST is
    /// ANIRA_ERROR_NOT_SUPPORTED there. In a contract file: the top-level "host_domains".
    ContractHandle& host_domain(std::string_view canonical, Domain domain) {
        const std::string name(canonical);
        detail::check(anira_contract_set_host_domain(m_contract, name.c_str(), domain),
                      "anira_contract_set_host_domain");
        return *this;
    }
    template <class Ext>
    ContractHandle& ext(const Ext& value) {
        const auto native = detail::ExtTraits<Ext>::mint(value);
        anira_error err{};
        detail::check(anira_contract_set_ext(m_contract, &native.header, &err), err);
        return *this;
    }
    ContractHandle& ext_json(std::string_view kind, std::string_view utf8) {
        anira_error err{};
        detail::check(anira_contract_set_ext_json(m_contract,
                                                  std::string(kind).c_str(),
                                                  detail::text_of(utf8),
                                                  utf8.size(),
                                                  &err),
                      err);
        return *this;
    }
    /// Whether this contract came out of a 2.x document (from_json, or a
    /// ModelConfig::take_legacy_contract).
    bool upgraded() const noexcept { return m_upgraded; }

    /// The Hard aggregate this handle holds, a loaded or legacy one alike: every field the
    /// read-back of anira/abi/config.h answers, ring_dtypes and latencies from their
    /// enumerations, and the budget's figure rounded to the nanosecond (the handle stores double
    /// milliseconds; std::chrono::round, so 42.66 ms reads 42660000 ns). Minting the result
    /// gives an equal contract. @throws Error{ANIRA_ERROR_WRONG_CONTRACT} on an Async handle,
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT} on an empty one.
    Hard hard() const {
        if (m_contract == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT, "anira_contract_hard_host_blocks");
        }
        anira_budget_kind budget_kind = ANIRA_BUDGET_MEASURED;
        double budget_ms = 0.0;
        detail::check(anira_contract_hard_budget(m_contract, &budget_kind, &budget_ms),
                      "anira_contract_hard_budget");
        Hard out{.budget = budget_kind == ANIRA_BUDGET_EXPLICIT
                               ? Budget(detail::nanoseconds_of(budget_ms))
                               : Budget::measured()};
        detail::check(anira_contract_hard_host_blocks(m_contract,
                                                      &out.host_block_min,
                                                      &out.host_block_max,
                                                      &out.host_rate),
                      "anira_contract_hard_host_blocks");
        detail::check(anira_contract_hard_host_block_quantum(m_contract, &out.host_block_quantum),
                      "anira_contract_hard_host_block_quantum");
        detail::check(anira_contract_hard_warmup(m_contract, &out.warmup, &out.warmup_iterations),
                      "anira_contract_hard_warmup");
        detail::check(anira_contract_hard_on_miss(m_contract, &out.on_miss),
                      "anira_contract_hard_on_miss");
        detail::check(anira_contract_hard_miss_fn(m_contract, &out.miss_fn, &out.miss_user_data),
                      "anira_contract_hard_miss_fn");
        detail::check(anira_contract_hard_execution(m_contract, &out.execution),
                      "anira_contract_hard_execution");
        detail::check(anira_contract_hard_driver_ratio(m_contract, &out.driver_ratio),
                      "anira_contract_hard_driver_ratio");
        anira_wait_strategy driver_wait = ANIRA_WAIT_BLOCKING;
        detail::check(anira_contract_hard_driver_wait(m_contract, &driver_wait),
                      "anira_contract_hard_driver_wait");
        out.driver_wait = driver_wait;
        const uint32_t num_ring_dtypes = anira_contract_hard_num_ring_dtypes(m_contract);
        for (uint32_t i = 0; i < num_ring_dtypes; ++i) {
            const char* name = nullptr;
            DType dtype = 0;
            detail::check(anira_contract_hard_ring_dtype(m_contract, i, &name, &dtype),
                          "anira_contract_hard_ring_dtype");
            out.ring_dtypes.emplace(name, dtype);
        }
        const uint32_t num_latencies = anira_contract_hard_num_latencies(m_contract);
        for (uint32_t i = 0; i < num_latencies; ++i) {
            const char* name = nullptr;
            uint32_t samples = 0;
            detail::check(anira_contract_hard_latency(m_contract, i, &name, &samples),
                          "anira_contract_hard_latency");
            out.latencies.emplace(name, samples);
        }
        detail::check(anira_contract_hard_variant_state(m_contract, &out.variant_state),
                      "anira_contract_hard_variant_state");
        out.edge_cost = detail::edge_cost_of(m_contract);
        detail::check(
            anira_contract_scheduling(m_contract, &out.scheduling.policy, &out.scheduling.value),
            "anira_contract_scheduling");
        return out;
    }

    /// The Async aggregate this handle holds, minted or loaded from a contract file alike: every
    /// field the read-back of anira/abi/config.h answers (anira_contract_async_deadline,
    /// anira_contract_async_policy, anira_contract_async_window_max, anira_contract_edge_cost), a
    /// negative stored deadline and an ANIRA_UNBOUNDED window_max as std::nullopt, and a deadline
    /// rounded to the nanosecond (the handle stores double milliseconds; rounded as hard() rounds
    /// the budget). An auto parallel or max_tickets reads 0, as stored. Minting the result gives
    /// an equal contract.
    /// @throws Error{ANIRA_ERROR_WRONG_CONTRACT} on a Hard handle,
    /// Error{ANIRA_ERROR_INVALID_ARGUMENT} on an empty one.
    Async async() const {
        // An empty handle is the getter's INVALID_ARGUMENT, thrown by the first check.
        double deadline_ms = -1.0;
        detail::check(anira_contract_async_deadline(m_contract, &deadline_ms),
                      "anira_contract_async_deadline");
        Async out{};
        if (deadline_ms >= 0.0) { out.deadline = detail::nanoseconds_of(deadline_ms); }
        detail::check(
            anira_contract_async_policy(m_contract, &out.on_late, &out.parallel, &out.max_tickets),
            "anira_contract_async_policy");
        int64_t window_max = ANIRA_UNBOUNDED;
        detail::check(anira_contract_async_window_max(m_contract, &window_max),
                      "anira_contract_async_window_max");
        if (window_max != ANIRA_UNBOUNDED) { out.window_max = window_max; }
        int64_t host_block_max = 0;
        detail::check(anira_contract_async_host_block_max(m_contract, &host_block_max),
                      "anira_contract_async_host_block_max");
        if (host_block_max > 0) { out.host_block_max = host_block_max; }
        out.edge_cost = detail::edge_cost_of(m_contract);
        detail::check(
            anira_contract_scheduling(m_contract, &out.scheduling.policy, &out.scheduling.value),
            "anira_contract_scheduling");
        return out;
    }

    const anira_contract* native() const noexcept { return m_contract; }
    anira_contract* native() noexcept { return m_contract; }
    /// Hands the handle out (to a C entry that takes ownership); this object becomes empty.
    anira_contract* release() noexcept { return std::exchange(m_contract, nullptr); }

private:
    friend class ModelConfig;
    ContractHandle(anira_contract* adopt, bool upgraded) noexcept
        : m_contract(adopt), m_upgraded(upgraded) {}

    anira_contract* m_contract = nullptr;
    bool m_upgraded = false;
};

// ---- model config (section 5) --------------------------------------------------------------

/**
 * @brief The model: one entry per export (an engine, and a provider when pinned; a file or
 * bytes) with what that export calls each tensor and how it lays out its axes, the input and
 * output specs, the default engine, the state, the instance ceiling and the anchor. Move-only.
 */
class ModelConfig {
public:
    /// @throws Error when the C entry refuses the call; the status says why.
    ModelConfig() {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_model_config_create(&m_config, &err), err);
    }
    /// A model file (section 8.1); relative paths resolve against base_dir. A 2.x document is
    /// upgraded: upgraded() is true and take_legacy_contract() carries its Hard contract.
    static ModelConfig from_json(std::string_view utf8, std::string_view base_dir = {}) {
        detail::abi_check_once();
        anira_error err{};
        anira_model_config* config = nullptr;
        const std::string base(base_dir);
        const anira_status status =
            anira_model_config_from_json(detail::text_of(utf8),
                                         utf8.size(),
                                         base.empty() ? nullptr : base.c_str(),
                                         &config,
                                         &err);
        detail::check(status, err);
        return {config, status == ANIRA_SUCCESS_UPGRADED};
    }
    /// Reads a model file; its directory is the base_dir.
    static ModelConfig from_file(const std::filesystem::path& path) {
        detail::abi_check_once();
        anira_error err{};
        anira_model_config* config = nullptr;
        const anira_status status =
            anira_model_config_from_json_file(detail::utf8(path).c_str(), &config, &err);
        detail::check(status, err);
        return {config, status == ANIRA_SUCCESS_UPGRADED};
    }

    ~ModelConfig() { anira_model_config_destroy(m_config); }
    ModelConfig(const ModelConfig&) = delete;
    ModelConfig& operator=(const ModelConfig&) = delete;
    ModelConfig(ModelConfig&& other) noexcept
        : m_config(std::exchange(other.m_config, nullptr)), m_upgraded(other.m_upgraded) {}
    ModelConfig& operator=(ModelConfig&& other) noexcept {
        if (this != &other) {
            anira_model_config_destroy(m_config);
            m_config = std::exchange(other.m_config, nullptr);
            m_upgraded = other.m_upgraded;
        }
        return *this;
    }

    // -- model entries --

    /// A file for a built-in engine; returns the entry index.
    uint32_t add_model_path(EngineKind engine, const std::filesystem::path& path) {
        anira_error err{};
        uint32_t index = 0;
        detail::check(anira_model_config_add_model_path(m_config,
                                                        engine,
                                                        nullptr,
                                                        detail::utf8(path).c_str(),
                                                        &index,
                                                        &err),
                      err);
        return index;
    }
    /// A file for a custom engine registered under a reverse-URI name (ANIRA_ENGINE_CUSTOM with
    /// the id).
    uint32_t add_model_path(std::string_view engine_id, const std::filesystem::path& path) {
        anira_error err{};
        uint32_t index = 0;
        detail::check(anira_model_config_add_model_path(m_config,
                                                        ANIRA_ENGINE_CUSTOM,
                                                        std::string(engine_id).c_str(),
                                                        detail::utf8(path).c_str(),
                                                        &index,
                                                        &err),
                      err);
        return index;
    }
    /// An entry without a source for a custom engine that declares
    /// ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL (a NULL path): the engine computes without a model file.
    uint32_t add_model(std::string_view engine_id) {
        anira_error err{};
        uint32_t index = 0;
        detail::check(anira_model_config_add_model_path(m_config,
                                                        ANIRA_ENGINE_CUSTOM,
                                                        std::string(engine_id).c_str(),
                                                        nullptr,
                                                        &index,
                                                        &err),
                      err);
        return index;
    }
    /// Bytes for a built-in engine: copied, or borrowed until the last carrier of the bytes
    /// dies (this config, a set_model_bytes replacement, later the handler that copied the
    /// config), when release(bytes, ctx), if given, is called exactly once.
    uint32_t add_model_bytes(EngineKind engine,
                             std::span<const std::byte> bytes,
                             anira_bytes_ownership ownership = ANIRA_BYTES_COPY,
                             anira_bytes_release_fn release = nullptr,
                             void* ctx = nullptr) {
        anira_error err{};
        uint32_t index = 0;
        detail::check(anira_model_config_add_model_bytes(m_config,
                                                         engine,
                                                         nullptr,
                                                         bytes.data(),
                                                         bytes.size(),
                                                         ownership,
                                                         release,
                                                         ctx,
                                                         &index,
                                                         &err),
                      err);
        return index;
    }
    uint32_t add_model_bytes(std::string_view engine_id,
                             std::span<const std::byte> bytes,
                             anira_bytes_ownership ownership = ANIRA_BYTES_COPY,
                             anira_bytes_release_fn release = nullptr,
                             void* ctx = nullptr) {
        anira_error err{};
        uint32_t index = 0;
        detail::check(anira_model_config_add_model_bytes(m_config,
                                                         ANIRA_ENGINE_CUSTOM,
                                                         std::string(engine_id).c_str(),
                                                         bytes.data(),
                                                         bytes.size(),
                                                         ownership,
                                                         release,
                                                         ctx,
                                                         &index,
                                                         &err),
                      err);
        return index;
    }
    /// Replaces an entry's source with bytes, e.g. to patch a path a JSON file named.
    ModelConfig& set_model_bytes(uint32_t index,
                                 std::span<const std::byte> bytes,
                                 anira_bytes_ownership ownership = ANIRA_BYTES_COPY,
                                 anira_bytes_release_fn release = nullptr,
                                 void* ctx = nullptr) {
        anira_error err{};
        detail::check(anira_model_config_set_model_bytes(m_config,
                                                         index,
                                                         bytes.data(),
                                                         bytes.size(),
                                                         ownership,
                                                         release,
                                                         ctx,
                                                         &err),
                      err);
        return *this;
    }
    uint32_t model_count() const noexcept { return anira_model_config_model_count(m_config); }
    /// The entry's engine as the pair (anira_model_config_model_engine): ANIRA_ENGINE_CUSTOM with
    /// the id for a custom one; {ANIRA_ENGINE_NONE, empty} for an index out of range. The id is
    /// owned by the config and valid until it is mutated, moved or destroyed.
    EngineRef model_engine(uint32_t index) const noexcept {
        return detail::engine_ref([&](anira_engine* engine, const char** id) {
            return anira_model_config_model_engine(m_config, index, engine, id);
        });
    }
    /// The provider the entry is pinned to as the pair (anira_model_config_model_provider):
    /// ANIRA_PROVIDER_CUSTOM with the name for a custom pin, ANIRA_PROVIDER_NONE for an entry
    /// without a pin and for an index out of range. The name is owned by the config.
    ProviderRef model_provider(uint32_t index) const noexcept {
        return detail::provider_ref([&](anira_provider* provider, const char** id) {
            return anira_model_config_model_provider(m_config, index, provider, id);
        });
    }
    /// The entry's path, owned by the config and valid until it is mutated, moved or
    /// destroyed. @throws Error{ANIRA_ERROR_INVALID_STATE} on a bytes entry and on an entry
    /// without a source (add_model(engine_id)), Error{ANIRA_ERROR_INVALID_ARGUMENT} for an index
    /// out of range.
    std::string_view model_path(uint32_t index) const {
        const char* path = anira_model_config_model_path(m_config, index);
        if (path == nullptr) {
            throw Error(
                index < model_count() ? ANIRA_ERROR_INVALID_STATE : ANIRA_ERROR_INVALID_ARGUMENT,
                "anira_model_config_model_path");
        }
        return path;
    }
    /// The entry's bytes; the span is invalidated by set_model_bytes on that entry and by the
    /// config's destruction. @throws Error on a path entry.
    std::span<const std::byte> model_bytes(uint32_t index) const {
        const void* bytes = nullptr;
        std::size_t size = 0;
        detail::check(anira_model_config_model_bytes(m_config, index, &bytes, &size),
                      "anira_model_config_model_bytes");
        return {static_cast<const std::byte*>(bytes), size};
    }
    /// Pins the entry to the provider its file is built for (an ExecuTorch export lowered for
    /// a provider (an ExecuTorch delegate), an ONNX Runtime .ort compiled for an execution
    /// provider): a provider of the enum here, a custom name through the string overload.
    /// Only a candidate naming that provider runs a pinned entry; an entry without a pin runs
    /// on any provider of its engine, the candidate deciding. Two entries of one engine may
    /// coexist when their pins differ. ANIRA_PROVIDER_NONE unpins; ANIRA_PROVIDER_CPU pins to
    /// the CPU path.
    ModelConfig& model_provider(uint32_t index, Provider provider) {
        anira_error err{};
        detail::check(
            anira_model_config_set_model_provider(m_config, index, provider, nullptr, &err),
            err);
        return *this;
    }
    /// Pins the entry to a custom provider, by its name in the engine's own vocabulary
    /// (ANIRA_PROVIDER_CUSTOM with the name).
    ModelConfig& model_provider(uint32_t index, std::string_view provider_id) {
        anira_error err{};
        detail::check(anira_model_config_set_model_provider(m_config,
                                                            index,
                                                            ANIRA_PROVIDER_CUSTOM,
                                                            std::string(provider_id).c_str(),
                                                            &err),
                      err);
        return *this;
    }
    /// What this entry's export calls the tensor you named canonical (binds it by name).
    ModelConfig& tensor_name(uint32_t index,
                             std::string_view canonical,
                             std::string_view export_name) {
        detail::check(anira_model_config_set_tensor_name(m_config,
                                                         index,
                                                         std::string(canonical).c_str(),
                                                         std::string(export_name).c_str()),
                      "anira_model_config_set_tensor_name");
        return *this;
    }
    /// The order in which this entry's export holds the tensor's axes: the spec axis at each
    /// file position, ANIRA_AXIS_INSERT for a unit axis the spec lacks. An empty span clears.
    ModelConfig& tensor_layout(uint32_t index,
                               std::string_view canonical,
                               std::span<const uint32_t> axes) {
        detail::check(anira_model_config_set_tensor_layout(m_config,
                                                           index,
                                                           std::string(canonical).c_str(),
                                                           axes.empty() ? nullptr : axes.data(),
                                                           static_cast<uint32_t>(axes.size())),
                      "anira_model_config_set_tensor_layout");
        return *this;
    }
    /// An extension on one entry, e.g. ext::Entry{"decode"}.
    template <class Ext>
    ModelConfig& model_ext(uint32_t index, const Ext& value) {
        const auto native = detail::ExtTraits<Ext>::mint(value);
        anira_error err{};
        detail::check(anira_model_config_set_model_ext(m_config, index, &native.header, &err), err);
        return *this;
    }
    ModelConfig& model_ext_json(uint32_t index, std::string_view kind, std::string_view utf8) {
        anira_error err{};
        detail::check(anira_model_config_set_model_ext_json(m_config,
                                                            index,
                                                            std::string(kind).c_str(),
                                                            detail::text_of(utf8),
                                                            utf8.size(),
                                                            &err),
                      err);
        return *this;
    }

    // -- tensors, selection, state, anchor --

    // -- the read-back --

    /// The number of input specs, State specs included.
    uint32_t input_count() const noexcept { return anira_model_config_num_inputs(m_config); }
    uint32_t output_count() const noexcept { return anira_model_config_num_outputs(m_config); }
    /// The config's own copy of input spec i, valid until the config is mutated, moved or
    /// destroyed. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} out of range.
    SpecView input_spec(uint32_t i) const {
        const anira_tensor_spec* spec = anira_model_config_input(m_config, i);
        if (spec == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT, "anira_model_config_input");
        }
        return SpecView(spec);
    }
    SpecView output_spec(uint32_t i) const {
        const anira_tensor_spec* spec = anira_model_config_output(m_config, i);
        if (spec == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT, "anira_model_config_output");
        }
        return SpecView(spec);
    }
    /// The default engine as the pair (anira_model_config_default_engine): ANIRA_ENGINE_NONE
    /// for plan 0, ANIRA_ENGINE_CUSTOM with the id for a custom one.
    EngineRef default_engine() const noexcept {
        return detail::engine_ref([&](anira_engine* engine, const char** id) {
            return anira_model_config_default_engine(m_config, engine, id);
        });
    }
    /// The default provider as the pair (anira_model_config_default_provider):
    /// ANIRA_PROVIDER_NONE for none, ANIRA_PROVIDER_CUSTOM with the name for a custom one.
    ProviderRef default_provider() const noexcept {
        return detail::provider_ref([&](anira_provider* provider, const char** id) {
            return anira_model_config_default_provider(m_config, provider, id);
        });
    }
    /// As set; a model with a declared State pair runs as ANIRA_MODEL_STATEFUL anyway.
    anira_model_state state() const noexcept { return anira_model_config_state(m_config); }
    /// As set: a count, or ANIRA_INSTANCES_AUTO (the default: the thread count of the group that
    /// runs the handler's work once a handler is prepared).
    uint32_t max_instances() const noexcept { return anira_model_config_max_instances(m_config); }
    /// The anchor's canonical name as set; empty for the default.
    std::string_view anchor() const noexcept {
        const char* name = anira_model_config_anchor(m_config);
        return name != nullptr ? std::string_view(name) : std::string_view();
    }
    /// What entry `index` calls the tensor; empty when it binds the tensor positionally.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for an index out of range.
    std::string_view tensor_name(uint32_t index, std::string_view canonical) const {
        check_entry(index, "anira_model_config_tensor_name");
        const char* name =
            anira_model_config_tensor_name(m_config, index, std::string(canonical).c_str());
        return name != nullptr ? std::string_view(name) : std::string_view();
    }
    /// The axis order entry `index` holds the tensor in; empty for the spec's order.
    /// @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for an index out of range or an empty name.
    std::vector<uint32_t> tensor_layout(uint32_t index, std::string_view canonical) const {
        const std::string name(canonical);
        uint32_t count = 0;
        detail::check(
            anira_model_config_tensor_layout(m_config, index, name.c_str(), &count, nullptr),
            "anira_model_config_tensor_layout");
        std::vector<uint32_t> axes(count);
        if (count > 0) {
            detail::check(anira_model_config_tensor_layout(m_config,
                                                           index,
                                                           name.c_str(),
                                                           &count,
                                                           axes.data()),
                          "anira_model_config_tensor_layout");
        }
        return axes;
    }
    /// The extension of kind Ext on entry `index`, copied out (ext::Entry: the entry point);
    /// nullopt when the entry carries none. @throws Error{ANIRA_ERROR_INVALID_ARGUMENT} for an
    /// index out of range.
    template <class Ext>
    std::optional<Ext> model_ext(uint32_t index) const {
        check_entry(index, "anira_model_config_model_ext");
        const anira_ext_header* header =
            anira_model_config_model_ext(m_config, index, detail::ExtTraits<Ext>::k_kind);
        if (header == nullptr) { return std::nullopt; }
        return detail::ExtTraits<Ext>::read(header);
    }

    /// Appends an input spec (copied; the spec may be destroyed afterwards).
    ModelConfig& input(const TensorSpec& spec) {
        detail::check(anira_model_config_add_input(m_config, spec.native()),
                      "anira_model_config_add_input");
        return *this;
    }
    ModelConfig& output(const TensorSpec& spec) {
        detail::check(anira_model_config_add_output(m_config, spec.native()),
                      "anira_model_config_add_output");
        return *this;
    }
    /// The engine the handler starts on (anira_model_config_set_default_engine): a built-in
    /// engine, or ANIRA_ENGINE_NONE for plan 0.
    ModelConfig& default_engine(EngineKind engine) {
        anira_error err{};
        detail::check(anira_model_config_set_default_engine(m_config, engine, nullptr, &err), err);
        return *this;
    }
    /// A custom engine the handler starts on, by its id (ANIRA_ENGINE_CUSTOM with the id).
    ModelConfig& default_engine(std::string_view engine_id) {
        anira_error err{};
        detail::check(anira_model_config_set_default_engine(m_config,
                                                            ANIRA_ENGINE_CUSTOM,
                                                            std::string(engine_id).c_str(),
                                                            &err),
                      err);
        return *this;
    }
    /// The provider the handler starts on beside the default engine: the first plan of the
    /// default engine (of any engine without one) on this provider. The default engine's rule
    /// holds: ANIRA_ERROR_CONFIG at create when no entry could run on it (each pinned to another
    /// provider); a plan table without such a plan starts as without it, with one Warning at
    /// prepare (anira_model_config_set_default_provider). A provider of the enum here, a
    /// custom name through the string overload; ANIRA_PROVIDER_NONE sets none.
    ModelConfig& default_provider(Provider provider) {
        detail::check(anira_model_config_set_default_provider(m_config, provider, nullptr),
                      "anira_model_config_set_default_provider");
        return *this;
    }
    /// A custom provider the handler starts on, by its name in the engine's own vocabulary
    /// (ANIRA_PROVIDER_CUSTOM with the name).
    ModelConfig& default_provider(std::string_view provider_id) {
        detail::check(anira_model_config_set_default_provider(m_config,
                                                              ANIRA_PROVIDER_CUSTOM,
                                                              std::string(provider_id).c_str()),
                      "anira_model_config_set_default_provider");
        return *this;
    }
    ModelConfig& state(anira_model_state value) {
        detail::check(anira_model_config_set_state(m_config, value),
                      "anira_model_config_set_state");
        return *this;
    }
    /// The shared instances of a stateless model, at least 1, or ANIRA_INSTANCES_AUTO (the
    /// default): as many as the thread group that runs the handler's work has threads. Each is a
    /// full copy of the model in memory; 1 keeps one. The variants of one inference stage declare
    /// the same value, unless their handler is exclusive (Pipeline::add_inference).
    ModelConfig& max_instances(uint32_t value) {
        detail::check(anira_model_config_set_max_instances(m_config, value),
                      "anira_model_config_set_max_instances");
        return *this;
    }
    /// The tensor whose Time axis is the model's clock, by canonical name; empty = default (the
    /// first Streamed input, else output, else the first Buffer input with a Time axis). A
    /// Streamed tensor, or under an Async contract a Buffer tensor with a Time axis the job sets,
    /// not ANIRA_DATA_DEPENDENT (anira_model_config_set_anchor).
    ModelConfig& anchor(std::string_view canonical) {
        const std::string name(canonical);
        detail::check(
            anira_model_config_set_anchor(m_config, name.empty() ? nullptr : name.c_str()),
            "anira_model_config_set_anchor");
        return *this;
    }
    template <class Ext>
    ModelConfig& ext(const Ext& value) {
        const auto native = detail::ExtTraits<Ext>::mint(value);
        anira_error err{};
        detail::check(anira_model_config_set_ext(m_config, &native.header, &err), err);
        return *this;
    }
    ModelConfig& ext_json(std::string_view kind, std::string_view utf8) {
        anira_error err{};
        detail::check(anira_model_config_set_ext_json(m_config,
                                                      std::string(kind).c_str(),
                                                      detail::text_of(utf8),
                                                      utf8.size(),
                                                      &err),
                      err);
        return *this;
    }

    // -- JSON and the 2.x upgrade --

    /// The model file in 3.x spelling, fixed key order.
    std::string to_json() const {
        return detail::write_json("anira_model_config_to_json",
                                  [this](char* buf, std::size_t cap, std::size_t* len) {
                                      return anira_model_config_to_json(m_config, buf, cap, len);
                                  });
    }
    /// Whether from_json/from_file read a 2.x document.
    bool upgraded() const noexcept { return m_upgraded; }
    /// The Hard contract a 2.x upgrade held back (max_inference_time, warm_up,
    /// blocking_ratio as its driver_ratio); once, and only after an upgrade.
    std::optional<ContractHandle> take_legacy_contract() {
        anira_contract* contract = nullptr;
        detail::check(anira_model_config_take_legacy_contract(m_config, &contract),
                      "anira_model_config_take_legacy_contract");
        if (contract == nullptr) { return std::nullopt; }
        return ContractHandle(contract, true);  // the product of a 2.x document
    }

    const anira_model_config* native() const noexcept { return m_config; }
    anira_model_config* native() noexcept { return m_config; }

private:
    ModelConfig(anira_model_config* config, bool upgraded) noexcept
        : m_config(config), m_upgraded(upgraded) {}

    void check_entry(uint32_t index, const char* entry) const {
        if (index >= model_count()) { throw Error(ANIRA_ERROR_INVALID_ARGUMENT, entry); }
    }

    anira_model_config* m_config = nullptr;
    bool m_upgraded = false;
};

// ---- context config (section 4) ------------------------------------------------------------

/**
 * @brief A thread group's OS policy (anira_thread_policy): a portable level and the Linux and
 * Apple fields that refine it, every field AUTO by default.
 *
 * ContextConfig::realtime_thread_policy and normal_thread_policy take it; the Context refuses
 * (ANIRA_ERROR_CONFIG, naming the field) a value out of its range, a field the level does not
 * read, a realtime level not strictly above the normal level and a policy set on a group set
 * to ANIRA_THREADS_SHARED, the same on every platform. AUTO gives the realtime threads REALTIME
 * (SCHED_FIFO 4 on Linux, VERY_HIGH at nice -10 where refused; Apple's time-constraint policy at
 * 7.5 ms within 15 ms) and the normal threads NORMAL. Without effect on WebAssembly.
 */
// NOLINTBEGIN(readability-identifier-naming) the aggregate spells anira_thread_policy's fields
struct ThreadPolicy {
    /// The level; ANIRA_THREAD_PRIORITY_AUTO for the group's default.
    anira_thread_priority priority = ANIRA_THREAD_PRIORITY_AUTO;
    /// Linux and Android, REALTIME only: the SCHED_FIFO priority, 1 to 99; 0 for the default, 4.
    int32_t linux_fifo_priority = 0;
    /// Linux and Android: the level's nice, -20 to 19 (REALTIME's and BACKGROUND's as their
    /// fallback's); empty for the level's own.
    std::optional<int32_t> linux_nice;
    /// Apple platforms, REALTIME only: the time-constraint policy's computation (0.05 to 50 ms),
    /// constraint (from the computation to 4294 ms) and period (0, aperiodic, to 4294 ms); 0 for
    /// anira's values, 7.5 ms within 15 ms. An expert setting: it holds for every session the group
    /// runs.
    double apple_computation_ms = 0;
    double apple_constraint_ms = 0;
    double apple_period_ms = 0;
    /// Apple platforms, the levels below REALTIME: the QoS relative priority, -15 to 0.
    int32_t apple_relative_priority = 0;
};
// NOLINTEND(readability-identifier-naming)

namespace detail {
inline anira_thread_policy native_policy(const ThreadPolicy& policy) noexcept {
    anira_thread_policy native = ANIRA_THREAD_POLICY_INIT;
    native.priority = static_cast<uint32_t>(policy.priority);
    native.linux_fifo_priority = policy.linux_fifo_priority;
    native.linux_nice = policy.linux_nice.value_or(ANIRA_NICE_AUTO);
    native.apple_computation_ms = policy.apple_computation_ms;
    native.apple_constraint_ms = policy.apple_constraint_ms;
    native.apple_period_ms = policy.apple_period_ms;
    native.apple_relative_priority = policy.apple_relative_priority;
    return native;
}
}  // namespace detail

/**
 * @brief The process: the inference thread groups, logging, the devices anira may use.
 * Move-only.
 */
class ContextConfig {
public:
    /// @throws Error when the C entry refuses the call; the status says why.
    ContextConfig() {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_context_config_create(&m_config, &err), err);
    }
    /// A context file (section 8.2); a 2.x document's context_config root is upgraded.
    static ContextConfig from_json(std::string_view utf8) {
        detail::abi_check_once();
        anira_error err{};
        anira_context_config* config = nullptr;
        const anira_status status =
            anira_context_config_from_json(detail::text_of(utf8), utf8.size(), &config, &err);
        detail::check(status, err);
        return {config, status == ANIRA_SUCCESS_UPGRADED};
    }
    static ContextConfig from_file(const std::filesystem::path& path) {
        return from_json(detail::read_text(path));
    }

    ~ContextConfig() { anira_context_config_destroy(m_config); }
    ContextConfig(const ContextConfig&) = delete;
    ContextConfig& operator=(const ContextConfig&) = delete;
    ContextConfig(ContextConfig&& other) noexcept
        : m_config(std::exchange(other.m_config, nullptr)), m_upgraded(other.m_upgraded) {}
    ContextConfig& operator=(ContextConfig&& other) noexcept {
        if (this != &other) {
            anira_context_config_destroy(m_config);
            m_config = std::exchange(other.m_config, nullptr);
            m_upgraded = other.m_upgraded;
        }
        return *this;
    }

    /// The realtime threads ("anira-realtime"), the thread group that runs REALTIME work, every
    /// Hard handler's, at the real-time OS class: a count, ANIRA_THREADS_AUTO (the default: half
    /// the hardware threads, at least one), 0 (this context asks for none: the host brings them,
    /// InferenceThread, unless another live context asks for some) or ANIRA_THREADS_SHARED
    /// (REALTIME work runs on the normal threads). A prepare grows the group to the largest count
    /// among the live contexts; no running group shrinks.
    ContextConfig& realtime_threads(uint32_t count) {
        detail::check(anira_context_config_set_realtime_threads(m_config, count),
                      "anira_context_config_set_realtime_threads");
        return *this;
    }
    /// How an idle realtime thread waits for work (the driver thread's waits follow the
    /// contract's Hard::driver_wait), by default the platform's: ANIRA_WAIT_BLOCKING natively
    /// (the backoff schedule's immediate and paused looks, then asleep on the thread group's
    /// semaphore, which a call of the driver thread that pushes chunks to the run list posts
    /// once while an inference thread sleeps there: a system call on the driver thread) and
    /// ANIRA_WAIT_SPIN_BACKOFF on WebAssembly.
    /// ANIRA_WAIT_SPIN_BACKOFF keeps the driver thread free of system calls. Refused by the
    /// Context for a realtime group set to ANIRA_THREADS_SHARED.
    ContextConfig& realtime_idle_wait(anira_wait_strategy wait) {
        detail::check(anira_context_config_set_realtime_idle_wait(m_config, wait),
                      "anira_context_config_set_realtime_idle_wait");
        return *this;
    }
    /// The normal threads ("anira-normal"), the thread group that runs NORMAL work (the Async
    /// contract's background jobs) at the normal OS class: a count, ANIRA_THREADS_AUTO (the
    /// default: half the hardware threads natively, ANIRA_THREADS_SHARED on WebAssembly), 0
    /// (the host brings them) or ANIRA_THREADS_SHARED (NORMAL work runs on the realtime
    /// threads, within the threads the Hard reserve leaves). The group starts with the first
    /// handler whose work it runs, so a host of Hard handlers never has normal threads unless the
    /// realtime group is ANIRA_THREADS_SHARED.
    /// Both groups ANIRA_THREADS_SHARED is refused by the Context.
    ContextConfig& normal_threads(uint32_t count) {
        detail::check(anira_context_config_set_normal_threads(m_config, count),
                      "anira_context_config_set_normal_threads");
        return *this;
    }
    /// How an idle normal thread waits for work; the platform's default as realtime_idle_wait.
    /// Refused by the Context for a normal group set to ANIRA_THREADS_SHARED (accepted and without
    /// effect under ANIRA_THREADS_AUTO on WebAssembly, where that is SHARED).
    ContextConfig& normal_idle_wait(anira_wait_strategy wait) {
        detail::check(anira_context_config_set_normal_idle_wait(m_config, wait),
                      "anira_context_config_set_normal_idle_wait");
        return *this;
    }
    /// The realtime threads' OS policy (ThreadPolicy), by default REALTIME: SCHED_FIFO 4 on
    /// Linux and Android (below JACK2's clients at 5; VERY_HIGH at nice -10 where the user has no
    /// rtprio rights), Apple's time-constraint policy, Windows' TIME_CRITICAL. A host whose audio
    /// thread is not real-time (SCHED_OTHER) keeps the realtime threads below it with a lower
    /// level, or with realtime_threads(ANIRA_THREADS_SHARED).
    ContextConfig& realtime_thread_policy(const ThreadPolicy& policy) {
        const anira_thread_policy native = detail::native_policy(policy);
        detail::check(anira_context_config_set_realtime_thread_policy(m_config, &native),
                      "anira_context_config_set_realtime_thread_policy");
        return *this;
    }
    /// The normal threads' OS policy (ThreadPolicy), by default NORMAL; its level stays below
    /// the realtime threads'.
    ContextConfig& normal_thread_policy(const ThreadPolicy& policy) {
        const anira_thread_policy native = detail::native_policy(policy);
        detail::check(anira_context_config_set_normal_thread_policy(m_config, &native),
                      "anira_context_config_set_normal_thread_policy");
        return *this;
    }
    ContextConfig& log_level(anira_log_level level) {
        detail::check(anira_context_config_set_log_level(m_config, level),
                      "anira_context_config_set_log_level");
        return *this;
    }
    ContextConfig& log_drain(anira_log_drain drain, uint32_t interval_ms = 10) {
        detail::check(anira_context_config_set_log_drain(m_config, drain, interval_ms),
                      "anira_context_config_set_log_drain");
        return *this;
    }
    ContextConfig& log_queue_capacity(uint32_t capacity) {
        detail::check(anira_context_config_set_log_queue_capacity(m_config, capacity),
                      "anira_context_config_set_log_queue_capacity");
        return *this;
    }
    ContextConfig& log_flags(uint32_t flags) {
        detail::check(anira_context_config_set_log_flags(m_config, flags),
                      "anira_context_config_set_log_flags");
        return *this;
    }
    /// The sink callback and its user data (the raw pair at this pre-release).
    ContextConfig& log_sink(anira_log_fn callback, void* user_data = nullptr) {
        detail::check(anira_context_config_set_log_sink(m_config, callback, user_data),
                      "anira_context_config_set_log_sink");
        return *this;
    }
    /// The one-shot descriptor equal to the five scalar log setters.
    ContextConfig& log(const anira_log_desc& desc) {
        detail::check(anira_context_config_set_log(m_config, &desc),
                      "anira_context_config_set_log");
        return *this;
    }
    ContextConfig& cuda(const anira_cuda_desc& desc) { return cuda(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& cuda(const anira_cuda_desc* desc) {
        detail::check(anira_context_config_set_cuda(m_config, desc),
                      "anira_context_config_set_cuda");
        return *this;
    }
    ContextConfig& gl(const anira_gl_desc& desc) { return gl(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& gl(const anira_gl_desc* desc) {
        detail::check(anira_context_config_set_gl(m_config, desc), "anira_context_config_set_gl");
        return *this;
    }
    ContextConfig& vulkan(const anira_vulkan_desc& desc) { return vulkan(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& vulkan(const anira_vulkan_desc* desc) {
        detail::check(anira_context_config_set_vulkan(m_config, desc),
                      "anira_context_config_set_vulkan");
        return *this;
    }
    ContextConfig& metal(const anira_metal_desc& desc) { return metal(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& metal(const anira_metal_desc* desc) {
        detail::check(anira_context_config_set_metal(m_config, desc),
                      "anira_context_config_set_metal");
        return *this;
    }
    ContextConfig& d3d12(const anira_d3d12_desc& desc) { return d3d12(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& d3d12(const anira_d3d12_desc* desc) {
        detail::check(anira_context_config_set_d3d12(m_config, desc),
                      "anira_context_config_set_d3d12");
        return *this;
    }
    ContextConfig& webgpu(const anira_webgpu_desc& desc) { return webgpu(&desc); }
    /// The pointer form: NULL clears the block.
    ContextConfig& webgpu(const anira_webgpu_desc* desc) {
        detail::check(anira_context_config_set_webgpu(m_config, desc),
                      "anira_context_config_set_webgpu");
        return *this;
    }
    template <class Ext>
    ContextConfig& ext(const Ext& value) {
        const auto native = detail::ExtTraits<Ext>::mint(value);
        anira_error err{};
        detail::check(anira_context_config_set_ext(m_config, &native.header, &err), err);
        return *this;
    }
    ContextConfig& ext_json(std::string_view kind, std::string_view utf8) {
        anira_error err{};
        detail::check(anira_context_config_set_ext_json(m_config,
                                                        std::string(kind).c_str(),
                                                        detail::text_of(utf8),
                                                        utf8.size(),
                                                        &err),
                      err);
        return *this;
    }
    std::string to_json() const {
        return detail::write_json("anira_context_config_to_json",
                                  [this](char* buf, std::size_t cap, std::size_t* len) {
                                      return anira_context_config_to_json(m_config, buf, cap, len);
                                  });
    }
    bool upgraded() const noexcept { return m_upgraded; }

    const anira_context_config* native() const noexcept { return m_config; }
    anira_context_config* native() noexcept { return m_config; }

private:
    ContextConfig(anira_context_config* config, bool upgraded) noexcept
        : m_config(config), m_upgraded(upgraded) {}

    anira_context_config* m_config = nullptr;
    bool m_upgraded = false;
};

// ---- context (section 4) -------------------------------------------------------------------

namespace detail {

/**
 * @brief Runs the two-call enumeration protocol of section 6a: the count, then the rows.
 * `call(count, out)` is the C entry with everything but those two bound; a stride-explicit
 * entry binds sizeof(T).
 */
template <class T, class Call>
std::vector<T> enumerate(Call&& call, const char* entry) {
    uint32_t count = 0;
    check(call(&count, static_cast<T*>(nullptr)), entry);
    std::vector<T> rows(count);
    if (count == 0) { return rows; }
    check(call(&count, rows.data()), entry);
    rows.resize(std::min<std::size_t>(count, rows.size()));
    return rows;
}

/// The query record of an edge lookup (anira_capabilities_edge,
/// anira_pipeline_capabilities_edge): ANIRA_EDGE_INFO_INIT with a domain from end and a backend
/// to end, the way an input goes.
inline anira_edge_info edge_query(Domain from, const BackendId& to) noexcept {
    anira_edge_info query = ANIRA_EDGE_INFO_INIT;
    query.from_domain = static_cast<uint32_t>(from);
    query.to_engine = to.engine;
    query.to_provider = to.provider;
    query.to_engine_id = to.engine_id;
    query.to_provider_id = to.provider_id;
    return query;
}

/// The query record of an edge lookup with a backend from end and a domain to end, the way an
/// output goes.
inline anira_edge_info edge_query(const BackendId& from, Domain to) noexcept {
    anira_edge_info query = ANIRA_EDGE_INFO_INIT;
    query.from_engine = from.engine;
    query.from_provider = from.provider;
    query.from_engine_id = from.engine_id;
    query.from_provider_id = from.provider_id;
    query.to_domain = static_cast<uint32_t>(to);
    return query;
}

}  // namespace detail

/**
 * @brief A view over a context's probed capabilities (anira_capabilities): what backends are
 * usable here, which memory domains a tensor may live in, the extension kinds this build
 * understands, and the edge registry. Valid while the Context is; refreshed in place by
 * Context::probe.
 */
class Capabilities {
public:
    explicit Capabilities(const anira_capabilities* capabilities) noexcept
        : m_capabilities(capabilities) {}

    /// The backends compiled in and usable here.
    std::vector<BackendId> backends() const {
        return detail::enumerate<BackendId>(
            [this](uint32_t* count, BackendId* out) {
                return anira_capabilities_backends(m_capabilities, sizeof(BackendId), count, out);
            },
            "anira_capabilities_backends");
    }
    std::vector<Domain> domains() const {
        return detail::enumerate<Domain>(
            [this](uint32_t* count, Domain* out) {
                return anira_capabilities_domains(m_capabilities, count, out);
            },
            "anira_capabilities_domains");
    }
    std::vector<std::string> ext_kinds() const {
        const std::vector<const char*> kinds = detail::enumerate<const char*>(
            [this](uint32_t* count, const char** out) {
                return anira_capabilities_ext_kinds(m_capabilities, count, out);
            },
            "anira_capabilities_ext_kinds");
        return {kinds.begin(), kinds.end()};
    }
    /// Every row of the edge registry, available or not: two per backend of backends(), in
    /// its order, edges()[2 * i] from the host domain to backends()[i] and
    /// edges()[2 * i + 1] back. The first read of a device provider's rows asks its device's
    /// memory kind (anira_edge_info.memory_kind; the unified-memory probe, bounded, kept by the
    /// context), so call it off the audio thread.
    std::vector<anira_edge_info> edges() const {
        return detail::enumerate<anira_edge_info>(
            [this](uint32_t* count, anira_edge_info* out) {
                return anira_capabilities_edges(m_capabilities,
                                                sizeof(anira_edge_info),
                                                count,
                                                out);
            },
            "anira_capabilities_edges");
    }
    /// The row from domain `from` to backend `to`, the way an input goes (a device provider's
    /// asks its memory kind as edges() does, for this backend alone).
    /// @throws Error with ANIRA_ERROR_EDGE_UNREACHABLE when the registry has no such row.
    anira_edge_info edge(Domain from, const BackendId& to) const {
        anira_edge_info row = detail::edge_query(from, to);
        detail::check(anira_capabilities_edge(m_capabilities, &row), "anira_capabilities_edge");
        return row;
    }
    /// The row from backend `from` to domain `to`, the way an output goes.
    /// @throws Error with ANIRA_ERROR_EDGE_UNREACHABLE when the registry has no such row.
    anira_edge_info edge(const BackendId& from, Domain to) const {
        anira_edge_info row = detail::edge_query(from, to);
        detail::check(anira_capabilities_edge(m_capabilities, &row), "anira_capabilities_edge");
        return row;
    }

    const anira_capabilities* native() const noexcept { return m_capabilities; }

private:
    const anira_capabilities* m_capabilities;
};

/**
 * @brief An anira_context with its lifetime: a refcounted handle over this copy's core,
 * created from a ContextConfig (section 4). Two contexts in one copy are two views of one
 * core with two log sinks.
 *
 * A plugin destroys its handlers, then its contexts, before its host unloads it (its instance
 * teardown or module-exit entry point), and never from its own static destructors, which run
 * inside the unload under the loader lock. On ELF and Mach-O a library unloaded with an
 * inference still running aborts with a message on stderr after a bounded wait (see
 * anira_shutdown and the usage guide's section on teardown).
 */
class Context {
public:
    /// @throws Error when the C entry refuses the config (a device block, an unconsumed
    /// context extension).
    explicit Context(const ContextConfig& config) {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_context_create(config.native(), &m_context, &err), err);
    }
    ~Context() { anira_context_destroy(m_context); }
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    Context(Context&& other) noexcept : m_context(std::exchange(other.m_context, nullptr)) {}
    Context& operator=(Context&& other) noexcept {
        if (this != &other) {
            anira_context_destroy(m_context);
            m_context = std::exchange(other.m_context, nullptr);
        }
        return *this;
    }

    Capabilities capabilities() const {
        return Capabilities(anira_context_capabilities(m_context));
    }
    /// Re-runs the probe in full: the runtimes are asked anew and the memory kinds the context
    /// kept are forgotten (anira_context_probe).
    void probe() {
        anira_error err{};
        detail::check(anira_context_probe(m_context, &err), err);
    }
    /// The size of a tensor's byte image under the edges this context probed.
    uint64_t byte_image_bytes(uint64_t num_elements, DType dtype) const {
        return anira_context_byte_image_bytes(m_context, num_elements, dtype);
    }

    const anira_context* native() const noexcept { return m_context; }
    anira_context* native() noexcept { return m_context; }

private:
    anira_context* m_context = nullptr;
};

/// What this build compiled in, without a context: one row per engine on ANIRA_PROVIDER_CPU
/// (anira_enabled_engines).
inline std::vector<BackendId> enabled_engines() {
    return detail::enumerate<BackendId>(
        [](uint32_t* count, BackendId* out) {
            return anira_enabled_engines(sizeof(BackendId), count, out);
        },
        "anira_enabled_engines");
}

/// The steady clock of anira_now_ms / anira_now_ns, for deadlines and submit timestamps.
inline double now_ms() noexcept {
    return anira_now_ms();
}
inline uint64_t now_ns() noexcept {
    return anira_now_ns();
}

/// anira_drain_log: delivers the queued real-time records of the core to the sinks, the
/// host's pump under ANIRA_LOG_DRAIN_MANUAL.
inline std::size_t drain_log() noexcept {
    return anira_drain_log();
}
/// anira_num_realtime_threads: the realtime threads anira runs now (host threads uncounted).
inline uint32_t num_realtime_threads() noexcept {
    return anira_num_realtime_threads();
}
/// anira_num_normal_threads: the normal threads anira runs now (host threads uncounted).
inline uint32_t num_normal_threads() noexcept {
    return anira_num_normal_threads();
}

/// anira_shutdown: effective only when no Context and no handler exist in this copy, so a
/// plugin's module-exit entry point destroys its handlers and contexts first (never its static
/// destructors: they run inside the unload).
inline anira_status shutdown() noexcept {
    return anira_shutdown();
}
/// anira_release_core_if_idle: true when the core was freed.
inline bool release_core_if_idle() noexcept {
    return anira_release_core_if_idle() != 0U;
}
inline bool has_core() noexcept {
    return anira_has_core() != 0U;
}

// ---- plan report (section 6) ---------------------------------------------------------------

/**
 * @brief What PlanReport::find looks for, the anira_plan_query of anira_plan_report_find as an
 * aggregate: every field names one property a plan must have, or matches every plan.
 * `report.find({.backend = {.engine = ANIRA_ENGINE_ONNXRUNTIME}})` finds the first plan on ONNX
 * Runtime, `report.find({.backend = {.provider = ANIRA_PROVIDER_COREML}})` the first on Core ML
 * whatever its engine, `report.find({.backend = {.engine = ANIRA_ENGINE_CUSTOM, .engine_id =
 * "com.example.engine"}})` the first on that custom engine.
 */
// NOLINTBEGIN(readability-identifier-naming) the aggregate spells anira_plan_query's field names
struct PlanQuery {
    /// The backend axes; NONE matches every engine or every provider. A custom engine is
    /// ANIRA_ENGINE_CUSTOM with its engine_id, a custom provider ANIRA_PROVIDER_CUSTOM with its
    /// provider_id (the pair rule: an id exactly beside its CUSTOM value).
    struct Backend {
        EngineKind engine = ANIRA_ENGINE_NONE;
        Provider provider = ANIRA_PROVIDER_NONE;
        const char* engine_id = nullptr;
        const char* provider_id = nullptr;
    };
    /// The variant of the inference stage; ANIRA_VARIANT_ANY matches every variant.
    uint32_t variant = ANIRA_VARIANT_ANY;
    Backend backend{};
};
// NOLINTEND(readability-identifier-naming)

// ---- a job's own variant and backend (D13) -----------------------------------------------------

// NOLINTBEGIN(readability-identifier-naming) the aggregates spell the C records' field names
namespace ext {

/// The "job_variant" kind, on a job's options (JobOptionsHandle::ext; anira_ext_job_variant):
/// the variant the job runs on, whatever the handler's selection names. The submit resolves the
/// job's plan as InferenceHandler::set_variant resolves the selection's: the plan of the variant
/// on the backend selected at the submit (on the one a JobBackend beside it names instead), and
/// the selection does not move. A variant without a plan there refuses the submit with
/// ANIRA_ERROR_NOT_FOUND, and no ticket is made.
struct JobVariant {
    uint32_t variant = 0;  ///< the variant's index in the inference stage's list
};

/// The "job_backend" kind, on a job's options (JobOptionsHandle::ext; anira_ext_job_backend):
/// the backend the job runs on, whatever the handler's selection names, as set_backend takes it
/// (`{.backend = {.engine = ANIRA_ENGINE_ONNXRUNTIME}}`). The submit resolves the job's plan as
/// InferenceHandler::set_backend resolves the selection's: the first plan of the variant selected
/// at the submit (of the one a JobVariant beside it names instead) with every property the backend
/// names, and the selection does not move. A backend without a plan for that variant refuses the
/// submit with ANIRA_ERROR_NOT_FOUND, and no ticket is made. The ids are copied by
/// JobOptionsHandle::ext.
struct JobBackend {
    PlanQuery::Backend backend{};
};

}  // namespace ext
// NOLINTEND(readability-identifier-naming)

namespace detail {

template <>
struct ExtTraits<ext::JobVariant> {
    using Native = anira_ext_job_variant;

    static Native mint(const ext::JobVariant& value) {
        Native native = ANIRA_EXT_JOB_VARIANT_INIT;
        native.variant = value.variant;
        return native;
    }
};

/// The C record of ext::JobBackend with copies of its two ids, so that the minted record stands
/// on its own for as long as it lives (a job options handle keeps it).
struct JobBackendNative : anira_ext_job_backend {
    std::vector<std::string> m_ids;  ///< the ids, at stable addresses (reserved once)

    JobBackendNative() = default;
    ~JobBackendNative() = default;
    /// A copy's ids would point into the source's strings; a move keeps the vector's buffer.
    JobBackendNative(const JobBackendNative&) = delete;
    JobBackendNative& operator=(const JobBackendNative&) = delete;
    JobBackendNative(JobBackendNative&&) noexcept = default;
    JobBackendNative& operator=(JobBackendNative&&) noexcept = default;
};

template <>
struct ExtTraits<ext::JobBackend> {
    using Native = JobBackendNative;

    static Native mint(const ext::JobBackend& value) {
        Native native;
        static_cast<anira_ext_job_backend&>(native) = ANIRA_EXT_JOB_BACKEND_INIT;
        native.m_ids.reserve(2);  // never grown afterwards: the pointers stay put
        const auto keep = [&native](const char* id) -> const char* {
            if (id == nullptr) { return nullptr; }
            native.m_ids.emplace_back(id);
            return native.m_ids.back().c_str();
        };
        native.backend.engine = static_cast<uint32_t>(value.backend.engine);
        native.backend.provider = static_cast<uint32_t>(value.backend.provider);
        native.backend.engine_id = keep(value.backend.engine_id);
        native.backend.provider_id = keep(value.backend.provider_id);
        return native;
    }
};

}  // namespace detail

/**
 * @brief A view of a handler's anira_plan_report (valid until its next prepare or destroy):
 * the rows copied into vectors through the stride-explicit enumerators. Plan 0 is the only
 * plan of a single-candidate pipeline; the budget is the row field anira_plan_info::budget_ms.
 * A handler makes a new report at every prepare and at every InferenceHandler::add_variant and
 * remove_variant that succeeds, and leaves the earlier ones of that prepare as they were: a
 * PlanReport taken before such a call keeps reading the rows it had, and
 * InferenceHandler::plan_report() returns the newest.
 */
class PlanReport {
public:
    /// Wraps a handler's report; a null report has no plans and its enumerators throw
    /// ANIRA_ERROR_INVALID_ARGUMENT.
    explicit PlanReport(const anira_plan_report* report) noexcept : m_report(report) {}

    /// The number of plans, the rows of removed variants included; a plan is a dense index
    /// below it.
    uint32_t num_plans() const noexcept { return anira_plan_report_num_plans(m_report); }
    /// One anira_plan_info per plan, in plan order. A plan keeps its index between two prepares:
    /// InferenceHandler::add_variant appends rows, and remove_variant leaves the rows of the
    /// variant it takes out where they are, their anira_plan_info::state ANIRA_PLAN_REMOVED
    /// (ANIRA_PLAN_READY for every plan that runs). A prepare numbers the plans anew. A row says
    /// what the warm-up measured for the plan (measured_ms, median_ms) and what the processor's
    /// own before_inference and after_inference took of it (before_inference_ms,
    /// after_inference_ms, with hook_source, an anira_hook_source, saying where the two come
    /// from), where its inferences run (execution, an anira_execution), the pickup margin its
    /// latency is sized with (pickup_margin_ms: an idle inference thread's worst pickup under the
    /// idle wait of the group that runs the work for a worker or hybrid plan, 0 for an inline one)
    /// and the window lengths the warm-up measured (measured_low_window, measured_mid_window,
    /// measured_high_window, each the anchor's window, and measured_low_ms, measured_mid_ms,
    /// measured_high_ms): for a flexible window the smallest legal window, the legal one nearest
    /// the middle and the largest a call runs, from which every window's inference time is
    /// estimated (the line through the two ends, or the parabola through all three where the
    /// middle lies above that line beyond the warm-up's tolerance), and with it budget_ms (the
    /// largest window's) and rt_factor (the worst window's); for a fixed window its one window as
    /// both ends and no middle.
    std::vector<anira_plan_info> plans() const {
        return detail::enumerate<anira_plan_info>(
            [this](uint32_t* count, anira_plan_info* out) {
                return anira_plan_report_plans(m_report, sizeof(anira_plan_info), count, out);
            },
            "anira_plan_report_plans");
    }
    /// The input (inputs == true) or output slots of one plan, in tensor order.
    std::vector<anira_plan_slot> slots(uint32_t plan, bool inputs) const {
        return detail::enumerate<anira_plan_slot>(
            [this, plan, inputs](uint32_t* count, anira_plan_slot* out) {
                return anira_plan_report_slots(m_report,
                                               plan,
                                               inputs ? 1U : 0U,
                                               sizeof(anira_plan_slot),
                                               count,
                                               out);
            },
            "anira_plan_report_slots");
    }
    /// The extensions one plan consumes.
    std::vector<anira_plan_ext> extensions(uint32_t plan) const {
        return detail::enumerate<anira_plan_ext>(
            [this, plan](uint32_t* count, anira_plan_ext* out) {
                return anira_plan_report_exts(m_report, plan, sizeof(anira_plan_ext), count, out);
            },
            "anira_plan_report_exts");
    }

    /// anira_plan_report_find: the dense index of the first plan with every property the
    /// query names (a row marked ANIRA_PLAN_REMOVED is skipped), std::nullopt when none has
    /// them (ANIRA_ERROR_NOT_FOUND) or for a query that breaks the pair rule. Allocation-free;
    /// callable from any thread while the report is valid, so a host looks the plan of a
    /// backend choice up where it applies it (set_plan).
    std::optional<uint32_t> find(const PlanQuery& query) const noexcept ANIRA_NONBLOCKING {
        const anira_plan_query native_query{
            .struct_size = sizeof(anira_plan_query),
            .variant = query.variant,
            .backend = {.struct_size = sizeof(anira_backend_id),
                        .engine = static_cast<uint32_t>(query.backend.engine),
                        .provider = static_cast<uint32_t>(query.backend.provider),
                        .engine_id = query.backend.engine_id,
                        .provider_id = query.backend.provider_id}};
        uint32_t plan = 0;
        if (anira_plan_report_find(m_report, &native_query, &plan) != ANIRA_OK) {
            return std::nullopt;
        }
        return plan;
    }

    const anira_plan_report* native() const noexcept { return m_report; }

private:
    const anira_plan_report* m_report;
};

// ---- processors (section 7) --------------------------------------------------------------------

/**
 * @brief A non-owning view of an anira_ring, the ring of a Streamed tensor as a phase callback
 * of a Processor gets it from ProcessorContext::input_ring / output_ring: the anira_ring accessors
 * of anira/abi/processor.h, one C call per method, the element type T mapped onto its anira_dtype
 * at compile time (float, double, bool and the fixed-width integers; anything else is a compiler
 * error).
 *
 * Nothing converts: T's dtype must be dtype(). A call with another one moves nothing, returns 0
 * and records ANIRA_ERROR_CONFIG in the handler's anira_handler_rt_error with one latched
 * record, as the C entry does. A view of no ring (what a refused input_ring / output_ring leaves)
 * is false, and every call on it returns 0. The view is valid until the callback returns.
 *
 * [driver-thread] [callback-safe], nonblocking: every method is noexcept, allocates nothing and
 * returns the count the C entry returns.
 */
class RingView {
public:
    /// A view of no ring.
    RingView() noexcept = default;
    /// Wraps a ring of the processor context; NULL is a view of no ring.
    explicit RingView(anira_ring* ring) noexcept : m_ring(ring) {}

    /// Whether the slot has a ring in this phase.
    explicit operator bool() const noexcept { return m_ring != nullptr; }

    /// anira_ring_dtype: the element type the ring stores, the ring dtype of the Hard contract
    /// (the spec's dtype when none was declared); 0 for a view of no ring.
    DType dtype() const noexcept { return anira_ring_dtype(m_ring); }
    /// anira_ring_num_channels: the extent of the tensor's Channel axis, 1 without one.
    uint32_t num_channels() const noexcept { return anira_ring_num_channels(m_ring); }
    /// anira_ring_available: the unread elements of one channel.
    std::size_t available(uint32_t channel) const noexcept {
        return anira_ring_available(m_ring, channel);
    }
    /// anira_ring_available_past: the consumed elements of one channel the ring still holds as
    /// history, what peek_past_block can address.
    std::size_t available_past(uint32_t channel) const noexcept {
        return anira_ring_available_past(m_ring, channel);
    }

    /// anira_ring_pop_block: pops out.size() elements of one channel, oldest first; elements
    /// beyond the available ones are zero. @return out.size(), or 0 with nothing popped.
    template <class T>
    std::size_t pop_block(uint32_t channel, std::span<T> out) noexcept {
        static_assert(!std::is_const_v<T>, "pop_block writes its span");
        return anira_ring_pop_block(m_ring, channel, out.data(), detail::dtype_of<T>(), out.size());
    }
    /// anira_ring_peek_past_block: copies the out.size() most recently consumed elements of one
    /// channel without popping, oldest first (the receptive field of a window longer than its
    /// hop). @return out.size(), or 0 with nothing written.
    template <class T>
    std::size_t peek_past_block(uint32_t channel, std::span<T> out) const noexcept {
        static_assert(!std::is_const_v<T>, "peek_past_block writes its span");
        return anira_ring_peek_past_block(m_ring,
                                          channel,
                                          out.data(),
                                          detail::dtype_of<T>(),
                                          out.size());
    }
    /// anira_ring_push_block: pushes in.size() elements into one channel. @return in.size(), or
    /// 0 with nothing pushed.
    template <class T>
    std::size_t push_block(uint32_t channel, std::span<T> in) noexcept {
        return anira_ring_push_block(m_ring, channel, in.data(), detail::dtype_of<T>(), in.size());
    }
    /// anira_ring_push_fill: pushes count copies of one element into one channel. @return
    /// count, or 0 with nothing pushed.
    template <class T>
    std::size_t push_fill(uint32_t channel, const T& value, std::size_t count) noexcept {
        return anira_ring_push_fill(m_ring, channel, &value, detail::dtype_of<T>(), count);
    }
    /// anira_ring_discard: drops up to count unread elements of one channel (they become
    /// history); no element crosses the call, so it takes no element type. @return the
    /// elements dropped.
    std::size_t discard(uint32_t channel, std::size_t count) noexcept {
        return anira_ring_discard(m_ring, channel, count);
    }
    /// anira_ring_pop_windows: pops num_batches overlapping windows of one channel, window b
    /// at out[offset + b * (num_new + num_old)], each num_old elements of history followed by
    /// num_new freshly popped ones. The span is the whole destination: one too short for
    /// offset + num_batches * (num_new + num_old) elements is refused here (0, nothing popped,
    /// nothing recorded). @return the elements written, or 0.
    template <class T>
    std::size_t pop_windows(uint32_t channel,
                            std::span<T> out,
                            std::size_t num_new,
                            std::size_t num_old,
                            std::size_t offset,
                            uint32_t num_batches) noexcept {
        static_assert(!std::is_const_v<T>, "pop_windows writes its span");
        const std::size_t needed =
            offset + static_cast<std::size_t>(num_batches) * (num_new + num_old);
        if (out.size() < needed) { return 0; }
        return anira_ring_pop_windows(m_ring,
                                      channel,
                                      out.data(),
                                      detail::dtype_of<T>(),
                                      num_new,
                                      num_old,
                                      offset,
                                      num_batches);
    }

    anira_ring* native() const noexcept { return m_ring; }

private:
    anira_ring* m_ring = nullptr;
};

/**
 * @brief A chunk's continuity (D32), what an engine call and a processor's phases see of it:
 * its index in its stream, modulo 2^32 (a Hard session's chunks since its prepare or reset, an
 * Async job's window in its stream), and whether a break comes ahead of it (hops a Hard session
 * dropped under overload, a chunk it completed as zeros at its formation; the first window of a
 * continued job that reports a loss of its stream), at which a model that keeps state may start
 * it over.
 */
// NOLINTBEGIN(readability-identifier-naming) the aggregate's fields are its API
struct Continuity {
    uint32_t sequence = 0;
    bool discontinuity = false;
};
// NOLINTEND(readability-identifier-naming)

/**
 * @brief What a phase callback of a Processor sees: a view of the anira_processor_ctx anira fills
 * on its own stack for the call, with the six context accessors of anira/abi/processor.h on it, one
 * C call per method. The tensors and the rings are not in the record: a processor asks per slot,
 * the tensor's position in the model configuration's input or output list (the number every entry
 * of anira_handler uses). Valid until the callback returns, and never kept beyond it.
 *
 * What a phase exposes: pre_process the input rings and the model's input tensors (a State
 * input has no host end there), before_inference the input tensors, after_inference the output
 * tensors, post_process the output tensors (State outputs excepted) and the output rings. Every
 * accessor returns a status and fills an out-parameter, reset on any status but ANIRA_OK. A
 * slot always has a role; asking for a ring or a tensor the slot does not have in this phase is
 * a bug in the processor, not an answer: a processor knows what a slot is, from its model config or
 * by asking the role first, so the accessor answers ANIRA_ERROR_INVALID_STATE and records it in
 * anira_handler_rt_error with one latched record per kind naming the entry, the slot and the
 * phase, as it records a slot out of range (ANIRA_ERROR_INVALID_ARGUMENT).
 *
 * [driver-thread | inference-thread] [callback-safe], nonblocking: every method is noexcept and
 * allocates nothing, one C call per method.
 */
class ProcessorContext {
public:
    /// Wraps the record a phase callback received; never NULL (anira hands out none).
    explicit ProcessorContext(const anira_processor_ctx* ctx) noexcept : m_ctx(ctx) {}

    /// The phase this call runs in.
    anira_phase phase() const noexcept { return static_cast<anira_phase>(m_ctx->phase); }
    /// anira_processor_engine: the engine of the plan the chunk was submitted under, as the pair
    /// (ANIRA_ENGINE_CUSTOM with the id for a custom one). Valid for the duration of the call.
    EngineRef engine() const noexcept {
        return detail::engine_ref([this](anira_engine* engine, const char** id) {
            return anira_processor_engine(m_ctx, engine, id);
        });
    }
    /// anira_processor_provider: the provider of that plan, as the pair (ANIRA_PROVIDER_CUSTOM
    /// with the name for a custom one).
    ProviderRef provider() const noexcept {
        return detail::provider_ref([this](anira_provider* provider, const char** id) {
            return anira_processor_provider(m_ctx, provider, id);
        });
    }
    /// The variant of that plan: its index in the inference stage's list (anira_plan_info.variant).
    uint32_t variant() const noexcept { return m_ctx->variant; }
    /// The tensors of the model's input list, State tensors included: the input slots.
    uint32_t num_inputs() const noexcept { return m_ctx->num_inputs; }
    /// The tensors of the model's output list, State tensors included: the output slots.
    uint32_t num_outputs() const noexcept { return m_ctx->num_outputs; }
    /// The ticket of the submitting job under an Async contract; ANIRA_TICKET_INVALID under a
    /// Hard one.
    anira_ticket ticket() const noexcept { return m_ctx->ticket; }
    /// The chunk's continuity (anira_processor_continuity, D32; see Continuity): 0 and false in
    /// a reset, which runs on no chunk.
    Continuity continuity() const noexcept {
        uint32_t sequence = 0;
        anira_bool discontinuity = 0;
        static_cast<void>(anira_processor_continuity(m_ctx, &sequence, &discontinuity));
        return Continuity{.sequence = sequence, .discontinuity = discontinuity != 0U};
    }
    /// The entry this chunk occupies, 0 .. anira_handler_num_entries() - 1: the same value in
    /// all four phases of the chunk, reused by a later chunk once this one has completed. The
    /// index of a per-chunk scratch a processor sized in its prepare (one slot per entry), so that
    /// what pre_process pops or computes is found again by before_inference, without an
    /// allocation: one entry holds one chunk at a time, however many are in flight.
    uint32_t entry() const noexcept { return m_ctx->entry; }

    /// anira_processor_input_role: fills out with what the tensor of an input slot is, the same
    /// answer in every phase; the first question about a slot the processor does not know from its
    /// model config. @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a slot at or beyond
    /// num_inputs(), recorded, with out ANIRA_ROLE_FORCE32, which is no role. A slot always has
    /// a role: never ANIRA_ERROR_INVALID_STATE.
    anira_status input_role(uint32_t slot, Role& out) const noexcept {
        return anira_processor_input_role(m_ctx, slot, &out);
    }
    /// anira_processor_output_role: the output twin, against num_outputs().
    anira_status output_role(uint32_t slot, Role& out) const noexcept {
        return anira_processor_output_role(m_ctx, slot, &out);
    }
    /// anira_processor_input_ring: fills out with a view of the ring of a Streamed input in
    /// pre_process, the phase that moves the input rings. @return ANIRA_OK;
    /// ANIRA_ERROR_INVALID_STATE for a tensor of another role and in every other phase, which is
    /// the processor's bug and is recorded, ANIRA_ERROR_INVALID_ARGUMENT for a slot out of range;
    /// out is then a view of no ring.
    anira_status input_ring(uint32_t slot, RingView& out) const noexcept {
        anira_ring* ring = nullptr;
        const anira_status status = anira_processor_input_ring(m_ctx, slot, &ring);
        out = RingView(ring);
        return status;
    }
    /// anira_processor_output_ring: fills out with a view of the ring of a Streamed output in
    /// post_process, the phase that moves the output rings. @return as input_ring.
    anira_status output_ring(uint32_t slot, RingView& out) const noexcept {
        anira_ring* ring = nullptr;
        const anira_status status = anira_processor_output_ring(m_ctx, slot, &ring);
        out = RingView(ring);
        return status;
    }
    /// anira_processor_input_tensor: fills out with the model end of an input slot, the tensor the
    /// engine binds (before_inference: every slot; pre_process: every slot with a host end,
    /// which a State slot has not). Built by this call over the memory the tensor has right
    /// now: ask again in every callback, keep neither the descriptor nor its data pointer.
    /// @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE in a phase that exposes the outputs and for
    /// a State slot in pre_process, which is the processor's bug and is recorded,
    /// ANIRA_ERROR_INVALID_ARGUMENT for a slot out of range; out is then all-zero.
    anira_status input_tensor(uint32_t slot, Tensor& out) const noexcept {
        return anira_processor_input_tensor(m_ctx, slot, &out);
    }
    /// anira_processor_output_tensor: fills out with the model end of an output slot, the tensor
    /// the engine wrote (after_inference: every slot; post_process: every slot with a host end,
    /// which a State slot has not). @return as input_tensor, against the phases that expose
    /// the outputs.
    anira_status output_tensor(uint32_t slot, Tensor& out) const noexcept {
        return anira_processor_output_tensor(m_ctx, slot, &out);
    }
    /// anira_processor_input_view: fills out with the view of an input slot under an Async
    /// contract, in pre_process: the part of the job's tensor the window reads (a Streamed slot's
    /// window clipped to the job; a Buffer slot's whole tensor in a model without a Streamed
    /// one), in the host's dtype, and `offset` with the index along the model end's Time axis its
    /// first element answers (above 0 for a window that starts ahead of the job). The model end
    /// is zeros outside it; the processor writes that part, converting where the dtypes differ.
    /// @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE for a slot without a view, another phase or a
    /// Hard contract (recorded); ANIRA_ERROR_INVALID_ARGUMENT for a slot out of range; out is then
    /// all-zero and `offset` 0.
    anira_status input_view(uint32_t slot, Tensor& out, int64_t& offset) const noexcept {
        return anira_processor_input_view(m_ctx, slot, &out, &offset);
    }
    /// anira_processor_output_view: fills out with the view of an output slot under an Async
    /// contract, in post_process: the part of the job's destination the window writes, and
    /// `offset` with the index along the model end's Time axis whose element its first element
    /// receives. @return as input_view, against post_process.
    anira_status output_view(uint32_t slot, Tensor& out, int64_t& offset) const noexcept {
        return anira_processor_output_view(m_ctx, slot, &out, &offset);
    }

    const anira_processor_ctx* native() const noexcept { return m_ctx; }

private:
    const anira_processor_ctx* m_ctx;
};

/**
 * @brief The record a Processor's or an Engine's init receives, anira_init_info of
 * anira/abi/lifecycle.h as views: the facts of the core in effect when the registration is
 * first used, and the context it is used under. Valid for the duration of init.
 */
class InitInfo {
public:
    explicit InitInfo(const anira_init_info* info) noexcept : m_info(info) {}

    /// The level in effect in this copy of anira (the core reconciles one per process).
    anira_log_level log_level() const noexcept {
        return static_cast<anira_log_level>(m_info->log_level);
    }
    /// The realtime threads this copy of anira runs once the prepare is done; 0 when the group
    /// is ANIRA_THREADS_SHARED, its threads are the host's, or on a target without threads.
    uint32_t realtime_threads() const noexcept { return m_info->realtime_threads; }
    /// The normal threads likewise: 0 until a handler whose work they run is prepared.
    uint32_t normal_threads() const noexcept { return m_info->normal_threads; }
    /// The context of the handler whose prepare reached the registration first: its
    /// capabilities are legal to query; valid until init returns, never kept.
    const anira_context* context() const noexcept { return m_info->context; }

    const anira_init_info* native() const noexcept { return m_info; }

private:
    const anira_init_info* m_info;
};

/**
 * @brief The record a Processor's and an Engine::Loaded's prepare receives, anira_prepare_info of
 * anira/abi/lifecycle.h as views. Valid for the duration of prepare: the spans die with the
 * call, the handler and the report stay valid while the handler stays prepared.
 */
class PrepareInfo {
public:
    explicit PrepareInfo(const anira_prepare_info* info) noexcept : m_info(info) {}

    /// The handler being prepared: its getters and the two Static entries are legal, never a
    /// control entry (prepare, add_variant, remove_variant, destroy: ANIRA_ERROR_INVALID_STATE
    /// from inside a callback of one) or a Hard entry. Under ANIRA_PREPARE_LIVE the handler is
    /// playing; the two Static entries stay legal (they are legal on any thread).
    anira_handler* handler() const noexcept { return m_info->handler; }
    /// This prepare's plan report; under ANIRA_PREPARE_LIVE the report the running
    /// InferenceHandler::add_variant publishes when it succeeds, with the rows of the new plans
    /// in it.
    PlanReport report() const noexcept { return PlanReport(m_info->report); }
    /// anira_handler_num_entries of this prepare: the chunks that can be in flight at once, one
    /// scratch slot per entry (ProcessorContext::entry).
    uint32_t num_entries() const noexcept { return m_info->num_entries; }
    /// One template per slot of the model's input list, State tensors included: the model end
    /// of the slot in the spec's dtype and shape at the window in use, the slot's host domain,
    /// all-zero strides, no memory (never dereferenced). What ProcessorContext::input_tensor will
    /// fill, minus the data. A Tensor is an anira_tensor with names on it (one size, standard
    /// layout), so the C array reads as one of Tensor.
    std::span<const Tensor> inputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<const Tensor*>(m_info->inputs), m_info->num_inputs};
    }
    /// The output twin.
    std::span<const Tensor> outputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<const Tensor*>(m_info->outputs), m_info->num_outputs};
    }
    /// The canonical names of the input list, in slot order.
    std::span<const char* const> input_names() const noexcept {
        return {m_info->input_names, m_info->num_inputs};
    }
    /// The canonical names of the output list, in slot order.
    std::span<const char* const> output_names() const noexcept {
        return {m_info->output_names, m_info->num_outputs};
    }
    /// The flags of this prepare: ANIRA_PREPARE_EXCLUSIVE when the handler's inferences run one
    /// at a time and in order (a model declared stateful or with a declared State pair), with a
    /// reset at every stream start; ANIRA_PREPARE_LIVE when the prepare runs beside the
    /// handler's playing stream (InferenceHandler::add_variant; an Engine::Loaded's prepare
    /// alone, never a Processor's); ANIRA_PREPARE_OWN_EXECUTOR when an Engine::Loaded builds an
    /// executor of its own in the handler's Prepared (own_executor()).
    uint32_t flags() const noexcept { return m_info->flags; }
    /// Whether ANIRA_PREPARE_EXCLUSIVE is set: the handler's inferences run one at a time and
    /// in order, with a reset at every stream start (Engine::Prepared::reset). Where they run
    /// is own_executor()'s to say.
    bool exclusive() const noexcept { return (m_info->flags & ANIRA_PREPARE_EXCLUSIVE) != 0U; }
    /// Whether ANIRA_PREPARE_OWN_EXECUTOR is set: an Engine::Loaded builds one executor of its
    /// own in the handler's Prepared, beside the Loaded's shared instances
    /// (EngineLoadInfo::instances). A call with EngineContext::own_executor(), the call side of
    /// the same word, runs on it, every other call on the shared instance
    /// EngineContext::instance() names, and the two kinds of one handler may run at once. Set
    /// for a stateful handler (beside exclusive()) and for an inline one (Hard::execution
    /// ANIRA_EXECUTION_INLINE: its driver thread runs every call there), and for a hybrid one
    /// (ANIRA_EXECUTION_HYBRID: its driver thread's calls run there while the inference threads
    /// run the same calls' other chunks on the shared instances); clear for a stateless worker
    /// handler, whose calls run on the shared instances. Informational for a Processor.
    bool own_executor() const noexcept {
        return (m_info->flags & ANIRA_PREPARE_OWN_EXECUTOR) != 0U;
    }

    const anira_prepare_info* native() const noexcept { return m_info; }

private:
    const anira_prepare_info* m_info;
};

/**
 * @brief The pipeline's processor (its custom pre- and post-processing) as a class: the
 * registration. Subclass it, hand it to a Pipeline with
 * Pipeline::add_processor(std::make_shared<YourProcessor>(...)). It is anira_processor_desc with
 * virtual functions in place of the function pointers, and the semantics are those of
 * anira/abi/processor.h, whose lifecycle it follows: the registration is one object shared by the
 * pipeline and every handler created from it (phases(), realtime_phases() and consumed_kinds() are
 * read once, when the processor is added); init() is called once per registration, by the first
 * anira_handler_prepare of a handler of the pipeline, with the facts of the core in effect
 * (InitInfo); prepare() is called once per anira_handler_prepare of each handler and returns that
 * handler's Processor::Prepared, the C lifecycle's prepared pointer as a class: the four phases and
 * reset run on it, so what a processor keeps per handler (its per-entry scratch, sized by
 * PrepareInfo::num_entries) is a member of the Prepared and never of the registration, which two
 * handlers of one pipeline share. anira owns the Prepared from prepare on and deletes it at the C
 * unprepare: at the next anira_handler_prepare of that handler, once the old session is released,
 * and at anira_handler_destroy, after the last phase call; release() runs once, when the last
 * carrier dies, after every Prepared was deleted, whether or not init ever ran.
 *
 * A Pipeline holds at most one processor, and the processor owns every phase it fills for every
 * slot. The phases of one chunk: pre_process takes the host end of every slot (the ring of a
 * Streamed tensor) to the model tensor, the chunking and every conversion, on the thread where
 * the host end is produced (the thread that drives the Hard entries); then, on an inference
 * thread, anira feeds the State inputs, before_inference runs, anira crosses the edge into the
 * backend's domain, the engine runs, anira crosses back, after_inference runs, anira captures
 * the State outputs; then post_process takes the model tensors back to the host end. A processor
 * never crosses a domain: every phase works in the host domain of the slot. reset runs for the
 * first chunk of a new stream (after prepare, after anira_handler_reset), before that chunk's
 * pre_process and on its thread, with the chunk's context in ANIRA_PHASE_RESET, where the
 * accessors answer the role only: what the Prepared keeps between chunks (a resampler, an overlap
 * buffer, a filter's history) starts over there.
 *
 * A processor states the phases it fills in phases(), which a subclass must define. The C
 * descriptor tells a filled phase from a NULL one: a NULL pre_process or post_process slot
 * means anira's default body runs (the window pop or push of every Streamed slot), a filled
 * slot means this processor owns the phase and composes what it does not handle itself by calling
 * the default through the base class ("call super"): Prepared::pre_process(ctx) is
 * anira_processor_default_pre_process, Prepared::post_process(ctx) is
 * anira_processor_default_post_process. A virtual function is never NULL, so the mask says which
 * of the four phases and reset this processor takes part in: only those reach the descriptor, the
 * others stay NULL and are never called (a Prepared that overrides reset names k_reset, else its
 * reset is never called).
 *
 * realtime_phases() is the processor's real-time promise, per phase
 * (anira_processor_desc::realtime_phases), in the bits of phases(): the bit of a phase says that
 * phase allocates nothing, locks nothing and blocks on nothing; the default promises nothing.
 * anira_handler_prepare checks the promise against the placement: every filled phase that the
 * contract runs on the driver thread must carry its bit, else prepare fails with
 * ANIRA_ERROR_CONFIG naming the phase. Under a Hard contract those are pre_process, post_process
 * and reset, so a processor of inference hooks alone needs no promise, unless the contract runs
 * the handler inline or hybrid (Hard::execution ANIRA_EXECUTION_INLINE, ANIRA_EXECUTION_HYBRID),
 * which puts before_inference and after_inference on the driver thread too (under hybrid on the
 * inference threads at the same time; under ANIRA_EXECUTION_AUTO a filled hook without its
 * bit keeps the handler on worker instead); a promised phase that is not filled is no error. In a
 * build of anira with RealtimeSanitizer a promised phase runs inside its scope on whichever thread
 * runs it, a phase without its bit outside it. A processor whose bodies are all real-time says so
 * in one line: realtime_phases() returns phases().
 * The phase functions and reset are noexcept (an override that throws does not compile without it,
 * and terminates with it) and carry no real-time attribute of their own; everything
 * ProcessorContext, RingView and Tensor offer is nonblocking, so a body that keeps its promise is
 * composed of those calls. A status other than ANIRA_OK fails the chunk: the status goes into
 * anira_handler_rt_error with one latched record naming the phase, and the chunk delivers zeros at
 * its stream position.
 *
 * Why the ownership spelling: the Prepared is polymorphic and lives on the heap; prepare
 * returns a std::unique_ptr because anira is its one owner from then on (the trampoline
 * releases it into the C out_prepared on success; a refused prepare destroys nothing that was
 * not returned); the registration is a std::shared_ptr because it IS shared, by the pipeline
 * and every handler created from it.
 *
 * A processor has no name: a Pipeline holds one, so a name would identify nothing; every record
 * about it says "the processor", and the consumer column of its anira_plan_ext rows reads
 * "processor". Its optional id (the constructor's) names its inference hooks for the model's
 * figure, which a prepare's warm-up pass measures with them: processors of one id share it.
 */
class Processor {
public:
    /// The bit of one phase in phases() and realtime_phases(), ANIRA_PHASE_BIT(phase).
    static constexpr uint32_t phase_bit(anira_phase phase) noexcept {
        return uint32_t{1} << static_cast<uint32_t>(phase);
    }
    static constexpr uint32_t k_pre_process = uint32_t{1} << ANIRA_PHASE_PRE_PROCESS;
    static constexpr uint32_t k_post_process = uint32_t{1} << ANIRA_PHASE_POST_PROCESS;
    static constexpr uint32_t k_before_inference = uint32_t{1} << ANIRA_PHASE_BEFORE_INFERENCE;
    static constexpr uint32_t k_after_inference = uint32_t{1} << ANIRA_PHASE_AFTER_INFERENCE;
    /// reset: its Prepared overrides reset, which is called only with this bit in phases().
    static constexpr uint32_t k_reset = uint32_t{1} << ANIRA_PHASE_RESET;
    /// Every bit phases() and realtime_phases() may carry.
    static constexpr uint32_t k_all_phases =
        k_pre_process | k_post_process | k_before_inference | k_after_inference | k_reset;

    /**
     * @brief One handler's prepared processor: what Processor::prepare returns, the C prepared
     * pointer as a class. The four phases and reset run on it, for that handler's chunks alone, and
     * what the processor keeps per handler lives here. Created by prepare on the main thread (it
     * may allocate there), deleted by anira at the C unprepare (the next anira_handler_prepare of
     * the handler, once the old session is released, or anira_handler_destroy), after the last
     * phase call; never copied, never moved.
     */
    class Prepared {
    public:
        Prepared() = default;
        virtual ~Prepared() = default;
        Prepared(const Prepared&) = delete;
        Prepared& operator=(const Prepared&) = delete;
        Prepared(Prepared&&) = delete;
        Prepared& operator=(Prepared&&) = delete;

        /// ANIRA_PHASE_PRE_PROCESS, on the thread where the host end is produced (the driver
        /// thread under a Hard contract): takes the host end of every slot to its model tensor.
        /// The base class is the default fill (anira_processor_default_pre_process).
        virtual anira_status pre_process(ProcessorContext& ctx) noexcept {
            return anira_processor_default_pre_process(ctx.native());
        }
        /// ANIRA_PHASE_POST_PROCESS, on the thread where the host end is consumed: takes the
        /// model tensor of every output slot back to its host end. The base class is the default
        /// push (anira_processor_default_post_process).
        virtual anira_status post_process(ProcessorContext& ctx) noexcept {
            return anira_processor_default_post_process(ctx.native());
        }
        /// ANIRA_PHASE_BEFORE_INFERENCE, on the thread that runs the inference (an inference
        /// thread, or the driver thread of an inline or hybrid handler, which needs its bit in
        /// realtime_phases) behind the State feed and ahead of the edge into the backend's
        /// domain. The base class does nothing.
        virtual anira_status before_inference(ProcessorContext& /*ctx*/) noexcept {
            return ANIRA_OK;
        }
        /// ANIRA_PHASE_AFTER_INFERENCE, on the thread that runs the inference (as
        /// before_inference) behind the edge out of the backend's domain and ahead of the State
        /// capture. The base class does nothing.
        virtual anira_status after_inference(ProcessorContext& /*ctx*/) noexcept {
            return ANIRA_OK;
        }
        /// ANIRA_PHASE_RESET: the first chunk of a new stream (after prepare, after
        /// anira_handler_reset), before that chunk's pre_process, on its thread, never
        /// mid-stream; the context answers the role only (a ring or a tensor asked here is
        /// refused and recorded). What this object keeps between chunks starts over. The base
        /// class does nothing.
        virtual void reset(ProcessorContext& /*ctx*/) noexcept {}
    };

    Processor() = default;
    /// A processor with an id (anira_processor_desc::id), a reverse-URI name: what its
    /// before_inference and after_inference are for the model's figure. A prepare's warm-up pass
    /// times those hooks with the engine call (and each on its own, for the plan row's
    /// before_inference_ms and after_inference_ms), so every handler whose processor gives the
    /// same id shares one figure of the model (identical plugins report identical latency);
    /// without an id, a processor that fills an inference hook measures its own. A processor
    /// without inference hooks needs none.
    explicit Processor(std::string id) : m_id(std::move(id)) {}
    virtual ~Processor() = default;
    Processor(const Processor&) = delete;
    Processor& operator=(const Processor&) = delete;
    Processor(Processor&&) = delete;
    Processor& operator=(Processor&&) = delete;

    /// The id the constructor took; empty for none.
    const std::string& id() const noexcept { return m_id; }

    /// The phases this processor fills: an OR of k_pre_process, k_post_process, k_before_inference,
    /// k_after_inference and k_reset (a Prepared that overrides reset names k_reset, else its reset
    /// is never called). Read once, when the processor is added to a Pipeline; 0 is a processor of
    /// prepare, unprepare and release alone.
    virtual uint32_t phases() const noexcept = 0;
    /// The processor's real-time promise, per phase, written into
    /// anira_processor_desc::realtime_phases by Pipeline::add_processor: an OR of the k_* bits of
    /// phases() whose bodies allocate nothing, lock nothing and block on nothing; 0 (the default)
    /// promises nothing. Every filled phase the contract runs on the driver thread must carry its
    /// bit, else anira_handler_prepare refuses the processor with ANIRA_ERROR_CONFIG naming the
    /// phase: under a Hard contract k_pre_process, k_post_process and k_reset, so one of
    /// before_inference and after_inference alone needs no promise there, unless the handler runs
    /// inline (k_before_inference and k_after_inference then too). A promised phase that is
    /// not filled is no error; a processor whose bodies are all real-time returns phases(). Read
    /// once, when the processor is added to a Pipeline.
    virtual uint32_t realtime_phases() const noexcept { return 0; }
    /// The extensions the processor reads at prepare, as "<host>:<kind>" strings (hosts:
    /// tensor_spec, model, model_config, context, contract); they join the consumed-or-fail
    /// walk. Read once, when the processor is added; the strings are copied.
    virtual std::span<const char* const> consumed_kinds() const noexcept { return {}; }

    /// Called once per Pipeline::add_processor of this processor, by the first
    /// anira_handler_prepare of a handler of that pipeline, on its caller's thread ([main-thread];
    /// it may allocate), before that handler's prepare, with the facts of the core in effect (the
    /// level, the two thread groups' sizes, the handler's context, whose capabilities are legal to
    /// query). What the processor keeps for its whole registration (a lookup table, a thread of its
    /// own) is built here, as a member of the object. It may throw, as prepare may: the status
    /// fails that anira_handler_prepare, the registration counts as uninitialised, and the next
    /// prepare calls init again. The base class does nothing.
    virtual void init(const InitInfo& /*info*/) {}
    /// Called by anira_handler_prepare on its caller's thread after the plan report is built,
    /// once per prepare of each handler ([main-thread]; it may allocate): returns the Prepared
    /// that runs the phases for that handler, sized by the record (its num_entries for a
    /// per-chunk scratch, its templates for the tensors), which anira owns from then on. Of
    /// anira it may call the [callback-safe] entries, the handler's getters and the two Static
    /// entries, never prepare, destroy or a Hard entry. It may throw: an anira::Error fails the
    /// prepare with its status, std::bad_alloc with ANIRA_ERROR_OUT_OF_MEMORY, anything else
    /// with ANIRA_ERROR_INTERNAL, and what() goes to the log (group "anira.hpp"), since the C
    /// callback has no error record; a null return fails it with ANIRA_ERROR_INTERNAL, since
    /// nothing could run the phases. A refused prepare leaves the handler unprepared and
    /// deletes nothing that was not returned.
    virtual std::unique_ptr<Prepared> prepare(const PrepareInfo& info) = 0;
    /// Called once per Pipeline::add_processor of this processor, when the last pipeline or handler
    /// that carries it dies, on the thread of that destroy ([main-thread]), after every Prepared of
    /// it was deleted, whether or not init ever ran; no callback of that chain runs afterwards.
    /// The object itself lives as long as a shared_ptr to it does.
    virtual void release() noexcept {}

private:
    std::string m_id;
};

namespace detail {

/**
 * @brief The C callbacks of a Processor added to a Pipeline. user_data is a heap-allocated
 * std::shared_ptr<Processor>, so the control block keeps the registration alive for as long as a
 * carrier of the descriptor exists; release deletes it, exactly once. prepared is the
 * Processor::Prepared of one handler, released from prepare's unique_ptr into the C out_prepared
 * and deleted at unprepare, exactly once per successful prepare.
 */
struct ProcessorTrampolines {
    static Processor& processor_of(void* user_data) noexcept {
        return **static_cast<std::shared_ptr<Processor>*>(user_data);
    }
    static Processor::Prepared& prepared_of(void* prepared) noexcept {
        return *static_cast<Processor::Prepared*>(prepared);
    }

    // The four phase trampolines and the reset carry no real-time attribute, like the C
    // typedefs: the promise is the processor's realtime_phases(), not a property of the type. They
    // run on the handler's Prepared; the registration in user_data is not read on a per-chunk path.
    static anira_status ANIRA_CALL pre_process(const anira_processor_ctx* ctx,
                                               void* prepared,
                                               void* /*user_data*/) noexcept {
        ProcessorContext context(ctx);
        return prepared_of(prepared).pre_process(context);
    }
    static anira_status ANIRA_CALL post_process(const anira_processor_ctx* ctx,
                                                void* prepared,
                                                void* /*user_data*/) noexcept {
        ProcessorContext context(ctx);
        return prepared_of(prepared).post_process(context);
    }
    static anira_status ANIRA_CALL before_inference(const anira_processor_ctx* ctx,
                                                    void* prepared,
                                                    void* /*user_data*/) noexcept {
        ProcessorContext context(ctx);
        return prepared_of(prepared).before_inference(context);
    }
    static anira_status ANIRA_CALL after_inference(const anira_processor_ctx* ctx,
                                                   void* prepared,
                                                   void* /*user_data*/) noexcept {
        ProcessorContext context(ctx);
        return prepared_of(prepared).after_inference(context);
    }
    static void ANIRA_CALL reset(const anira_processor_ctx* ctx,
                                 void* prepared,
                                 void* /*user_data*/) noexcept {
        ProcessorContext context(ctx);
        prepared_of(prepared).reset(context);
    }

    /// A throw never crosses the C boundary: it becomes the status, and its text a log line.
    static anira_status ANIRA_CALL init(const anira_init_info* info, void* user_data) noexcept {
        try {
            processor_of(user_data).init(InitInfo(info));
            return ANIRA_OK;
        } catch (const Error& error) {
            log_throw("init", error.what());
            return failed(error.status) ? error.status : ANIRA_ERROR_INTERNAL;
        } catch (const std::bad_alloc& error) {
            log_throw("init", error.what());
            return ANIRA_ERROR_OUT_OF_MEMORY;
        } catch (const std::exception& error) {
            log_throw("init", error.what());
            return ANIRA_ERROR_INTERNAL;
        } catch (...) {
            log_throw("init", "an exception that is no std::exception");
            return ANIRA_ERROR_INTERNAL;
        }
    }

    /// A throw never crosses the C boundary: it becomes the status, and its text a log line. On
    /// success the Prepared leaves the unique_ptr for the C out_prepared, anira's from then on;
    /// a throw destroys nothing that was not returned, and a null return is ANIRA_ERROR_INTERNAL.
    static anira_status ANIRA_CALL prepare(const anira_prepare_info* info,
                                           void* user_data,
                                           void** out_prepared) noexcept {
        Processor& processor = processor_of(user_data);
        try {
            std::unique_ptr<Processor::Prepared> prepared = processor.prepare(PrepareInfo(info));
            if (prepared == nullptr) {
                anira_log(
                    ANIRA_LOG_ERROR,
                    "anira.hpp",
                    "the processor's prepare returned no Prepared: nothing can run the phases");
                return ANIRA_ERROR_INTERNAL;
            }
            *out_prepared = prepared.release();
            return ANIRA_OK;
        } catch (const Error& error) {
            log_throw("prepare", error.what());
            return failed(error.status) ? error.status : ANIRA_ERROR_INTERNAL;
        } catch (const std::bad_alloc& error) {
            log_throw("prepare", error.what());
            return ANIRA_ERROR_OUT_OF_MEMORY;
        } catch (const std::exception& error) {
            log_throw("prepare", error.what());
            return ANIRA_ERROR_INTERNAL;
        } catch (...) {
            log_throw("prepare", "an exception that is no std::exception");
            return ANIRA_ERROR_INTERNAL;
        }
    }

    /// The Prepared of one handler, back from the C lifecycle: deleted here, once.
    static void ANIRA_CALL unprepare(void* prepared, void* /*user_data*/) noexcept {
        std::unique_ptr<Processor::Prepared> holder(static_cast<Processor::Prepared*>(prepared));
        holder.reset();
    }

    static void ANIRA_CALL release(void* user_data) noexcept {
        const std::unique_ptr<std::shared_ptr<Processor>> holder(
            static_cast<std::shared_ptr<Processor>*>(user_data));
        (*holder)->release();
    }

private:
    /// Formats into a fixed buffer: nothing here may throw inside the handler of a throw.
    static void log_throw(const char* slot, const char* what) noexcept {
        std::array<char, ANIRA_ERROR_MESSAGE_CAPACITY> text{};
        std::snprintf(text.data(), text.size(), "the processor's %s threw: %s", slot, what);
        anira_log(ANIRA_LOG_ERROR, "anira.hpp", text.data());
    }
};

}  // namespace detail

// ---- engines (section 7) -------------------------------------------------------------------

/**
 * @brief How a custom engine passes one slot to its runtime, as the plan report states it
 * (anira_engine_edge of anira/abi/engine.h): where the bytes go, and why. Engine::Loaded::edge
 * returns it; the mover follows from the class (the engine's code moves whatever moves, nobody
 * on a zero-copy edge).
 */
// NOLINTBEGIN(readability-identifier-naming) the aggregate spells anira_engine_edge's field names
struct EngineEdge {
    anira_edge_class edge_class = ANIRA_EDGE_ZERO_COPY;
    /// Why the edge is what it is: static storage or a member of the Loaded (anira copies it
    /// before the call returns); nullptr with nothing to say.
    const char* reason = nullptr;
};
// NOLINTEND(readability-identifier-naming)

/**
 * @brief The record an Engine's load receives, anira_engine_load_info of anira/abi/engine.h as
 * views. Valid for the duration of load: the spans and the model die with the call, so an
 * engine copies what it keeps (the templates, the names, what it loads from the row's path or
 * bytes).
 */
class EngineLoadInfo {
public:
    explicit EngineLoadInfo(const anira_engine_load_info* info) noexcept : m_info(info) {}

    /// This engine's entry in the variant's model list: the row whose path or bytes the engine
    /// loads (model_path(row()), model_bytes(row())).
    uint32_t row() const noexcept { return m_info->row; }
    /// The variant, anira's own copy of the model configuration: read through the config
    /// getters of anira/abi/config.h during the call, never kept.
    const anira_model_config* model() const noexcept { return m_info->model; }
    /// anira_model_config_model_count: the entries of the variant.
    uint32_t model_count() const noexcept { return anira_model_config_model_count(m_info->model); }
    /// anira_model_config_model_engine: an entry's engine as the pair, ANIRA_ENGINE_CUSTOM with
    /// the id for a custom entry (the row's is the id this engine was registered under);
    /// {ANIRA_ENGINE_NONE, empty} for an index out of range. Valid for the duration of the call.
    EngineRef model_engine(uint32_t index) const noexcept {
        return detail::engine_ref([&](anira_engine* engine, const char** id) {
            return anira_model_config_model_engine(m_info->model, index, engine, id);
        });
    }
    /// anira_model_config_model_path: an entry's file, which anira never opens for a registered
    /// engine's row; empty for a bytes entry or an index out of range. Valid for the duration of
    /// the call.
    std::string_view model_path(uint32_t index) const noexcept {
        const char* path = anira_model_config_model_path(m_info->model, index);
        return path != nullptr ? std::string_view(path) : std::string_view();
    }
    /// anira_model_config_model_bytes: an entry's bytes, valid for the duration of the call;
    /// empty for a path entry or an index out of range.
    std::span<const std::byte> model_bytes(uint32_t index) const noexcept {
        const void* bytes = nullptr;
        std::size_t size = 0;
        if (anira_model_config_model_bytes(m_info->model, index, &bytes, &size) != ANIRA_OK ||
            bytes == nullptr) {
            return {};
        }
        return {static_cast<const std::byte*>(bytes), size};
    }
    /// One template per slot of the model's input list, State tensors included: the ENGINE side
    /// of the slot, the spec's dtype and the extents in the engine's order (the entry's layout
    /// applied) at the largest window a call runs, all-zero strides, ANIRA_DOMAIN_HOST, no memory
    /// (never dereferenced). What EngineContext::inputs will carry, minus the data. A Tensor is an
    /// anira_tensor with names on it (one size, standard layout), so the C array reads as one
    /// of Tensor.
    std::span<const Tensor> inputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<const Tensor*>(m_info->inputs), m_info->num_inputs};
    }
    /// The output twin.
    std::span<const Tensor> outputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<const Tensor*>(m_info->outputs), m_info->num_outputs};
    }
    /// The name each input slot binds to, in slot order: the entry's tensors record where it
    /// names the slot, else the canonical name. An engine whose side has names binds by these,
    /// and refuses load for a name its side does not have.
    std::span<const char* const> input_names() const noexcept {
        return {m_info->input_names, m_info->num_inputs};
    }
    /// The output twin.
    std::span<const char* const> output_names() const noexcept {
        return {m_info->output_names, m_info->num_outputs};
    }
    /// The shared call slots of this loaded model: the process calls that may run at once on
    /// them, each on its own instance below this count (EngineContext::instance), the model's
    /// max_instances for a stateless model; 0 for a model declared stateful or with a declared
    /// State pair, whose handlers are exclusive (PrepareInfo::exclusive at their prepare) and
    /// run on the executor their Prepared builds (PrepareInfo::own_executor), never on a
    /// shared slot, and for the model of an inline handler, which runs every call on its own
    /// executor too. A hybrid handler loads the stateless model's ordinary record with its
    /// shared slots, beside the executor its Prepared builds.
    uint32_t instances() const noexcept { return m_info->instances; }
    /// The provider this load is for, as the pair: a provider of the enum, or
    /// ANIRA_PROVIDER_CUSTOM with the custom provider's name in the engine's own vocabulary (an
    /// entry of providers()). A provider is part of the loaded model: two providers of one model
    /// are two loads, each its own Loaded. What a load cannot serve it refuses with
    /// ANIRA_ERROR_NOT_SUPPORTED (the handler checked the plan's provider against providers()
    /// at create; a device missing at run time is the load's to report). Valid for the
    /// duration of the call.
    ProviderRef provider() const noexcept {
        return ProviderRef{.kind = static_cast<Provider>(m_info->provider),
                           .id = m_info->provider_id != nullptr
                                     ? std::string_view(m_info->provider_id)
                                     : std::string_view()};
    }
    /// The provider options of this backend: the set of the context config's
    /// "provider_options" extension for the engine on this provider (ext::ProviderOptions), as
    /// two parallel spans of the keys and the values in the engine's own vocabulary. Handed to
    /// an Engine whose consumed_kinds() lists "context:provider_options" and empty otherwise
    /// (a set for an Engine that does not list it is refused at anira_handler_create, naming
    /// the backend). The options are part of the loaded model: two contexts with different
    /// options for one backend load twice. Valid for the duration of the call.
    std::span<const char* const> option_keys() const noexcept {
        return {m_info->option_keys, m_info->num_options};
    }
    /// The values, one per key.
    std::span<const char* const> option_values() const noexcept {
        return {m_info->option_values, m_info->num_options};
    }

    const anira_engine_load_info* native() const noexcept { return m_info; }

private:
    const anira_engine_load_info* m_info;
};

/**
 * @brief What a process or reset call of an Engine::Prepared sees: a view of the
 * anira_engine_ctx anira fills on its own stack for the call, the engine's twin of
 * ProcessorContext. The tensors are in the record, one descriptor per slot of either side in slot
 * order (the tensor's position in the model configuration's input or output list, State
 * tensors included), over the memory the engine reads and writes. Valid until the callback
 * returns, and never kept beyond it. The engine rule of anira/abi/engine.h binds here: read
 * every extent and every memory handle from the tensors of THIS call, never from a value kept
 * at prepare, and never assume a tensor is anira's own buffer (the halves of a declared State
 * pair alternate between two buffers, unless the engine's flags() carry
 * ANIRA_ENGINE_FLAG_STATE_ALIAS, where one stable buffer is both halves of every call and the
 * engine updates it in place; a later pre-release hands a caller's Buffer tensor over in
 * place).
 *
 * [inference-thread]: every method is noexcept, allocates nothing and reads one field of the
 * record.
 */
class EngineContext {
public:
    /// Wraps the record a process or reset call received; never NULL (anira hands out none).
    explicit EngineContext(const anira_engine_ctx* ctx) noexcept : m_ctx(ctx) {}

    /// The shared slot of the loaded model this call runs on, 0 .. EngineLoadInfo::instances
    /// - 1; never two calls at once on one instance. 0 for a call on the Prepared's own
    /// executor (own_executor()), which claimed no slot: per-slot state indexed by the instance
    /// is read only behind a check of own_executor().
    uint32_t instance() const noexcept { return m_ctx->instance; }
    /// The chunk's position in the handler's chunk pool (ProcessorContext::entry of the same
    /// chunk).
    uint32_t entry() const noexcept { return m_ctx->entry; }
    /// ANIRA_TICKET_INVALID under a Hard contract; the job's ticket under an Async one.
    anira_ticket ticket() const noexcept { return m_ctx->ticket; }
    /// Per-call flags: ANIRA_ENGINE_CALL_OWN_EXECUTOR for a call on the Prepared's own executor,
    /// ANIRA_ENGINE_CALL_DISCONTINUITY where a break comes ahead of the chunk.
    uint32_t flags() const noexcept { return m_ctx->flags; }
    /// The chunk's continuity (D32): anira_engine_ctx::sequence and the
    /// ANIRA_ENGINE_CALL_DISCONTINUITY bit of flags (see Continuity).
    Continuity continuity() const noexcept {
        return Continuity{.sequence = m_ctx->sequence,
                          .discontinuity = (m_ctx->flags & ANIRA_ENGINE_CALL_DISCONTINUITY) != 0U};
    }
    /// Whether ANIRA_ENGINE_CALL_OWN_EXECUTOR is set: the call runs on the executor the Prepared
    /// built as its own (PrepareInfo::own_executor at its prepare) and claimed no shared slot.
    /// (exclusive() in 3.0.0-alpha.3.)
    bool own_executor() const noexcept {
        return (m_ctx->flags & ANIRA_ENGINE_CALL_OWN_EXECUTOR) != 0U;
    }
    /// What this loaded model's load handed back (the C loaded pointer): for an anira::Engine
    /// the Engine::Loaded the call runs on, which its Prepared holds already.
    void* loaded() const noexcept { return m_ctx->loaded; }
    /// The model's input list, State tensors included: the descriptors over the memory the
    /// engine reads, the spec's dtype and the engine-side extents of the load record's
    /// templates, with the data.
    std::span<const Tensor> inputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<const Tensor*>(m_ctx->inputs), m_ctx->num_inputs};
    }
    /// The output twin, over the memory the engine writes.
    std::span<Tensor> outputs() const noexcept {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-static-cast-downcast) a Tensor is the record
        return {static_cast<Tensor*>(m_ctx->outputs), m_ctx->num_outputs};
    }

    const anira_engine_ctx* native() const noexcept { return m_ctx; }

private:
    const anira_engine_ctx* m_ctx;
};

namespace detail {
struct EngineHandle;
struct EngineTrampolines;
}  // namespace detail

/**
 * @brief A custom engine as a class: the engine object. Subclass it, construct it with its
 * reverse-URI id (Engine(std::string id)), add it to a Pipeline (Pipeline::add_engine), and name
 * the id on a model entry
 * (ModelConfig::add_model_path(id, path)): that entry is then a plan like a built-in engine's,
 * ANIRA_ENGINE_CUSTOM with the id wherever the engine-provider pair travels. It is
 * anira_engine_desc with virtual functions in place of the function pointers, and the
 * semantics are those of anira/abi/engine.h, whose lifecycle it follows, the processor's lifecycle
 * with one level more and the same words (Processor, Processor::Prepared). The object is the
 * engine's identity and its id the engine's name, as an anira_custom_engine and its id are in C:
 * the first Pipeline::add_engine of an object creates its C engine under the id (flags(),
 * consumed_kinds() and providers() are read then, once), and every later addition of the
 * same object, on another Pipeline, adds that same C engine for as long as anything holds it
 * (a Pipeline, a handler created from one, a loaded model in the pool: the object keeps a
 * detached handle of it, anira_custom_engine_detach). The levels, from
 * the outermost in: init() is called once per C engine, by the first anira_handler_prepare
 * that reaches it, with the facts of the core in effect (InitInfo); load() is called once per
 * loaded model anira pools and returns that model's Engine::Loaded, the C lifecycle's loaded
 * pointer as a class: the weights live there, with the shared executors of its instances;
 * Loaded::prepare() is called once per handler that runs the model and returns that handler's
 * Engine::Prepared, the C prepared pointer as a class: process and reset run on it, so what a
 * handler keeps for itself (the executor of its own PrepareInfo::own_executor asks for,
 * whose calls claim no shared instance, and an exclusive handler's state per stream) is a
 * member of the Prepared, and what every handler shares a member of the Loaded;
 * nothing an inference needs is a member of the Engine. Two handlers share one Loaded and its
 * instances when they run the same Engine object on an equal model configuration resolved to
 * equal tensors, whichever Pipelines they were created from (two Engine objects never share),
 * a stateful model included: it is loaded once, with no shared instance, and every handler of
 * it is exclusive (PrepareInfo::exclusive). So instances of one plugin that share a model load
 * it once when they register one Engine object, kept by the plugin for the whole binary. anira
 * owns the Prepared from prepare on and deletes it at the C unprepare (the handler's next
 * prepare or its destroy, on the thread of that entry, after its in-flight inferences have
 * drained), the Loaded from load on and deletes it at the C unload (when the last handler
 * holding it is re-prepared or destroyed, after every Prepared over it); release() runs once
 * per C engine, when the last reference to it dies, after every Loaded was deleted, whether or
 * not init ever ran.
 *
 * anira never opens a registered row's path or reads its bytes: load does, through the record
 * (EngineLoadInfo::model_path(row()), model_bytes(row()), the config getters on the variant),
 * and binds the slots by the names the record carries where its side has names, so every slot
 * of the plan reports ANIRA_BINDING_ENGINE. process runs on an inference thread, or on the
 * driver thread of an inline or hybrid handler (Hard::execution ANIRA_EXECUTION_INLINE or
 * ANIRA_EXECUTION_HYBRID, whose inference threads run its other chunks at once: inside the host's
 * Hard entry, and in its prepare's warm-up pass on the preparing thread), in
 * ANIRA_PHASE_INFERENCE, over an EngineContext, on the shared instance the context names or,
 * for a call with EngineContext::own_executor(), on the executor the Prepared built as its own (the
 * two kinds of one handler may run at once); it may block
 * and must not allocate per call. reset runs for an exclusive handler at the first inference
 * of a new stream (after prepare, after anira_handler_reset), with that inference's context, on
 * its thread, right before its process; a handler whose model is stateless is never reset. A status
 * other than ANIRA_OK from process fails the chunk: it lands in anira_handler_rt_error with one
 * latched record, anira zeroes the outputs, the chunk delivers zeros at its stream position, a
 * State pair keeps its last good value (an aliasing engine writes in place: what a failed call
 * left in the buffer is its own).
 *
 * flags() is the engine's promise (anira_engine_desc::flags): an OR of
 * ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, ANIRA_ENGINE_FLAG_REALTIME_SAFE,
 * ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_STATE_ALIAS, declared and reported in
 * anira_plan_info::engine_flags; the default promises nothing. A host that forces inline
 * execution runs an engine without ANIRA_ENGINE_FLAG_REALTIME_SAFE on its driver thread all the
 * same, with a Warning at prepare and its calls outside RealtimeSanitizer's scope (a plan of a
 * flexible window is dropped or refused instead: it needs ANIRA_ENGINE_FLAG_DYNAMIC_TIME and this
 * promise);
 * ANIRA_EXECUTION_AUTO chooses inline only where every plan's engine sets it. process and
 * reset are noexcept (an override that throws does not compile without it, and terminates with it)
 * and carry no real-time attribute of their own, like the C typedefs: whether process is real-time
 * is the flag, and everything EngineContext and Tensor offer is nonblocking, so a body that keeps
 * the promise is composed of those calls and the engine's own real-time code.
 *
 * Why the ownership spelling: the Loaded and the Prepared are polymorphic and live on the heap;
 * load and prepare return a std::unique_ptr because anira is their one owner from then on (the
 * trampoline releases it into the C out pointer on success; a refused call destroys nothing
 * that was not returned); the Engine is a std::shared_ptr because it IS shared, by every
 * pipeline it is registered on and every handler created from them: its C engine holds a copy
 * until release.
 */
class Engine {
public:
    /**
     * @brief One handler's prepared handle over a loaded model: what Engine::Loaded::prepare
     * returns, the C prepared pointer as a class. process and reset run on it: a shared call on
     * the instance the context names (the Loaded's), a call with EngineContext::own_executor() on
     * the executor this object built at prepare as its own (PrepareInfo::own_executor),
     * the two kinds of one handler possibly at once. Created by prepare on the main thread (it may
     * allocate there), deleted by anira at the C unprepare (the handler's next prepare or its
     * destroy, or the InferenceHandler::remove_variant that takes its variant out), after the
     * last process and before the Loaded; never copied, never moved.
     */
    class Prepared {
    public:
        Prepared() = default;
        virtual ~Prepared() = default;
        Prepared(const Prepared&) = delete;
        Prepared& operator=(const Prepared&) = delete;
        Prepared(Prepared&&) = delete;
        Prepared& operator=(Prepared&&) = delete;

        /// ANIRA_PHASE_INFERENCE, on an inference thread or on the driver thread of an inline
        /// handler: one inference over the context's tensors, on ctx.instance() of the Loaded,
        /// or on this object's own executor when ctx.own_executor() (every call of an inline
        /// handler). May block, must not allocate per call; every extent and every
        /// memory handle from the context's tensors, never from load or prepare. Any status but
        /// ANIRA_OK fails the chunk (zeros at its stream position, the status latched in
        /// anira_handler_rt_error).
        virtual anira_status process(EngineContext& ctx) noexcept = 0;
        /// This plan's first inference of a new stream of an exclusive handler (after prepare,
        /// after anira_handler_reset; every plan is reset at its own first inference, a plan
        /// switch alone is no boundary), with that inference's context, on its thread, right
        /// before its process; never for a handler whose model is stateless, whatever its
        /// execution: the state this object keeps per stream starts over. The base class does
        /// nothing.
        virtual void reset(EngineContext& /*ctx*/) noexcept {}
    };

    /**
     * @brief One loaded model of the engine: what Engine::load returns, the C loaded pointer as
     * a class. The weights and the executors of the shared instances (EngineLoadInfo::instances
     * of them, never two calls at once on one) live here; prepare hands every handler that runs
     * the model its Prepared. Created by load on the main thread under the core's lifecycle
     * lock (it may allocate and read files there), deleted by anira at the C unload (when the
     * last handler holding the model is re-prepared or destroyed, or removes the last variant
     * that runs it), after every Prepared over it; never copied, never moved.
     */
    class Loaded {
    public:
        Loaded() = default;
        virtual ~Loaded() = default;
        Loaded(const Loaded&) = delete;
        Loaded& operator=(const Loaded&) = delete;
        Loaded(Loaded&&) = delete;
        Loaded& operator=(Loaded&&) = delete;

        /// Called by anira_handler_prepare on its caller's thread, once per handler that runs
        /// this model ([main-thread]; it may allocate), after the plan report is built, with
        /// the record the processor's prepare receives: returns the Prepared that runs the
        /// handler's inferences, which anira owns from then on. Under
        /// PrepareInfo::own_executor the Prepared builds one executor of its own: the calls with
        /// EngineContext::own_executor() run on it and claim no shared instance, every other call
        /// runs on the shared instance it names. Under PrepareInfo::exclusive (one executor of
        /// its own there) it also builds what the handler keeps per stream, which reset starts
        /// over. Of anira it may call the [callback-safe] entries,
        /// the handler's getters and the two Static entries, never a control entry (prepare,
        /// add_variant, remove_variant, destroy: ANIRA_ERROR_INVALID_STATE) or a Hard entry.
        /// InferenceHandler::add_variant calls it too, for the plans of the variant it adds to
        /// a prepared handler, beside the playing stream (ANIRA_PREPARE_LIVE in
        /// PrepareInfo::flags): process and reset keep running on the inference threads
        /// meanwhile, for the handler's other plans and on this Loaded's other Prepared
        /// objects; from inside such a prepare the getters answer and the two Static entries
        /// work, as they do on any thread beside the playing stream. The
        /// prepares of one Loaded never overlap, nor a prepare and the destruction of a Prepared
        /// of it (anira serialises them per loaded model; those of different loaded models may
        /// run at once). It may throw, as Engine::load may; a null return is
        /// ANIRA_ERROR_INTERNAL.
        virtual std::unique_ptr<Prepared> prepare(const PrepareInfo& info) = 0;

        /// How this model's engine passes one slot to its runtime (the input slot `slot` under
        /// `is_input`, else the output slot), for the plan report's slot rows and the
        /// contract's edge cost (anira_engine_edge_fn): called right after Engine::load
        /// returned this Loaded, once per slot, inputs first, on the same thread and under the
        /// same lock. `provider_rule` is what anira reports without a statement, the provider
        /// rule for the slot's direction, and the base returns it: zero-copy on
        /// ANIRA_PROVIDER_CPU and XNNPACK; on any other provider ANIRA_EDGE_UNIFIED_TRANSFER where
        /// its device computes in unified memory, ANIRA_EDGE_DEDICATED_TRANSFER where it has
        /// memory of its own, ANIRA_EDGE_UNKNOWN where no probe established which (the plan row's
        /// memory_kind, anira_memory_kind), the same class both ways, the reason saying which,
        /// what the probe saw and the direction's move (an input's upload, an output's
        /// readback). An engine that copies the slot into host memory of
        /// its own returns ANIRA_EDGE_COPY and why. It may throw, as load may: the prepare fails
        /// with the status, and the Loaded is deleted.
        virtual EngineEdge edge(bool /*is_input*/,
                                uint32_t /*slot*/,
                                const EngineEdge& provider_rule) const {
            return provider_rule;
        }
    };

    /// The engine object under its id: the reverse-URI name model entries name it by
    /// (ModelConfig::add_model_path(id, path)), which the plan report and every message about
    /// the engine carry, fixed for the object's life as anira_custom_engine_create fixes a C
    /// engine's. It is checked when the object's C engine is created, at its first
    /// registration: an id without a '.' or with the prefix "anira." is
    /// ANIRA_ERROR_INVALID_ARGUMENT there (anira.v2.custom excepted: the id of a 2.x custom
    /// backend, anira/compat/v2.hpp). The engines of one Pipeline have distinct ids; two
    /// objects may carry one id on two Pipelines (two instances of a plugin, each with its own
    /// engine) and never share a loaded model. They share the model's figure, which a prepare's
    /// warm-up pass measures, so that identical plugins report the same latency: an id names one
    /// implementation (anira.v2.custom excepted, whose figures stay per object).
    explicit Engine(std::string id) : m_id(std::move(id)) {}
    virtual ~Engine() = default;
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) = delete;
    Engine& operator=(Engine&&) = delete;

    /// The id the object was constructed with.
    const std::string& id() const noexcept { return m_id; }

    /// The engine's promises, written into anira_engine_desc::flags at registration: an OR of
    /// ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, ANIRA_ENGINE_FLAG_REALTIME_SAFE,
    /// ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_STATE_ALIAS; 0 (the default)
    /// promises nothing. A bit anira/abi/enums.h does not define is refused at registration
    /// with ANIRA_ERROR_INVALID_ARGUMENT. Read once, when the engine is registered.
    virtual uint32_t flags() const noexcept { return 0; }
    /// The extensions the engine reads at load, as "<host>:<kind>" strings (hosts:
    /// tensor_spec, model, model_config, context, contract); they join the consumed-or-fail
    /// walk for the entries of this engine, keyed by its id. Read once, when the engine is
    /// registered; the strings are copied.
    virtual std::span<const char* const> consumed_kinds() const noexcept { return {}; }
    /// The providers the engine serves, written into anira_engine_desc::providers at
    /// registration: exactly the listed ones (ANIRA_PROVIDER_CPU only if the list has "cpu").
    /// The JSON spellings of anira_provider ("cpu", "cuda", "webgpu", "vulkan", "directml",
    /// "coreml", "xnnpack") name a provider of the enum, any other string a custom provider in
    /// the engine's own vocabulary (the name a candidate's provider_id and a model entry's pin
    /// spell); "none" and "default" are refused. Empty (the default) serves ANIRA_PROVIDER_CPU
    /// alone; a candidate naming a provider the engine does not serve is
    /// ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create. Read once, when the engine is
    /// registered; the strings are copied. A provider is part of the loaded model: two
    /// providers of one model are two loads (EngineLoadInfo::provider, provider_id).
    virtual std::span<const char* const> providers() const noexcept { return {}; }
    /// Which of providers() are usable here, now, as a bitmask over the list (bit i set:
    /// providers()[i]; the mask covers the list alone, and an empty list serves the CPU path
    /// without a bit): the engine's
    /// own GetAvailableProviders, a device present, a library loaded. Called before init and
    /// any number of times, on the main thread ([main-thread]; it may log, must not call an
    /// entry that takes the core's lifecycle lock): at anira_handler_create, where every
    /// candidate's provider of the engine is checked against the answer (a declared provider
    /// the answer clears is ANIRA_ERROR_NOT_SUPPORTED, "declares provider 'x' but its query
    /// reports it unavailable here"), and at Pipeline::capabilities, which reports the
    /// engine's rows beside the context's. A handler's prepare uses the answer its create got
    /// and never calls query, whatever thread it runs on. The base answers every bit: every
    /// declared provider is usable. It may throw, as init may: the status fails the calling entry.
    virtual std::uint64_t query(const InitInfo& /*info*/) const { return ~std::uint64_t{0}; }

    /// Called once per C engine of this object, by the first anira_handler_prepare that reaches
    /// it (a row of the engine survives validation), under the core's lifecycle lock
    /// ([main-thread]; it may allocate and log, and may query the context's capabilities, but
    /// must not call an entry that takes that lock), before the engine's first load, with the
    /// facts of the core in effect: the level, the two thread groups' sizes, the handler's context.
    /// What the engine keeps for its whole life (a device context, a thread pool, a weights cache)
    /// is built here, as a member of the object. It may throw, as load may: the status fails
    /// that anira_handler_prepare, the C engine counts as uninitialised, and the next prepare
    /// calls init again. The base class does nothing.
    virtual void init(const InitInfo& /*info*/) {}
    /// Called by anira_handler_prepare on its caller's thread, once per loaded model anira
    /// pools ([main-thread], under the core's lifecycle lock, so it may allocate, read files
    /// and log, but must not call an entry that takes that lock: context create and destroy,
    /// handler create, destroy and prepare, anira_inference_thread_create, anira_shutdown,
    /// anira_release_core_if_idle): loads the row's model out of the record, binds the slots
    /// by the record's names and sizes the shared instances the record counts (none for a
    /// model whose handlers are exclusive), and returns the Loaded, which anira owns from then
    /// on. It may throw: an anira::Error fails the prepare with its status, std::bad_alloc with
    /// ANIRA_ERROR_OUT_OF_MEMORY, anything else with ANIRA_ERROR_INTERNAL, and what() goes to
    /// the log (group "anira.hpp"), since the C callback has no error record; a null return
    /// fails it with ANIRA_ERROR_INTERNAL, since nothing could run the inference. The handler's
    /// prepare then fails with the status, its message naming the engine, and unload is not
    /// called.
    virtual std::unique_ptr<Loaded> load(const EngineLoadInfo& info) = 0;
    /// Called once per C engine of this object, when the last reference to it dies (every
    /// Pipeline that registered it, every handler created from them, every loaded model), on
    /// the thread of that destroy ([main-thread]), after every Loaded of it was deleted,
    /// whether or not init ever ran; no callback of that C engine runs afterwards. A
    /// registration after that creates a new C engine, answered by a release of its own. The
    /// object itself lives as long as a shared_ptr to it does.
    virtual void release() noexcept {}

private:
    friend struct detail::EngineTrampolines;
    std::string m_id;
    /// The handle of this object's C engine, detached (anira_custom_engine_detach) once the
    /// C engine was added to its first Pipeline: it names the C engine for every later
    /// registration for as long as anything holds it (a Pipeline, a handler created from one,
    /// a loaded model in the pool) and keeps it alive no longer, since the C engine owns a
    /// shared_ptr to this object (its user_data) and a strong reference back would keep both
    /// alive forever. Reset by the C engine's release, so a registration after that creates a
    /// new C engine. Guarded by m_handle_mutex: two plugin instances may register one object
    /// from two threads, and the release runs on the thread of the last destroy.
    std::mutex m_handle_mutex;
    std::shared_ptr<detail::EngineHandle> m_handle;
};

namespace detail {

/**
 * @brief The handle of the C engine of an Engine object (anira_custom_engine): a reference
 * until Pipeline::add_engine detached it, a name afterwards; freed at destruction. Held
 * by the object (Engine::m_handle) until the C engine's release, and by a registration for
 * the duration of its addition.
 */
struct EngineHandle {
    EngineHandle() = default;
    ~EngineHandle() { anira_custom_engine_destroy(m_engine); }
    EngineHandle(const EngineHandle&) = delete;
    EngineHandle& operator=(const EngineHandle&) = delete;
    EngineHandle(EngineHandle&&) = delete;
    EngineHandle& operator=(EngineHandle&&) = delete;

    anira_custom_engine* m_engine = nullptr;
};

/**
 * @brief The C callbacks of an Engine added through Pipeline::add_engine, and the C
 * engine of an Engine object (handle_of). user_data is a heap-allocated std::shared_ptr<Engine>,
 * so the control block keeps the object alive for as long as the C engine exists; release
 * deletes it, exactly once per C engine. loaded is the Engine::Loaded of one loaded model,
 * released from load's unique_ptr into the C out_loaded and deleted at unload; prepared the
 * Engine::Prepared of one handler on it, released from prepare's unique_ptr into the C
 * out_prepared and deleted at unprepare, exactly once per successful call each.
 */
struct EngineTrampolines {
    /// The C engine of `engine`: the one its handle names while anything holds it, else a new
    /// one (anira_custom_engine_create) under the object's id, whose descriptor is read from the
    /// object now: flags(), consumed_kinds(), providers(), the ten slots. A new C engine's
    /// handle keeps it alive until Pipeline::add_engine added it and detached the handle
    /// (a refused addition detaches too, so the C engine goes again and release answers it).
    /// @throws Error when the C entry refuses the id (no reverse-URI name, or anira's own) or
    /// the descriptor (a flags() bit anira/abi/enums.h does not define); a refused create keeps
    /// no copy of the object and never calls its release.
    static std::shared_ptr<EngineHandle> handle_of(const std::shared_ptr<Engine>& engine) {
        const std::scoped_lock<std::mutex> lock(engine->m_handle_mutex);
        if (engine->m_handle != nullptr) { return engine->m_handle; }
        const std::span<const char* const> kinds = engine->consumed_kinds();
        const std::span<const char* const> providers = engine->providers();
        anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
        desc.consumed_kinds = kinds.empty() ? nullptr : kinds.data();
        desc.num_consumed_kinds = static_cast<uint32_t>(kinds.size());
        desc.providers = providers.empty() ? nullptr : providers.data();
        desc.num_providers = static_cast<uint32_t>(providers.size());
        desc.flags = engine->flags();  // the C entry refuses a bit it does not define
        // The shared lifecycle, every slot filled: process and reset on the handler's Prepared,
        // prepare returning it and unprepare deleting it, load returning the Loaded and unload
        // deleting it, init and release for the C engine.
        desc.process = &process;
        desc.reset = &reset;
        desc.prepare = &prepare;
        desc.unprepare = &unprepare;
        desc.load = &load;
        desc.unload = &unload;
        desc.init = &init;
        desc.release = &release;
        desc.query = &query;
        desc.edge = &edge;
        // The C engine owns the copy from a successful create on and deletes it in release; a
        // refused create never calls release, so the copy dies here with the throw. The handle
        // exists first, so that nothing between the create and its owner can leak the engine.
        auto holder = std::make_unique<std::shared_ptr<Engine>>(engine);
        desc.user_data = holder.get();
        auto handle = std::make_shared<EngineHandle>();
        anira_error err{};
        check(anira_custom_engine_create(engine->id().c_str(), &desc, &handle->m_engine, &err),
              err);
        [[maybe_unused]] const std::shared_ptr<Engine>* const carried = holder.release();
        engine->m_handle = handle;
        return handle;
    }

    /// Whether `handle` still names `engine`'s C engine: false once that C engine was released
    /// (its last holder gone on another thread between a registration's lookup and its
    /// addition), which the registration answers with a fresh C engine.
    static bool still_named(Engine& engine, const std::shared_ptr<EngineHandle>& handle) {
        const std::scoped_lock<std::mutex> lock(engine.m_handle_mutex);
        return engine.m_handle == handle;
    }

    static Engine& engine_of(void* user_data) noexcept {
        return **static_cast<std::shared_ptr<Engine>*>(user_data);
    }
    static Engine::Loaded& loaded_of(void* loaded) noexcept {
        return *static_cast<Engine::Loaded*>(loaded);
    }
    static Engine::Prepared& prepared_of(void* prepared) noexcept {
        return *static_cast<Engine::Prepared*>(prepared);
    }

    // process and reset carry no real-time attribute, like the C typedefs: the promise is the
    // engine's flags(), not a property of the type. They run on the handler's Prepared; the
    // registration in user_data and the Loaded in the context are not read on a per-inference
    // path.
    static anira_status ANIRA_CALL process(const anira_engine_ctx* ctx,
                                           void* prepared,
                                           void* /*user_data*/) noexcept {
        EngineContext context(ctx);
        return prepared_of(prepared).process(context);
    }
    static void ANIRA_CALL reset(const anira_engine_ctx* ctx,
                                 void* prepared,
                                 void* /*user_data*/) noexcept {
        EngineContext context(ctx);
        prepared_of(prepared).reset(context);
    }

    /// A throw never crosses the C boundary: it becomes the status, and its text a log line.
    static anira_status ANIRA_CALL init(const anira_init_info* info, void* user_data) noexcept {
        return guarded("init", [&] {
            engine_of(user_data).init(InitInfo(info));
            return ANIRA_OK;
        });
    }
    /// The query: the object's query() as the bitmask, a throw the status.
    static anira_status ANIRA_CALL query(const anira_init_info* info,
                                         void* user_data,
                                         std::uint64_t* out_available) noexcept {
        return guarded("query", [&] {
            *out_available = engine_of(user_data).query(InitInfo(info));
            return ANIRA_OK;
        });
    }

    /// On success the Loaded leaves the unique_ptr for the C out_loaded, anira's from then on;
    /// a throw destroys nothing that was not returned, and a null return is ANIRA_ERROR_INTERNAL.
    static anira_status ANIRA_CALL load(const anira_engine_load_info* info,
                                        void* user_data,
                                        void** out_loaded) noexcept {
        return guarded("load", [&] {
            std::unique_ptr<Engine::Loaded> loaded =
                engine_of(user_data).load(EngineLoadInfo(info));
            if (loaded == nullptr) {
                anira_log(ANIRA_LOG_ERROR,
                          "anira.hpp",
                          "the engine's load returned no Loaded: nothing can run the inference");
                return ANIRA_ERROR_INTERNAL;
            }
            *out_loaded = loaded.release();
            return ANIRA_OK;
        });
    }

    /// The Loaded's statement for one slot, over the provider rule's edge the record arrives
    /// with; a call without a Loaded is ANIRA_ERROR_INTERNAL (an Engine always loads one).
    static anira_status ANIRA_CALL edge(void* loaded,
                                        uint32_t is_input,
                                        uint32_t slot,
                                        anira_engine_edge* out,
                                        void* /*user_data*/) noexcept {
        return guarded("edge", [&] {
            if (loaded == nullptr) {
                anira_log(ANIRA_LOG_ERROR,
                          "anira.hpp",
                          "the engine's edge statement was asked without a Loaded");
                return ANIRA_ERROR_INTERNAL;
            }
            const EngineEdge rule{.edge_class = static_cast<anira_edge_class>(out->edge_class),
                                  .reason = out->reason};
            const EngineEdge stated = loaded_of(loaded).edge(is_input != 0, slot, rule);
            out->edge_class = static_cast<uint32_t>(stated.edge_class);
            out->reason = stated.reason;
            return ANIRA_OK;
        });
    }

    /// The Loaded of one loaded model, back from the C lifecycle: deleted here, once.
    static void ANIRA_CALL unload(void* loaded, void* /*user_data*/) noexcept {
        std::unique_ptr<Engine::Loaded> holder(static_cast<Engine::Loaded*>(loaded));
        holder.reset();
    }

    /// On success the Prepared leaves the unique_ptr for the C out_prepared, anira's from then
    /// on; a throw destroys nothing that was not returned, and a null return is
    /// ANIRA_ERROR_INTERNAL, as is a call without a Loaded (an Engine always loads one).
    static anira_status ANIRA_CALL prepare(const anira_prepare_info* info,
                                           void* loaded,
                                           void* /*user_data*/,
                                           void** out_prepared) noexcept {
        return guarded("prepare", [&] {
            if (loaded == nullptr) {
                anira_log(ANIRA_LOG_ERROR,
                          "anira.hpp",
                          "the engine's prepare was called without a Loaded");
                return ANIRA_ERROR_INTERNAL;
            }
            std::unique_ptr<Engine::Prepared> prepared =
                loaded_of(loaded).prepare(PrepareInfo(info));
            if (prepared == nullptr) {
                anira_log(ANIRA_LOG_ERROR,
                          "anira.hpp",
                          "the engine's prepare returned no Prepared: nothing can run the "
                          "inference");
                return ANIRA_ERROR_INTERNAL;
            }
            *out_prepared = prepared.release();
            return ANIRA_OK;
        });
    }

    /// The Prepared of one handler, back from the C lifecycle: deleted here, once.
    static void ANIRA_CALL unprepare(void* prepared, void* /*user_data*/) noexcept {
        std::unique_ptr<Engine::Prepared> holder(static_cast<Engine::Prepared*>(prepared));
        holder.reset();
    }

    static void ANIRA_CALL release(void* user_data) noexcept {
        const std::unique_ptr<std::shared_ptr<Engine>> holder(
            static_cast<std::shared_ptr<Engine>*>(user_data));
        Engine& engine = **holder;
        {
            // The handle names this C engine no more: a later registration creates a new one.
            const std::scoped_lock<std::mutex> lock(engine.m_handle_mutex);
            engine.m_handle.reset();
        }
        engine.release();
    }

private:
    /// Runs `body` with the C boundary's rule: a throw becomes the status (an anira::Error its
    /// own, std::bad_alloc ANIRA_ERROR_OUT_OF_MEMORY, anything else ANIRA_ERROR_INTERNAL) and
    /// its text a log line naming the slot.
    template <class Body>
    static anira_status guarded(const char* slot, Body&& body) noexcept {
        try {
            return body();
        } catch (const Error& error) {
            log_throw(slot, error.what());
            return failed(error.status) ? error.status : ANIRA_ERROR_INTERNAL;
        } catch (const std::bad_alloc& error) {
            log_throw(slot, error.what());
            return ANIRA_ERROR_OUT_OF_MEMORY;
        } catch (const std::exception& error) {
            log_throw(slot, error.what());
            return ANIRA_ERROR_INTERNAL;
        } catch (...) {
            log_throw(slot, "an exception that is no std::exception");
            return ANIRA_ERROR_INTERNAL;
        }
    }

    /// Formats into a fixed buffer: nothing here may throw inside the handler of a throw.
    static void log_throw(const char* slot, const char* what) noexcept {
        std::array<char, ANIRA_ERROR_MESSAGE_CAPACITY> text{};
        std::snprintf(text.data(), text.size(), "the engine's %s threw: %s", slot, what);
        anira_log(ANIRA_LOG_ERROR, "anira.hpp", text.data());
    }
};

}  // namespace detail
// ---- pipeline (section 6) ------------------------------------------------------------------

/**
 * @brief The backends and edges a handler of one Pipeline sees on one Context: the context's
 * probed rows (Capabilities) and then one row per custom engine added to the pipeline
 * and provider it serves here: ANIRA_PROVIDER_CPU alone for an engine without a providers
 * list, else every declared provider its Engine::query reports usable
 * (anira_pipeline_capabilities_backends / anira_pipeline_capabilities_edge). Every call runs the
 * engines' queries; the built-in rows are the context's last probe's. The strings of the rows point
 * into the pipeline's engines and the context's store: valid while the Pipeline lives and until the
 * context's next probe.
 */
class PipelineCapabilities {
public:
    PipelineCapabilities(const anira_pipeline* pipeline, const anira_context* context) noexcept
        : m_pipeline(pipeline), m_context(context) {}

    /// The context's backends, then the custom engines' rows (ANIRA_ENGINE_CUSTOM with the
    /// engine's id). @throws Error with a query's status when an engine's query() throws.
    std::vector<BackendId> backends() const {
        return detail::enumerate<BackendId>(
            [this](uint32_t* count, BackendId* out) {
                return anira_pipeline_capabilities_backends(m_pipeline,
                                                            m_context,
                                                            sizeof(BackendId),
                                                            count,
                                                            out);
            },
            "anira_pipeline_capabilities_backends");
    }
    /// The row from domain `from` to backend `to`, the way an input goes: the context's
    /// registry for a built-in engine, the pipeline's for a custom one (engine_id set).
    /// @throws Error with ANIRA_ERROR_EDGE_UNREACHABLE when neither registry has such a row.
    anira_edge_info edge(Domain from, const BackendId& to) const {
        anira_edge_info row = detail::edge_query(from, to);
        detail::check(anira_pipeline_capabilities_edge(m_pipeline, m_context, &row),
                      "anira_pipeline_capabilities_edge");
        return row;
    }
    /// The row from backend `from` to domain `to`, the way an output goes, from the same
    /// registries.
    /// @throws Error with ANIRA_ERROR_EDGE_UNREACHABLE when neither registry has such a row.
    anira_edge_info edge(const BackendId& from, Domain to) const {
        anira_edge_info row = detail::edge_query(from, to);
        detail::check(anira_pipeline_capabilities_edge(m_pipeline, m_context, &row),
                      "anira_pipeline_capabilities_edge");
        return row;
    }

private:
    const anira_pipeline* m_pipeline;
    const anira_context* m_context;
};

/**
 * @brief An anira_pipeline with its lifetime: what a handler runs. Exactly one inference stage
 * (add_inference: the model configuration and its candidate backends), at most one Processor
 * around it (add_processor: the custom pre- and post-processing), and the custom engines of
 * the pipeline (add_engine). One member per C entry, named as the entry without its
 * anira_pipeline_ prefix. A custom engine belongs to the pipeline, not to a stage: it is one
 * more implementation the inference stage's model entries name by its id (Engine::id;
 * ModelConfig::add_model_path(id, path)) and its candidates resolve to. The pipeline holds the
 * C engine of every Engine object added to it, so another Pipeline adding the same object
 * reuses it, and handlers of both share loaded models. Move-only; copied by the handler that
 * takes it, engines included: an addition after a handler's create does not reach that
 * handler.
 */
class Pipeline {
public:
    /// An empty pipeline (anira_pipeline_create).
    /// @throws Error when the C entry refuses the call; the status says why.
    Pipeline() {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_pipeline_create(&m_pipeline, &err), err);
    }
    ~Pipeline() { anira_pipeline_destroy(m_pipeline); }
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&& other) noexcept : m_pipeline(std::exchange(other.m_pipeline, nullptr)) {}
    Pipeline& operator=(Pipeline&& other) noexcept {
        if (this != &other) {
            anira_pipeline_destroy(m_pipeline);
            m_pipeline = std::exchange(other.m_pipeline, nullptr);
        }
        return *this;
    }

    /**
     * @brief Adds the inference stage (anira_pipeline_add_inference): one model configuration,
     * which the pipeline copies, and its candidate backends (the form below takes several
     * variants). Empty candidates are the default
     * set: every engine this build carries on ANIRA_PROVIDER_CPU, every custom engine an entry
     * names (ANIRA_ENGINE_CUSTOM with its id), and every provider a model entry is pinned to,
     * on that entry's engine, so that a pinned entry runs on its pin and a neutral one on its
     * engine's home provider: the CPU path, or a custom engine's first listed provider when it
     * does not serve the CPU path; a plan its engine cannot use here is dropped.
     * @throws Error when the C entry refuses it: a second inference stage is ANIRA_ERROR_CONFIG;
     * a candidate whose provider is no value of anira_provider, carries a provider of the enum
     * and a provider_id at once, or an empty provider_id, is ANIRA_ERROR_INVALID_ARGUMENT.
     * Whether an engine serves a candidate's provider is anira_handler_create's question.
     */
    Pipeline& add_inference(const ModelConfig& model,
                            std::initializer_list<BackendId> candidates = {}) {
        const anira_model_config* const variant = model.native();
        add_inference_variants(std::span<const anira_model_config* const>(&variant, 1), candidates);
        return *this;
    }
    /**
     * @brief The inference stage over several variants (anira_pipeline_add_inference): models
     * of one form that differ in what they compute (other weights, another training of one
     * architecture) and in nothing the stream can see. One handler loads and measures them
     * together and runs them in one stream; the plan table spans them in this order
     * (anira_plan_info.variant is the position here), and InferenceHandler::set_plan switches
     * between them while audio runs. Free per variant: its model entries, layouts and binding
     * names, extensions, default engine and provider and the internal latency (the handler
     * reports the largest per output). max_instances is part of the form unless the handler is
     * exclusive (a stateful model or a declared State pair): the variants declare one value,
     * compared as declared (ANIRA_INSTANCES_AUTO matches ANIRA_INSTANCES_AUTO alone), because
     * the latency is computed for one instance count.
     * Empty candidates are the default set over the entries of every variant. A handler's
     * variants also change after its creation: InferenceHandler::add_variant and
     * remove_variant, on a prepared handler while its stream plays.
     * @throws Error as the single form does. That every variant has the form of the first is
     * the handler's question: ANIRA_ERROR_CONFIG from the InferenceHandler constructor and from
     * prepare, naming the variant, the slot and the property.
     */
    Pipeline& add_inference(
        std::initializer_list<std::reference_wrapper<const ModelConfig>> variants,
        std::initializer_list<BackendId> candidates) {
        std::vector<const anira_model_config*> natives;
        natives.reserve(variants.size());
        for (const ModelConfig& variant : variants) { natives.push_back(variant.native()); }
        add_inference_variants(natives, candidates);
        return *this;
    }

    /**
     * @brief Adds the pipeline's one Processor (anira_pipeline_add_processor), read once, here:
     * its phases(), realtime_phases() and consumed_kinds() fill an anira_processor_desc, and only
     * the phases of the mask reach it; its prepare runs per handler at anira_handler_prepare and
     * the Prepared it returns runs the phases and the reset of that handler until the C
     * unprepare deletes it. The pipeline's carrier holds a copy of the shared_ptr, which the
     * pipeline and every handler created from it share, so the object lives at least until the
     * last of them is destroyed, whatever the caller does with its own pointer;
     * Processor::release answers this addition once. The order relative to the inference stage
     * means nothing.
     * @throws Error ANIRA_ERROR_INVALID_STATE for a second processor; ANIRA_ERROR_INVALID_ARGUMENT
     * for a null one, or a phases() or realtime_phases() bit that names none of the four phases
     * and reset.
     */
    Pipeline& add_processor(const std::shared_ptr<Processor>& processor) {
        if (processor == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT,
                        "anira::Pipeline::add_processor: a null processor");
        }
        const uint32_t phases = processor->phases();
        if ((phases & ~Processor::k_all_phases) != 0U) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT,
                        "anira::Processor::phases: a bit that names none of the four phases "
                        "and reset");
        }
        const uint32_t realtime_phases = processor->realtime_phases();
        if ((realtime_phases & ~Processor::k_all_phases) != 0U) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT,
                        "anira::Processor::realtime_phases: a bit that names none of the four "
                        "phases and reset");
        }
        const std::span<const char* const> kinds = processor->consumed_kinds();
        anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
        desc.consumed_kinds = kinds.empty() ? nullptr : kinds.data();
        desc.num_consumed_kinds = static_cast<uint32_t>(kinds.size());
        desc.realtime_phases = realtime_phases;
        desc.id = processor->id().empty() ? nullptr : processor->id().c_str();  // copied
        // A NULL phase slot means "not taking part": only the phases of the mask are filled, so
        // that a processor of other phases leaves anira's default pre_process / post_process
        // running.
        if ((phases & Processor::k_pre_process) != 0U) {
            desc.pre_process = &detail::ProcessorTrampolines::pre_process;
        }
        if ((phases & Processor::k_post_process) != 0U) {
            desc.post_process = &detail::ProcessorTrampolines::post_process;
        }
        if ((phases & Processor::k_before_inference) != 0U) {
            desc.before_inference = &detail::ProcessorTrampolines::before_inference;
        }
        if ((phases & Processor::k_after_inference) != 0U) {
            desc.after_inference = &detail::ProcessorTrampolines::after_inference;
        }
        if ((phases & Processor::k_reset) != 0U) {
            desc.reset = &detail::ProcessorTrampolines::reset;
        }
        // The shared lifecycle: prepare returning the Prepared, unprepare deleting it, init and
        // release for the registration.
        desc.prepare = &detail::ProcessorTrampolines::prepare;
        desc.unprepare = &detail::ProcessorTrampolines::unprepare;
        desc.init = &detail::ProcessorTrampolines::init;
        desc.release = &detail::ProcessorTrampolines::release;
        // The carrier owns the copy from a successful add on and deletes it in release; a
        // refused add never calls release, so the copy dies here with the throw.
        auto holder = std::make_unique<std::shared_ptr<Processor>>(processor);
        desc.user_data = holder.get();
        anira_error err{};
        detail::check(anira_pipeline_add_processor(m_pipeline, &desc, &err), err);
        [[maybe_unused]] const std::shared_ptr<Processor>* const carried = holder.release();
        return *this;
    }

    /**
     * @brief Adds a custom engine to the pipeline under its id, Engine::id
     * (anira_pipeline_add_engine). The object's C engine is created at its first addition
     * (anira_custom_engine_create: the id, and flags(), consumed_kinds() and providers() fill
     * an anira_engine_desc whose slots are the class's virtuals, read once, then) and reused by
     * every later one while a Pipeline holding it lives, on another Pipeline, so handlers of
     * all of them share loaded models of equal configurations. The C engine holds a copy of
     * the shared_ptr, so the object lives at least until the last pipeline and handler that
     * carry it are destroyed, whatever the caller does with its own pointer; Engine::release
     * answers the C engine once. Legal before or after the inference stage; a model entry that
     * names the id is a plan of the handler, an engine no entry names is not a plan and not
     * an error, and an entry whose id no engine of the pipeline has is
     * ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create.
     * @throws Error ANIRA_ERROR_INVALID_ARGUMENT for a null engine (before the C call), an
     * id without a '.' or with the prefix "anira." (anira.v2.custom excepted: the id of a 2.x
     * custom backend, anira/compat/v2.hpp), or a flags() bit anira/abi/enums.h does not define
     * (the C engine's create refuses them, and nothing is created); ANIRA_ERROR_INVALID_STATE
     * when this pipeline already has an engine with the id, this object or another. A refused
     * call keeps no reference the call created: a C engine the call created is dropped again,
     * and Engine::release answers it.
     */
    Pipeline& add_engine(const std::shared_ptr<Engine>& engine) {
        if (engine == nullptr) {
            throw Error(ANIRA_ERROR_INVALID_ARGUMENT, "anira::Pipeline::add_engine: a null engine");
        }
        std::shared_ptr<detail::EngineHandle> handle = detail::EngineTrampolines::handle_of(engine);
        anira_error err{};
        anira_status status = anira_pipeline_add_engine(m_pipeline, handle->m_engine, &err);
        if (status == ANIRA_ERROR_INVALID_STATE &&
            !detail::EngineTrampolines::still_named(*engine, handle)) {
            // The C engine the handle named was released between the lookup and the addition
            // (its last holder gone on another thread): a fresh one.
            handle = detail::EngineTrampolines::handle_of(engine);
            status = anira_pipeline_add_engine(m_pipeline, handle->m_engine, &err);
        }
        // Added or refused, the handle keeps the C engine alive no longer: the pipeline holds
        // it now, or nothing does and Engine::release answers.
        anira_custom_engine_detach(handle->m_engine);
        detail::check(status, err);
        return *this;
    }

    /// The backends and edges a handler of this pipeline sees on a context: the context's
    /// rows and the custom engines' (their Engine::query runs on every call).
    PipelineCapabilities capabilities(const Context& context) const noexcept {
        return {m_pipeline, context.native()};
    }
    /// The same over a C context handle.
    PipelineCapabilities capabilities(const anira_context* context) const noexcept {
        return {m_pipeline, context};
    }

    const anira_pipeline* native() const noexcept { return m_pipeline; }
    anira_pipeline* native() noexcept { return m_pipeline; }

private:
    void add_inference_variants(std::span<const anira_model_config* const> variants,
                                std::initializer_list<BackendId> candidates) {
        anira_error err{};
        detail::check(
            anira_pipeline_add_inference(m_pipeline,
                                         variants.data(),
                                         static_cast<uint32_t>(variants.size()),
                                         candidates.size() == 0 ? nullptr : candidates.begin(),
                                         static_cast<uint32_t>(candidates.size()),
                                         &err),
            err);
    }

    anira_pipeline* m_pipeline = nullptr;
};
// ---- the handler (section 6) ---------------------------------------------------------------

// ---- job options (section 6) ---------------------------------------------------------------

/**
 * @brief An anira_job_options with its lifetime, minted from a JobOptions aggregate, for
 * InferenceHandler::submit. Extension values set through ext() are copied and kept alive, with
 * their C records, by the handle (the C entry borrows them until submit). An extension that
 * nothing consumes fails the job, never the submit: the job ends ANIRA_TICKET_FAILED at its start
 * (ANIRA_ERROR_EXTENSION_UNCONSUMED in Ticket::error).
 */
class JobOptionsHandle {
public:
    /// @throws Error when the C entry refuses the call; the status says why.
    explicit JobOptionsHandle(const JobOptions& options = {}) {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_job_options_create(&m_options, &err), err);
        try {
            if (!options.head_trim.empty()) {
                detail::check(
                    anira_job_options_set_head_trim(m_options,
                                                    static_cast<uint32_t>(options.head_trim.size()),
                                                    options.head_trim.data()),
                    "anira_job_options_set_head_trim");
            }
            if (options.tail_flush.has_value()) {
                detail::check(
                    anira_job_options_set_tail_flush(m_options, *options.tail_flush ? 1u : 0u),
                    "anira_job_options_set_tail_flush");
            }
            detail::check(anira_job_options_set_pad(m_options, options.pad),
                          "anira_job_options_set_pad");
            detail::check(anira_job_options_set_stream(m_options, options.stream),
                          "anira_job_options_set_stream");
            detail::check(
                anira_job_options_set_on_end(m_options, options.on_end, options.on_end_user_data),
                "anira_job_options_set_on_end");
        } catch (...) {
            anira_job_options_destroy(m_options);
            throw;
        }
    }
    ~JobOptionsHandle() { anira_job_options_destroy(m_options); }
    JobOptionsHandle(const JobOptionsHandle&) = delete;
    JobOptionsHandle& operator=(const JobOptionsHandle&) = delete;
    JobOptionsHandle(JobOptionsHandle&& other) noexcept
        : m_options(std::exchange(other.m_options, nullptr)), m_kept(std::move(other.m_kept)) {}
    JobOptionsHandle& operator=(JobOptionsHandle&& other) noexcept {
        if (this != &other) {
            anira_job_options_destroy(m_options);
            m_options = std::exchange(other.m_options, nullptr);
            m_kept = std::move(other.m_kept);
        }
        return *this;
    }

    /// A per-job extension. The C entry borrows the record until submit, so the handle keeps
    /// the value and its record alive (a copy of the value: a temporary argument is fine).
    template <class Ext>
    JobOptionsHandle& ext(const Ext& value) {
        auto kept = std::make_shared<detail::KeptExt<Ext>>(value);
        m_kept.reserve(m_kept.size() + 1);  // so that the push below cannot throw
        detail::check(anira_job_options_set_ext(m_options, &kept->m_native.header),
                      "anira_job_options_set_ext");
        m_kept.push_back(std::move(kept));
        return *this;
    }
    JobOptionsHandle& ext_json(std::string_view kind, std::string_view utf8) {
        detail::check(anira_job_options_set_ext_json(m_options,
                                                     std::string(kind).c_str(),
                                                     detail::text_of(utf8),
                                                     utf8.size()),
                      "anira_job_options_set_ext_json");
        return *this;
    }

    const anira_job_options* native() const noexcept { return m_options; }
    anira_job_options* native() noexcept { return m_options; }

private:
    anira_job_options* m_options = nullptr;
    std::vector<std::shared_ptr<void>> m_kept;
};

// ---- jobs (section 6, anira/abi/ticket.h) ------------------------------------------------------

namespace detail {

/**
 * @brief The C++ side's hold on a handler's jobs, which an InferenceHandler and its Tickets share
 *
 * One record per job the InferenceHandler submitted: its ticket, the copies of its tensors that
 * carry a release (anira_tensor_release_proc), and whether its Ticket detached it. The holder of a
 * descriptor with a release calls it once itself, under the Async contract once the job has ended
 * (anira never calls it): the keeper does, behind the job's end and the close of its ticket, so a
 * submit takes over the release of every tensor that has one. A Ticket closed while its job is
 * pending and borrows host memory, which the C close refuses (the job may still read or write
 * it), detaches the job instead: the keeper closes the ticket once the job has ended (reap(), at
 * the handler's next submit, wait_ended or for_each_ended) and calls the releases then.
 *
 * A prepare or a destroy of the handler ends every job of its ticket table (the queued ones
 * CANCELLED without a wake, the running ones waited for) and drops the table: every ticket of it
 * is stale from then on. Behind the prepare the keeper lets go of every record whose ticket names
 * no open job any more (forget_gone()), behind the destroy of all of them (forget_all()), the
 * releases called; a Ticket kept across either holds nothing and answers stale.
 *
 * A mutex guards the records: the keeper's members are [main-thread] work (they may allocate and
 * lock), never an audio thread's; handler() alone is a nonblocking load. The releases run behind
 * the lock (a release may block, a Python producer's takes its interpreter's lock, or it may close
 * a Ticket of this handler itself).
 */
class JobKeeper {
public:
    JobKeeper() = default;
    ~JobKeeper() = default;
    JobKeeper(const JobKeeper&) = delete;
    JobKeeper& operator=(const JobKeeper&) = delete;
    JobKeeper(JobKeeper&&) = delete;
    JobKeeper& operator=(JobKeeper&&) = delete;

    /// The handler, once created; nullptr before and once it is destroyed.
    anira_handler* handler() const noexcept ANIRA_NONBLOCKING {
        return m_handler.load(std::memory_order_acquire);
    }
    void attach(anira_handler* handler) noexcept {
        m_handler.store(handler, std::memory_order_release);
    }

    /// anira_handler_submit, and the job's record behind it: the place reserved and the tensors
    /// with a release copied before the C call, so that nothing can fail behind a submit that
    /// took the job. `serial` receives the record's serial, which no other record of the keeper
    /// ever has (a ticket value repeats once its slot's 16-bit generation wraps).
    anira_status submit(std::span<const Tensor> inputs,
                        std::span<const Tensor> outputs,
                        const anira_job_options* options,
                        double deadline_ms,
                        void* job_user_data,
                        anira_ticket& out,
                        uint64_t& serial) {
        std::vector<Tensor> owned;
        for (const std::span<const Tensor> side : {inputs, outputs}) {
            for (const Tensor& tensor : side) {
                if (tensor.release != nullptr) { owned.push_back(tensor); }
            }
        }
        const std::scoped_lock lock(m_mutex);
        m_jobs.reserve(m_jobs.size() + 1);
        const anira_status status = anira_handler_submit(handler(),
                                                         inputs.data(),
                                                         static_cast<uint32_t>(inputs.size()),
                                                         outputs.data(),
                                                         static_cast<uint32_t>(outputs.size()),
                                                         options,
                                                         deadline_ms,
                                                         job_user_data,
                                                         &out);
        if (status == ANIRA_OK) {
            serial = ++m_last_serial;
            m_jobs.push_back(Job{.m_ticket = out,
                                 .m_serial = serial,
                                 .m_owned = std::move(owned),
                                 .m_detached = false});
        }
        return status;
    }

    /**
     * @brief Closes `ticket` (Ticket::close)
     *
     * ANIRA_OK for an ended job, its tensors' releases called; ANIRA_OK too for a pending one that
     * borrows host memory, which is detached (closed by reap() once it ended);
     * ANIRA_ERROR_TICKET_STALE for a ticket that names no open job any more (a prepare or a
     * destroy ended it, or another Ticket closed it), whose releases were called then; the C
     * close's refusals otherwise. A ticket of a record (`serial` not 0: submit's) whose record is
     * gone, or is another job's, is stale without a C close: its value may name another job once
     * the slot's 16-bit generation wrapped, and the serial tells the jobs apart. The releases are
     * called behind the keeper's lock: a release may block, or close a Ticket of this handler
     * itself.
     */
    anira_status close(anira_ticket ticket, uint64_t serial) noexcept {
        std::vector<Tensor> releasing;
        anira_status status = ANIRA_ERROR_TICKET_STALE;
        {
            const std::scoped_lock lock(m_mutex);
            anira_handler* const native = handler();
            const auto job = find(ticket);
            const bool ours = job != m_jobs.end() && job->m_serial == serial;
            if (native == nullptr || (serial != 0 && !ours) ||
                (serial == 0 && job != m_jobs.end())) {
                return ANIRA_ERROR_TICKET_STALE;
            }
            status = gone_is_stale(anira_handler_ticket_close(native, ticket));
            if (job != m_jobs.end()) {
                if (status == ANIRA_ERROR_INVALID_STATE) {
                    job->m_detached = true;
                    return ANIRA_OK;
                }
                if (status == ANIRA_OK || status == ANIRA_ERROR_TICKET_STALE) {
                    releasing = take(job);
                }
            }
        }
        release(releasing);
        return status;
    }

    /// What the keeper holds of `ticket`'s job: its record's serial (0: none, a job submitted
    /// through the C entry), and whether its Ticket detached it.
    struct Held {
        uint64_t m_serial = 0;
        bool m_detached = false;
    };
    Held held(anira_ticket ticket) noexcept {
        const std::scoped_lock lock(m_mutex);
        const auto job = find(ticket);
        return job == m_jobs.end() ? Held{}
                                   : Held{.m_serial = job->m_serial, .m_detached = job->m_detached};
    }

    /// Closes every detached ticket whose job has ended, its releases called (behind the lock,
    /// one job at a time).
    void reap() noexcept {
        for (;;) {
            std::vector<Tensor> releasing;
            {
                const std::scoped_lock lock(m_mutex);
                anira_handler* const native = handler();
                if (native == nullptr) { return; }
                auto job = m_jobs.begin();
                for (; job != m_jobs.end(); ++job) {
                    if (job->m_detached && anira_handler_ticket_close(native, job->m_ticket) !=
                                               ANIRA_ERROR_INVALID_STATE) {
                        break;
                    }
                }
                if (job == m_jobs.end()) { return; }
                releasing = take(job);
            }
            release(releasing);
        }
    }

    /// Behind a prepare: lets go of every record whose ticket names no open job of the handler
    /// any more (the table the prepare dropped, whose jobs all ended), its releases called. A
    /// prepare refused before it touched the session leaves every ticket open, and every record.
    void forget_gone() noexcept {
        for (;;) {
            std::vector<Tensor> releasing;
            {
                const std::scoped_lock lock(m_mutex);
                anira_handler* const native = handler();
                auto job = m_jobs.begin();
                for (; job != m_jobs.end(); ++job) {
                    void* user_data = nullptr;
                    if (native == nullptr ||
                        anira_handler_ticket_user_data(native, job->m_ticket, &user_data) !=
                            ANIRA_OK) {
                        break;
                    }
                }
                if (job == m_jobs.end()) { return; }
                releasing = take(job);
            }
            release(releasing);
        }
    }

    /// Behind the destroy: every job has ended; every record goes, its releases called behind the
    /// lock, and the handler with them (a Ticket that outlives it answers stale).
    void forget_all() noexcept {
        std::vector<Job> gone;
        {
            const std::scoped_lock lock(m_mutex);
            m_handler.store(nullptr, std::memory_order_release);
            gone.swap(m_jobs);
        }
        for (Job& job : gone) { release(job.m_owned); }
    }

    /// A ticket of a dropped table: the C accessors answer ANIRA_ERROR_NOT_PREPARED while the
    /// handler is unprepared and ANIRA_ERROR_WRONG_CONTRACT once a Hard prepare replaced it, where
    /// for the ticket both mean stale.
    static anira_status gone_is_stale(anira_status status) noexcept ANIRA_NONBLOCKING {
        return status == ANIRA_ERROR_NOT_PREPARED || status == ANIRA_ERROR_WRONG_CONTRACT
                   ? ANIRA_ERROR_TICKET_STALE
                   : status;
    }

private:
    struct Job {
        anira_ticket m_ticket = ANIRA_TICKET_INVALID;
        uint64_t m_serial = 0;        ///< the submit's, from 1; no two records share one
        std::vector<Tensor> m_owned;  ///< the job's tensors that carry a release
        bool m_detached = false;      ///< its Ticket closed it while it was pending
    };

    std::vector<Job>::iterator find(anira_ticket ticket) noexcept {
        return std::ranges::find_if(m_jobs,
                                    [ticket](const Job& job) { return job.m_ticket == ticket; });
    }

    /// Drops the job's record (under the lock) and hands its tensors with a release out, for
    /// release() behind the lock. No allocation: the vector moves.
    std::vector<Tensor> take(std::vector<Job>::iterator job) noexcept {
        std::vector<Tensor> owned = std::move(job->m_owned);
        if (job != m_jobs.end() - 1) { *job = std::move(m_jobs.back()); }
        m_jobs.pop_back();
        return owned;
    }

    /// Calls the release of each tensor that has one, once (the release disarms the copy it is
    /// handed).
    static void release(std::vector<Tensor>& owned) noexcept {
        for (Tensor& tensor : owned) {
            if (tensor.release != nullptr) { tensor.release(&tensor); }
        }
    }

    std::atomic<anira_handler*> m_handler{nullptr};
    std::mutex m_mutex;
    std::vector<Job> m_jobs;
    uint64_t m_last_serial = 0;
};

}  // namespace detail

/**
 * @brief The handle of one submitted job (anira_ticket): move-only; its destructor closes it.
 *
 * InferenceHandler::submit hands it out. anira ends the job, the holder closes the ticket: the
 * destructor (or close()) closes, never cancels and never waits. Closing a job that has ended frees
 * its slot of the handler's ticket table and calls the release of every tensor of the job that
 * carries one. Closing a job that is pending detaches it: the C close refuses a pending job that
 * borrows host memory, so the handler keeps the job's record (its tensors with a release) and
 * closes the ticket itself once the job has ended (at its next submit, wait_ended or
 * for_each_ended), the releases called then. A detached job still reads and writes its tensors
 * until it ends: the memory of a borrowed tensor (one without a release) stays valid until then,
 * Ticket or no Ticket; anira's own tensors (InferenceHandler::allocate_input) until free_tensor,
 * the next prepare or the destroy.
 *
 * A prepare or a destroy of the handler ends every job of its ticket table, a queued one
 * ANIRA_TICKET_CANCELLED without a wake, and drops the table: every Ticket of it answers stale
 * from then on (its accessors and close() ANIRA_ERROR_TICKET_STALE, status() and wait()
 * ANIRA_TICKET_FAILED) and holds nothing (the handler called the releases). A Ticket may outlive
 * its InferenceHandler. A Ticket of a job submit took closes that job once: the handler's record of
 * it carries a serial of the submit, which the Ticket holds too, and once a visit of
 * InferenceHandler::for_each_ended, a prepare or the destroy closed or dropped the record, the
 * Ticket's close is stale without a C call; so a ticket value reused after the slot's 16-bit
 * generation wrapped is never closed by an old Ticket. (A visit's Ticket of a job submitted
 * through the C entry has the C ticket's aliasing: kept across 65535 reuses of its slot, its
 * value names the slot's job again.)
 *
 * The accessors, cancel() and status() are the [thread-safe] [callback-safe] C entries:
 * noexcept and nonblocking, each returning the C status and filling an out-parameter. wait() is
 * [any-thread, blocking]. close(), the destructor and the move assignment, which closes the job
 * the Ticket named before, take the handler's lock of its records: [main-thread] work, never an
 * audio thread's. One Ticket object is used from one thread at a time while one of them closes or
 * moves it, and no Ticket call runs beside a prepare or the destroy of its handler.
 */
class Ticket {
public:
    /// A Ticket that names no job (ANIRA_TICKET_INVALID).
    Ticket() noexcept = default;
    ~Ticket() { static_cast<void>(close()); }
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    Ticket(Ticket&& other) noexcept
        : m_jobs(std::move(other.m_jobs))
        , m_ticket(std::exchange(other.m_ticket, ANIRA_TICKET_INVALID))
        , m_serial(std::exchange(other.m_serial, 0)) {}
    /// Closes the job this Ticket named, then takes the other's.
    Ticket& operator=(Ticket&& other) noexcept {
        if (this != &other) {
            static_cast<void>(close());
            m_jobs = std::move(other.m_jobs);
            m_ticket = std::exchange(other.m_ticket, ANIRA_TICKET_INVALID);
            m_serial = std::exchange(other.m_serial, 0);
        }
        return *this;
    }

    /// The ticket's value; ANIRA_TICKET_INVALID for a Ticket that names no job.
    anira_ticket native() const noexcept ANIRA_NONBLOCKING { return m_ticket; }

    /// anira_handler_ticket_status: ANIRA_TICKET_PENDING until anira ends the job, then its
    /// final status; ANIRA_TICKET_FAILED for a stale ticket and one that names no job.
    anira_ticket_status status() const noexcept ANIRA_NONBLOCKING {
        return anira_handler_ticket_status(handler(), m_ticket);
    }
    /// anira_handler_ticket_wait: waits for the job to end, up to timeout_ms (0 or more, or
    /// ANIRA_WAIT_FOREVER), and answers its status (ANIRA_TICKET_PENDING at the timeout). Never
    /// from inside a callback of anira, nor from a thread that pumps the inference.
    anira_ticket_status wait(double timeout_ms = ANIRA_WAIT_FOREVER) const noexcept {
        return anira_handler_ticket_wait(handler(), m_ticket, timeout_ms);
    }
    // The accessors: the C entries' answers, ANIRA_ERROR_TICKET_STALE for a ticket of a dropped
    // table (the C entries' NOT_PREPARED and WRONG_CONTRACT for it included), of a destroyed
    // handler, and for a Ticket that names no job.

    /// anira_handler_ticket_info: the job's status, plan, progress, staged copies and times.
    anira_status info(anira_ticket_info& out) const noexcept ANIRA_NONBLOCKING {
        out = anira_ticket_info{};
        out.struct_size = sizeof(anira_ticket_info);
        anira_handler* const native = handler();
        return native == nullptr ? ANIRA_ERROR_TICKET_STALE
                                 : detail::JobKeeper::gone_is_stale(
                                       anira_handler_ticket_info(native, m_ticket, &out));
    }
    /// anira_handler_ticket_error: why the job ended CANCELLED or FAILED.
    anira_status error(anira_error& out) const noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr ? ANIRA_ERROR_TICKET_STALE
                                 : detail::JobKeeper::gone_is_stale(
                                       anira_handler_ticket_error(native, m_ticket, &out));
    }
    /// anira_handler_ticket_user_data: the submit's job_user_data.
    anira_status user_data(void*& out) const noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr ? ANIRA_ERROR_TICKET_STALE
                                 : detail::JobKeeper::gone_is_stale(
                                       anira_handler_ticket_user_data(native, m_ticket, &out));
    }
    /// anira_handler_ticket_input_released: ANIRA_OK and the token once anira reads input `slot`
    /// no more, ANIRA_PENDING before.
    anira_status input_released(uint32_t slot, SyncToken& out) const noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr
                   ? ANIRA_ERROR_TICKET_STALE
                   : detail::JobKeeper::gone_is_stale(
                         anira_handler_ticket_input_released(native, m_ticket, slot, &out));
    }
    /// anira_handler_ticket_output_ready: ANIRA_OK and the token once output `slot` is final.
    anira_status output_ready(uint32_t slot, SyncToken& out) const noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr
                   ? ANIRA_ERROR_TICKET_STALE
                   : detail::JobKeeper::gone_is_stale(
                         anira_handler_ticket_output_ready(native, m_ticket, slot, &out));
    }
    /// anira_handler_ticket_output_extent: the Time extent (a data-dependent output's: the
    /// extent the model made) output `slot` holds once the job ended DONE or LATE.
    anira_status output_extent(uint32_t slot, size_t& out) const noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr
                   ? ANIRA_ERROR_TICKET_STALE
                   : detail::JobKeeper::gone_is_stale(
                         anira_handler_ticket_output_extent(native, m_ticket, slot, &out));
    }
    /// anira_handler_ticket_cancel: the job ends ANIRA_TICKET_CANCELLED at its next chunk
    /// boundary; a running inference finishes; an ended job is untouched. Never closes.
    anira_status cancel() noexcept ANIRA_NONBLOCKING {
        anira_handler* const native = handler();
        return native == nullptr ? ANIRA_ERROR_TICKET_STALE
                                 : detail::JobKeeper::gone_is_stale(
                                       anira_handler_ticket_cancel(native, m_ticket));
    }
    /**
     * @brief Closes the ticket (the destructor's call): never cancels, never waits
     *
     * ANIRA_OK for an ended job (its slot freed, the releases of its tensors called) and for a
     * pending one, which is detached (see the class comment); ANIRA_ERROR_TICKET_STALE for a stale
     * ticket, one closed before and one that names no job. The Ticket names no job afterwards.
     */
    anira_status close() noexcept {
        if (m_jobs == nullptr || m_ticket == ANIRA_TICKET_INVALID) {
            m_jobs.reset();
            m_ticket = ANIRA_TICKET_INVALID;
            return ANIRA_ERROR_TICKET_STALE;
        }
        const anira_status status = m_jobs->close(m_ticket, m_serial);
        m_jobs.reset();
        m_ticket = ANIRA_TICKET_INVALID;
        m_serial = 0;
        return status;
    }

private:
    friend class InferenceHandler;
    /// `serial`: the serial of the keeper's record of the job (submit's), which the close
    /// checks; 0 for a job submitted through the C entry, which has none.
    Ticket(std::shared_ptr<detail::JobKeeper> jobs, anira_ticket ticket, uint64_t serial) noexcept
        : m_jobs(std::move(jobs)), m_ticket(ticket), m_serial(serial) {}

    anira_handler* handler() const noexcept ANIRA_NONBLOCKING {
        return m_jobs != nullptr ? m_jobs->handler() : nullptr;
    }

    std::shared_ptr<detail::JobKeeper> m_jobs;
    anira_ticket m_ticket = ANIRA_TICKET_INVALID;
    uint64_t m_serial = 0;
};

/**
 * @brief An anira_handler with its lifetime: the runtime of one pipeline on a context. Move-only;
 * the destructor is anira_handler_destroy, which drains the handler's in-flight work.
 *
 * Created from a Pipeline, whose processors and engines the handler copies (anira_handler_create):
 * the Pipeline may die afterwards, and so may the Engine and Processor objects the program holds
 * (the handler keeps what it runs alive). prepare takes the contract and returns the PlanReport,
 * a view of the handler's report, valid until the next prepare or the handler's end. add_variant
 * and remove_variant change the variants of the inference stage afterwards, on a prepared
 * handler while its stream plays; each publishes a new report, which plan_report() returns.
 *
 * Under an Async contract the handler takes jobs: submit hands out a Ticket per job (see
 * Ticket: its destructor closes, a pending job detaches); ended lists the open tickets whose
 * jobs have ended, earliest end first, wait_ended waits for one, and for_each_ended visits each
 * with a Ticket that closes behind the visit; job_counts counts; allocate_input and
 * allocate_output hand out anira's own tensors, which bind in place. The handler keeps a record
 * of every job it submitted (detail::JobKeeper): the tensors that carry a release, called once
 * the job has ended and its ticket is closed, and the jobs a Ticket detached, closed once they
 * end. A prepare and the destructor end every job of the ticket table (a queued one CANCELLED,
 * without a wake) and let go of the records, the releases called: a host that waits for a wake
 * per job stops waiting for the jobs still queued before it prepares the handler again or
 * destroys it.
 *
 * The Hard entries are one-line forwarders onto the tensor entries of anira/abi/handler.h:
 * noexcept, ANIRA_NONBLOCKING, a status returned and never thrown (the reason of a failure is
 * rt_error()), nothing copied but the samples. They take anira::Tensor descriptors only, as the
 * C surface does; a float host builds its planar tensors once per prepare with
 * Tensor::from_host_planar and sets the block length (shape[1]) per call. The forms over one
 * slot take the slot's tensor; the forms over every slot (the _multi entries) take one tensor
 * per slot of the model's list: a Streamed slot's block, a Static slot's whole tensor, or an
 * empty element (a rank of 1 or more with an extent of 0; a value-initialised Tensor{} has
 * rank 0 and is not empty) that leaves its slot out. `delivered` receives the samples written
 * per output (one count for the single forms, one per output slot for the multi forms), or is
 * NULL. The process and pop entries wait for their block under a driver ratio above 0
 * (Hard::driver_ratio, get_driver_ratio()) when the call requests a Streamed output, up to that
 * share of the block's period, outside RealtimeSanitizer's scope; at 0, the default under worker
 * execution, and for a push or a call that requests no Streamed output they never wait. A call
 * that hands chunks to the inference threads (worker, a hybrid call's offers) pushes them onto
 * its session's ring of the run list and reads the monotonic clock once, when it pushes the
 * first (or at its start, when it waits), to date their deadlines; a call that hands none reads
 * none for them. Under the context's ANIRA_WAIT_BLOCKING (the native default) such a call wakes
 * the inference threads asleep on their group's semaphore once, a system call on the driver
 * thread, outside RealtimeSanitizer's scope (the wake alone); under ANIRA_WAIT_SPIN_BACKOFF the
 * push makes none. The _wait twins wait for the inference the call
 * needs, up to timeout_ms (0 or more, or ANIRA_WAIT_FOREVER; any other negative value or NaN is
 * ANIRA_ERROR_INVALID_ARGUMENT); they are not nonblocking. A finite timeout counts from the start
 * of the call and ends once the call's block is deliverable (a call without a Streamed output: once
 * the inferences it submitted are collected; over a range whose every call's inferences, run from
 * idle inference threads, end inside the call's own wait, also once those are collected, which
 * the latency and the inference slots count on, the timeout then no miss); ANIRA_WAIT_FOREVER
 * collects every inference in flight. Every such wait follows the contract's Hard::driver_wait: the
 * backoff schedule's immediate and paused looks, then asleep on the inference's semaphore
 * (BLOCKING, the native default), or polling with the backoff (SPIN_BACKOFF, WebAssembly's).
 *
 * Every member is [main-thread] except: ended and job_counts, which are [thread-safe] and
 * nonblocking (ended [callback-safe] too); wait_ended ([any-thread, blocking]; it closes the
 * detached jobs that ended first, under the lock of the job records); the Hard entries,
 * the Static pair, reset and get_available_samples, which are the driver thread's
 * ([driver-thread], nonblocking); rt_error,
 * set_plan, set_variant, set_backend, get_plan, get_driver_ratio, get_execution, get_scheduling,
 * get_latency and get_latencies, which are [thread-safe] (the three setters, get_plan,
 * get_driver_ratio, get_execution and get_scheduling nonblocking); the _wait twins ([any-thread,
 * blocking]). prepare, add_variant, remove_variant and the destructor are the handler's control
 * entries: each blocks its caller, they take turns on one handler, and none is called from the
 * driver thread or from inside a callback of another (an engine's load or prepare, a processor's
 * prepare: ANIRA_ERROR_INVALID_STATE). One called from inside a driver-thread entry of the handler
 * (a processor's phase or hook, the miss callback), or on an inference thread inside a chunk of the
 * handler's session (a processor's inference hook, an engine's process), is refused the same way
 * (the destructor cannot be, so do not destroy there: the C destroy then does nothing, while the
 * wrapper would still let go of its job records and call the releases of tensors that running
 * jobs use). prepare and the destructor need the driver thread to have stopped calling;
 * add_variant and remove_variant are made to run beside it.
 */
class InferenceHandler {
public:
    /// @throws Error with the status of anira_handler_create (an engine the pipeline does not
    /// carry, a structural rule of the model config).
    InferenceHandler(Context& context, const Pipeline& pipeline)
        : m_jobs((detail::abi_check_once(), std::make_shared<detail::JobKeeper>())) {
        anira_error err{};
        detail::check(anira_handler_create(context.native(), pipeline.native(), &m_handler, &err),
                      err);
        m_jobs->attach(m_handler);
    }
    /// anira_handler_destroy (every job ends: a queued one CANCELLED without a wake, a running one
    /// waited for), then the releases of the jobs' tensors; a Ticket that outlives the handler
    /// answers stale.
    ~InferenceHandler() { destroy(); }
    InferenceHandler(const InferenceHandler&) = delete;
    InferenceHandler& operator=(const InferenceHandler&) = delete;
    InferenceHandler(InferenceHandler&& other) noexcept
        : m_handler(std::exchange(other.m_handler, nullptr)), m_jobs(std::move(other.m_jobs)) {}
    InferenceHandler& operator=(InferenceHandler&& other) noexcept {
        if (this != &other) {
            destroy();
            m_handler = std::exchange(other.m_handler, nullptr);
            m_jobs = std::move(other.m_jobs);
        }
        return *this;
    }

    /// anira_handler_prepare: the blocking quiescence point, never from the driver thread. A
    /// handler prepared before ends every job of its ticket table first (a queued one CANCELLED
    /// without a wake, a running one waited for) and drops the table: its Tickets answer stale,
    /// and the releases of their jobs' tensors are called behind the prepare, a refused one's too
    /// (a prepare refused before it touched the session, as one called from inside a callback,
    /// keeps every job and every record).
    /// @throws Error with the status and the reason; the handler is unprepared after a refusal,
    /// but for one refused before it touched the session, which leaves the handler as it was.
    PlanReport prepare(const ContractHandle& contract) {
        anira_error err{};
        const anira_status status = anira_handler_prepare(m_handler, contract.native(), &err);
        if (m_jobs != nullptr) { m_jobs->forget_gone(); }
        detail::check(status, err);
        return plan_report();
    }
    PlanReport prepare(const Hard& hard) { return prepare(ContractHandle(hard)); }
    PlanReport prepare(const Async& async) { return prepare(ContractHandle(async)); }
    PlanReport prepare(const Contract& contract) { return prepare(ContractHandle(contract)); }
    /// anira_handler_plan_report: the newest report, the one of the last successful prepare or
    /// the one a later add_variant or remove_variant published (a report without plans before
    /// the first prepare). A PlanReport taken earlier keeps the rows it had: read this again
    /// behind either call.
    PlanReport plan_report() const noexcept {
        return PlanReport(anira_handler_plan_report(m_handler));
    }
    /// anira_handler_num_entries: the chunks that can be in flight at once.
    uint32_t num_entries() const noexcept { return anira_handler_num_entries(m_handler); }

    // Hard entries: wait only under a driver ratio above 0, for a call that requests a Streamed
    // output (see the class comment).
    anira_status process(const Tensor& in,
                         uint32_t in_slot,
                         const Tensor& out,
                         uint32_t out_slot,
                         size_t* delivered = nullptr) noexcept ANIRA_NONBLOCKING {
        return anira_handler_process(m_handler, &in, in_slot, &out, out_slot, delivered);
    }
    anira_status process(std::span<const Tensor> inputs,
                         std::span<const Tensor> outputs,
                         size_t* delivered = nullptr) noexcept ANIRA_NONBLOCKING {
        return anira_handler_process_multi(m_handler,
                                           inputs.data(),
                                           static_cast<uint32_t>(inputs.size()),
                                           outputs.data(),
                                           static_cast<uint32_t>(outputs.size()),
                                           delivered);
    }
    anira_status push_data(const Tensor& in, uint32_t slot) noexcept ANIRA_NONBLOCKING {
        return anira_handler_push_data(m_handler, &in, slot);
    }
    anira_status push_data(std::span<const Tensor> inputs) noexcept ANIRA_NONBLOCKING {
        return anira_handler_push_data_multi(m_handler,
                                             inputs.data(),
                                             static_cast<uint32_t>(inputs.size()));
    }
    anira_status pop_data(const Tensor& out,
                          uint32_t slot,
                          size_t* delivered = nullptr) noexcept ANIRA_NONBLOCKING {
        return anira_handler_pop_data(m_handler, &out, slot, delivered);
    }
    anira_status pop_data(std::span<const Tensor> outputs,
                          size_t* delivered = nullptr) noexcept ANIRA_NONBLOCKING {
        return anira_handler_pop_data_multi(m_handler,
                                            outputs.data(),
                                            static_cast<uint32_t>(outputs.size()),
                                            delivered);
    }

    // The _wait twins: blocking.
    anira_status process_wait(const Tensor& in,
                              uint32_t in_slot,
                              const Tensor& out,
                              uint32_t out_slot,
                              double timeout_ms,
                              size_t* delivered = nullptr) noexcept {
        return anira_handler_process_wait(m_handler,
                                          &in,
                                          in_slot,
                                          &out,
                                          out_slot,
                                          delivered,
                                          timeout_ms);
    }
    anira_status process_wait(std::span<const Tensor> inputs,
                              std::span<const Tensor> outputs,
                              double timeout_ms,
                              size_t* delivered = nullptr) noexcept {
        return anira_handler_process_multi_wait(m_handler,
                                                inputs.data(),
                                                static_cast<uint32_t>(inputs.size()),
                                                outputs.data(),
                                                static_cast<uint32_t>(outputs.size()),
                                                delivered,
                                                timeout_ms);
    }
    anira_status pop_data_wait(const Tensor& out,
                               uint32_t slot,
                               double timeout_ms,
                               size_t* delivered = nullptr) noexcept {
        return anira_handler_pop_data_wait(m_handler, &out, slot, delivered, timeout_ms);
    }
    anira_status pop_data_wait(std::span<const Tensor> outputs,
                               double timeout_ms,
                               size_t* delivered = nullptr) noexcept {
        return anira_handler_pop_data_multi_wait(m_handler,
                                                 outputs.data(),
                                                 static_cast<uint32_t>(outputs.size()),
                                                 delivered,
                                                 timeout_ms);
    }

    /// anira_handler_set_static_input: a whole Static tensor in the spec's dtype and shape.
    /// Legal on any thread, beside the playing stream too (a UI thread stores a parameter); the
    /// driver thread never waits for it. ANIRA_ERROR_CONCURRENT_CALL, with nothing stored, when
    /// another thread is inside its store of the same slot: store again.
    anira_status set_static_input(uint32_t slot, const Tensor& value) noexcept ANIRA_NONBLOCKING {
        return anira_handler_set_static_input(m_handler, slot, &value);
    }
    /// anira_handler_get_static_output: the latest collected value of a Static output. Legal on
    /// any thread and from several at once, beside the playing stream too (a UI thread reads a
    /// meter).
    anira_status get_static_output(uint32_t slot, const Tensor& out) noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_static_output(m_handler, slot, &out);
    }

    /// anira_handler_get_latency: one output's latency in samples of that output.
    uint32_t get_latency(uint32_t slot = 0) const noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_latency(m_handler, slot);
    }
    /// anira_handler_get_latencies: one per output slot, 0 for a slot that is not Streamed;
    /// empty before a successful prepare.
    std::vector<uint32_t> get_latencies() const {
        uint32_t count = 0;
        if (ANIRA_FAILED(anira_handler_get_latencies(m_handler, &count, nullptr))) { return {}; }
        std::vector<uint32_t> latencies(count);
        if (count > 0 &&
            ANIRA_FAILED(anira_handler_get_latencies(m_handler, &count, latencies.data()))) {
            return {};
        }
        return latencies;
    }
    /// anira_handler_get_available_samples: the samples waiting in one channel of an output
    /// ring (it collects finished inferences, hence non-const).
    anira_status get_available_samples(uint32_t slot,
                                       uint32_t channel,
                                       size_t* out) noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_available_samples(m_handler, slot, channel, out);
    }

    /// anira_handler_reset: restarts the stream (the rings, the declared state, rt_error()).
    void reset() noexcept ANIRA_NONBLOCKING { anira_handler_reset(m_handler); }
    /// anira_handler_rt_error: the last real-time failure, ANIRA_OK when there was none.
    anira_status rt_error() const noexcept ANIRA_NONBLOCKING {
        return anira_handler_rt_error(m_handler);
    }
    /// anira_handler_set_plan: the dense plan index of the report; effective at the next chunk.
    /// The row of a removed variant (ANIRA_PLAN_REMOVED) is ANIRA_ERROR_NOT_FOUND, with the
    /// selection as it was and the status in rt_error(). Like set_variant and set_backend it
    /// returns ANIRA_ERROR_CONCURRENT_CALL, with the selection as it was and nothing in
    /// rt_error(), while another call of the three is inside the handler on another thread:
    /// call again, a real-time caller with its next block.
    anira_status set_plan(uint32_t plan) noexcept ANIRA_NONBLOCKING {
        return anira_handler_set_plan(m_handler, plan);
    }
    uint32_t get_plan() const noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_plan(m_handler);
    }
    /// anira_handler_get_driver_ratio: the driver ratio the last prepare resolved from its
    /// contract (Hard::driver_ratio); ANIRA_DRIVER_RATIO_AUTO while unprepared.
    double get_driver_ratio() const noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_driver_ratio(m_handler);
    }
    /// anira_handler_get_execution: where the last prepare runs the handler's inferences
    /// (Hard::execution), what every row of the plan report says: WORKER, INLINE or HYBRID, never
    /// AUTO once prepared, which the prepare resolved; ANIRA_EXECUTION_AUTO, nothing resolved,
    /// while unprepared, as get_driver_ratio() answers ANIRA_DRIVER_RATIO_AUTO.
    anira_execution get_execution() const noexcept ANIRA_NONBLOCKING {
        return anira_handler_get_execution(m_handler);
    }
    /// anira_handler_get_scheduling: the scheduling class and value the last prepare resolved
    /// (Hard::scheduling): the pair the contract set, or what AUTO resolved to (a Hard handler:
    /// ANIRA_SCHEDULING_REALTIME, priority 80), never AUTO once prepared; AUTO and 0, nothing
    /// resolved, while unprepared, as get_execution() answers ANIRA_EXECUTION_AUTO.
    Scheduling get_scheduling() const noexcept ANIRA_NONBLOCKING {
        Scheduling out{};
        static_cast<void>(anira_handler_get_scheduling(m_handler, &out.policy, &out.value));
        return out;
    }
    /// anira_handler_set_variant: the variant the next chunk runs, on the backend that runs now:
    /// the plan of `variant` (its position in the list Pipeline::add_inference took) on the
    /// selected plan's engine and provider. One axis of the selection moves and the other stays,
    /// also against a set_backend on another thread. ANIRA_ERROR_NOT_FOUND, with the selection as
    /// it was and the status in rt_error(), when the variant has no plan on that backend, or was
    /// removed. What the switch does to the model's state is the contract's
    /// (Hard::variant_state).
    anira_status set_variant(uint32_t variant) noexcept ANIRA_NONBLOCKING {
        return anira_handler_set_variant(m_handler, variant);
    }
    /// anira_handler_set_backend: the backend the next chunk runs on, for the variant that runs
    /// now: the first plan of the selected plan's variant with every property `backend` names
    /// (an engine and a provider, each exact or left out, as PlanReport::find reads them:
    /// `handler.set_backend({.engine = ANIRA_ENGINE_ONNXRUNTIME})`). ANIRA_ERROR_NOT_FOUND, with
    /// the selection as it was and the status in rt_error(), when the variant has no plan there;
    /// ANIRA_ERROR_INVALID_ARGUMENT for a backend that breaks the pair rule. A backend switch
    /// inside one variant keeps the model's state.
    anira_status set_backend(const PlanQuery::Backend& backend) noexcept ANIRA_NONBLOCKING {
        const anira_backend_id native_backend{.struct_size = sizeof(anira_backend_id),
                                              .engine = static_cast<uint32_t>(backend.engine),
                                              .provider = static_cast<uint32_t>(backend.provider),
                                              .engine_id = backend.engine_id,
                                              .provider_id = backend.provider_id};
        return anira_handler_set_backend(m_handler, &native_backend);
    }

    /**
     * @brief anira_handler_add_variant: adds a model of the stage's form to the handler and
     * returns its variant index (anira_plan_info.variant, what set_variant takes): the next one of
     * the inference stage, which no variant of the handler had before. A control entry like
     * prepare: it blocks its caller and is never called from the driver thread. Unlike prepare
     * it is legal while the driver thread calls the Hard entries, and the stream keeps playing.
     *
     * On an unprepared handler the variant joins the handler's copy of the pipeline, and the
     * next prepare builds it. On a prepared handler the model is validated under the contract of
     * the last prepare, and its plans are built and measured beside the stream, in a session of
     * their own: the models load, the engines' handles are prepared (an Engine::Loaded's prepare
     * sees ANIRA_PREPARE_LIVE in PrepareInfo::flags and runs while process runs for the
     * handler's other plans), and the contract's warm-up pass runs for every new plan without a
     * stored figure. The call blocks for all of it, as long as a prepare does for those plans,
     * and shares the inference threads with the stream meanwhile. It then appends the plans
     * behind the existing ones and publishes a new report: read plan_report() again (a
     * PlanReport taken earlier keeps the rows it had). A plan keeps its index between two
     * prepares; a prepare numbers the plans anew and keeps the variants' indices. The
     * selection, the latency (get_latency) and num_entries() do not change: set_variant or
     * set_plan selects the new variant, and what the switch does to the model's state is the
     * contract's (Hard::variant_state).
     *
     * The Processor is not called: it is not prepared again (every variant has the same
     * shapes) and no phase of it runs for the build, so the pass of an added plan measures the
     * engine alone. The plan's figure is that time plus the times the processor's
     * before_inference and after_inference took at the last prepare (per hook the largest the
     * handler's ready plans report): anira_plan_info::measured_ms and median_ms carry the sum,
     * before_inference_ms and after_inference_ms the two estimates, and hook_source reads
     * ANIRA_HOOK_SOURCE_ESTIMATED. Every variant runs the same hooks, so the estimate is exact
     * unless a hook takes longer for one variant or backend than for another (it branches on
     * ProcessorContext::variant() or the backend, or its time depends on the tensors' values);
     * the next prepare measures the whole. An internal latency other than the reported one, and
     * beside a worker stream an inference time above the budget the stream is sized for, are one
     * Warning each, never a refusal. The model is copied: `model` may die when the call returns.
     *
     * The new plans run in the handler's execution (get_execution), which only a prepare
     * resolves. Beside an inline stream (ANIRA_EXECUTION_INLINE) each model loads without a
     * shared slot, each plan's engine builds an executor of its own (PrepareInfo::own_executor),
     * and the warm-up pass runs on the calling thread on that executor: no inference thread
     * is needed, and the stream's inferences go on running on the driver thread. The rows say
     * the execution and carry the inline verdict of the figure, the hooks' estimate included; a
     * plan whose engine does not set ANIRA_ENGINE_FLAG_REALTIME_SAFE gets the Warning an inline
     * prepare writes for it. Where ANIRA_EXECUTION_AUTO chose inline at the last prepare, a plan
     * it would not have chosen inline for (an engine without the flag, or an inline load not
     * below the driver ratio) runs inline all the same until the next prepare, with one Warning
     * per call naming each such plan and what it lacks; under a forced inline there is none.
     * A model with a flexible window is the exception under either inline: its added plans need
     * ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_REALTIME_SAFE, and a plan whose calls
     * cannot fit their period is refused.
     *
     * Beside an Async handler's jobs (prepared under an Async contract) the call builds the new
     * plans as that prepare builds the handler's: the models load as the handler's own loads,
     * each plan's binding of the jobs' slots is decided and checked, the engines' prepares see
     * ANIRA_PREPARE_LIVE, and the jobs in flight run on, none waited for. Under a contract
     * deadline a fixed-shape form's new plans are warmed up as that prepare warms the handler's
     * up, by a pass on a session of the call's own (its inferences ahead of the playing jobs
     * queued, under REALTIME of those not due yet, one at a time, no processor's inference
     * hook: the figure takes on the hooks' times at the prepare unless a prepare measured the
     * model with the same processor's hooks), and admission reads their figure; without one, or
     * for a dynamic form, the new rows say ANIRA_RT_UNMEASURED. A job whose options choose the
     * new variant (ext::JobVariant, ext::JobBackend) may be submitted from the call's return.
     * @throws Error with the status and the reason, and the handler as it was (nothing is
     * published, everything the call built is released): ANIRA_ERROR_CONFIG for a rule the
     * model breaks, a form other than the handler's (the message names the variant, the slot
     * and the property; a model of another form is another handler) or a variant without a
     * plan; ANIRA_ERROR_NOT_SUPPORTED and the extension statuses as the constructor. On a
     * prepared handler also ANIRA_ERROR_NOT_SUPPORTED for a flexible variant whose plans' engines
     * lack per-call lengths (and the real-time promise beside an inline or hybrid stream) or whose
     * calls beside an inline stream cannot fit their period (naming the engine and the tensor, or
     * the block), what a load or an engine's prepare failed with
     * (ANIRA_ERROR_NO_SUCH_FILE, ANIRA_ERROR_MODEL_LOAD, ANIRA_ERROR_ENGINE),
     * ANIRA_ERROR_EDGE_UNREACHABLE when no plan of the variant is within the contract's edge
     * cost, ANIRA_ERROR_ENGINE when an inference of the warm-up fails, and
     * ANIRA_ERROR_INVALID_STATE when the warm-up finds no inference thread inside its loop
     * (beside a worker stream, or under an Async contract with a deadline no thread that takes
     * the handler's class of work). ANIRA_ERROR_INVALID_STATE too when called from inside a
     * callback of a control entry of this handler, from inside one of its driver-thread
     * entries (a processor's phase or hook, the miss callback), or on an inference thread inside
     * a chunk of its session (a processor's inference hook, an engine's process).
     */
    uint32_t add_variant(const ModelConfig& model) {
        anira_error err{};
        uint32_t variant = 0;
        detail::check(anira_handler_add_variant(m_handler, model.native(), &variant, &err), err);
        return variant;
    }
    /**
     * @brief anira_handler_remove_variant: removes a variant from the handler and frees what
     * only it held. A control entry like add_variant: it blocks its caller, and on a prepared
     * handler it is legal while the stream plays. On an unprepared handler the variant leaves
     * the handler's copy of the pipeline. On a prepared handler its plans leave the table: their
     * rows stay at their indices, marked ANIRA_PLAN_REMOVED (anira_plan_info.state) in a new
     * report (read plan_report() again; a PlanReport taken earlier keeps the rows it had);
     * PlanReport::find, set_variant and set_backend skip them, and set_plan on one is
     * ANIRA_ERROR_NOT_FOUND. The call then waits until the entry the driver thread is inside
     * has returned (a _wait twin for its timeout) and until the variant's inferences in flight
     * have ended, without a timeout (their chunks are delivered; a driver thread that is not
     * running holds nothing back; beside an inline stream that entry is the one call that runs,
     * its inferences included, and nothing is in flight behind it), and gives the engines'
     * prepared handles back and releases the models on the calling thread: a model no other
     * plan of any handler runs is unloaded. It returns when the memory is released.
     *
     * The variant's index is never given out again (add_variant continues behind the highest
     * index the stage has had); a later prepare keeps the indices of the variants that remain
     * and numbers the plans anew, without the removed rows. num_entries() and the latency do
     * not change before the next prepare, also when the removed variant had the largest
     * internal latency. Read get_plan() again: a selection of one of the variant's plans that
     * raced the call was moved to the first ready plan.
     *
     * On an Async handler (prepared under an Async contract) every job of the variant leaves the
     * run list and its windows that no inference thread took are cut (a queued job's every one, a
     * Streamed job's rest): it ends ANIRA_TICKET_CANCELLED with ANIRA_ERROR_NOT_FOUND
     * (Ticket::error: the variant was removed; a job's first cause stands: one the host had
     * cancelled keeps its cancel, one with a failure of its own ends FAILED), at once and without
     * its on_end wake when no window of it is in flight, else behind the last of them, its wake on
     * its inference thread; its ticket stays open, listed by ended() and for_each_ended(), until
     * it is closed. The call waits for the variant's windows in flight alone, one inference each,
     * never for a backlog; the other variants' jobs keep their order and run, while the call waits
     * too. A later job whose options choose the variant is refused at submit
     * (ANIRA_ERROR_NOT_FOUND).
     * @throws Error with the handler as it was: ANIRA_ERROR_NOT_FOUND for an index that names
     * no variant of the handler, or one that was removed; ANIRA_ERROR_INVALID_STATE for the
     * last variant the handler has, for the variant of the selected plan (select a plan of
     * another variant first: set_variant), and when called from inside a callback of a control
     * entry of this handler, from inside one of its driver-thread entries (a processor's phase
     * or hook, the miss callback: the removal would wait for that very entry), or on an inference
     * thread inside a chunk of its session (a processor's inference hook, an engine's process:
     * the removal would wait for that very chunk).
     */
    void remove_variant(uint32_t variant) {
        anira_error err{};
        detail::check(anira_handler_remove_variant(m_handler, variant, &err), err);
    }

    // ---- jobs: an Async handler's (anira/abi/ticket.h) ----

    /**
     * @brief anira_handler_submit: submits a job and writes its Ticket into `out`
     *
     * One tensor per slot of each of the model config's lists, as the C entry takes them (see
     * anira/abi/ticket.h); options are a JobOptionsHandle's, or nullptr for the defaults;
     * deadline_ms is absolute in anira_now_ms, negative for the contract's (it orders the job
     * within a REALTIME priority and judges it under both classes: LATE past it, cancelled at a
     * chunk boundary past it under ANIRA_LATE_DROP); job_user_data is read
     * back by Ticket::user_data. The submit takes over the release of every tensor that carries
     * one: the handler calls it once, behind the job's end and the close of its ticket, so such
     * a tensor goes into one submit and the caller calls its release on none of them; a borrowed
     * tensor's memory stays valid until the job has ended. The job `out` named before is closed
     * first, as by its move assignment (an ended one's slot is free for the new job; a pending one
     * is detached and keeps its slot until it ends); `out` names
     * the new job, or no job on a refusal, and on a refusal every tensor stays the caller's.
     * Closes the detached tickets whose jobs ended first. Not real-time: it takes the handler's
     * lock of its job records and may allocate (a host's audio thread submits through the C
     * entry).
     * @return The C status: ANIRA_OK, ANIRA_ERROR_CAPACITY at a full table (back-pressure), or
     * a refusal (anira_handler_submit's)
     */
    anira_status submit(std::span<const Tensor> inputs,
                        std::span<const Tensor> outputs,
                        Ticket& out,
                        const JobOptionsHandle* options = nullptr,
                        double deadline_ms = -1.0,
                        void* job_user_data = nullptr) {
        static_cast<void>(out.close());
        if (m_jobs == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        m_jobs->reap();
        anira_ticket ticket = ANIRA_TICKET_INVALID;
        uint64_t serial = 0;
        const anira_status status = m_jobs->submit(inputs,
                                                   outputs,
                                                   options != nullptr ? options->native() : nullptr,
                                                   deadline_ms,
                                                   job_user_data,
                                                   ticket,
                                                   serial);
        if (status == ANIRA_OK) { out = Ticket(m_jobs, ticket, serial); }
        return status;
    }

    /// anira_handler_ended: the open tickets whose jobs have ended, earliest end first, into
    /// `out`; `count` receives their number (ANIRA_INCOMPLETE when out is too short: the earliest
    /// out.size() are written; an empty out asks for the count). A ticket stays listed until it is
    /// closed, so two threads see the same tickets; a detached job's is listed too until the
    /// handler closes it. The raw values: a Ticket of them is for_each_ended's.
    anira_status ended(std::span<anira_ticket> out,
                       uint32_t& count) const noexcept ANIRA_NONBLOCKING {
        count = static_cast<uint32_t>(out.size());
        return anira_handler_ended(m_handler, out.empty() ? nullptr : out.data(), &count);
    }

    /// anira_handler_wait_ended: waits until an open ticket of the handler has ended, up to
    /// timeout_ms (0 or more, or ANIRA_WAIT_FOREVER): ANIRA_OK at once while one is open
    /// (level-triggered: a loop of wait_ended and for_each_ended progresses by closing),
    /// ANIRA_TIMEOUT at the timeout. Closes the detached tickets whose jobs ended first. A reaper
    /// that must stop while no job is pending waits with a finite timeout.
    anira_status wait_ended(double timeout_ms = ANIRA_WAIT_FOREVER) noexcept {
        if (m_jobs != nullptr) { m_jobs->reap(); }
        return anira_handler_wait_ended(m_handler, timeout_ms);
    }

    /**
     * @brief Calls fn(Ticket&) once for each open ticket whose job has ended, earliest end first,
     * and closes each behind its call unless fn moved it out; the number of calls
     *
     * The tickets listed when the call starts (anira_handler_ended); a job that ends meanwhile is
     * the next call's. A detached job is not visited: the handler closes it (it closes the ended
     * ones first). A Ticket of the same job that the host still holds (submit's) answers stale
     * once the visit closed it. [main-thread]: allocates the list.
     */
    template <class Fn>
    uint32_t for_each_ended(Fn&& fn) {
        if (m_jobs == nullptr) { return 0; }
        m_jobs->reap();
        uint32_t count = 0;
        if (anira_handler_ended(m_handler, nullptr, &count) != ANIRA_OK || count == 0) { return 0; }
        std::vector<anira_ticket> tickets(count);
        if (ANIRA_FAILED(anira_handler_ended(m_handler, tickets.data(), &count))) { return 0; }
        tickets.resize(std::min<size_t>(count, tickets.size()));
        uint32_t visited = 0;
        for (const anira_ticket ticket : tickets) {
            const detail::JobKeeper::Held held = m_jobs->held(ticket);
            if (held.m_detached) { continue; }
            Ticket visit(m_jobs, ticket, held.m_serial);
            std::invoke(fn, visit);
            ++visited;
        }
        return visited;
    }

    /// anira_handler_job_counts: the handler's jobs since its prepare, submitted, refused,
    /// open, pending, done, late, cancelled and failed (while no job is ending, submitted is
    /// pending plus the four ends); all 0 before an Async prepare.
    anira_job_counts job_counts() const noexcept ANIRA_NONBLOCKING {
        anira_job_counts out{};
        out.struct_size = sizeof(anira_job_counts);
        static_cast<void>(anira_handler_job_counts(m_handler, &out));
        return out;
    }

    /// anira_handler_allocate_input: a tensor of anira's for input `slot`, host memory, zeroed,
    /// packed, on the plans' alignment, which every plan binds in place; `shape` empty for the
    /// spec's own (a slot whose Time axis the job sets needs one). The handler keeps it until
    /// free_tensor, the next prepare or the destroy; its release is empty. Only this handler's
    /// jobs carry it: its prepare and destroy free it without waiting for another handler's jobs.
    /// @throws Error with the status and the reason
    Tensor allocate_input(uint32_t slot,
                          Domain domain = ANIRA_DOMAIN_HOST,
                          std::span<const int64_t> shape = {}) {
        Tensor out{};
        anira_error err{};
        detail::check(anira_handler_allocate_input(m_handler,
                                                   slot,
                                                   domain,
                                                   detail::rank_of(shape),
                                                   shape.empty() ? nullptr : shape.data(),
                                                   &out,
                                                   &err),
                      err);
        return out;
    }
    /// anira_handler_allocate_output: as allocate_input, for output `slot`.
    /// @throws Error with the status and the reason
    Tensor allocate_output(uint32_t slot,
                           Domain domain = ANIRA_DOMAIN_HOST,
                           std::span<const int64_t> shape = {}) {
        Tensor out{};
        anira_error err{};
        detail::check(anira_handler_allocate_output(m_handler,
                                                    slot,
                                                    domain,
                                                    detail::rank_of(shape),
                                                    shape.empty() ? nullptr : shape.data(),
                                                    &out,
                                                    &err),
                      err);
        return out;
    }
    /// anira_handler_free_tensor: gives a tensor of allocate_input or allocate_output back (never
    /// while a pending job carries it).
    anira_status free_tensor(Tensor& tensor) noexcept {
        return anira_handler_free_tensor(m_handler, &tensor);
    }

    const anira_handler* native() const noexcept { return m_handler; }
    anira_handler* native() noexcept { return m_handler; }

private:
    /// anira_handler_destroy, then the records of its jobs (every one ended).
    void destroy() noexcept {
        anira_handler_destroy(m_handler);
        m_handler = nullptr;
        if (m_jobs != nullptr) { m_jobs->forget_all(); }
    }

    anira_handler* m_handler = nullptr;
    /// The records of the jobs this handler submitted, which its Tickets share.
    std::shared_ptr<detail::JobKeeper> m_jobs;
};

/**
 * @brief An inference thread the host drives (anira_inference_thread of anira/abi/thread.h),
 * for a context whose thread group brings none of its own (ContextConfig::realtime_threads(0)),
 * serving the classes it declares (ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL, or both): start()
 * runs the loop on a thread of anira's, or the host calls run_loop() or execute() on a thread of
 * its own. Move-only; the destructor is anira_inference_thread_destroy, which natively stops and
 * joins a started thread first (on WebAssembly the thread must have left its loop: stop(), then
 * wait for has_exited()).
 */
class InferenceThread {
public:
    /// `classes`: ANIRA_THREAD_REALTIME, ANIRA_THREAD_NORMAL, or both ORed (REALTIME work first).
    /// @throws Error with the status of anira_inference_thread_create.
    InferenceThread(Context& context, uint32_t classes) {
        detail::abi_check_once();
        anira_error err{};
        detail::check(anira_inference_thread_create(context.native(), classes, &m_thread, &err),
                      err);
    }
    ~InferenceThread() { anira_inference_thread_destroy(m_thread); }
    InferenceThread(const InferenceThread&) = delete;
    InferenceThread& operator=(const InferenceThread&) = delete;
    InferenceThread(InferenceThread&& other) noexcept
        : m_thread(std::exchange(other.m_thread, nullptr)) {}
    InferenceThread& operator=(InferenceThread&& other) noexcept {
        if (this != &other) {
            anira_inference_thread_destroy(m_thread);
            m_thread = std::exchange(other.m_thread, nullptr);
        }
        return *this;
    }

    /// anira_inference_thread_start: the loop on a thread of anira's, named and scheduled as its
    /// group's own threads ("anira-realtime" at the real-time OS class for one that serves REALTIME
    /// work).
    /// @throws Error when the thread cannot be started.
    void start() {
        anira_error err{};
        detail::check(anira_inference_thread_start(m_thread, &err), err);
    }
    /// anira_inference_thread_stop: asks the loop to return and joins the thread start() started
    /// (WebAssembly: waits up to 5 s for its Worker to leave the loop, then terminates it, inside
    /// the loop if it has not left; has_exited() is true then); a run_loop() on a thread of the
    /// host's is asked to return only (poll has_exited()).
    void stop() noexcept { anira_inference_thread_stop(m_thread); }
    /// anira_inference_thread_execute: one pick from the run list on the caller's thread; whether
    /// it ran a chunk. One caller per object at a time, and none beside the object's own loop:
    /// such a call takes nothing and returns false.
    bool execute() noexcept { return anira_inference_thread_execute(m_thread) != 0U; }
    /// anira_inference_thread_run_loop: the loop on the caller's thread, until stop().
    void run_loop() noexcept { anira_inference_thread_run_loop(m_thread); }
    bool should_exit() const noexcept { return anira_inference_thread_should_exit(m_thread) != 0U; }
    bool is_running() const noexcept { return anira_inference_thread_is_running(m_thread) != 0U; }
    bool has_exited() const noexcept { return anira_inference_thread_has_exited(m_thread) != 0U; }

    const anira_inference_thread* native() const noexcept { return m_thread; }
    anira_inference_thread* native() noexcept { return m_thread; }

private:
    anira_inference_thread* m_thread = nullptr;
};

/// anira_log_rt: one record from a real-time thread into the core's queue (a static message
/// and up to two integers; nothing is formatted or allocated on the caller's thread).
inline void log_rt(anira_log_level level,
                   const char* group,
                   const char* static_message,
                   int32_t a = 0,
                   int32_t b = 0) noexcept ANIRA_NONBLOCKING {
    anira_log_rt(level, group, static_message, a, b);
}

/// The extension kinds this build understands (anira_registered_ext_kinds); the names are
/// static storage.
inline std::vector<std::string_view> registered_ext_kinds() {
    uint32_t count = 0;
    detail::check(anira_registered_ext_kinds(&count, nullptr), "anira_registered_ext_kinds");
    std::vector<const char*> names(count, nullptr);
    if (count != 0) {
        detail::check(anira_registered_ext_kinds(&count, names.data()),
                      "anira_registered_ext_kinds");
    }
    std::vector<std::string_view> kinds;
    kinds.reserve(names.size());
    for (const char* name : names) {
        if (name != nullptr) { kinds.emplace_back(name); }
    }
    return kinds;
}

}  // namespace anira

#endif  // ANIRA_HPP
