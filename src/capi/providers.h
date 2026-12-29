#ifndef ANIRA_CAPI_PROVIDERS_H
#define ANIRA_CAPI_PROVIDERS_H
/*
 * What a backend's engine serves here, answered one way for every kind of engine: a built-in
 * engine by the context's probed rows (its runtime was asked at the last anira_context_probe),
 * a custom engine by its descriptor's declared list filtered through its query slot's answer
 * (a descriptor without a list serves ANIRA_PROVIDER_CPU alone, one with a list exactly what
 * it lists). The query runs inside three entries only, on their caller's thread (each is
 * [main-thread]): anira_handler_create asks it for every plan's provider and every
 * provider_options set (control.cpp check_providers, check_option_sets) and of every other
 * engine of the pipeline that declares providers (a plan may reach it later), and keeps the
 * answers with the handler (QueryAnswers, engine.h), which anira_handler_prepare checks the
 * plans against again without asking; the pipeline's two capabilities entries ask it to build
 * a custom engine's rows and edges (custom_rows). Private to src/capi.
 */
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "../engines/Adapter.h"
#include "../engines/Adapters.h"
#include "engine.h"
#include "handles.h"
#include "memory.h"

namespace anira::capi {

/// The smallest anira_edge_info the two lookups (anira_capabilities_edge,
/// anira_pipeline_capabilities_edge) read and write: every field through to_provider_id, the
/// baseline record. Spelled as the end of that field rather than sizeof, so that a tail field a
/// later release appends leaves a caller of this one valid.
inline constexpr uint32_t k_edge_info_baseline =
    static_cast<uint32_t>(offsetof(anira_edge_info, to_provider_id) + sizeof(const char*));

/// The two capability rows of one backend, from ANIRA_EDGE_INFO_INIT, available: the input row
/// from ANIRA_DOMAIN_HOST to `backend`, then the output row from `backend` back to it
/// (anira_capabilities_edges' order). Their facts are set_provider_edge's, per row.
std::array<anira_edge_info, 2> backend_rows(const anira_backend_id& backend) noexcept;

/// The backend end of a capability row: its to end where to_engine is set, else its from end
/// (every row of this pre-release has one Host end and one backend end).
anira_backend_id backend_end(const anira_edge_info& row) noexcept;

/// Whether a registry row has the two ends a lookup names: a domain end (engine
/// ANIRA_ENGINE_NONE) by its domain; a backend end by its engine, its provider and both ids
/// (NULL equal to ""), its domain field not read.
bool same_ends(const anira_edge_info& row, const anira_edge_info& query) noexcept;

/// The facts of a capability row of a backend on `provider`, whose device computes in `memory`,
/// by the plan rows' rule (engine::provider_rule) for the row's own direction, read from its
/// ends (to the backend: an input's upload; from it: an output's readback), for the context's
/// rows and a pipeline's alike: the class, the mover and the memory kind; to and from a
/// provider that runs over host memory zero-copy, moved by nobody, from compiled-in knowledge
/// (ANIRA_RUNG_STATIC) with `host_reason`; to and from every other one the move the engine's
/// runtime makes itself, its class the memory kind's, as sure as the report that lists the
/// provider (ANIRA_RUNG_IDENTITY), the reason `device_reason` and then the rule's for the
/// direction (the memory kind, what the probe saw, the direction's move), kept in `texts`. The
/// ends are the caller's (backend_rows) and must be set first. The two given reasons are static
/// storage.
void set_provider_edge(anira_edge_info& edge,
                       anira_provider provider,
                       std::string_view provider_id,
                       const anira::engine::DeviceMemory& memory,
                       const char* host_reason,
                       const char* device_reason,
                       MemoryKinds& texts);

/// The facts of the core a query receives: the level in effect, the two thread counts the
/// context's config asks for (ANIRA_THREADS_AUTO resolved; 0 for a caller's own threads and for
/// a SHARED group), the context asking.
anira_init_info query_info(const anira_context& context);

/// What one engine serves here.
struct ServedProviders {
    enum class Kind : uint8_t { BuiltIn, Custom };
    Kind m_kind = Kind::BuiltIn;
    std::string m_label;  ///< the engine's word, or a custom engine's id, for a message
    /// Usable here: a built-in engine's probed rows (the CPU path first), a custom engine's
    /// declared list through its query (the CPU path alone for an engine without a list).
    std::vector<anira::engine::ProviderInfo> m_available;
    /// A custom engine's declared list (the CPU path alone without one); a built-in engine's
    /// equals m_available.
    std::vector<anira::engine::ProviderInfo> m_declared;

    bool serves(anira_provider provider, std::string_view provider_id) const noexcept;
    bool declares(anira_provider provider, std::string_view provider_id) const noexcept;
};

/// What a built-in engine serves on this context: its probed rows, the CPU path first.
ServedProviders served_by_builtin(const anira_context& context, anira_engine engine);

/// A custom engine's query, run now with query_info(context): the bitmask over its declared
/// list. Throws anira::StatusError with the query's status when it fails, naming the engine
/// ("the engine 'x' refused query: it returned N (...)"). Called from anira_handler_create and
/// the capabilities entries alone (the slot's contract).
uint64_t query_engine(const anira_context& context, const EngineCarrier& engine);

/// What a custom engine serves given its query's answer `available`: its declared list
/// filtered by the answer (the CPU path alone for an engine without a list).
ServedProviders served_by_custom(const EngineCarrier& engine, uint64_t available);

/// How served_providers learns a custom engine's answer.
enum class QueryUse : uint8_t {
    /// anira_handler_create, the main thread: the kept answer when there is one, else the
    /// query's, run now (query_engine) and kept in the answers.
    Ask,
    /// anira_handler_prepare, any control thread: the answer create kept; the query is never
    /// called. ANIRA_ERROR_INTERNAL naming the engine when create kept none.
    Reuse,
};

/// What the engine of a model entry serves: a registered engine of the pipeline through its
/// query's answer (`answers`, asked or reused per `use`) and served_by_custom, a built-in
/// engine through served_by_builtin. Throws as query_engine does, and ANIRA_ERROR_INTERNAL for
/// a custom row no engine of the pipeline has (validate refused it first).
ServedProviders served_providers(const anira_context& context,
                                 const anira_pipeline& pipeline,
                                 const ModelEntry& row,
                                 QueryAnswers& answers,
                                 QueryUse use);

/// A custom engine's answer under QueryUse::Ask: the kept one, else query_engine's, kept.
uint64_t ask_query(const anira_context& context,
                   const EngineCarrier& engine,
                   QueryAnswers& answers);

/// The text of a refusal: why `served`'s engine does not serve the provider, naming what it
/// does serve (a custom engine's declared but unavailable provider says so).
std::string unserved_message(const ServedProviders& served,
                             anira_provider provider,
                             std::string_view provider_id);

/// The backend rows and the edge rows of a pipeline's custom engines on a context, in the order
/// the engines were added: per engine the CPU path alone for an engine without a list, else
/// every declared provider its query reports usable; two edge rows per backend row
/// (backend_rows: m_edges[2i] from the host to m_backends[i], m_edges[2i + 1] back); the
/// strings point into the carriers. The queries run here, on the caller's thread (the
/// capabilities entries are [main-thread]). A device provider's edge rows are not complete:
/// complete_custom_edge asks its memory kind, for the row a caller reads alone. Throws as
/// query_engine does.
struct CustomRows {
    std::vector<anira_backend_id> m_backends;
    std::vector<anira_edge_info> m_edges;
};
CustomRows custom_rows(const anira_context& context, const anira_pipeline& pipeline);

/// Completes an edge row of a custom backend (custom_rows) on a device provider, either
/// direction: its device's memory kind as the context keeps it (asked now when it has none) and
/// the provider rule's class, mover and reason, kept by the context. Nothing for a host-memory
/// provider's row, which custom_rows completed.
void complete_custom_edge(const anira_context& context, anira_edge_info& edge);

}  // namespace anira::capi

#endif  // ANIRA_CAPI_PROVIDERS_H
