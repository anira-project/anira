#ifndef ANIRA_CAPI_BACKEND_ID_H
#define ANIRA_CAPI_BACKEND_ID_H
/*
 * A backend record (anira_backend_id) as a caller's header holds it: its fixed head, the part of
 * it a size lets anira read, and the pair rule of its two axes. What every entry that reads a
 * caller's backend shares: the candidates of a pipeline, a plan query, anira_handler_set_backend
 * and a job's own backend (the "job_backend" extension). Private to src/capi and the tests.
 * Nothing here allocates or locks.
 */
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace anira::capi {

// The fixed head of anira_backend_id: struct_size, engine, provider.
inline constexpr uint32_t k_backend_id_head = 3 * sizeof(uint32_t);

/// A backend record of which `readable` bytes may be read (at least k_backend_id_head): the
/// engine and the provider, and each id where the record reaches its slot; a slot it ends before
/// reads as ANIRA_BACKEND_ID_INIT holds it.
inline anira_backend_id readable_backend(const anira_backend_id& backend,
                                         size_t readable) noexcept ANIRA_NONBLOCKING {
    anira_backend_id read = ANIRA_BACKEND_ID_INIT;
    read.engine = backend.engine;
    read.provider = backend.provider;
    if (readable >= offsetof(anira_backend_id, engine_id) + sizeof(const char*)) {
        read.engine_id = backend.engine_id;
    }
    if (readable >= offsetof(anira_backend_id, provider_id) + sizeof(const char*)) {
        read.provider_id = backend.provider_id;
    }
    return read;
}

/// The pair rule of each axis of a backend a query names: an id exactly beside its CUSTOM value.
inline bool keeps_pair_rule(const anira_backend_id& backend) noexcept ANIRA_NONBLOCKING {
    return (backend.engine == ANIRA_ENGINE_CUSTOM) == (backend.engine_id != nullptr) &&
           (backend.provider == ANIRA_PROVIDER_CUSTOM) == (backend.provider_id != nullptr);
}

/// The backend a selection takes from a record of which `readable` bytes may be read
/// (readable_backend()), under the pair rule; nothing for a record that ends before its head or
/// a backend against the rule: what anira_handler_set_backend and a job's own backend accept.
inline std::optional<anira_backend_id> accepted_backend(const anira_backend_id& backend,
                                                        size_t readable) noexcept
    ANIRA_NONBLOCKING {
    if (readable < k_backend_id_head) { return std::nullopt; }
    const anira_backend_id read = readable_backend(backend, readable);
    if (!keeps_pair_rule(read)) { return std::nullopt; }
    return read;
}

}  // namespace anira::capi

#endif  // ANIRA_CAPI_BACKEND_ID_H
