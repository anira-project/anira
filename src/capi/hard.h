#ifndef ANIRA_CAPI_HARD_H
#define ANIRA_CAPI_HARD_H
/*
 * The Hard entries of anira/abi/handler.h (hard.cpp): what the handler's prepare installs from
 * them, the two trampolines of ANIRA_MISS_CALLBACK. Private to src/capi.
 */
#include <anira/abi/export.h>
#include <anira/abi/tensor.h>

#include <cstdint>

namespace anira::capi {

/// What the manager calls once per missed block under ANIRA_MISS_CALLBACK (InferenceManager::
/// MissHook), on the thread that drives the call: the Static outputs filled from the store, then
/// the host's function with the arrays the copy path was handed. `ctx` is the handler.
bool miss_hook(void* ctx,
               const anira_tensor* inputs,
               uint32_t num_inputs,
               const anira_tensor* outputs,
               uint32_t num_outputs) noexcept ANIRA_NONBLOCKING;

/// ANIRA_MISS_CALLBACK for a dropped hop: the host's function with the hop's tensors. `ctx` is
/// the handler.
bool drop_hook(void* ctx,
               const anira_tensor* inputs,
               uint32_t num_inputs,
               const anira_tensor* outputs,
               uint32_t num_outputs) noexcept ANIRA_NONBLOCKING;

}  // namespace anira::capi

#endif  // ANIRA_CAPI_HARD_H
