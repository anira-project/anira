// anira/abi/handler.h, the Hard entries: the block calls over host tensors, their _wait
// twins, the two Static entries, the driver ratio and the execution the prepare resolved, the
// latencies, the ring state, reset and rt_error, and the trampolines of ANIRA_MISS_CALLBACK the
// handler's prepare installs (hard.h).
//
// The Hard entries are ANIRA_NONBLOCKING:
// no handler, no lock, no allocation; every one returns an anira_status (ANIRA_OK,
// ANIRA_MISSED for a block the miss policy filled, or a failure) and hands the delivered count
// back through a nullable size_t*; a refusal records into the handler's latch (rt_refuse), and
// a NULL handler has no word to record on. The _wait twins run the same checks, then wait on
// the manager; without an inference thread inside its loop they run the nonblocking stem and
// refuse ANIRA_ERROR_INVALID_STATE.
//
// One face over the copy path (InferenceManager's tensor stems): the Hard entries take host
// tensors, one per slot. They validate every descriptor (anira::tensor_run::check_host_tensor,
// src/scheduler/TensorRun.h) and its count against the declared block (one host block of
// host_block_max on the slot's stream, StreamPort::m_max_samples: a larger block is refused, never
// cut to its tail), hand the arrays to the stems as they are and report the counts the stems
// return. A host that holds float channel pointers presents them itself, as one planar tensor
// over its pointer array (anira_tensor_init_host_planar).
//
// The stems move Streamed slots. A Static slot has no ring: its value lives in the
// handler's static port (port.h), a whole tensor in the spec's shape and dtype, written
// by anira_handler_set_static_input and read by anira_handler_get_static_output. A multi form
// is that sequence: the set of every non-empty Static input element, the stem, the get of every
// non-empty Static output element, over the same two functions the entries call.
//
// One slot space. A slot is the tensor's position in the model config's list of its side, and
// that one number is what the host names (`slot`, `in_slot`, `out_slot`, the
// positions of the multi forms' arrays and of `delivered`, the latency vector, the report's
// slot rows) and what the session, the stems, the handler's two port vectors and the processor
// chain index by. The ROLE of the tensor decides the port's arm and with it which entries take a
// slot: a Streamed one the block calls, a
// Static one the two Static entries or a multi form's element, a State one no Hard entry at
// all (declared state: the session feeds and captures it on the inference thread), so a single
// form that names it is refused and its position in a multi form's array must be the empty
// tensor. The caller's arrays reach the stems as they are, and the miss function receives them.
#include "hard.h"

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <ratio>
#include <utility>
#include <variant>
#include <vector>

#include "../scheduler/Core.h"
#include "../scheduler/InferenceManager.h"
#include "../scheduler/InferenceThread.h"
#include "../scheduler/SessionElement.h"
#include "../scheduler/TensorRun.h"
#include "../utils/Logger.h"
#include "../utils/RtLatch.h"
#include "../utils/ThreadIdentity.h"
#include "entry.h"
#include "handler.h"
#include "handles.h"
#include "port.h"
#include "words.h"

using anira::capi::has_arguments;
using anira::capi::is_hard;
using anira::capi::is_prepared;
using anira::capi::rt_refuse;

namespace {

// A timeout at or above this many milliseconds (about 31 years) waits without limit: the
// double -> int64 nanosecond conversion and now() + budget would overflow.
constexpr double k_max_wait_ms = 1e12;

// ==== the driver thread's hold on the handler =================================================

// A driver-thread entry's hold on its handler for the length of its call: the read lease on the
// session's plan table (every chunk of the call is stamped from the version it holds; the
// control thread waits for it) and, while the lease is held, the mark of the calling thread on
// the handler (anira_handler::m_driver_entry_thread), which refuses a control entry the entry's
// callbacks call (refuse_reentry). The mark is made behind the claim and cleared before
// the lease goes back (the destructor's body runs before the members' destructors), so one
// entry at a time writes it. Without the lease (another driver-thread entry holds the slot)
// nothing is marked: claimed() answers false, and the entry returns ANIRA_ERROR_CONCURRENT_CALL.
// One compare-and-swap and two relaxed stores: legal on the driver thread.
class DriverEntry {
public:
    explicit DriverEntry(anira_handler& handler) noexcept ANIRA_NONBLOCKING
        : m_handler(handler),
          m_lease(handler.m_manager->claim_plans()) {
        if (m_lease.has_value()) {
            handler.m_driver_entry_thread.store(anira::detail::this_thread_identity(),
                                                std::memory_order_relaxed);
        }
    }
    ~DriverEntry() {
        if (m_lease.has_value()) {
            m_handler.m_driver_entry_thread.store(anira::detail::ThreadIdentity{},
                                                  std::memory_order_relaxed);
        }
    }
    DriverEntry(const DriverEntry&) = delete;
    DriverEntry& operator=(const DriverEntry&) = delete;
    DriverEntry(DriverEntry&&) = delete;
    DriverEntry& operator=(DriverEntry&&) = delete;

    /// Whether the entry holds the lease (and the mark).
    bool claimed() const noexcept ANIRA_NONBLOCKING { return m_lease.has_value(); }
    /// The plan table the lease holds; NULL without the lease (an entry asks claimed() first).
    const anira::SessionElement::PlanTable* plans() const noexcept ANIRA_NONBLOCKING {
        return m_lease.has_value() ? &m_lease->data() : nullptr;
    }

private:
    anira_handler& m_handler;
    std::optional<anira::SessionElement::PlanLease> m_lease;
};

// ==== the read leases =========================================================================
//
// What a control thread replaces while the stream runs is read through a lease
// (RcuReaderSlot.h), claimed by the entry behind its checks and before anything moves, and held
// until the entry returns: the session's plan table by every entry of the driver thread (the
// Hard entries, their _wait twins, the ring state: DriverEntry, which marks the calling thread
// too; reset: handler->m_manager->claim_plans() alone; every chunk of the call is stamped from
// the one version the lease holds), the handler's plan
// rows by a selection entry (handler->m_plan_row_reader.claim()). The control thread waits for
// the lease that is out, never the other way round.
//
// Each of the two groups has one reader slot, on an RCU of its own, so neither holds the other
// up. No lease means another entry of the same group is inside its call: the entry does nothing
// and returns ANIRA_ERROR_CONCURRENT_CALL. What that says depends on the group:
// - The driver thread's entries never overlap on one handler (the thread contract), so a
//   second one is a second driver thread: a contract violation, recorded and logged like every
//   other refusal of a Hard entry (concurrent_driver_call below).
// - The selection entries are thread-safe, and two of them may meet. Their calls are a lookup
//   and one store, so the second one is told to call again instead of being given a slot of its
//   own: a legal overlap, neither recorded in anira_handler_rt_error nor logged.

// The refusal of a driver-thread entry that found the reader slot of the session's plan table
// held: another driver-thread entry of the handler is inside its call.
anira_status concurrent_driver_call(anira_handler& handler,
                                    const char* entry) noexcept ANIRA_NONBLOCKING {
    rt_refuse(handler, ANIRA_ERROR_CONCURRENT_CALL, entry);
    return ANIRA_ERROR_CONCURRENT_CALL;
}

// ==== the slots ===============================================================================

// The port of a slot answers what the tensor is in here (port.h): anira_handler_create fixed
// the arm from the spec's role, and nothing changes it. Every question below is a plain read
// of the handler's port vector (std::get_if), a slot at or beyond the side's count included.
const anira::capi::Ports& side_ports(const anira_handler& handler,
                                     bool input) noexcept ANIRA_NONBLOCKING {
    return input ? handler.m_input_ports : handler.m_output_ports;
}

// The canonical name of a slot's tensor, for a record: the host names the tensor by its slot
// number, the model file by this name. `slot` is below the side's count. A pointer into the
// handler's slot signature, whose names anira_handler_create set and nothing changes: no
// allocation, and no read of the pipeline copy, whose variants may come and go. A handler
// create did not build (a test's white-box handler, which reaches the Static entries
// unprepared) has empty names.
[[maybe_unused]] const char* slot_name(const anira_handler& handler,
                                       bool input,
                                       uint32_t slot) noexcept ANIRA_NONBLOCKING {
    return handler.m_signature.side(input).m_names[slot].c_str();
}

// The argument predicates of the single-tensor forms (the pointers are checked for NULL only;
// the descriptors themselves go through slot_tensor_status). A single form is the form of a
// Streamed slot, the one with a stream port: a number that names a Static or a State slot is
// refused like one out of range, because the single form of a Static slot is
// anira_handler_set_static_input / _get_static_output and a State tensor is never the host's.
bool input_slot(const anira_handler& handler, const anira_tensor* in, uint32_t slot) noexcept {
    return in != nullptr && anira::capi::stream_port(handler.m_input_ports, slot) != nullptr;
}

bool output_slot(const anira_handler& handler, const anira_tensor* out, uint32_t slot) noexcept {
    return out != nullptr && anira::capi::stream_port(handler.m_output_ports, slot) != nullptr;
}

// The two-slot form: each side names its own slot.
bool both_slots(const anira_handler& handler,
                const anira_tensor* in,
                uint32_t in_slot,
                const anira_tensor* out,
                uint32_t out_slot) noexcept {
    return input_slot(handler, in, in_slot) && output_slot(handler, out, out_slot);
}

// ==== the host tensors ========================================================================

// The count of a well-formed host block against its slot's stream port: one host block of the
// contract's host_block_max at most (StreamPort::m_max_samples, prepare's), what the latency and
// the rings were sized for. A larger block is refused before anything moves, never cut to its tail.
// A compare against prepare's figure: no allocation, no lock. Recorded and logged like every other
// refusal, naming the slot and the bound.
anira_status block_count_status(anira_handler& handler,
                                const anira::capi::StreamPort& port,
                                const anira_tensor& tensor,
                                bool input,
                                [[maybe_unused]] uint32_t slot,
                                [[maybe_unused]] const char* entry) noexcept ANIRA_NONBLOCKING {
    if (std::cmp_less_equal(tensor.shape[1], port.m_max_samples)) { return ANIRA_OK; }
    if (!handler.m_rt.record(ANIRA_ERROR_INVALID_ARGUMENT)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    ANIRA_LOG_RT_VIOLATION(
        anira::log_group::k_capi,
        "%s: the tensor of %s slot %u '%s' carries %lld samples, more than one "
        "host block of the contract's host_block_max (%zu on this stream); nothing "
        "moved. Declare the largest block the host passes as host_block_max",
        entry,
        input ? "input" : "output",
        slot,
        slot_name(handler, input, slot),
        static_cast<long long>(tensor.shape[1]),
        port.m_max_samples);
    return ANIRA_ERROR_INVALID_ARGUMENT;
}

// One host tensor of a tensor form against its slot's stream port: the check the manager's
// stems leave to their caller (anira::tensor_run::check_host_tensor: a status only, no
// allocation, no log, the order rank, domain, flags, shape, dtype, memory and strides), then
// its count against the block (block_count_status). A refusal is recorded last-wins like every
// other and logged on the kind's first occurrence, naming the slot. Every caller asked the port
// first (input_slot, output_slot, side_tensors_status): `slot` has a stream port.
anira_status slot_tensor_status(anira_handler& handler,
                                const anira_tensor& tensor,
                                bool input,
                                uint32_t slot,
                                [[maybe_unused]] const char* entry) noexcept ANIRA_NONBLOCKING {
    const anira::capi::StreamPort* port =
        anira::capi::stream_port(side_ports(handler, input), slot);
    if (port == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira_dtype dtype = port->m_ring_dtype;
    const uint32_t channels = port->m_channels;
    const anira_status status =
        anira::tensor_run::check_host_tensor(tensor, dtype, channels, /*output=*/!input);
    if (status == ANIRA_OK) {
        return block_count_status(handler, *port, tensor, input, slot, entry);
    }
    if (!handler.m_rt.record(status)) { return status; }
    [[maybe_unused]] const char* side = input ? "input" : "output";
    switch (status) {
        case ANIRA_ERROR_CONFIG:
            ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                                   "%s: the tensor of %s slot %u '%s' is %s, the slot's ring dtype "
                                   "is %s; nothing converts: pass a tensor of the ring dtype, or "
                                   "name %s in the contract's ring_dtypes and add a processor that "
                                   "converts in %s",
                                   entry,
                                   side,
                                   slot,
                                   slot_name(handler, input, slot),
                                   anira::capi::dtype_word(tensor.dtype),
                                   anira::capi::dtype_word(dtype),
                                   anira::capi::dtype_word(tensor.dtype),
                                   anira::capi::phase_word(input ? ANIRA_PHASE_PRE_PROCESS
                                                                 : ANIRA_PHASE_POST_PROCESS));
            break;
        case ANIRA_ERROR_NOT_SUPPORTED:
            ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                                   "%s: the tensor of %s slot %u '%s' carries a flag this library "
                                   "does not know (flags 0x%x)",
                                   entry,
                                   side,
                                   slot,
                                   slot_name(handler, input, slot),
                                   static_cast<unsigned int>(tensor.flags));
            break;
        default:
            ANIRA_LOG_RT_VIOLATION(
                anira::log_group::k_capi,
                "%s: the tensor of %s slot %u '%s' is malformed (rank %u, domain "
                "%u, flags 0x%x, shape [%lld, %lld]); a host block is a rank 2 "
                "host tensor [%u, samples] over memory its strides can address",
                entry,
                side,
                slot,
                slot_name(handler, input, slot),
                static_cast<unsigned int>(tensor.ndim),
                static_cast<unsigned int>(tensor.domain),
                static_cast<unsigned int>(tensor.flags),
                static_cast<long long>(tensor.shape[0]),
                static_cast<long long>(tensor.shape[1]),
                static_cast<unsigned int>(channels));
            break;
    }
    return status;
}

// ==== the Static tensors ======================================================================

// The element of a multi form that leaves its slot out: a rank of 1 or more with an extent of
// 0 ({channels, 0} for a Streamed slot). Nothing else of it is read. A spec extent is never 0,
// so no real Static tensor is empty.
bool is_empty_element(const anira_tensor& tensor) noexcept ANIRA_NONBLOCKING {
    const uint32_t rank = std::min<uint32_t>(tensor.ndim, ANIRA_MAX_RANK);
    for (uint32_t axis = 0; axis < rank; ++axis) {
        if (tensor.shape[axis] == 0) { return true; }
    }
    return false;
}

// One tensor against its static port's layout: "fits" is a check, never a clamp
// (StaticLayout::check: a status only, the order domain, flags, shape, dtype, memory and strides).
// A refusal is recorded last-wins like every other and logged on the kind's first occurrence,
// naming the slot. The one check of the two Static entries and of a Static element of a multi form.
anira_status static_tensor_status(anira_handler& handler,
                                  const anira::capi::StaticLayout& store,
                                  const anira_tensor& tensor,
                                  bool input,
                                  [[maybe_unused]] uint32_t slot,
                                  [[maybe_unused]] const char* entry) noexcept ANIRA_NONBLOCKING {
    const anira_status status = store.check(tensor, /*output=*/!input);
    if (status == ANIRA_OK || !handler.m_rt.record(status)) { return status; }
    [[maybe_unused]] const char* side = input ? "input" : "output";
    switch (status) {
        case ANIRA_ERROR_CONFIG:
            ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                                   "%s: the tensor of Static %s slot %u '%s' is %s, the spec's "
                                   "dtype is %s; a Static tensor carries its spec's dtype (nothing "
                                   "converts)",
                                   entry,
                                   side,
                                   slot,
                                   slot_name(handler, input, slot),
                                   anira::capi::dtype_word(tensor.dtype),
                                   anira::capi::dtype_word(store.dtype()));
            break;
        case ANIRA_ERROR_NOT_SUPPORTED:
            ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                                   "%s: the tensor of Static %s slot %u '%s' is planar or carries "
                                   "a flag this library does not know (flags 0x%x); a Static "
                                   "tensor is one block",
                                   entry,
                                   side,
                                   slot,
                                   slot_name(handler, input, slot),
                                   static_cast<unsigned int>(tensor.flags));
            break;
        default:
            ANIRA_LOG_RT_VIOLATION(
                anira::log_group::k_capi,
                "%s: the tensor of Static %s slot %u '%s' does not fit (rank %u, "
                "domain %u, flags 0x%x): a Static tensor travels whole, a host "
                "tensor of the spec's rank %zu and extents (%zu elements) over "
                "memory its strides can address",
                entry,
                side,
                slot,
                slot_name(handler, input, slot),
                static_cast<unsigned int>(tensor.ndim),
                static_cast<unsigned int>(tensor.domain),
                static_cast<unsigned int>(tensor.flags),
                store.shape().size(),
                store.num_elements());
            break;
    }
    return status;
}

// The element of a multi form at the position of a State tensor: the empty tensor, nothing
// else. Declared state is the session's (fed and captured on the inference thread), so no Hard
// entry carries it; the position exists because the array covers every tensor of the side. A
// refusal is recorded last-wins like every other and logged on the kind's first occurrence,
// naming the slot.
anira_status state_element_status(anira_handler& handler,
                                  const anira_tensor& tensor,
                                  bool input,
                                  [[maybe_unused]] uint32_t slot,
                                  [[maybe_unused]] const char* entry) noexcept ANIRA_NONBLOCKING {
    if (is_empty_element(tensor)) { return ANIRA_OK; }
    if (!handler.m_rt.record(ANIRA_ERROR_INVALID_ARGUMENT)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                           "%s: the element of %s slot %u '%s' is not the empty tensor (rank %u, "
                           "shape [%lld, %lld]); the slot is a State tensor, which anira feeds and "
                           "captures itself: its position in the array must be an empty tensor (a "
                           "rank of 1 or more with an extent of 0)",
                           entry,
                           input ? "input" : "output",
                           slot,
                           slot_name(handler, input, slot),
                           static_cast<unsigned int>(tensor.ndim),
                           static_cast<long long>(tensor.shape[0]),
                           static_cast<long long>(tensor.shape[1]));
    return ANIRA_ERROR_INVALID_ARGUMENT;
}

// Every tensor of one side of a multi form, in slot order; the first refusal ends the walk.
// The port decides what the element must be: a stream port's is a host block; a static port's
// is the whole tensor or an empty one; a state port's is the empty tensor. A buffer port is
// never met behind the prepared check (prepare refuses the spec under a Hard contract).
anira_status side_tensors_status(anira_handler& handler,
                                 const anira_tensor* tensors,
                                 bool input,
                                 const char* entry) noexcept ANIRA_NONBLOCKING {
    const anira::capi::Ports& ports = side_ports(handler, input);
    for (uint32_t slot = 0; slot < ports.size(); ++slot) {
        const anira::capi::Port& port = ports[slot];
        anira_status status = ANIRA_OK;
        if (std::holds_alternative<anira::capi::StreamPort>(port)) {
            status = slot_tensor_status(handler, tensors[slot], input, slot, entry);
        } else if (const auto* fixed = std::get_if<anira::capi::StaticPort>(&port)) {
            if (is_empty_element(tensors[slot])) { continue; }
            status =
                static_tensor_status(handler, fixed->layout(), tensors[slot], input, slot, entry);
        } else if (std::holds_alternative<anira::capi::StatePort>(port)) {
            status = state_element_status(handler, tensors[slot], input, slot, entry);
        }
        if (status != ANIRA_OK) { return status; }
    }
    return ANIRA_OK;
}

// The first step of a multi form: anira_handler_set_static_input's store for every non-empty
// Static element of `inputs`. Every element passed side_tensors_status. An element whose slot
// another thread is storing into at this moment (anira_handler_set_static_input from a UI
// thread) is left out of this call: the driver thread does not wait for the other writer, and
// the block is processed. The chunks this call forms then read the value stored before both
// (the other store is not published yet), and from its publication on the slot holds the other
// writer's value: this call's value is lost, and the call does not say so. A host that carries
// a Static input in its multi form carries it with every block, so the next block stores it
// again; a slot with two writers holds whichever stored last either way.
void set_static_inputs(anira_handler& handler,
                       const anira_tensor* inputs) noexcept ANIRA_NONBLOCKING {
    for (uint32_t slot = 0; slot < handler.m_num_inputs; ++slot) {
        anira::capi::StaticInputSlot* store =
            anira::capi::static_input_slot(handler.m_input_ports, slot);
        if (store == nullptr || is_empty_element(inputs[slot])) { continue; }
        static_cast<void>(store->write(inputs[slot]));
    }
}

// The last step of a multi form, and the first of the miss trampoline:
// anira_handler_get_static_output's read for every non-empty Static element of `outputs`, the
// caller's array: one tensor per output slot.
void get_static_outputs(const anira_handler& handler,
                        const anira_tensor* outputs) noexcept ANIRA_NONBLOCKING {
    for (uint32_t slot = 0; slot < handler.m_num_outputs; ++slot) {
        const anira::capi::StaticOutputSlot* store =
            anira::capi::static_output_slot(handler.m_output_ports, slot);
        if (store == nullptr || is_empty_element(outputs[slot])) { continue; }
        store->read(outputs[slot]);
    }
}

// The arrays of a multi tensor form: both non-NULL and as long as the handler's slot lists
// (a side without slots may be NULL). Strict: an unused slot is an empty tensor.
bool slot_array(const anira_tensor* tensors, uint32_t count, uint32_t slots) noexcept {
    return count == slots && (tensors != nullptr || slots == 0);
}

// The per-slot array a single-tensor form hands the manager, with the caller's one tensor
// staged in its slot. The manager takes one tensor per slot: on a side with one slot the
// caller's descriptor is that array; on a side with more the handler's staging array of that
// side (anira_handler::m_staged_inputs / m_staged_outputs: the signature's empty tensors as
// prepare copied them) with the caller's descriptor copied into its slot (one struct copy,
// nothing is built). When the call returns the slot is the signature's empty tensor again,
// every field of it: a later call that does not carry the slot hands the array to the miss
// function, which must not find the memory arm, the byte offset, the flags or the release pair
// of an earlier caller in it (the memory they name may be gone by then).
class StagedSlotArray {
public:
    /// `tensor` staged in `slot` of the handler's input side (`input`) or its output side.
    StagedSlotArray(anira_handler& handler,
                    bool input,
                    const anira_tensor& tensor,
                    uint32_t slot) noexcept ANIRA_NONBLOCKING : m_array(&tensor) {
        std::vector<anira_tensor>& slots =
            input ? handler.m_staged_inputs : handler.m_staged_outputs;
        if (slots.size() > 1) {
            slots[slot] = tensor;
            m_staged = &slots[slot];
            m_empty = &handler.m_signature.side(input).m_empty[slot];
            m_array = slots.data();
        }
    }
    ~StagedSlotArray() {
        // One struct copy back: the empty tensor of the slot as prepare built it.
        if (m_staged != nullptr) { *m_staged = *m_empty; }
    }
    StagedSlotArray(const StagedSlotArray&) = delete;
    StagedSlotArray& operator=(const StagedSlotArray&) = delete;
    StagedSlotArray(StagedSlotArray&&) = delete;
    StagedSlotArray& operator=(StagedSlotArray&&) = delete;

    const anira_tensor* array() const noexcept ANIRA_NONBLOCKING { return m_array; }

private:
    const anira_tensor* m_array;
    anira_tensor* m_staged = nullptr;
    const anira_tensor* m_empty = nullptr;
};

// ==== the status and the count ================================================================

// The delivered count of a single-tensor form, written when the caller asked for it.
void set_delivered(size_t* delivered, size_t count) noexcept ANIRA_NONBLOCKING {
    if (delivered != nullptr) { *delivered = count; }
}

// The delivered counts of a multi tensor form: a pure out parameter, zeroed before any check
// and written from the counts the stem returns (all 0 on a missed block).
void zero_delivered(size_t* delivered, uint32_t count) noexcept ANIRA_NONBLOCKING {
    if (delivered == nullptr) { return; }
    for (uint32_t i = 0; i < count; ++i) { delivered[i] = 0; }
}

// `counts` is the stem's array and `delivered` the caller's: one count per output slot, both.
void set_delivered(const anira_handler& handler,
                   size_t* delivered,
                   const size_t* counts) noexcept ANIRA_NONBLOCKING {
    if (delivered == nullptr) { return; }
    for (uint32_t slot = 0; slot < handler.m_num_outputs; ++slot) {
        delivered[slot] = counts[slot];
    }
}

// The Static half of a multi form's delivered counts: the element count of every Static output
// the call carried (0 for one it left out, which zero_delivered wrote), whatever the block's
// status: the stored value is delivered on a miss too.
void set_static_delivered(const anira_handler& handler,
                          const anira_tensor* outputs,
                          size_t* delivered) noexcept ANIRA_NONBLOCKING {
    if (delivered == nullptr) { return; }
    for (uint32_t slot = 0; slot < handler.m_num_outputs; ++slot) {
        const anira::capi::StaticLayout* store =
            anira::capi::static_layout(handler.m_output_ports, slot);
        if (store == nullptr || is_empty_element(outputs[slot])) { continue; }
        delivered[slot] = store->num_elements();
    }
}

// The output half of a multi form behind its stem, whatever the stem's status: the Streamed
// counts, then the Static outputs. `outputs` and `delivered` are the caller's and `counts` is
// the stem's, all three per output slot. Under ANIRA_MISS_CALLBACK a missed block's
// Static outputs were filled by the trampoline ahead of the host's function, which has the
// last word on them: the get step is skipped for that block.
void finish_multi(anira_handler& handler,
                  const anira_tensor* outputs,
                  const size_t* counts,
                  size_t* delivered) noexcept ANIRA_NONBLOCKING {
    set_delivered(handler, delivered, counts);
    if (!handler.m_miss_fn_ran) { get_static_outputs(handler, outputs); }
    set_static_delivered(handler, outputs, delivered);
}

// The status of a process or pop form after the manager ran: ANIRA_MISSED when the block went
// through the starvation path (the miss policy filled the requested memory; every delivered
// count is 0), else ANIRA_OK. A miss is a success and is not recorded.
anira_status block_status(const anira_handler& handler) noexcept ANIRA_NONBLOCKING {
    return handler.m_manager->last_block_missed() ? ANIRA_MISSED : ANIRA_OK;
}

// ==== the wait budget =========================================================================

// A _wait twin's timeout_ms is 0 or more milliseconds, or ANIRA_WAIT_FOREVER; any other
// negative value and NaN are refused as an argument. The alpha's ANIRA_WAIT_CONTRACT (-2.0),
// which a binary built against it may still pass, is one of them: it would otherwise wait
// without limit on the caller's thread.
bool accepted_timeout(double timeout_ms) noexcept ANIRA_NONBLOCKING {
    return timeout_ms >= 0.0 || timeout_ms == ANIRA_WAIT_FOREVER;
}

// timeout_ms -> the budget a _wait twin hands the manager: 0 or more milliseconds below
// k_max_wait_ms is that budget; ANIRA_WAIT_FOREVER and anything at or above k_max_wait_ms wait
// without limit. Only a timeout accepted_timeout() accepted reaches it.
std::chrono::steady_clock::duration twin_budget(double timeout_ms) noexcept {
    if (timeout_ms >= 0.0 && timeout_ms < k_max_wait_ms) {
        return std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double, std::milli>(timeout_ms));
    }
    return std::chrono::steady_clock::duration::max();
}

// ==== the bodies of the _wait twins ===========================================================
// Over the arrays the stems take: the caller's, or the staged arrays of a single-tensor form.
//
// Without an inference thread inside its loop the twin runs the nonblocking stem (so the
// stream accounting stays consistent and an in-place buffer never leaves the call holding
// pass-through input the policy did not choose), then refuses INVALID_STATE with the count the
// stem delivered; a NoThread outcome of the wait is the same refusal after process_output has
// completed the block as a miss. A Deadline is a miss, ANIRA_MISSED, not a refusal. `counts`
// receives the stem's delivered counts on every path: on the INVALID_STATE refusals they are
// what the stem delivered. `plans` is the plan table of the twin's read lease, held for the
// whole call, the wait included.

anira_status process_tensors_wait_body(anira_handler& handler,
                                       const anira_tensor* inputs,
                                       const anira_tensor* outputs,
                                       double timeout_ms,
                                       const char* entry,
                                       const anira::SessionElement::PlanTable& plans,
                                       const size_t*& counts) noexcept {
    // An inline handler's call runs its inferences itself and collects them: the nonblocking
    // stem delivers its block, with or without an inference thread, and nothing waits. Neither it
    // nor a worker handler's call shares chunks (share false): only a hybrid one does.
    // A hybrid handler's call runs its own share itself and waits by the host's timeout for the
    // chunks the inference threads took (QH22), the loop the timeout picks as for worker. It
    // needs no inference thread to begin with (without one its call is inline's work and nothing
    // is in flight); a wait for a chunk an inference thread holds ends as a worker's does once
    // none is inside its loop (NoThread, below).
    switch (handler.m_manager->session().execution()) {
        case ANIRA_EXECUTION_INLINE:
            counts = handler.m_manager->process_nowait(inputs, outputs, &plans, /*share=*/false);
            return block_status(handler);
        case ANIRA_EXECUTION_HYBRID: break;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
            if (!anira::scheduler::InferenceThread::any_loop_active()) {
                counts =
                    handler.m_manager->process_nowait(inputs, outputs, &plans, /*share=*/false);
                rt_refuse(handler, ANIRA_ERROR_INVALID_STATE, entry);
                return ANIRA_ERROR_INVALID_STATE;
            }
            break;
    }
    anira::Core::WaitOutcome outcome = anira::Core::WaitOutcome::Done;
    counts = handler.m_manager->process_wait(inputs,
                                             outputs,
                                             twin_budget(timeout_ms),
                                             outcome,
                                             &plans,
                                             anira::Core::Waiter::Explicit,
                                             handler.m_manager->shares_call());
    if (outcome == anira::Core::WaitOutcome::NoThread) {
        rt_refuse(handler, ANIRA_ERROR_INVALID_STATE, entry);
        return ANIRA_ERROR_INVALID_STATE;
    }
    return block_status(handler);
}

anira_status pop_tensors_wait_body(anira_handler& handler,
                                   const anira_tensor* outputs,
                                   double timeout_ms,
                                   const char* entry,
                                   const anira::SessionElement::PlanTable& plans,
                                   const size_t*& counts) noexcept {
    // As process_tensors_wait_body: an inline handler's pop never waits, a hybrid handler's
    // waits by the host's timeout for the chunks the inference threads took.
    switch (handler.m_manager->session().execution()) {
        case ANIRA_EXECUTION_INLINE:
            counts = handler.m_manager->pop_data_nowait(outputs, &plans, /*share=*/false);
            return block_status(handler);
        case ANIRA_EXECUTION_HYBRID: break;
        case ANIRA_EXECUTION_AUTO:
        case ANIRA_EXECUTION_FORCE32: anira::capi::unresolved_execution(); [[fallthrough]];
        case ANIRA_EXECUTION_WORKER:
            if (!anira::scheduler::InferenceThread::any_loop_active()) {
                counts = handler.m_manager->pop_data_nowait(outputs, &plans, /*share=*/false);
                rt_refuse(handler, ANIRA_ERROR_INVALID_STATE, entry);
                return ANIRA_ERROR_INVALID_STATE;
            }
            break;
    }
    anira::Core::WaitOutcome outcome = anira::Core::WaitOutcome::Done;
    counts = handler.m_manager->pop_data_wait(outputs,
                                              twin_budget(timeout_ms),
                                              outcome,
                                              &plans,
                                              anira::Core::Waiter::Explicit,
                                              handler.m_manager->shares_call());
    if (outcome == anira::Core::WaitOutcome::NoThread) {
        rt_refuse(handler, ANIRA_ERROR_INVALID_STATE, entry);
        return ANIRA_ERROR_INVALID_STATE;
    }
    return block_status(handler);
}

}  // namespace

// ==== the trampolines of ANIRA_MISS_CALLBACK ==================================================

namespace anira::capi {

// What the manager calls once per missed block under ANIRA_MISS_CALLBACK, on the thread that
// drives the call: it forwards the arrays the copy path was handed, as they are, to the host's
// function: the caller's own arrays of a multi form, one tensor per slot of the side (a State
// position holds the empty tensor the caller put there), or a single form's staged arrays.
// Nothing is built on a miss. First the non-empty Static output elements are filled
// with the stored value (the arrays of a single form carry none), so the function finds the
// latest captured value there and may leave it or write its own; what it writes goes to the
// caller's memory and never into the store. The host's status decides about the Streamed
// outputs: ANIRA_OK means they are filled, anything else makes the manager zero-fill them.
// prepare refused a CALLBACK contract without a function, so the pointer is set.
bool miss_hook(void* ctx,
               const anira_tensor* inputs,
               uint32_t num_inputs,
               const anira_tensor* outputs,
               uint32_t num_outputs) noexcept ANIRA_NONBLOCKING {
    auto* handler = static_cast<anira_handler*>(ctx);
    get_static_outputs(*handler, outputs);
    handler->m_miss_fn_ran = true;
    return handler->m_miss_fn(handler,
                              inputs,
                              num_inputs,
                              outputs,
                              num_outputs,
                              handler->m_miss_user_data) == ANIRA_OK;
}

// ANIRA_MISS_CALLBACK for a dropped hop: the host's function with the hop's tensors. A hop
// carries no Static slot and fills nothing of the running call, so neither the Static outputs nor
// m_miss_fn_ran are touched.
bool drop_hook(void* ctx,
               const anira_tensor* inputs,
               uint32_t num_inputs,
               const anira_tensor* outputs,
               uint32_t num_outputs) noexcept ANIRA_NONBLOCKING {
    auto* handler = static_cast<anira_handler*>(ctx);
    return handler->m_miss_fn(handler,
                              inputs,
                              num_inputs,
                              outputs,
                              num_outputs,
                              handler->m_miss_user_data) == ANIRA_OK;
}

}  // namespace anira::capi

// ==== the Hard entries over host tensors ======================================================
// The order of every entry: the caller's counts zeroed, the NULL handler (not recorded), the
// prepared check, the arguments, every tensor validated before anything is pushed, the read
// lease on the session's plan table (see "the read leases": held until the entry returns, its
// table handed to the stem), the stem, the counts the stem returns, the status. The process and
// pop stems wait for the call's block under a resolved driver_ratio above 0 when the call
// requests a Streamed output (InferenceManager::waits_by_ratio), the wait outside
// RealtimeSanitizer's scope; at 0 they never wait, and read the clock once only to date the
// chunks a call hands to the inference threads (none under inline execution). A push never waits.

anira_status ANIRA_CALL anira_handler_process(anira_handler* handler,
                                              const anira_tensor* in,
                                              uint32_t in_slot,
                                              const anira_tensor* out,
                                              uint32_t out_slot,
                                              size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    set_delivered(delivered, 0);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler, both_slots(*handler, in, in_slot, out, out_slot), __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = slot_tensor_status(*handler, *in, true, in_slot, __func__);
    if (status == ANIRA_OK) {
        status = slot_tensor_status(*handler, *out, false, out_slot, __func__);
    }
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    const StagedSlotArray inputs(*handler, true, *in, in_slot);
    const StagedSlotArray outputs(*handler, false, *out, out_slot);
    const size_t* counts =
        handler->m_manager->process(inputs.array(), outputs.array(), entry.plans());
    set_delivered(delivered, counts[out_slot]);
    return block_status(*handler);
}

anira_status ANIRA_CALL anira_handler_process_multi(anira_handler* handler,
                                                    const anira_tensor* inputs,
                                                    uint32_t num_inputs,
                                                    const anira_tensor* outputs,
                                                    uint32_t num_outputs,
                                                    size_t* delivered)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    zero_delivered(delivered, num_outputs);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler,
                       slot_array(inputs, num_inputs, handler->m_num_inputs) &&
                           slot_array(outputs, num_outputs, handler->m_num_outputs),
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = side_tensors_status(*handler, inputs, true, __func__);
    if (status == ANIRA_OK) { status = side_tensors_status(*handler, outputs, false, __func__); }
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    // The sequence: the Static inputs, the streamed call, the Static outputs.
    set_static_inputs(*handler, inputs);
    handler->m_miss_fn_ran = false;
    const size_t* counts = handler->m_manager->process(inputs, outputs, entry.plans());
    finish_multi(*handler, outputs, counts, delivered);
    return block_status(*handler);
}

anira_status ANIRA_CALL anira_handler_push_data(anira_handler* handler,
                                                const anira_tensor* in,
                                                uint32_t slot) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler, input_slot(*handler, in, slot), __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status = slot_tensor_status(*handler, *in, true, slot, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    const StagedSlotArray inputs(*handler, true, *in, slot);
    handler->m_manager->push_data(inputs.array(), entry.plans());
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_push_data_multi(anira_handler* handler,
                                                      const anira_tensor* inputs,
                                                      uint32_t num_inputs)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler, slot_array(inputs, num_inputs, handler->m_num_inputs), __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status = side_tensors_status(*handler, inputs, true, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    set_static_inputs(*handler, inputs);
    handler->m_manager->push_data(inputs, entry.plans());
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_pop_data(anira_handler* handler,
                                               const anira_tensor* out,
                                               uint32_t slot,
                                               size_t* delivered) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    set_delivered(delivered, 0);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler, output_slot(*handler, out, slot), __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status = slot_tensor_status(*handler, *out, false, slot, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    const StagedSlotArray outputs(*handler, false, *out, slot);
    const size_t* counts = handler->m_manager->pop_data(outputs.array(), entry.plans());
    set_delivered(delivered, counts[slot]);
    return block_status(*handler);
}

anira_status ANIRA_CALL anira_handler_pop_data_multi(anira_handler* handler,
                                                     const anira_tensor* outputs,
                                                     uint32_t num_outputs,
                                                     size_t* delivered)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    zero_delivered(delivered, num_outputs);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler,
                       slot_array(outputs, num_outputs, handler->m_num_outputs),
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status = side_tensors_status(*handler, outputs, false, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    handler->m_miss_fn_ran = false;
    const size_t* counts = handler->m_manager->pop_data(outputs, entry.plans());
    finish_multi(*handler, outputs, counts, delivered);
    return block_status(*handler);
}

// ==== the Static entries ======================================================================
// Legal from anira_handler_create on, prepared or not, and on any thread: the store is the
// handler's, and each side has the latch its threads need (port.h). The order: the NULL handler
// (not recorded), the slot and the tensor pointer, the tensor against the slot, the copy.
// An input has one writer at a time: a store that meets another thread inside its store of the
// same slot stores nothing and says so (ANIRA_ERROR_CONCURRENT_CALL), a legal overlap like two
// selection entries' and, like theirs, neither recorded in the handler's latch nor logged; the
// caller stores again. An output is read by as many threads as come.

anira_status ANIRA_CALL anira_handler_set_static_input(anira_handler* handler,
                                                       uint32_t slot,
                                                       const anira_tensor* tensor)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    anira::capi::StaticInputSlot* store =
        anira::capi::static_input_slot(handler->m_input_ports, slot);
    if (!has_arguments(*handler, store != nullptr && tensor != nullptr, __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status =
        static_tensor_status(*handler, *store, *tensor, true, slot, __func__);
    if (status != ANIRA_OK) { return status; }
    return store->write(*tensor);
}

anira_status ANIRA_CALL anira_handler_get_static_output(anira_handler* handler,
                                                        uint32_t slot,
                                                        const anira_tensor* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira::capi::StaticOutputSlot* store =
        anira::capi::static_output_slot(handler->m_output_ports, slot);
    if (!has_arguments(*handler, store != nullptr && out != nullptr, __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const anira_status status = static_tensor_status(*handler, *store, *out, false, slot, __func__);
    if (status != ANIRA_OK) { return status; }
    store->read(*out);
    return ANIRA_OK;
}

// ==== what the prepare resolved for the stream ===============================================
// Getters on any thread, not Hard entries: nothing is recorded. They load the handler's own
// atomics, which prepare stores from its resolved snapshot before it marks the handler prepared,
// and never reach into the snapshot or the session, which a prepare on another thread may be
// replacing.

double ANIRA_CALL anira_handler_get_driver_ratio(const anira_handler* handler)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) {
        return ANIRA_DRIVER_RATIO_AUTO;
    }
    // The handler's own atomic, which prepare stores from its resolved snapshot: no read of the
    // snapshot or the session, which a prepare on another thread may be replacing.
    return handler->m_driver_ratio.load(std::memory_order_relaxed);
}

anira_execution ANIRA_CALL anira_handler_get_execution(const anira_handler* handler)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) {
        return ANIRA_EXECUTION_AUTO;
    }
    // The handler's own atomic, stored by prepare from its resolved snapshot, as the ratio's.
    return handler->m_execution.load(std::memory_order_relaxed);
}

anira_status ANIRA_CALL anira_handler_get_scheduling(const anira_handler* handler,
                                                     anira_scheduling* policy,
                                                     int32_t* value)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (policy == nullptr || value == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    // Nothing resolved: AUTO, as the execution's getter answers.
    anira::capi::Scheduling scheduling;
    if (handler != nullptr && handler->m_prepared.load(std::memory_order_acquire)) {
        // The handler's own word, stored by prepare from its resolved snapshot, as the
        // execution's: the class and its value never tear.
        scheduling = handler->m_scheduling.load(std::memory_order_relaxed);
    }
    *policy = scheduling.m_policy;
    *value = scheduling.m_value;
    return ANIRA_OK;
}

// ==== latencies, the ring state, reset, rt_error =============================================
// The latency accessors are not Hard entries: nothing is recorded. They load the handler's own
// figures, which prepare stores at every sizing of the session (publish_latencies), and never
// reach into the session: one entry per output slot, 0 for a tensor without a ring (Static,
// State).

uint32_t ANIRA_CALL anira_handler_get_latency(const anira_handler* handler,
                                              uint32_t slot) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr || !handler->m_prepared.load(std::memory_order_acquire)) { return 0U; }
    if (slot >= handler->m_latencies.size()) { return 0U; }
    return handler->m_latencies[slot].load(std::memory_order_relaxed);
}

anira_status ANIRA_CALL anira_handler_get_latencies(const anira_handler* handler,
                                                    uint32_t* count,
                                                    uint32_t* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr || count == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!handler->m_prepared.load(std::memory_order_acquire)) { return ANIRA_ERROR_NOT_PREPARED; }
    const auto total = static_cast<uint32_t>(handler->m_latencies.size());
    if (out == nullptr) {
        *count = total;
        return ANIRA_OK;
    }
    const uint32_t capacity = *count;
    const uint32_t written = std::min(capacity, total);
    for (uint32_t slot = 0; slot < written; ++slot) {
        out[slot] = handler->m_latencies[slot].load(std::memory_order_relaxed);
    }
    *count = total;
    return capacity < total ? ANIRA_INCOMPLETE : ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_get_available_samples(anira_handler* handler,
                                                            uint32_t slot,
                                                            uint32_t channel,
                                                            size_t* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    set_delivered(out, 0);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler, out != nullptr && slot < handler->m_num_outputs, __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    // What the slot is, off its port (a tensor with a stream has a stream port, and its channel
    // count is prepare's): no read of a variant's derivation.
    const anira::capi::StreamPort* const stream =
        anira::capi::stream_port(handler->m_output_ports, slot);
    // The ring's own accessor is unbounded on the channel (an output without a ring has no
    // channel to check).
    if (stream != nullptr && !has_arguments(*handler, channel < stream->m_channels, __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    // The call collects the completed inferences, on the driver thread: under the read lease
    // of that thread's entries.
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    // An output without a ring (Static, State): 0, nothing recorded, and the completed
    // inferences collected all the same (the manager's call collects before it answers 0), so a
    // Static output's stored value is the latest collected one after this call too.
    if (stream == nullptr) {
        static_cast<void>(handler->m_manager->get_available_samples(slot, 0));
        return ANIRA_OK;
    }
    *out = handler->m_manager->get_available_samples(slot, channel);
    return ANIRA_OK;
}

void ANIRA_CALL anira_handler_reset(anira_handler* handler) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return; }
    if (handler->m_runnable.load(std::memory_order_acquire) &&
        !handler->m_async.load(std::memory_order_relaxed)) {
        // The stream's reset, on the driver thread: under the read lease of that thread's
        // entries, so that a control thread which waits for the leases waits for a reset in
        // progress too. The reset reads no table and has no status to refuse with: when another
        // driver-thread entry holds the reader slot (two threads drive the handler, which the
        // thread contract forbids) it resets all the same, and records nothing, since the latch
        // is re-armed right below.
        const auto plans = handler->m_manager->claim_plans();
        handler->m_manager->reset();
    }
    const uint32_t suppressed = handler->m_rt.rearm();
    if (suppressed > 0) {
        ANIRA_LOG_RT_INFO(anira::log_group::k_capi,
                          "anira_handler_reset: %u real-time failures were suppressed since "
                          "the last prepare or reset",
                          suppressed);
    }
}

anira_status ANIRA_CALL anira_handler_rt_error(const anira_handler* handler)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    return handler == nullptr ? ANIRA_OK : handler->m_rt.rt_error();
}

// ==== the _wait twins over host tensors =======================================================
// A twin is its bare form with `double timeout_ms` appended as the last parameter. The same
// checks as the nonblocking stems (the prepared check before the thread count), the timeout
// among the arguments (accepted_timeout), then the wait; not ANIRA_NONBLOCKING.

anira_status ANIRA_CALL anira_handler_process_wait(anira_handler* handler,
                                                   const anira_tensor* in,
                                                   uint32_t in_slot,
                                                   const anira_tensor* out,
                                                   uint32_t out_slot,
                                                   size_t* delivered,
                                                   double timeout_ms) ANIRA_NOEXCEPT {
    set_delivered(delivered, 0);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(
            *handler,
            both_slots(*handler, in, in_slot, out, out_slot) && accepted_timeout(timeout_ms),
            __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = slot_tensor_status(*handler, *in, true, in_slot, __func__);
    if (status == ANIRA_OK) {
        status = slot_tensor_status(*handler, *out, false, out_slot, __func__);
    }
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    const StagedSlotArray inputs(*handler, true, *in, in_slot);
    const StagedSlotArray outputs(*handler, false, *out, out_slot);
    const size_t* counts = nullptr;
    status = process_tensors_wait_body(*handler,
                                       inputs.array(),
                                       outputs.array(),
                                       timeout_ms,
                                       __func__,
                                       *entry.plans(),
                                       counts);
    set_delivered(delivered, counts[out_slot]);
    return status;
}

anira_status ANIRA_CALL anira_handler_process_multi_wait(anira_handler* handler,
                                                         const anira_tensor* inputs,
                                                         uint32_t num_inputs,
                                                         const anira_tensor* outputs,
                                                         uint32_t num_outputs,
                                                         size_t* delivered,
                                                         double timeout_ms) ANIRA_NOEXCEPT {
    zero_delivered(delivered, num_outputs);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler,
                       slot_array(inputs, num_inputs, handler->m_num_inputs) &&
                           slot_array(outputs, num_outputs, handler->m_num_outputs) &&
                           accepted_timeout(timeout_ms),
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = side_tensors_status(*handler, inputs, true, __func__);
    if (status == ANIRA_OK) { status = side_tensors_status(*handler, outputs, false, __func__); }
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    set_static_inputs(*handler, inputs);
    handler->m_miss_fn_ran = false;
    const size_t* counts = nullptr;
    status = process_tensors_wait_body(*handler,
                                       inputs,
                                       outputs,
                                       timeout_ms,
                                       __func__,
                                       *entry.plans(),
                                       counts);
    finish_multi(*handler, outputs, counts, delivered);
    return status;
}

anira_status ANIRA_CALL anira_handler_pop_data_wait(anira_handler* handler,
                                                    const anira_tensor* out,
                                                    uint32_t slot,
                                                    size_t* delivered,
                                                    double timeout_ms) ANIRA_NOEXCEPT {
    set_delivered(delivered, 0);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler,
                       output_slot(*handler, out, slot) && accepted_timeout(timeout_ms),
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = slot_tensor_status(*handler, *out, false, slot, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    const StagedSlotArray outputs(*handler, false, *out, slot);
    const size_t* counts = nullptr;
    status = pop_tensors_wait_body(*handler,
                                   outputs.array(),
                                   timeout_ms,
                                   __func__,
                                   *entry.plans(),
                                   counts);
    set_delivered(delivered, counts[slot]);
    return status;
}

anira_status ANIRA_CALL anira_handler_pop_data_multi_wait(anira_handler* handler,
                                                          const anira_tensor* outputs,
                                                          uint32_t num_outputs,
                                                          size_t* delivered,
                                                          double timeout_ms) ANIRA_NOEXCEPT {
    zero_delivered(delivered, num_outputs);
    if (handler == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    if (!is_prepared(*handler, __func__)) { return ANIRA_ERROR_NOT_PREPARED; }
    if (!is_hard(*handler, __func__)) { return ANIRA_ERROR_WRONG_CONTRACT; }
    if (!has_arguments(*handler,
                       slot_array(outputs, num_outputs, handler->m_num_outputs) &&
                           accepted_timeout(timeout_ms),
                       __func__)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira_status status = side_tensors_status(*handler, outputs, false, __func__);
    if (status != ANIRA_OK) { return status; }
    const DriverEntry entry(*handler);
    if (!entry.claimed()) { return concurrent_driver_call(*handler, __func__); }
    handler->m_miss_fn_ran = false;
    const size_t* counts = nullptr;
    status = pop_tensors_wait_body(*handler, outputs, timeout_ms, __func__, *entry.plans(), counts);
    finish_multi(*handler, outputs, counts, delivered);
    return status;
}
