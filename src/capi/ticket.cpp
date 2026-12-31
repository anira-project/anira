// The Async contract's ticket entries of anira/abi/ticket.h (see ticket.h): submit, the ticket
// accessors, cancel, close, the job counts and anira's own tensors; on WebAssembly the handler's
// end word of anira/anira_em.h, the page's wake.
#include "ticket.h"

#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/ticket.h>
#include <anira/anira_em.h>  // IWYU pragma: keep (anira_em_handler_end_word, on WebAssembly)

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../engines/Adapter.h"  // IWYU pragma: keep (engine::Loaded::k_default_buffer_alignment)
#include "../scheduler/Actor.h"
#include "../scheduler/ChunkMark.h"
#include "../scheduler/ChunkStorage.h"
#include "../scheduler/Core.h"
#include "../scheduler/JobStream.h"
#include "../scheduler/JobTable.h"
#include "../scheduler/SessionElement.h"
#include "../scheduler/TensorRun.h"
#include "../utils/Logger.h"
#include "capi_internal.h"
#include "entry.h"
#include "ext_registry.h"
#include "handler.h"
#include "handles.h"
#include "selection.h"
#include "validate.h"
#include "wait_timeout.h"

using anira::scheduler::JobBinding;
using anira::scheduler::JobError;
using anira::scheduler::JobForm;
using anira::scheduler::JobRecord;
using anira::scheduler::JobSlot;
using anira::scheduler::JobState;
using anira::scheduler::JobStream;
using anira::scheduler::JobTable;

namespace anira::capi {

JobSession::~JobSession() {
    static_cast<void>(release());
}

std::optional<uint16_t> JobSession::release() noexcept {
    if (!m_released) {
        // Off the run list, the queued jobs ended CANCELLED, the running ones waited for, the
        // prepared handles given back, the loaded models released.
        Core::release_session(m_session);
        m_released = true;
    }
    // A session a refused prepare dropped before its table was installed handed out nothing.
    if (!m_session->has_jobs()) { return std::nullopt; }
    return m_session->jobs().first_generation_after();
}

}  // namespace anira::capi

namespace {

// ==== the handler of a ticket entry ===========================================================

// The job table of a handler prepared under an Async contract, or the status that refuses the
// call: ANIRA_ERROR_INVALID_ARGUMENT for NULL, ANIRA_ERROR_NOT_PREPARED, ANIRA_ERROR_WRONG_CONTRACT
// for a Hard handler. The acquire of m_runnable orders what the prepare built.
struct JobsOf {
    anira::SessionElement* m_session = nullptr;
    anira_status m_status = ANIRA_OK;
};

JobsOf jobs_of(const anira_handler* handler) noexcept ANIRA_NONBLOCKING {
    if (handler == nullptr) { return {.m_status = ANIRA_ERROR_INVALID_ARGUMENT}; }
    if (!handler->m_runnable.load(std::memory_order_acquire)) {
        return {.m_status = ANIRA_ERROR_NOT_PREPARED};
    }
    if (!handler->m_async.load(std::memory_order_relaxed)) {
        return {.m_status = ANIRA_ERROR_WRONG_CONTRACT};
    }
    return {.m_session = &handler->m_jobs->session()};
}

// ==== submit's checks =========================================================================

// A refusal of submit: recorded last-wins in the handler's rt_error and logged on the kind's first
// occurrence since the latch's re-arm, naming the slot and what is wrong (static text).
anira_status refuse(anira_handler& handler,
                    anira_status status,
                    bool input,
                    uint32_t slot,
                    const char* why) noexcept ANIRA_NONBLOCKING {
    if (!handler.m_rt.record(status)) { return status; }
    [[maybe_unused]] const std::string& name = handler.m_signature.side(input).m_names[slot];
    ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi,
                           "anira_handler_submit: %s slot %u '%s': %s; no ticket",
                           input ? "input" : "output",
                           slot,
                           name.c_str(),
                           why);
    return status;
}

// Whether memory at `base` plus `byte_offset` starts off a multiple of `element_size`, in unsigned
// arithmetic: no pointer is formed (host_tensor_status checks the offset against the address
// space, before or after this).
bool misaligned_to_element(const void* base,
                           uint64_t byte_offset,
                           int64_t element_size) noexcept ANIRA_NONBLOCKING {
    if (element_size <= 1) { return false; }
    const uint64_t first =
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base)) + byte_offset;  // NOLINT
    return first % static_cast<uint64_t>(element_size) != 0;
}

// What a host tensor's description is, against its slot's dtype and rank (not its extents): the
// checks every non-empty tensor of a job passes, in the order domain, acquire, flags, rank,
// extents' signs, dtype, memory (a planar tensor's plane count, its planes and their alignment),
// strides, the reach of its offsets (every product over the descriptor within int64, its largest
// offset in bytes and its byte_offset within ptrdiff_t) and the alignment of its first element.
anira_status host_tensor_status(const anira_tensor& tensor,
                                const JobSlot& slot,
                                bool output,
                                const char*& why,
                                bool any_dtype = false) noexcept ANIRA_NONBLOCKING {
    if (tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST) &&
        tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST_PINNED)) {
        why = "the tensor is not host memory (device data is refused until M4)";
        return ANIRA_ERROR_NOT_SUPPORTED;
    }
    if (tensor.acquire.kind != static_cast<uint32_t>(ANIRA_SYNC_NONE)) {
        why = "the tensor carries an acquire token (refused until M4)";
        return ANIRA_ERROR_NOT_SUPPORTED;
    }
    constexpr uint32_t k_accepted_flags = static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY) |
                                          static_cast<uint32_t>(ANIRA_TENSOR_DISCARD_CONTENTS) |
                                          static_cast<uint32_t>(ANIRA_TENSOR_HOST_COHERENT) |
                                          static_cast<uint32_t>(ANIRA_TENSOR_PLANAR);
    if ((tensor.flags & ~k_accepted_flags) != 0U) {
        why = "the tensor carries a flag this library does not know";
        return ANIRA_ERROR_NOT_SUPPORTED;
    }
    if (output && (tensor.flags & static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY)) != 0U) {
        why = "an output is ANIRA_TENSOR_READ_ONLY";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (static_cast<size_t>(tensor.ndim) != slot.m_dims.size()) {
        why = "the tensor's rank is not the spec's";
        return ANIRA_ERROR_CONFIG;
    }
    for (uint32_t axis = 0; axis < tensor.ndim; ++axis) {
        if (tensor.shape[axis] < 0) {
            why = "an extent of the tensor is negative";
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
    }
    // A slot whose bytes the processor moves through its view may carry the host's own dtype,
    // which the processor converts (#346); every other one the spec's.
    if (any_dtype ? anira::tensor_run::dtype_size(tensor.dtype) == 0
                  : tensor.dtype != slot.m_dtype) {
        why = any_dtype ? "the tensor's dtype is no dtype this library knows"
                        : "the tensor's dtype is not the spec's (nothing converts)";
        return ANIRA_ERROR_CONFIG;
    }
    const bool planar = anira::tensor_run::is_planar(tensor);
    if (planar ? tensor.handle.planes.ptrs == nullptr : tensor.handle.host.ptr == nullptr) {
        why = "the tensor names no memory";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (planar &&
        (tensor.ndim == 0 || !std::cmp_equal(tensor.handle.planes.count, tensor.shape[0]))) {
        why = "the tensor's plane count is not its shape[0]";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const auto element_size = static_cast<int64_t>(anira::tensor_run::dtype_size(tensor.dtype));
    if (planar) {
        for (int64_t plane = 0; plane < tensor.shape[0]; ++plane) {
            if (tensor.handle.planes.ptrs[plane] == nullptr) {
                why = "a plane of the tensor names no memory";
                return ANIRA_ERROR_INVALID_ARGUMENT;
            }
            if (misaligned_to_element(tensor.handle.planes.ptrs[plane],
                                      tensor.byte_offset,
                                      element_size)) {
                why = "a plane of the tensor does not start on a multiple of its element size";
                return ANIRA_ERROR_INVALID_ARGUMENT;
            }
        }
    }
    const bool any_stride = anira::scheduler::job_tensor::has_strides(tensor);
    if (any_stride) {
        for (uint32_t axis = planar ? 1U : 0U; axis < tensor.ndim; ++axis) {
            if (tensor.strides[axis] < 0 || (tensor.strides[axis] == 0 && tensor.shape[axis] > 1)) {
                why =
                    "the tensor's strides cannot address it (negative, or 0 on an axis longer "
                    "than 1)";
                return ANIRA_ERROR_INVALID_ARGUMENT;
            }
        }
    }
    // Every product and offset the conformance check and the copies form over the descriptor
    // fits: the extents' within int64 (zero extents aside, as a packed stride steps over them),
    // the largest element offset within int64 and in bytes within ptrdiff_t (a copy's steps; an
    // axis of one element is never stepped, strides_of), and the byte_offset beside it within
    // ptrdiff_t. A descriptor past it describes no memory a host has.
    int64_t product = 1;
    int64_t reach = 0;
    for (uint32_t axis = planar ? 1U : 0U; axis < tensor.ndim; ++axis) {
        const int64_t extent = tensor.shape[axis];
        if (extent == 0) { continue; }
        const int64_t stride = any_stride ? tensor.strides[axis] : 0;
        if (product > INT64_MAX / extent ||
            (stride > 0 && extent - 1 > (INT64_MAX - reach) / stride)) {
            why = "the tensor's extents or strides address past int64";
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        product *= extent;
        reach += (extent - 1) * stride;
    }
    if (!any_stride) { reach = product - 1; }
    if (element_size > 0 && reach > static_cast<int64_t>(PTRDIFF_MAX) / element_size) {
        why =
            "the tensor's largest element offset in bytes passes the platform's "
            "pointer-difference range (ptrdiff_t)";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (std::cmp_greater(tensor.byte_offset,
                         static_cast<int64_t>(PTRDIFF_MAX) - (reach * element_size))) {
        why =
            "the tensor's byte_offset with its largest element offset passes the platform's "
            "pointer-difference range (ptrdiff_t)";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    if (!planar &&
        misaligned_to_element(tensor.handle.host.ptr, tensor.byte_offset, element_size)) {
        why = "the tensor's memory does not start on a multiple of its element size";
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    return ANIRA_OK;
}

// Whether `extent` is a legal window of `slot` (its Time axis the job sets).
bool legal_window(const JobSlot& slot, int64_t extent) noexcept ANIRA_NONBLOCKING {
    if (extent < slot.m_window_min) { return false; }
    if (slot.m_window_max != ANIRA_UNBOUNDED && extent > slot.m_window_max) { return false; }
    return slot.m_quantum <= 1 || extent % slot.m_quantum == 0;
}

// The window a job of extent `extent` runs at on `slot` under ANIRA_PAD_ZEROS: the next legal
// one at or above it; 0 where none is (above the effective maximum).
int64_t padded_window(const JobSlot& slot, int64_t extent) noexcept ANIRA_NONBLOCKING {
    int64_t window = std::max(extent, slot.m_window_min);
    if (slot.m_quantum > 1) {
        const std::optional<int64_t> next =
            anira::tensor_run::next_multiple(window, slot.m_quantum);
        if (!next.has_value()) { return 0; }
        window = *next;
    }
    if (slot.m_window_max != ANIRA_UNBOUNDED && window > slot.m_window_max) { return 0; }
    return window;
}

// a * num / den when it is a count; -1 otherwise, a negative anchor and a product past int64
// included (the anchor's extent is the host's, read before its own check). The ratio is in lowest
// terms (job_form), so a count exists only on a multiple of den (as the prepare's follower range
// counts it): (a / den) * num.
int64_t follow(int64_t anchor, const JobSlot& slot) noexcept ANIRA_NONBLOCKING {
    if (anchor < 0 || slot.m_ratio_num <= 0 || slot.m_ratio_den <= 0) { return -1; }
    if (anchor % slot.m_ratio_den != 0) { return -1; }
    const int64_t multiple = anchor / slot.m_ratio_den;
    return multiple > INT64_MAX / slot.m_ratio_num ? -1 : multiple * slot.m_ratio_num;
}

// The extents of a job on its Time axes: the anchor's (the job's and the one its inference runs
// at), computed by submit's first pass.
struct AnchorExtent {
    int64_t m_job = 0;
    int64_t m_run = 0;
};

// The Time extent a follower (a tensor whose Time extent is the anchor's by its ratio) runs at:
// the anchor's run extent by the ratio, which must be a legal window of the follower's own (its
// spec's window and quantum within the anchor's by the ratio), since the follower's storage is
// sized at the largest of them. Refused otherwise, its own extent having passed.
anira_status follower_run_status(const JobSlot& slot,
                                 const AnchorExtent& anchor,
                                 int64_t& run,
                                 const char*& why) noexcept ANIRA_NONBLOCKING {
    run = follow(anchor.m_run, slot);
    if (run < 0) {
        why = "the anchor's run window is no whole count by the tensor's time ratio";
        return ANIRA_ERROR_CONFIG;
    }
    if (!legal_window(slot, run)) {
        why =
            "the anchor's window gives the tensor a Time extent (by its time ratio) that is no "
            "legal window of its own (its spec's window and window quantum)";
        return ANIRA_ERROR_CONFIG;
    }
    return ANIRA_OK;
}

// The Time extent a non-anchor slot runs at, and its job extent's check: a follower's is the
// anchor's by its ratio, exactly; an input of its own window is a legal window of its own (or
// padded). `run` receives the extent the inference runs at; the status refuses the job.
anira_status time_extent_status(const JobSlot& slot,
                                bool is_anchor,
                                int64_t extent,
                                const AnchorExtent& anchor,
                                anira_pad_policy pad,
                                int64_t& run,
                                const char*& why) noexcept ANIRA_NONBLOCKING {
    if (is_anchor || !slot.m_follows_anchor) {
        if (slot.m_window_max != ANIRA_UNBOUNDED && extent > slot.m_window_max) {
            why =
                "the Time extent is above the effective maximum window (the smaller of the spec's "
                "window_max and the contract's): a Buffer is one inference, never cut";
            return ANIRA_ERROR_CONFIG;
        }
        if (legal_window(slot, extent)) {
            run = is_anchor ? anchor.m_run : extent;
            return ANIRA_OK;
        }
        if (pad != ANIRA_PAD_ZEROS) {
            why =
                "the Time extent is no legal window (below window_min, or off the window "
                "quantum's grid); ANIRA_PAD_ZEROS pads it";
            return ANIRA_ERROR_CONFIG;
        }
        if (slot.unbounded()) {
            why =
                "the Time extent is off the grid under an unbounded effective window, which stages "
                "nothing (contract window_max)";
            return ANIRA_ERROR_CONFIG;
        }
        run = is_anchor ? anchor.m_run : padded_window(slot, extent);
        if (run <= 0 || !legal_window(slot, run)) {
            why = "no legal window at or above the Time extent to pad it to (ANIRA_PAD_ZEROS)";
            return ANIRA_ERROR_CONFIG;
        }
        return ANIRA_OK;
    }
    if (follow(anchor.m_job, slot) != extent) {
        why = "the Time extent is not the anchor's by the tensor's time ratio";
        return ANIRA_ERROR_CONFIG;
    }
    return follower_run_status(slot, anchor, run, why);
}

// One tensor of a job against its slot, beside the plan: its shape (every extent the spec's but a
// Time axis the job sets and a data-dependent axis, whose extent is the capacity) and its Time
// extent. `run` receives the Time extent its inference runs at (0 without a Time axis).
anira_status tensor_status(const anira_tensor& tensor,
                           const JobSlot& slot,
                           bool output,
                           bool is_anchor,
                           const AnchorExtent& anchor,
                           anira_pad_policy pad,
                           int64_t& run,
                           const char*& why,
                           bool any_dtype = false) noexcept ANIRA_NONBLOCKING {
    run = 0;
    const anira_status described = host_tensor_status(tensor, slot, output, why, any_dtype);
    if (described != ANIRA_OK) { return described; }
    for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
        const int64_t extent = tensor.shape[axis];
        if (slot.m_time_axis.has_value() && axis == *slot.m_time_axis) {
            const anira_status time =
                time_extent_status(slot, is_anchor, extent, anchor, pad, run, why);
            if (time != ANIRA_OK) { return time; }
            if (output && slot.m_data_dependent_axis.has_value() && run != extent) {
                why =
                    "a data-dependent output is written by the engine at the job's padded window, "
                    "which ANIRA_PAD_ZEROS cannot trim back: submit a legal window";
                return ANIRA_ERROR_CONFIG;
            }
            continue;
        }
        if (slot.m_data_dependent_axis.has_value() && axis == *slot.m_data_dependent_axis) {
            if (extent <= 0) {
                why = "the destination's capacity on the data-dependent axis is not positive";
                return ANIRA_ERROR_CONFIG;
            }
            continue;
        }
        if (extent != slot.m_dims[axis]) {
            why = "an extent is not the spec's";
            return ANIRA_ERROR_CONFIG;
        }
    }
    return ANIRA_OK;
}

// ==== the windows of a job of a Streamed anchor (#346) ========================================

// Whether a slot's bytes reach its model end through its view, moved by the processor's phase of
// its side (pre_process, post_process): it may carry the host's own dtype, which the processor
// converts.
bool moved_by_processor(const JobForm& form,
                        const JobSlot& slot,
                        bool input) noexcept ANIRA_NONBLOCKING {
    return form.has_view(slot) &&
           (input ? form.m_processor_moves_inputs : form.m_processor_moves_outputs);
}

// The head trim in effect of output `o` (anira_job_options_set_head_trim): the options' value, an
// output's latency for -1, 0 without; a Streamed output's alone.
int64_t trim_of(const anira_job_options* options,
                const JobSlot& slot,
                size_t o) noexcept ANIRA_NONBLOCKING {
    if (options == nullptr || o >= options->m_head_trim.size() || !slot.streamed()) { return 0; }
    const int64_t trim = options->m_head_trim[o];
    return trim < 0 ? slot.m_latency : trim;
}

// Whether a job flushes its stream's tail (anira_job_options_set_tail_flush): where its options
// say so, else as its stream decides: a NEW job flushes, a CONTINUE job does not.
bool flushes_tail(const anira_job_options* options) noexcept ANIRA_NONBLOCKING {
    if (options == nullptr) { return true; }
    return options->m_tail_flush.value_or(options->m_stream != ANIRA_JOB_STREAM_CONTINUE);
}

// The windows of a job of a Streamed anchor (JobRecord: the anchor's extent, the stream's (the
// extent and its tail flush), the count, the full and the last hop).
struct WindowPlan {
    int64_t m_extent = 0;
    int64_t m_stream = 0;
    uint32_t m_windows = 0;
    int64_t m_full_hop = 0;
    int64_t m_last_hop = 0;
};

// The plan of a job whose anchor's extent is `extent` (D3, D5): its stream runs `extent`
// elements, and under a tail flush on as many more zeros as the largest head trim of a Streamed
// output it writes needs (in the anchor's elements, rounded up). A fixed anchor hop cuts it into
// windows of that hop, the last one's tail zeros (the stream past its end). Under a flexible one
// the job's pad option decides a job whose extent fits the largest legal hop and is no legal hop
// itself: ANIRA_PAD_REJECT refuses it, ANIRA_PAD_ZEROS runs it. A stream that fits the largest
// legal hop runs in one window, at the next legal hop at or above it (the flush's zeros, and the
// pad's, behind the job); a longer one is cut into windows of the largest hop, the last one at the
// next legal hop at or above what is left (zeros behind it). Refused: a head trim past the stream
// (with the tail flush off, one that would drop every element the job makes), a plan past int64 or
// of more windows than 32 bits count, and under an unbounded window anything but one window at the
// stream's own extent (anira pads nothing there).
anira_status window_plan(const JobForm& form,
                         int64_t extent,
                         const anira_tensor* outputs,
                         const anira_job_options* options,
                         WindowPlan& plan,
                         const char*& why) noexcept ANIRA_NONBLOCKING {
    const anira::capi::AnchorHops& hops = form.m_hops;
    const bool unbounded = hops.unbounded();
    // The anchor elements the largest head trim of a Streamed output with a destination takes.
    int64_t trimmed = 0;
    for (size_t o = 0; o < form.m_outputs.size(); ++o) {
        const JobSlot& slot = form.m_outputs[o];
        if (!slot.streamed() || anira::scheduler::job_tensor::is_empty(outputs[o])) { continue; }
        const int64_t needed = slot.anchor_elements(trim_of(options, slot, o));
        if (needed < 0) {
            why = "the head trim of a Streamed output passes int64 in the anchor's elements";
            return ANIRA_ERROR_CONFIG;
        }
        trimmed = std::max(trimmed, needed);
    }
    const int64_t flush = flushes_tail(options) ? trimmed : 0;
    if (extent > INT64_MAX - flush) {
        why = "the job's stream with its tail flush passes int64";
        return ANIRA_ERROR_CONFIG;
    }
    const int64_t stream = extent + flush;
    if (trimmed > stream) {
        why =
            "the head trim of a Streamed output passes the job's stream (its tail flush off): it "
            "would drop every element the job makes";
        return ANIRA_ERROR_CONFIG;
    }
    if (!unbounded && stream > INT64_MAX - hops.m_last) {
        why = "the job's windows run its stream past int64";
        return ANIRA_ERROR_CONFIG;
    }
    plan.m_extent = extent;
    plan.m_stream = stream;
    int64_t windows = 1;
    if (!hops.varies()) {
        windows = anira::capi::ceil_div(stream, hops.m_first);
        plan.m_full_hop = hops.m_first;
        plan.m_last_hop = hops.m_first;
    } else {
        if (extent <= hops.m_last && !hops.legal(extent)) {
            if (unbounded) {
                why =
                    "the job's extent is no legal window, and under an unbounded effective window "
                    "(contract window_max) anira pads nothing (it stages nothing of a job's size)";
                return ANIRA_ERROR_CONFIG;
            }
            if (options == nullptr || options->m_pad != ANIRA_PAD_ZEROS) {
                why =
                    "the job's extent is no legal window of the anchor (below window_min, or off "
                    "the window quantum's grid, its overlap aside); ANIRA_PAD_ZEROS pads it";
                return ANIRA_ERROR_CONFIG;
            }
        }
        if (stream <= hops.m_last) {
            // One window: the job within the largest one runs in one shot.
            const int64_t hop = hops.at_or_above(stream);
            if (unbounded && hop != stream) {
                why =
                    "the job's stream with its tail flush is no legal window, and under an "
                    "unbounded effective window (contract window_max) anira pads nothing";
                return ANIRA_ERROR_CONFIG;
            }
            plan.m_full_hop = hop;
            plan.m_last_hop = hop;
        } else {
            windows = anira::capi::ceil_div(stream, hops.m_last);
            plan.m_full_hop = hops.m_last;
            plan.m_last_hop = hops.at_or_above(stream - ((windows - 1) * hops.m_last));
        }
    }
    if (std::cmp_greater(windows, UINT32_MAX) || plan.m_last_hop <= 0) {
        why = "the job's stream makes more windows than anira counts (2^32 - 1)";
        return ANIRA_ERROR_CONFIG;
    }
    plan.m_windows = static_cast<uint32_t>(windows);
    // Every Streamed slot's stream position at the end of the last window fits int64 (the end at
    // most a hop past the stream, which the check above bounds).
    const int64_t end = ((windows - 1) * plan.m_full_hop) + plan.m_last_hop;
    for (const std::vector<JobSlot>* side : {&form.m_inputs, &form.m_outputs}) {
        for (const JobSlot& slot : *side) {
            if (!slot.streamed()) { continue; }
            if (end / slot.m_ratio_den > (INT64_MAX - slot.m_overlap) / slot.m_ratio_num ||
                slot.at_anchor_rounded_up(stream) < 0) {
                why = "the job's windows run a Streamed tensor past int64 by its time ratio";
                return ANIRA_ERROR_CONFIG;
            }
        }
    }
    return ANIRA_OK;
}

// One Streamed tensor of a job against its slot (the first pass): its description, every extent
// the spec's but its Time extent, which is `expected` (the anchor's by the tensor's time ratio;
// the anchor's own: any above 0), and a planar tensor's planes not its Time axis.
anira_status streamed_status(const anira_tensor& tensor,
                             const JobSlot& slot,
                             bool output,
                             int64_t expected,
                             bool any_dtype,
                             const char*& why) noexcept ANIRA_NONBLOCKING {
    const anira_status described = host_tensor_status(tensor, slot, output, why, any_dtype);
    if (described != ANIRA_OK) { return described; }
    const size_t time = slot.m_time_axis.value_or(0);
    if (anira::tensor_run::is_planar(tensor) && time == 0) {
        why = "a planar tensor's planes are its first axis, which is the Time axis here";
        return ANIRA_ERROR_CONFIG;
    }
    for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
        if (axis == time) { continue; }
        if (tensor.shape[axis] != slot.m_dims[axis]) {
            why = "an extent is not the spec's";
            return ANIRA_ERROR_CONFIG;
        }
    }
    if (expected < 0 || tensor.shape[time] != expected) {
        why =
            "the Time extent is not the anchor's by the tensor's time ratio (a Streamed tensor of "
            "a "
            "job runs the job's whole stretch)";
        return ANIRA_ERROR_CONFIG;
    }
    return ANIRA_OK;
}

// Whether every window of a Streamed tensor binds in place (the edge cost ANIRA_EDGE_ZERO_COPY,
// and an unbounded window, stage nothing): no overlap, every window inside the job's tensor (an
// output's hop inside its destination past its head trim, or, for a slot with storage, wholly
// outside it: it lands in the storage, no element copied) and on the plan's boundary: what
// JobTable::run_window binds in place. `tensor` binds at all (JobBinding::InPlace: packed, its
// windows runs of its memory). `trim` is within the stream (window_plan).
bool every_window_in_place(const JobSlot& slot,
                           const anira_tensor& tensor,
                           bool input,
                           const WindowPlan& plan,
                           int64_t trim,
                           size_t alignment) noexcept ANIRA_NONBLOCKING {
    if (slot.m_overlap != 0 || !anira::scheduler::job_tensor::conforms(tensor, alignment)) {
        return false;
    }
    const size_t time = slot.m_time_axis.value_or(0);
    // The bytes of one step along the Time axis (a run of the packed memory).
    auto step = static_cast<int64_t>(anira::tensor_run::dtype_size(tensor.dtype));
    for (size_t axis = time + 1; axis < tensor.ndim; ++axis) { step *= tensor.shape[axis]; }
    const int64_t full = slot.at_anchor(plan.m_full_hop);
    const int64_t windows = plan.m_windows;
    const bool aligned =
        windows == 1 || alignment == 0 || (full * step) % static_cast<int64_t>(alignment) == 0;
    const int64_t produced = ((windows - 1) * full) + slot.at_anchor(plan.m_last_hop);
    const int64_t extent = tensor.shape[time];
    if (input) { return aligned && produced <= extent; }
    // What the windows write of the destination ends at the destination's end or at the stream's
    // (its elements past the stream are zeros, JobTable::run_window), whichever comes first: the
    // stream's end by the slot's ratio, rounded up, at most `produced`.
    const int64_t stream_end =
        std::min(slot.at_anchor_rounded_up(plan.m_stream), produced);  // counted: window_plan
    const int64_t end = trim >= stream_end - extent ? stream_end : trim + extent;
    // A slot without storage (an unbounded window) has every window inside the destination.
    if (!slot.has_storage()) { return aligned && trim == 0 && produced <= end; }
    // The written part's ends fall on a window's boundary, or outside what the windows write.
    const auto boundary = [&](int64_t at) {
        return at <= 0 || at >= produced || (at % full == 0 && at <= (windows - 1) * full);
    };
    return aligned && boundary(trim) && boundary(end);
}

// The anchor's extents of a job (submit's first look): the anchor input's Time extent, and the
// window its inference runs at (the extent, or under ANIRA_PAD_ZEROS the next legal window). A
// tensor that cannot be the anchor's leaves them 0: the anchor slot's own check refuses it.
AnchorExtent anchor_extent(const JobForm& form,
                           const anira_tensor* inputs,
                           anira_pad_policy pad) noexcept ANIRA_NONBLOCKING {
    AnchorExtent out;
    if (!form.m_anchor.has_value()) { return out; }
    const auto index = static_cast<uint32_t>(*form.m_anchor);
    const JobSlot& slot = form.m_inputs[index];
    const anira_tensor& tensor = inputs[index];
    if (anira::scheduler::job_tensor::is_empty(tensor) || tensor.ndim != slot.m_dims.size() ||
        !slot.m_time_axis.has_value()) {
        return out;
    }
    out.m_job = tensor.shape[*slot.m_time_axis];
    out.m_run = out.m_job;
    if (legal_window(slot, out.m_job)) { return out; }
    if (pad == ANIRA_PAD_ZEROS && !slot.unbounded() &&
        (slot.m_window_max == ANIRA_UNBOUNDED || out.m_job <= slot.m_window_max)) {
        const int64_t padded = padded_window(slot, out.m_job);
        if (padded > 0) { out.m_run = padded; }
    }
    return out;
}

// Submit's first pass over one side: every tensor against its slot, beside the plan. Nothing is
// written.
anira_status side_status(anira_handler& handler,
                         const JobForm& form,
                         const anira_tensor* tensors,
                         bool input,
                         const AnchorExtent& anchor,
                         anira_pad_policy pad) noexcept ANIRA_NONBLOCKING {
    const std::vector<JobSlot>& slots = input ? form.m_inputs : form.m_outputs;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        const JobSlot& slot = slots[i];
        if (slot.streamed()) { continue; }  // streamed_side_status
        const anira_tensor& tensor = tensors[i];
        const bool empty = anira::scheduler::job_tensor::is_empty(tensor);
        const char* why = "";
        if (slot.m_role == ANIRA_ROLE_STATE) {
            if (!empty) {
                return refuse(handler,
                              ANIRA_ERROR_INVALID_ARGUMENT,
                              input,
                              i,
                              "a State slot takes the empty tensor (the declared state is the "
                              "handler's)");
            }
            continue;
        }
        if (empty) {
            if (input && slot.m_role == ANIRA_ROLE_BUFFER) {
                return refuse(handler,
                              ANIRA_ERROR_INVALID_ARGUMENT,
                              input,
                              i,
                              "a Buffer input is the job's whole tensor, never empty");
            }
            if (!input && slot.m_data_dependent_axis.has_value()) {
                return refuse(handler,
                              ANIRA_ERROR_CONFIG,
                              input,
                              i,
                              "a data-dependent output needs a destination: its extent there is "
                              "the capacity");
            }
            if (!input && !slot.has_storage()) {
                return refuse(handler,
                              ANIRA_ERROR_CONFIG,
                              input,
                              i,
                              "under an unbounded effective window (contract window_max) every "
                              "output is the job's: anira holds nothing of its size");
            }
            // A discarded output that follows the anchor lands in its storage at its run extent.
            if (!input && slot.m_follows_anchor && slot.m_time_axis.has_value()) {
                int64_t run = 0;
                const anira_status status = follower_run_status(slot, anchor, run, why);
                if (status != ANIRA_OK) { return refuse(handler, status, input, i, why); }
            }
            continue;
        }
        const bool is_anchor = input && !form.m_streamed && form.is_anchor(input, i);
        int64_t run = 0;
        const anira_status status = tensor_status(tensor,
                                                  slot,
                                                  !input,
                                                  is_anchor,
                                                  anchor,
                                                  pad,
                                                  run,
                                                  why,
                                                  moved_by_processor(form, slot, input));
        if (status != ANIRA_OK) { return refuse(handler, status, input, i, why); }
    }
    return ANIRA_OK;
}

// Submit's first pass over the Streamed tensors of one side of a job of a Streamed anchor whose
// extent is `extent` (-1: the anchor's tensor is no stretch, refused at its own slot): every one
// runs the job's whole stretch, the anchor's by its time ratio. Nothing is written.
anira_status streamed_side_status(anira_handler& handler,
                                  const JobForm& form,
                                  const anira_tensor* tensors,
                                  bool input,
                                  int64_t extent,
                                  bool continued) noexcept ANIRA_NONBLOCKING {
    const std::vector<JobSlot>& slots = input ? form.m_inputs : form.m_outputs;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        const JobSlot& slot = slots[i];
        if (!slot.streamed()) { continue; }
        const anira_tensor& tensor = tensors[i];
        const bool is_anchor = form.is_anchor(input, i);
        if (anira::scheduler::job_tensor::is_empty(tensor)) {
            // A continued job adds the elements it has to its stream, possibly none (a job that
            // flushes the stream's tail): its Streamed inputs are empty together.
            if (input && continued) {
                if (extent != 0) {
                    return refuse(handler,
                                  ANIRA_ERROR_INVALID_ARGUMENT,
                                  input,
                                  i,
                                  "a continued job's Streamed inputs are empty together or not at "
                                  "all");
                }
                continue;
            }
            if (input || is_anchor) {
                return refuse(handler,
                              ANIRA_ERROR_INVALID_ARGUMENT,
                              input,
                              i,
                              input ? "a Streamed input is the job's stretch, never empty"
                                    : "the anchor's destination sets the extent of a generator's "
                                      "job, never empty");
            }
            if (!slot.has_storage()) {
                return refuse(handler,
                              ANIRA_ERROR_CONFIG,
                              input,
                              i,
                              "under an unbounded effective window (contract window_max) every "
                              "output is the job's: anira holds nothing of its size");
            }
            continue;
        }
        // The anchor's extent by the tensor's ratio, rounded up (an analyser's output of one
        // element per hop holds one per hop the job starts, the last over the tail's zeros). A
        // continued job's destination is a capacity: its windows' outputs go to its front (D4's
        // rule, §4.3 (c); submit checks it against what they write).
        const int64_t expected = !input && continued ? tensor.shape[slot.m_time_axis.value_or(0)]
                                 : is_anchor         ? extent
                                 : extent < 0        ? -1
                                                     : slot.at_anchor_rounded_up(extent);
        const char* why = "";
        const anira_status status = streamed_status(tensor,
                                                    slot,
                                                    !input,
                                                    expected,
                                                    moved_by_processor(form, slot, input),
                                                    why);
        if (status != ANIRA_OK) { return refuse(handler, status, input, i, why); }
    }
    return ANIRA_OK;
}

// Submit's second pass over one side, on the claimed record, under the plan the submit stamped:
// each tensor's copy, its binding (D10: in place where the plan binds the slot in place and the
// tensor conforms; else staged, which a slot without storage and the edge cost ANIRA_EDGE_ZERO_COPY
// refuse) and the Time extent its inference runs at.
anira_status bind_side(anira_handler& handler,
                       const JobForm& form,
                       const anira::SessionElement::PlanSlot& plan,
                       const anira_tensor* tensors,
                       bool input,
                       const AnchorExtent& anchor,
                       anira_pad_policy pad,
                       const WindowPlan* windows,
                       const anira_job_options* options,
                       bool continued,
                       JobRecord& record) noexcept ANIRA_NONBLOCKING {
    const std::vector<JobSlot>& slots = input ? form.m_inputs : form.m_outputs;
    const std::vector<uint8_t>& in_place = input ? plan.m_in_place_inputs : plan.m_in_place_outputs;
    anira_tensor* copies = input ? record.m_inputs.get() : record.m_outputs.get();
    JobBinding* bindings = input ? record.m_input_binding.get() : record.m_output_binding.get();
    int64_t* runs = input ? record.m_input_run.get() : record.m_output_run.get();
    // A job of several windows writes an output that keeps its last value (a Static one, a
    // Buffer one beside a Streamed anchor) from its last window only: staged, so that no two
    // windows write the destination at once.
    const bool several = windows != nullptr && windows->m_windows > 1;
    for (uint32_t i = 0; i < slots.size(); ++i) {
        const JobSlot& slot = slots[i];
        const anira_tensor& tensor = tensors[i];
        copies[i] = tensor;
        bindings[i] = JobBinding::Empty;
        runs[i] = 0;
        if (input) {
            record.m_input_released[i].store(0, std::memory_order::relaxed);
        } else {
            record.m_output_extent[i].store(-1, std::memory_order::relaxed);
            record.m_destination_start[i] = trim_of(options, slot, i);
        }
        if (slot.streamed() && input && continued) {
            // Copied into the stream's ring at submit (place_in_stream): the windows read the
            // ring, the host's memory is borrowed by no one.
            bindings[i] = JobBinding::Staged;
            record.m_input_released[i].store(1, std::memory_order::relaxed);
            continue;
        }
        if (slot.streamed()) {
            // A window of the stretch binds in place where the plan binds the slot, no processor
            // moves its bytes, and the tensor's windows are runs of its packed memory; the run
            // decides per window (inside the job, on the plan's boundary). Under the edge cost
            // ANIRA_EDGE_ZERO_COPY, and without storage (an unbounded window), every window must.
            if (anira::scheduler::job_tensor::is_empty(tensor)) {
                if (input) { record.m_input_released[i].store(1, std::memory_order::relaxed); }
                continue;
            }
            record.m_borrows.store(true, std::memory_order::relaxed);
            const bool hooked = input && form.m_stage_inputs;
            const bool moved = moved_by_processor(form, slot, input);
            const bool binds =
                i < in_place.size() && in_place[i] != 0 && !hooked && !moved &&
                anira::scheduler::job_tensor::runs_along(tensor, slot.m_time_axis.value_or(0));
            bindings[i] = binds ? JobBinding::InPlace : JobBinding::Staged;
            const bool zero_copy = form.m_edge_cost == ANIRA_EDGE_ZERO_COPY;
            // A Streamed slot's job has its windows' plan (submit made it).
            if ((zero_copy || !slot.has_storage()) &&
                (!binds || windows == nullptr ||
                 !every_window_in_place(slot,
                                        tensor,
                                        input,
                                        *windows,
                                        input ? 0 : record.m_destination_start[i],
                                        plan.m_buffer_alignment))) {
                return refuse(
                    handler,
                    ANIRA_ERROR_CONFIG,
                    input,
                    i,
                    zero_copy ? "a window of the tensor would be staged (an overlap, a window "
                                "past the job or across its head trim, off the plan's boundary, "
                                "strided, planar, or moved by a processor), and the contract's "
                                "edge cost is ANIRA_EDGE_ZERO_COPY"
                              : "a window of the tensor would be staged, and under an unbounded "
                                "effective window (contract window_max) anira stages nothing of "
                                "a job's size");
            }
            continue;
        }
        if (slot.m_role == ANIRA_ROLE_STATE || anira::scheduler::job_tensor::is_empty(tensor)) {
            // No host memory: an empty input reads released at once; an empty output lands in
            // the chunk's storage at the run's extents (side_status checked them).
            if (input) {
                record.m_input_released[i].store(1, std::memory_order::relaxed);
            } else if (slot.m_time_axis.has_value()) {
                runs[i] = slot.m_follows_anchor ? follow(anchor.m_run, slot) : 0;
            }
            continue;
        }
        record.m_borrows.store(true, std::memory_order::relaxed);
        const bool is_anchor = input && !form.m_streamed && form.is_anchor(input, i);
        const bool moved = moved_by_processor(form, slot, input);
        const char* why = "";
        const anira_status status =
            tensor_status(tensor, slot, !input, is_anchor, anchor, pad, runs[i], why, moved);
        if (status != ANIRA_OK) { return refuse(handler, status, input, i, why); }
        if (!input && slot.m_data_dependent_axis.has_value()) {
            // The adapter writes the destination at its own extents: packed host memory.
            if (!anira::scheduler::job_tensor::conforms(tensor, 0)) {
                return refuse(handler,
                              ANIRA_ERROR_CONFIG,
                              input,
                              i,
                              "a data-dependent output's destination is packed host memory (the "
                              "engine writes it; anira holds nothing of its size)");
            }
            bindings[i] = JobBinding::Delivered;
            continue;
        }
        const bool padded =
            slot.m_time_axis.has_value() && runs[i] != tensor.shape[*slot.m_time_axis];
        // A processor's before_inference may write the inputs it sees: none is the host's. A
        // processor's pre_process or post_process moves the bytes of a slot with a view itself.
        const bool hooked = input && form.m_stage_inputs;
        const bool kept = !input && several;
        const bool binds = i < in_place.size() && in_place[i] != 0 && !hooked && !moved && !kept;
        if (binds && !padded &&
            anira::scheduler::job_tensor::conforms(tensor, plan.m_buffer_alignment)) {
            bindings[i] = JobBinding::InPlace;
            continue;
        }
        if (form.m_edge_cost == ANIRA_EDGE_ZERO_COPY) {
            return refuse(handler,
                          ANIRA_ERROR_CONFIG,
                          input,
                          i,
                          hooked  ? "the processor's before_inference sees the inputs, so every "
                                    "input is staged, and the contract's edge cost is "
                                    "ANIRA_EDGE_ZERO_COPY"
                          : moved ? "the processor moves the slot's bytes through its view, so it "
                                    "is staged, and the contract's edge cost is "
                                    "ANIRA_EDGE_ZERO_COPY"
                          : kept  ? "a job of several windows stages an output that keeps its last "
                                    "window's value, and the contract's edge cost is "
                                    "ANIRA_EDGE_ZERO_COPY"
                          : binds ? "the tensor would be staged (strided, misaligned, planar or "
                                    "padded), and the contract's edge cost is ANIRA_EDGE_ZERO_COPY"
                                  : "the plan copies the slot, and the contract's edge cost is "
                                    "ANIRA_EDGE_ZERO_COPY");
        }
        if (!slot.has_storage()) {
            return refuse(
                handler,
                ANIRA_ERROR_CONFIG,
                input,
                i,
                "the tensor would be staged (strided, misaligned or planar), and under an "
                "unbounded effective window (contract window_max) anira stages nothing "
                "of a job's size");
        }
        bindings[i] = JobBinding::Staged;
    }
    return ANIRA_OK;
}

// ==== the job's plan ==========================================================================

// What a job's options choose of its plan (D13): its variant (the extension "job_variant") and
// its backend ("job_backend"), each read from the record the options borrow or from the payload
// their JSON twin parsed, the same reader for both; whether they carry an extension that nothing
// consumes (any other kind, or another version of these two); and ANIRA_ERROR_INVALID_ARGUMENT
// with what is wrong for a record of the two that cannot be read.
struct JobChoice {
    std::optional<uint32_t> m_variant;
    std::optional<anira_backend_id> m_backend;
    bool m_unconsumed = false;
    anira_status m_status = ANIRA_OK;
    const char* m_why = nullptr;

    bool chooses() const noexcept { return m_variant.has_value() || m_backend.has_value(); }
};

// One extension record of a job's options, into the choice.
void read_choice(JobChoice& choice, const anira_ext_header& header) noexcept ANIRA_NONBLOCKING {
    if (anira::capi::is_job_kind(header, anira::capi::k_job_variant)) {
        choice.m_variant = anira::capi::job_variant_of(header);
        if (!choice.m_variant.has_value()) {
            choice.m_status = ANIRA_ERROR_INVALID_ARGUMENT;
            choice.m_why = "the job's job_variant record ends before its variant";
        }
    } else if (anira::capi::is_job_kind(header, anira::capi::k_job_backend)) {
        choice.m_backend = anira::capi::job_backend_of(header);
        if (!choice.m_backend.has_value()) {
            choice.m_status = ANIRA_ERROR_INVALID_ARGUMENT;
            choice.m_why =
                "the job's job_backend record ends before the backend's engine and provider, or "
                "the backend breaks the pair rule";
        }
    } else {
        choice.m_unconsumed = true;
    }
}

JobChoice job_choice(const anira_job_options* options) noexcept ANIRA_NONBLOCKING {
    JobChoice choice;
    if (options == nullptr) { return choice; }
    for (const anira::capi::BorrowedExt& borrowed : options->m_borrowed_ext) {
        read_choice(choice, *borrowed.m_header);
    }
    for (const anira::capi::ExtSlot& slot : options->m_json_ext.slots()) {
        // A known kind's payload starts with its record's header; an unknown kind has none.
        if (!slot.known()) {
            choice.m_unconsumed = true;
            continue;
        }
        read_choice(choice, *static_cast<const anira_ext_header*>(slot.payload()));
    }
    return choice;
}

// A refusal of submit that names no slot: recorded and logged as refuse() does.
anira_status refuse_job(anira_handler& handler,
                        anira_status status,
                        const char* why) noexcept ANIRA_NONBLOCKING {
    if (!handler.m_rt.record(status)) { return status; }
    ANIRA_LOG_RT_VIOLATION(anira::log_group::k_capi, "anira_handler_submit: %s; no ticket", why);
    return status;
}

// A plan of the table a submit's lease holds: its dense index and its slot.
struct JobPlan {
    uint32_t m_index = 0;
    anira::SessionElement::PlanSlot* m_slot = nullptr;
};

// The plan selected now, or the first the table has when that one is gone (a selection that
// raced a removal of its variant, which moves it to the first ready plan behind its table:
// finish_removal in control.cpp).
std::optional<JobPlan> selected_plan(const anira_handler& handler,
                                     const anira::SessionElement::PlanTable& table) noexcept
    ANIRA_NONBLOCKING {
    const uint32_t plan = handler.m_selected_plan.load(std::memory_order_relaxed);
    if (plan < table.m_slots.size() && table.m_slots[plan] != nullptr) {
        return JobPlan{.m_index = plan, .m_slot = table.m_slots[plan]};
    }
    for (uint32_t first = 0; first < table.m_slots.size(); ++first) {
        if (table.m_slots[first] != nullptr) {
            return JobPlan{.m_index = first, .m_slot = table.m_slots[first]};
        }
    }
    return std::nullopt;
}

// The plan a submit stamps its job with: the selected one (selected_plan()), or, for a job whose
// options choose a variant or a backend, the plan the choice resolves to from the selected one,
// moving the axes it names and keeping the others, by the resolver of anira_handler_set_variant
// and anira_handler_set_backend (selection.h), over the table the lease holds. The selection does
// not move. Nothing when no plan has the pair, ANIRA_VARIANT_ANY included (it names no variant).
std::optional<JobPlan> job_plan(const anira_handler& handler,
                                const anira::SessionElement::PlanTable& table,
                                const JobChoice& choice) noexcept ANIRA_NONBLOCKING {
    const std::optional<JobPlan> selected = selected_plan(handler, table);
    if (!selected.has_value() || !choice.chooses()) { return selected; }
    if (choice.m_variant == ANIRA_VARIANT_ANY) { return std::nullopt; }
    const anira_plan_query query =
        anira::capi::moved_query(anira::capi::plan_row(selected->m_slot),
                                 choice.m_variant.has_value() ? &*choice.m_variant : nullptr,
                                 choice.m_backend.has_value() ? &*choice.m_backend : nullptr);
    uint32_t plan = 0;
    if (!anira::capi::resolve_plan(table.m_slots, query, plan)) { return std::nullopt; }
    return JobPlan{.m_index = plan, .m_slot = table.m_slots[plan]};
}

// ==== a continued job's stream (#350) ==========================================================

// Holds the handler's stream for one continued submit (JobStream::claim_submit) and gives it back
// on every path out of the submit.
class StreamClaim {
public:
    explicit StreamClaim(JobStream* stream) noexcept ANIRA_NONBLOCKING
        : m_stream(stream != nullptr && stream->claim_submit() ? stream : nullptr) {}
    ~StreamClaim() noexcept ANIRA_NONBLOCKING {
        if (m_stream != nullptr) { m_stream->release_submit(); }
    }
    StreamClaim(const StreamClaim&) = delete;
    StreamClaim& operator=(const StreamClaim&) = delete;
    StreamClaim(StreamClaim&&) = delete;
    StreamClaim& operator=(StreamClaim&&) = delete;

    bool held() const noexcept ANIRA_NONBLOCKING { return m_stream != nullptr; }

private:
    JobStream* m_stream;
};

// What a continued job of a Streamed input anchor needs beside a NEW one's checks (D5, D30): an
// edge cost other than ANIRA_EDGE_ZERO_COPY (its inputs are copied), a stream (a bounded window:
// the rings), an extent the rings take, on every Streamed input's ratio grid (each one's own
// extent whole), and its Streamed inputs in their specs' dtypes (the rings'). `why` names what
// fails.
anira_status continued_status(const JobForm& form,
                              const JobStream* stream,
                              const anira_tensor* inputs,
                              int64_t extent,
                              const char*& why) noexcept ANIRA_NONBLOCKING {
    if (form.m_edge_cost == ANIRA_EDGE_ZERO_COPY) {
        why =
            "a continued job's Streamed inputs are copied into the stream's ring at submit, and "
            "the contract's edge cost is ANIRA_EDGE_ZERO_COPY";
        return ANIRA_ERROR_CONFIG;
    }
    if (stream == nullptr) {
        why =
            "a continued job's Streamed inputs go into the stream's ring, and under an unbounded "
            "effective window (contract window_max) anira holds none";
        return ANIRA_ERROR_CONFIG;
    }
    if (extent > stream->max_extent()) {
        why =
            "a continued job is longer than the stream's ring takes ((2 * parallel + 1) of the "
            "anchor's largest hops, the effective window less its overlap, and the contract's "
            "host_block_max): it would never fit";
        return ANIRA_ERROR_CONFIG;
    }
    for (size_t i = 0; i < form.m_inputs.size(); ++i) {
        const JobSlot& slot = form.m_inputs[i];
        if (!slot.streamed()) { continue; }
        if (extent % slot.m_ratio_den != 0) {
            why =
                "a continued job's extent is no multiple of a Streamed input's time ratio "
                "denominator (each job of a stream holds whole elements of every Streamed input)";
            return ANIRA_ERROR_CONFIG;
        }
        if (!anira::scheduler::job_tensor::is_empty(inputs[i]) && inputs[i].dtype != slot.m_dtype) {
            why = "a continued job's Streamed input is of its spec's dtype (its stream's ring's)";
            return ANIRA_ERROR_CONFIG;
        }
    }
    return ANIRA_OK;
}

// The head trim of output `o` in a continued job: its options' at the stream's first job (`first`),
// else the stream's.
int64_t stream_trim(const JobSlot& slot,
                    size_t o,
                    const JobStream& stream,
                    const anira_job_options* options,
                    bool first) noexcept ANIRA_NONBLOCKING {
    return first ? trim_of(options, slot, o) : stream.trim(o);
}

// Whether the head trims a continued job starts its stream with hold in int64 where its
// destinations start (destination_start: the stream's origin by each output's ratio plus its
// trim); `slot` names the first that does not.
bool stream_trims_fit(const JobForm& form,
                      int64_t origin,
                      const anira_job_options* options,
                      uint32_t& slot) noexcept ANIRA_NONBLOCKING {
    for (size_t o = 0; o < form.m_outputs.size(); ++o) {
        const JobSlot& output = form.m_outputs[o];
        if (!output.streamed()) { continue; }
        if (trim_of(options, output, o) > INT64_MAX - output.at_anchor(origin)) {
            slot = static_cast<uint32_t>(o);
            return false;
        }
    }
    return true;
}

// The anchor elements a continued job's tail flush runs past the stream's data: the largest head
// trim of the stream's Streamed outputs that have a destination, in the anchor's elements
// (window_plan's rule); -1 for a trim whose anchor elements pass int64.
int64_t stream_flush(const JobForm& form,
                     const JobStream& stream,
                     const anira_tensor* outputs,
                     const anira_job_options* options,
                     bool first) noexcept ANIRA_NONBLOCKING {
    int64_t flush = 0;
    for (size_t o = 0; o < form.m_outputs.size(); ++o) {
        const JobSlot& slot = form.m_outputs[o];
        if (!slot.streamed() || anira::scheduler::job_tensor::is_empty(outputs[o])) { continue; }
        const int64_t elements = slot.anchor_elements(stream_trim(slot, o, stream, options, first));
        if (elements < 0) { return -1; }
        flush = std::max(flush, elements);
    }
    return flush;
}

// Where a continued job's destination of Streamed output `o` starts, in that slot's stream
// positions: the first window's (it writes its hop there), or the stream's head trim past its
// origin (the stream's first jobs).
int64_t destination_start(const JobSlot& slot,
                          int64_t trim,
                          const JobStream::Plan& plan) noexcept ANIRA_NONBLOCKING {
    return std::max(slot.at_anchor(plan.m_first), slot.at_anchor(plan.m_origin) + trim);
}

// What a continued job's windows write of a destination of Streamed output `o`: from its origin
// to the stream's end by the slot's ratio, rounded up (what JobTable::written_extent reads off
// the record).
int64_t produced_extent(const JobSlot& slot,
                        int64_t trim,
                        const JobStream::Plan& plan) noexcept ANIRA_NONBLOCKING {
    return std::max<int64_t>(
        slot.at_anchor_rounded_up(plan.m_stream_end) - destination_start(slot, trim, plan),
        0);
}

// A continued job's output past its destination's capacity (D4's rule, §4.3 (c)): the first
// Streamed output whose destination holds less than the job's windows write.
struct ShortOutput {
    bool m_short = false;
    uint32_t m_slot = 0;
    uint32_t m_axis = 0;
    int64_t m_capacity = 0;
    int64_t m_needed = 0;
};

ShortOutput short_output(const JobForm& form,
                         const JobStream& stream,
                         const JobStream::Plan& plan,
                         const anira_tensor* outputs,
                         const anira_job_options* options) noexcept ANIRA_NONBLOCKING {
    for (size_t o = 0; o < form.m_outputs.size(); ++o) {
        const JobSlot& slot = form.m_outputs[o];
        if (!slot.streamed() || anira::scheduler::job_tensor::is_empty(outputs[o])) { continue; }
        const size_t time = slot.m_time_axis.value_or(0);
        const int64_t trim = stream_trim(slot, o, stream, options, plan.m_first_job);
        const int64_t needed = produced_extent(slot, trim, plan);
        if (needed > outputs[o].shape[time]) {
            return ShortOutput{.m_short = true,
                               .m_slot = static_cast<uint32_t>(o),
                               .m_axis = static_cast<uint32_t>(time),
                               .m_capacity = outputs[o].shape[time],
                               .m_needed = needed};
        }
    }
    return ShortOutput{};
}

// A continued job's place in its stream, on its record beside a NEW one's fields (the claimed
// submit's, inside its lease): where its windows start, the stream's origin and ends, and where
// each Streamed output's destination starts in that slot's stream positions.
void place_in_stream(const JobForm& form,
                     const JobStream& stream,
                     const JobStream::Plan& plan,
                     const anira_job_options* options,
                     JobRecord& record) noexcept ANIRA_NONBLOCKING {
    record.m_stream_start = plan.m_first;
    record.m_stream_origin = plan.m_origin;
    record.m_data_end = plan.m_data_end;
    record.m_stream_end = plan.m_stream_end;
    for (size_t o = 0; o < form.m_outputs.size(); ++o) {
        const JobSlot& slot = form.m_outputs[o];
        if (!slot.streamed()) { continue; }
        record.m_destination_start[o] =
            destination_start(slot, stream_trim(slot, o, stream, options, plan.m_first_job), plan);
    }
}

// A continued job's Streamed inputs into their rings, from the stream position its data begin
// at (the claimed submit's, ahead of the plan table's read lease and of the job's publication):
// anira reads the host's memory no more (D30), its windows read the rings. How many it copied:
// they count as the job's input copies (its windows' add theirs).
uint32_t copy_into_rings(const JobForm& form,
                         JobStream& stream,
                         const JobStream::Plan& plan,
                         int64_t extent,
                         const anira_tensor* inputs) noexcept ANIRA_NONBLOCKING {
    uint32_t copies = 0;
    for (size_t i = 0; i < form.m_inputs.size(); ++i) {
        if (form.m_inputs[i].streamed() && !anira::scheduler::job_tensor::is_empty(inputs[i])) {
            stream.write(i, inputs[i], plan.m_data_end - extent);
            ++copies;
        }
    }
    return copies;
}

// ==== the accessors ===========================================================================

// The word of an open ticket's slot, or nothing (stale): the first look of every accessor.
struct OpenTicket {
    JobTable* m_table = nullptr;
    JobRecord* m_record = nullptr;
    uint32_t m_word = 0;
    anira_status m_status = ANIRA_OK;
};

OpenTicket open_ticket(const anira_handler* handler,
                       anira_ticket ticket) noexcept ANIRA_NONBLOCKING {
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return {.m_status = jobs.m_status}; }
    JobTable& table = jobs.m_session->jobs();
    const std::optional<uint32_t> word = table.open_word(ticket);
    if (!word.has_value()) { return {.m_status = ANIRA_ERROR_TICKET_STALE}; }
    return {.m_table = &table,
            .m_record = &table.record(JobTable::slot_of(ticket)),
            .m_word = *word};
}

bool ended(uint32_t word) noexcept ANIRA_NONBLOCKING {
    return JobTable::state_of(word) == static_cast<uint32_t>(JobState::Ended);
}

// The second look of an accessor that read the record between: the ticket still names its job.
bool still(const OpenTicket& open, anira_ticket ticket) noexcept ANIRA_NONBLOCKING {
    std::atomic_thread_fence(std::memory_order::acquire);
    const uint32_t word = open.m_record->m_word.load(std::memory_order::relaxed);
    return open.m_table->still_open(ticket, word);
}

// Microseconds per millisecond, for a time printed as milliseconds by integer conversions.
constexpr long long k_us_per_ms = 1000;

// A time of a ticket's error message in whole microseconds (`up`: rounded up, else to the
// nearest), clamped to [0, 9e12] ms (past every clock reading; 9e15 microseconds, inside long
// long) ahead of the scaling, so that no step overflows or leaves long long's range for whatever
// a record holds: a deadline a host gave as a far-future sentinel, or a read that the accessor's
// second look discards. NaN never reaches it (submit refuses a deadline that is not finite).
long long whole_microseconds(double ms, bool up) noexcept ANIRA_NONBLOCKING {
    constexpr double k_most_ms = 9.0e12;
    const double us = std::clamp(ms, 0.0, k_most_ms) * static_cast<double>(k_us_per_ms);
    return std::llround(up ? std::ceil(us) : us);
}

// The words of a phase in a ticket's error.
const char* failed_phase(uint32_t phase) noexcept ANIRA_NONBLOCKING {
    switch (static_cast<anira_phase>(phase)) {
        case ANIRA_PHASE_PRE_PROCESS: return "pre_process (the processor's, or the default body)";
        case ANIRA_PHASE_BEFORE_INFERENCE: return "the processor's before_inference";
        case ANIRA_PHASE_AFTER_INFERENCE: return "the processor's after_inference";
        case ANIRA_PHASE_POST_PROCESS: return "post_process (the processor's, or the default body)";
        default: return "the engine";
    }
}

}  // namespace

// ==== the entries =============================================================================

anira_status ANIRA_CALL anira_handler_submit(anira_handler* handler,
                                             const anira_tensor* inputs,
                                             uint32_t num_inputs,
                                             const anira_tensor* outputs,
                                             uint32_t num_outputs,
                                             const anira_job_options* options,
                                             double deadline_ms,
                                             void* job_user_data,
                                             anira_ticket* out) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out != nullptr) { *out = ANIRA_TICKET_INVALID; }
    if (handler == nullptr || out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) {
        anira::capi::rt_refuse(*handler, jobs.m_status, __func__);
        return jobs.m_status;
    }
    if (num_inputs != handler->m_num_inputs || num_outputs != handler->m_num_outputs ||
        (num_inputs > 0 && inputs == nullptr) || (num_outputs > 0 && outputs == nullptr)) {
        anira::capi::rt_refuse(*handler, ANIRA_ERROR_INVALID_ARGUMENT, __func__);
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    anira::SessionElement& session = *jobs.m_session;
    JobTable& table = session.jobs();
    const JobForm& form = table.form();
    const anira_pad_policy pad = options != nullptr ? options->m_pad : ANIRA_PAD_REJECT;

    // The job's deadline (D17): the submit's, else the contract's relative one from now, else
    // none. Not finite is refused; one past the clock's range (about 292 years) is none.
    if (!std::isfinite(deadline_ms)) {
        anira::capi::rt_refuse(*handler, ANIRA_ERROR_INVALID_ARGUMENT, __func__);
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const double now = anira_now_ms();
    double deadline = -1.0;
    if (deadline_ms >= 0.0) {
        deadline = deadline_ms;
    } else if (form.m_deadline_ms >= 0.0) {
        deadline = now + form.m_deadline_ms;
    }
    // Its order on the run list in nanoseconds of the clock: INT64_MAX (last) for none, past the
    // range, and for every job of a NORMAL handler (submit order).
    constexpr double k_ns_per_ms = 1.0e6;
    constexpr double k_max_ms = 9.2e12;  // below INT64_MAX nanoseconds
    const int64_t order_ns = deadline >= 0.0 && deadline < k_max_ms && form.m_deadline_orders
                                 ? static_cast<int64_t>(deadline * k_ns_per_ms)
                                 : INT64_MAX;

    // First pass, beside the plan: every tensor against its slot; a job of a Streamed anchor's
    // windows (#346).
    const AnchorExtent anchor = form.m_streamed ? AnchorExtent{} : anchor_extent(form, inputs, pad);
    anira_status status = side_status(*handler, form, inputs, true, anchor, pad);
    if (status == ANIRA_OK) { status = side_status(*handler, form, outputs, false, anchor, pad); }
    if (status != ANIRA_OK) { return status; }
    // What the options choose of the job's plan (D13), and whether they carry an extension that
    // nothing consumes: the two kinds the plan is resolved from are consumed here.
    const JobChoice choice = job_choice(options);
    if (choice.m_status != ANIRA_OK) { return refuse_job(*handler, choice.m_status, choice.m_why); }

    WindowPlan windows;
    // A continued job of a Streamed input anchor feeds the handler's stream (JobStream, D5, D30);
    // a generator's continued job, and every NEW one, is a stretch of its own.
    JobStream* const stream = table.stream();
    const bool continues = options != nullptr && options->m_stream == ANIRA_JOB_STREAM_CONTINUE;
    const bool continued = form.m_streamed && form.m_anchor_is_input && continues;
    if (form.m_streamed && !form.m_anchor_is_input && continues) {
        // A generator's continued job carries the declared state alone (its Streamed output is
        // its stretch); Streamed inputs beside it have no stream that carries them yet.
        for (uint32_t i = 0; i < form.m_inputs.size(); ++i) {
            if (!form.m_inputs[i].streamed()) { continue; }
            return refuse(*handler,
                          ANIRA_ERROR_NOT_SUPPORTED,
                          true,
                          i,
                          "a continued job of a model whose Streamed anchor is an output carries "
                          "no Streamed input's history in this pre-release (submit it NEW)");
        }
    }
    if (form.m_streamed) {
        const auto anchor_slot = static_cast<uint32_t>(form.m_anchor.value_or(0));
        const anira_tensor& stretch = (form.m_anchor_is_input ? inputs : outputs)[anchor_slot];
        const JobSlot& anchor_form = form.anchor_slot();
        // A continued job's empty stretch adds nothing to its stream (a job that flushes it).
        const int64_t extent = continued && anira::scheduler::job_tensor::is_empty(stretch) ? 0
                               : std::cmp_equal(stretch.ndim, anchor_form.m_dims.size())
                                   ? stretch.shape[anchor_form.m_time_axis.value_or(0)]
                                   : -1;
        windows.m_extent = extent;
        status = streamed_side_status(*handler, form, inputs, true, extent, continued);
        if (status == ANIRA_OK) {
            status = streamed_side_status(*handler, form, outputs, false, extent, continued);
        }
        if (status != ANIRA_OK) { return status; }
        if (options != nullptr && !options->m_head_trim.empty() &&
            options->m_head_trim.size() != num_outputs) {
            return refuse(*handler,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          form.m_anchor_is_input,
                          anchor_slot,
                          "the options' head trims (anira_job_options_set_head_trim) are not one "
                          "per output");
        }
        const char* why = "";
        if (!continued) {
            status = window_plan(form, extent, outputs, options, windows, why);
        } else {
            status = continued_status(form, stream, inputs, extent, why);
        }
        if (status != ANIRA_OK) {
            return refuse(*handler, status, form.m_anchor_is_input, anchor_slot, why);
        }
    }
    // A continued job of the stream (#350): the stream for this submit alone, the positions no
    // ended job reads any more let go, the job's windows planned behind what the stream keeps.
    const StreamClaim stream_claim(continued ? stream : nullptr);
    JobStream::Plan stream_plan;
    ShortOutput short_destination;
    uint32_t ring_copies = 0;
    if (continued) {
        if (!stream_claim.held()) {
            return refuse(*handler,
                          ANIRA_ERROR_CONCURRENT_CALL,
                          true,
                          static_cast<uint32_t>(form.m_anchor.value_or(0)),
                          "another continued submit of the handler runs at once (a stream is fed "
                          "from one thread at a time)");
        }
        stream->release([&table](uint32_t slot, uint32_t generation) noexcept {
            return table.job_ended(slot, generation);
        });
        // The head trims of a stream its job starts: its destinations start within int64.
        uint32_t trimmed = 0;
        if (stream->starts() && !stream_trims_fit(form, stream->next_origin(), options, trimmed)) {
            return refuse(*handler,
                          ANIRA_ERROR_CONFIG,
                          false,
                          trimmed,
                          "the head trim starts the continued stream's destination past int64");
        }
        // A continued job flushes the stream's tail where it asks for it (its default: none).
        const bool flush = flushes_tail(options);
        const int64_t flush_extent =
            flush ? stream_flush(form, *stream, outputs, options, stream->starts()) : 0;
        const JobStream::Fit fit =
            flush_extent < 0 ? JobStream::Fit::Never
                             : stream->plan(windows.m_extent, flush, flush_extent, stream_plan);
        if (fit == JobStream::Fit::Never) {
            return refuse(*handler,
                          ANIRA_ERROR_CONFIG,
                          true,
                          static_cast<uint32_t>(form.m_anchor.value_or(0)),
                          "the continued job's tail flush (the stream's largest head trim) runs "
                          "its stream past int64, or past 2^32 - 1 windows");
        }
        if (fit == JobStream::Fit::Full) {
            // The rings keep what the jobs ahead may read: back-pressure, as a full table is.
            table.refuse();
            return ANIRA_ERROR_CAPACITY;
        }
        windows.m_windows = stream_plan.m_windows;
        windows.m_full_hop = stream_plan.m_full_hop;
        windows.m_last_hop = stream_plan.m_last_hop;
        short_destination = short_output(form, *stream, stream_plan, outputs, options);
        // The copy into the rings, ahead of the plan table's read lease (it is the submit's one
        // stretch of work the size of the job) and of the publication that hands the job out: no
        // job reads the stream past its end, and a submit refused from here on leaves the cursors
        // where they were, so the next one writes the same positions again.
        ring_copies = copy_into_rings(form, *stream, stream_plan, windows.m_extent, inputs);
    }

    // Under a read lease on the plan table: the plan, a ticket, the record, its publication and
    // its push. A removal of a variant waits for the leases (SessionElement::synchronize_plans)
    // and then finds every job stamped with one of its plans on the ring. The unit comes behind
    // the lease.
    anira_status result = ANIRA_OK;
    std::optional<uint32_t> claimed;
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    const bool leased = table.with_plans([&](const anira::SessionElement::PlanTable& plans) {
        const std::optional<JobPlan> job = job_plan(*handler, plans, choice);
        if (!job.has_value()) {
            // No plan has the pair the job chose (a table without a plan never reaches a
            // submit: a prepared session has one at least).
            result = choice.chooses() ? ANIRA_ERROR_NOT_FOUND : ANIRA_ERROR_INTERNAL;
            return;
        }
        const uint32_t plan_index = job->m_index;
        anira::SessionElement::PlanSlot* plan = job->m_slot;
        claimed = table.claim();
        if (!claimed.has_value()) {
            table.refuse();
            result = ANIRA_ERROR_CAPACITY;
            return;
        }
        JobRecord& record = table.record(*claimed);
        record.m_borrows.store(false, std::memory_order::relaxed);
        const WindowPlan* const planned = form.m_streamed ? &windows : nullptr;
        result = bind_side(*handler,
                           form,
                           *plan,
                           inputs,
                           true,
                           anchor,
                           pad,
                           planned,
                           options,
                           continued,
                           record);
        if (result == ANIRA_OK) {
            result = bind_side(*handler,
                               form,
                               *plan,
                               outputs,
                               false,
                               anchor,
                               pad,
                               planned,
                               options,
                               continued,
                               record);
        }
        if (result != ANIRA_OK) {
            table.give_back(*claimed);
            claimed.reset();
            return;
        }
        // The job counts on its plan slot from here, inside the lease (a removal that waits for
        // the leases reads a count that has it), until its run, or its end without one, gives it
        // back.
        plan->retain_chunk();
        record.m_plan = plan_index;
        record.m_plan_slot = plan;
        // The job's windows: one for a job without a Streamed anchor.
        record.m_anchor_extent = windows.m_extent;
        record.m_stream_end = windows.m_stream;
        record.m_full_hop = windows.m_full_hop;
        record.m_last_hop = windows.m_last_hop;
        record.m_feeds_stream = continued;
        record.m_no_window.store(continued && stream_plan.m_windows == 0,
                                 std::memory_order::relaxed);
        record.m_sequence.store(continued ? stream_plan.m_sequence : 0U,
                                std::memory_order::relaxed);
        record.m_discontinuity.store(false, std::memory_order::relaxed);
        record.m_stream_epoch = continued ? stream_plan.m_epoch : 0U;
        record.m_stream_start = 0;
        record.m_stream_origin = 0;
        record.m_data_end = 0;
        if (continued) { place_in_stream(form, *stream, stream_plan, options, record); }
        table.open_windows(*claimed, form.m_streamed ? windows.m_windows : 1U);
        record.m_model =
            session.inference_threads_run_own_executor() ? nullptr : plan->shared_model();
        // The stream (anira_job_options_set_stream): its stamp is taken when the job starts.
        record.m_continue_stream =
            options != nullptr && options->m_stream == ANIRA_JOB_STREAM_CONTINUE;
        record.m_on_end = options != nullptr ? options->m_on_end : nullptr;
        record.m_on_end_user_data = options != nullptr ? options->m_on_end_user_data : nullptr;
        record.m_user_data.store(job_user_data, std::memory_order::relaxed);
        record.m_status.store(ANIRA_TICKET_PENDING, std::memory_order::relaxed);
        record.m_plan_index.store(plan_index, std::memory_order::relaxed);
        record.m_windows_done.store(0, std::memory_order::relaxed);
        // A continued job's ring copies count as its input copies; its windows add theirs.
        record.m_input_copies.store(continued ? ring_copies : 0U, std::memory_order::relaxed);
        record.m_output_copies.store(0, std::memory_order::relaxed);
        record.m_submit_ms.store(now, std::memory_order::relaxed);
        record.m_start_ms.store(-1.0, std::memory_order::relaxed);
        record.m_end_ms.store(-1.0, std::memory_order::relaxed);
        record.m_deadline_ms.store(deadline, std::memory_order::relaxed);
        // The plan's figure, what admission projects the job's end by (D17; none without one).
        record.m_figure_ms.store(plan->m_figure_ms, std::memory_order::relaxed);
        // Consumed-or-fail: an extension of the job's that nothing consumes (the submit consumes
        // job_variant and job_backend alone) fails the job, never the handler. A continued job
        // whose windows write past a
        // destination's capacity fails too, nothing written (D4's rule; its windows are known
        // here). Either ends FAILED at its start (JobTable::run), on the thread that ends jobs,
        // never inside this call.
        JobError failed = JobError::None;
        anira_status failed_status = ANIRA_OK;
        if (choice.m_unconsumed) {
            failed = JobError::ExtensionUnconsumed;
            failed_status = ANIRA_ERROR_EXTENSION_UNCONSUMED;
        } else if (short_destination.m_short) {
            failed = JobError::Capacity;
            failed_status = ANIRA_ERROR_CAPACITY;
        }
        record.m_error_status.store(failed_status, std::memory_order::relaxed);
        if (failed == JobError::Capacity) {
            record.m_error_slot.store(short_destination.m_slot, std::memory_order::relaxed);
            record.m_error_axis.store(short_destination.m_axis, std::memory_order::relaxed);
            record.m_error_capacity.store(short_destination.m_capacity, std::memory_order::relaxed);
            record.m_error_needed.store(short_destination.m_needed, std::memory_order::relaxed);
        }
        record.m_error.store(static_cast<uint32_t>(failed), std::memory_order::relaxed);

        ticket = table.ticket_of_claimed(*claimed);
        table.publish(*claimed);
        // A job of several windows stays at its ring's head until a pick claims its last one.
        const uint32_t several = form.m_streamed && windows.m_windows > 1
                                     ? anira::scheduler::ChunkRef::k_several_windows
                                     : 0U;
        const anira::scheduler::ChunkRef ref{.m_entry = *claimed,
                                             .m_offer = anira::scheduler::ChunkRef::k_job |
                                                        several | JobTable::generation_of(ticket),
                                             .m_model = record.m_model,
                                             .m_deadline_ns = order_ns};
        if (!anira::Core::push_job(session, ref)) {
            // The ring's position is held back by a pop preempted between its two steps (its
            // size is twice the table's, so this is rare): back-pressure, as a full table is.
            table.unpublish(*claimed);
            claimed.reset();
            result = ANIRA_ERROR_CAPACITY;
        }
    });
    if (!leased) {
        // Every reader slot of the plan table is held by a submit at once: call again.
        table.refuse();
        return ANIRA_ERROR_CAPACITY;
    }
    if (result == ANIRA_ERROR_NOT_FOUND) {
        // The one refusal of a job's extension at submit: the pair it names has no plan, so no
        // job could run it (a job whose extension nothing consumes fails at its start instead).
        return refuse_job(*handler,
                          result,
                          "the variant or backend the job's options choose (job_variant, "
                          "job_backend) has no plan");
    }
    if (result != ANIRA_OK) { return result; }
    if (!claimed.has_value()) { return ANIRA_ERROR_INTERNAL; }  // a lease that claimed nothing

    // The stream moves on behind the job it now has (its head trims its first job's); a NEW job
    // is a stretch of its own, which ends it.
    if (continued) {
        if (stream_plan.m_first_job) {
            for (size_t o = 0; o < form.m_outputs.size(); ++o) {
                stream->set_trim(o, trim_of(options, form.m_outputs[o], o));
            }
        }
        stream->commit(stream_plan, *claimed, JobTable::generation_of(ticket));
    } else if (stream != nullptr) {
        stream->end_by_new();
    }
    // The job's unit, behind its push (RunLists::post_for_job).
    anira::Core::post_job(session);
    *out = ticket;
    return ANIRA_OK;
}

anira_ticket_status ANIRA_CALL anira_handler_ticket_status(const anira_handler* handler,
                                                           anira_ticket ticket)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return ANIRA_TICKET_FAILED; }
    if (!ended(open.m_word)) { return ANIRA_TICKET_PENDING; }
    const auto status =
        static_cast<anira_ticket_status>(open.m_record->m_status.load(std::memory_order::relaxed));
    return still(open, ticket) ? status : ANIRA_TICKET_FAILED;
}

anira_ticket_status ANIRA_CALL anira_handler_ticket_wait(const anira_handler* handler,
                                                         anira_ticket ticket,
                                                         double timeout_ms) ANIRA_NOEXCEPT {
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr || !anira::capi::accepted_timeout(timeout_ms)) {
        return ANIRA_TICKET_FAILED;
    }
    // Inside a chunk of the handler (an on_end wake, an engine, a hook) the thread holds what the
    // job may wait for.
    if (anira::ChunkMark::runs_chunk_of(*handler)) { return ANIRA_TICKET_FAILED; }
    JobTable& table = jobs.m_session->jobs();
    // The job has ended, or its ticket names it no more (closed by another thread): the status
    // answers either.
    const auto ended_or_gone = [&table, ticket]() noexcept {
        const std::optional<uint32_t> word = table.open_word(ticket);
        return !word.has_value() || ended(*word);
    };
    static_cast<void>(
        table.wait_for_end(ended_or_gone,
                           anira::capi::wait_deadline(anira::capi::wait_budget(timeout_ms))));
    return anira_handler_ticket_status(handler, ticket);
}

anira_status ANIRA_CALL anira_handler_ticket_info(const anira_handler* handler,
                                                  anira_ticket ticket,
                                                  anira_ticket_info* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    constexpr uint32_t k_head = 4 * sizeof(uint32_t);
    if (out == nullptr || out->struct_size < k_head) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    // One state's snapshot: the fields are read between two looks at the word, and read again
    // when the job moved on meanwhile (QUEUED, RUNNING, ENDED: at most two more reads).
    anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
    for (;;) {
        const OpenTicket open = open_ticket(handler, ticket);
        if (open.m_record == nullptr) { return open.m_status; }
        const JobRecord& record = *open.m_record;
        info.status = ended(open.m_word) ? record.m_status.load(std::memory_order::relaxed)
                                         : static_cast<uint32_t>(ANIRA_TICKET_PENDING);
        info.plan = record.m_plan_index.load(std::memory_order::relaxed);
        // The windows (#346): every one that ran; the done prefix while the job runs from the
        // windows claimed and not ended (JobTable::chunks_in_order), at most the count read
        // before it (a window that completes between the two reads would lift it past), once it
        // ended up to its first window that did not complete.
        info.sequence = record.m_sequence.load(std::memory_order::relaxed);
        info.discontinuity = record.m_discontinuity.load(std::memory_order::relaxed) ? 1U : 0U;
        info.chunks = record.m_no_window.load(std::memory_order::relaxed)
                          ? 0U
                          : record.m_window_count.load(std::memory_order::relaxed);
        info.chunks_done = record.m_windows_done.load(std::memory_order::relaxed);
        info.chunks_in_order =
            ended(open.m_word)
                ? std::min(info.chunks_done, record.m_first_gap.load(std::memory_order::relaxed))
                : std::min(
                      info.chunks_done,
                      open.m_table->windows_in_order(JobTable::slot_of(ticket),
                                                     handler->m_jobs->session().m_struct_pool));
        info.input_copies = record.m_input_copies.load(std::memory_order::relaxed);
        info.output_copies = record.m_output_copies.load(std::memory_order::relaxed);
        // The times by the state the first look read: a time written ahead of the state's change
        // (the end's, the start's) is not reported before it.
        const uint32_t state = JobTable::state_of(open.m_word);
        info.submit_ms = record.m_submit_ms.load(std::memory_order::relaxed);
        info.start_ms = state == static_cast<uint32_t>(JobState::Queued)
                            ? -1.0
                            : record.m_start_ms.load(std::memory_order::relaxed);
        info.end_ms = ended(open.m_word) ? record.m_end_ms.load(std::memory_order::relaxed) : -1.0;
        info.deadline_ms = record.m_deadline_ms.load(std::memory_order::relaxed);
        std::atomic_thread_fence(std::memory_order::acquire);
        const uint32_t again = record.m_word.load(std::memory_order::relaxed);
        if (!open.m_table->still_open(ticket, again)) { return ANIRA_ERROR_TICKET_STALE; }
        if (JobTable::state_of(again) == JobTable::state_of(open.m_word)) { break; }
    }
    const uint32_t size = std::min<uint32_t>(out->struct_size, sizeof(anira_ticket_info));
    info.struct_size = out->struct_size;
    std::memcpy(out, &info, size);
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_error(const anira_handler* handler,
                                                   anira_ticket ticket,
                                                   anira_error* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return open.m_status; }
    const JobRecord& record = *open.m_record;
    anira_status status = ANIRA_OK;
    std::array<char, ANIRA_ERROR_MESSAGE_CAPACITY> message{};
    if (ended(open.m_word)) {
        status = static_cast<anira_status>(record.m_error_status.load(std::memory_order::relaxed));
        const auto error = static_cast<JobError>(record.m_error.load(std::memory_order::relaxed));
        const uint32_t plan = record.m_plan_index.load(std::memory_order::relaxed);
        const uint32_t phase = record.m_error_phase.load(std::memory_order::relaxed);
        const uint32_t slot = record.m_error_slot.load(std::memory_order::relaxed);
        const uint32_t axis = record.m_error_axis.load(std::memory_order::relaxed);
        const auto capacity =
            static_cast<long long>(record.m_error_capacity.load(std::memory_order::relaxed));
        const auto needed =
            static_cast<long long>(record.m_error_needed.load(std::memory_order::relaxed));
        const double boundary_ms = record.m_error_boundary_ms.load(std::memory_order::relaxed);
        const double deadline_ms = record.m_deadline_ms.load(std::memory_order::relaxed);
        const uint32_t windows_done = record.m_windows_done.load(std::memory_order::relaxed);
        const uint32_t windows = record.m_window_count.load(std::memory_order::relaxed);
        // NOLINTBEGIN(cppcoreguidelines-pro-type-vararg) the message is composed on the call
        switch (error) {
            case JobError::None: status = ANIRA_OK; break;
            case JobError::Cancelled:
                std::snprintf(message.data(), message.size(), "cancelled");
                break;
            case JobError::Quiesced:
                std::snprintf(message.data(),
                              message.size(),
                              "cancelled: the handler was prepared again or destroyed before "
                              "all the job's windows ran");
                break;
            case JobError::Removed:
                std::snprintf(message.data(),
                              message.size(),
                              "cancelled: the variant of the job's plan %u was removed "
                              "(anira_handler_remove_variant) before all the job's windows ran; "
                              "only the job's done prefix (anira_ticket_info.chunks_in_order) "
                              "is final",
                              plan);
                break;
            case JobError::Deadline: {
                // How far past the deadline the boundary came (rounded up: never "0.000 ms past")
                // and the deadline, in whole microseconds printed as milliseconds by integer
                // conversions alone: a floating-point conversion may lock or allocate in some C
                // libraries (gdtoa's Balloc on Apple platforms and Android), which this entry
                // must not.
                const long long late_us =
                    whole_microseconds(boundary_ms - deadline_ms, /*up=*/true);
                const long long deadline_us = whole_microseconds(deadline_ms, /*up=*/false);
                std::snprintf(message.data(),
                              message.size(),
                              "the job's deadline cannot be met: ANIRA_LATE_DROP cancelled it at a "
                              "chunk boundary %lld.%03lld ms past its deadline (%lld.%03lld ms on "
                              "anira_now_ms), after %u of its %u windows ran",
                              late_us / k_us_per_ms,
                              late_us % k_us_per_ms,
                              deadline_us / k_us_per_ms,
                              deadline_us % k_us_per_ms,
                              windows_done,
                              windows);
                break;
            }
            case JobError::Admission: {
                // The projected end admission refused (D17): the plan's figure for each of
                // ceil(windows / parallel) rounds from the look on, how far past the deadline that
                // end lies (rounded up) and the deadline, by integer conversions alone (as above).
                const uint32_t parallel = std::max<uint32_t>(open.m_table->parallel(), 1U);
                const uint32_t rounds = open.m_table->admission_rounds(windows);
                const double figure_ms = record.m_figure_ms.load(std::memory_order::relaxed);
                const long long figure_us = whole_microseconds(figure_ms, /*up=*/false);
                const long long late_us = whole_microseconds(
                    boundary_ms + (figure_ms * static_cast<double>(rounds)) - deadline_ms,
                    /*up=*/true);
                const long long deadline_us = whole_microseconds(deadline_ms, /*up=*/false);
                std::snprintf(message.data(),
                              message.size(),
                              "the job's deadline cannot be met: ANIRA_LATE_DROP cancelled it at "
                              "admission, no window run: its %u windows, %u at a time (parallel), "
                              "%u rounds of the plan's figure %lld.%03lld ms, would end "
                              "%lld.%03lld ms past its deadline (%lld.%03lld ms on anira_now_ms)",
                              windows,
                              parallel,
                              rounds,
                              figure_us / k_us_per_ms,
                              figure_us % k_us_per_ms,
                              late_us / k_us_per_ms,
                              late_us % k_us_per_ms,
                              deadline_us / k_us_per_ms,
                              deadline_us % k_us_per_ms);
                break;
            }
            case JobError::Phase:
                std::snprintf(message.data(),
                              message.size(),
                              "%s of plan %u returned %d (%s); only the job's done prefix "
                              "(anira_ticket_info.chunks_in_order) is final",
                              failed_phase(phase),
                              plan,
                              static_cast<int>(status),
                              anira_status_string(status));
                break;
            case JobError::Capacity:
                if (slot < open.m_table->form().m_outputs.size() &&
                    open.m_table->form().m_outputs[slot].streamed()) {
                    std::snprintf(message.data(),
                                  message.size(),
                                  "output slot %u: the continued job's windows write %lld along "
                                  "the Time axis %u, past the destination's capacity of %lld (it "
                                  "needs %lld); nothing was written",
                                  slot,
                                  needed,
                                  axis,
                                  capacity,
                                  needed);
                    break;
                }
                std::snprintf(message.data(),
                              message.size(),
                              "output slot %u: the model made %lld along the data-dependent axis "
                              "%u, past the destination's capacity of %lld (it needs %lld); "
                              "nothing was copied",
                              slot,
                              needed,
                              axis,
                              capacity,
                              needed);
                break;
            case JobError::ExtensionUnconsumed:
                std::snprintf(message.data(),
                              message.size(),
                              "the job's options carry an extension that nothing consumes (a "
                              "job takes job_variant and job_backend, version 1, alone in this "
                              "pre-release)");
                break;
            case JobError::NoPlan:
                std::snprintf(message.data(),
                              message.size(),
                              "the job's plan %u could not run it (anira's own bug)",
                              plan);
                break;
            case JobError::Unstaged:
                std::snprintf(message.data(),
                              message.size(),
                              "a window of the job did not fit its chunk's storage, so plan %u "
                              "ran none of its phases (anira's own bug); only the job's done "
                              "prefix is final",
                              plan);
                break;
        }
        // NOLINTEND(cppcoreguidelines-pro-type-vararg)
    }
    if (!still(open, ticket)) { return ANIRA_ERROR_TICKET_STALE; }
    out->status = status;
    out->reserved = 0;
    std::memcpy(out->message, message.data(), message.size());
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_user_data(const anira_handler* handler,
                                                       anira_ticket ticket,
                                                       void** out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return open.m_status; }
    void* user_data = open.m_record->m_user_data.load(std::memory_order::relaxed);
    if (!still(open, ticket)) { return ANIRA_ERROR_TICKET_STALE; }
    *out = user_data;
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_input_released(const anira_handler* handler,
                                                            anira_ticket ticket,
                                                            uint32_t slot,
                                                            anira_sync_token* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr || (handler != nullptr && slot >= handler->m_num_inputs)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return open.m_status; }
    // Acquire: the thread's reads of the host's memory happen before the host's reuse of it.
    const bool released = ended(open.m_word) || open.m_record->m_input_released[slot].load(
                                                    std::memory_order::acquire) != 0;
    if (!still(open, ticket)) { return ANIRA_ERROR_TICKET_STALE; }
    if (!released) { return ANIRA_PENDING; }
    *out = anira_sync_token{};
    out->kind = static_cast<uint32_t>(ANIRA_SYNC_NONE);
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_output_ready(const anira_handler* handler,
                                                          anira_ticket ticket,
                                                          uint32_t slot,
                                                          anira_sync_token* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (out == nullptr || (handler != nullptr && slot >= handler->m_num_outputs)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return open.m_status; }
    // An output is written when the job ended with it written (its extent recorded).
    const bool ready = ended(open.m_word) &&
                       open.m_record->m_output_extent[slot].load(std::memory_order::relaxed) >= 0;
    if (!still(open, ticket)) { return ANIRA_ERROR_TICKET_STALE; }
    if (!ready) { return ANIRA_PENDING; }
    *out = anira_sync_token{};
    out->kind = static_cast<uint32_t>(ANIRA_SYNC_NONE);
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_output_extent(const anira_handler* handler,
                                                           anira_ticket ticket,
                                                           uint32_t slot,
                                                           size_t* extent)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (extent == nullptr || (handler != nullptr && slot >= handler->m_num_outputs)) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    const OpenTicket open = open_ticket(handler, ticket);
    if (open.m_record == nullptr) { return open.m_status; }
    const int64_t written =
        ended(open.m_word) ? open.m_record->m_output_extent[slot].load(std::memory_order::relaxed)
                           : -1;
    if (!still(open, ticket)) { return ANIRA_ERROR_TICKET_STALE; }
    if (written < 0) { return ANIRA_PENDING; }
    *extent = static_cast<size_t>(written);
    return ANIRA_OK;
}

anira_status ANIRA_CALL anira_handler_ticket_cancel(anira_handler* handler, anira_ticket ticket)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    return jobs.m_session->jobs().cancel(ticket);
}

anira_status ANIRA_CALL anira_handler_ticket_close(anira_handler* handler, anira_ticket ticket)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    return jobs.m_session->jobs().close(ticket);
}

anira_status ANIRA_CALL anira_handler_ended(const anira_handler* handler,
                                            anira_ticket* out,
                                            uint32_t* count) ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (count == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    const JobTable& table = jobs.m_session->jobs();
    if (out == nullptr) {
        *count = table.count_ended();
        return ANIRA_OK;
    }
    const JobTable::Ended listed = table.ended(out, *count);
    if (!listed.m_more) {
        *count = listed.m_written;
        return ANIRA_OK;
    }
    // More than fit: the count of them, at least one past the capacity (a ticket closed since
    // the listing may have left the count below it).
    *count = std::max(table.count_ended(), listed.m_written + 1);
    return ANIRA_INCOMPLETE;
}

anira_status ANIRA_CALL anira_handler_wait_ended(const anira_handler* handler,
                                                 double timeout_ms) ANIRA_NOEXCEPT {
    if (!anira::capi::accepted_timeout(timeout_ms)) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    if (anira::ChunkMark::runs_chunk_of(*handler)) { return ANIRA_ERROR_INVALID_STATE; }
    JobTable& table = jobs.m_session->jobs();
    const bool any =
        table.wait_for_end([&table]() noexcept { return table.any_ended(); },
                           anira::capi::wait_deadline(anira::capi::wait_budget(timeout_ms)));
    return any ? ANIRA_OK : ANIRA_TIMEOUT;
}

anira_status ANIRA_CALL anira_handler_job_counts(const anira_handler* handler,
                                                 anira_job_counts* out)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    constexpr uint32_t k_head = 2 * sizeof(uint32_t);
    if (out == nullptr || out->struct_size < k_head) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    const JobTable::Counts counts = jobs.m_session->jobs().counts();
    anira_job_counts record = ANIRA_JOB_COUNTS_INIT;
    record.struct_size = out->struct_size;
    record.submitted = counts.m_submitted;
    record.refused = counts.m_refused;
    record.open = counts.m_open;
    record.pending = counts.m_pending;
    record.done = counts.m_done;
    record.late = counts.m_late;
    record.cancelled = counts.m_cancelled;
    record.failed = counts.m_failed;
    std::memcpy(out, &record, std::min<uint32_t>(out->struct_size, sizeof(anira_job_counts)));
    return ANIRA_OK;
}

namespace {

// anira_handler_allocate_input and _output: a tensor of anira's for one slot (see the
// registry's doc). The shape is the spec's, or the caller's where a Time axis the job sets (any
// extent up to its effective maximum) or a data-dependent axis (its capacity) is free; zeroed
// aligned host memory, packed, on the boundary the session's chunks start on.
anira_status allocate_tensor(anira_handler* handler,
                             bool input,
                             uint32_t slot,
                             anira_domain domain,
                             uint32_t ndim,
                             const int64_t* shape,
                             anira_tensor* out,
                             anira_error* err,
                             const char* entry) {
    ANIRA_CAPI_REQUIRE_AT(entry,
                          handler != nullptr && out != nullptr,
                          err,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          "NULL handler or out");
    const JobsOf jobs = jobs_of(handler);
    ANIRA_CAPI_REQUIRE_AT(entry,
                          jobs.m_session != nullptr,
                          err,
                          jobs.m_status,
                          "no handler prepared under an Async contract");
    const JobForm& form = jobs.m_session->jobs().form();
    const std::vector<JobSlot>& slots = input ? form.m_inputs : form.m_outputs;
    ANIRA_CAPI_REQUIRE_AT(entry,
                          slot < slots.size(),
                          err,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          "slot %u is out of range (%zu slots)",
                          slot,
                          slots.size());
    ANIRA_CAPI_REQUIRE_AT(entry,
                          shape != nullptr || ndim == 0,
                          err,
                          ANIRA_ERROR_INVALID_ARGUMENT,
                          "a NULL shape with ndim %u",
                          ndim);
    ANIRA_CAPI_REQUIRE_AT(entry,
                          domain == ANIRA_DOMAIN_HOST,
                          err,
                          ANIRA_ERROR_NOT_SUPPORTED,
                          "domain %u: anira allocates host memory (ANIRA_DOMAIN_HOST) in this "
                          "pre-release",
                          static_cast<unsigned int>(domain));
    const JobSlot& spec = slots[slot];
    ANIRA_CAPI_REQUIRE_AT(entry,
                          spec.m_role != ANIRA_ROLE_STATE,
                          err,
                          ANIRA_ERROR_CONFIG,
                          "slot %u is a State tensor: a job carries no tensor there",
                          slot);
    const bool free_axis = spec.m_time_axis.has_value() || spec.m_data_dependent_axis.has_value();
    std::vector<int64_t> dims = spec.m_dims;
    if (shape == nullptr) {
        ANIRA_CAPI_REQUIRE_AT(entry,
                              !free_axis,
                              err,
                              ANIRA_ERROR_CONFIG,
                              "slot %u has an extent the job sets (a Time axis or a data-dependent "
                              "axis): give the shape",
                              slot);
    } else {
        ANIRA_CAPI_REQUIRE_AT(entry,
                              ndim == dims.size(),
                              err,
                              ANIRA_ERROR_CONFIG,
                              "rank %u, the spec's is %zu",
                              ndim,
                              dims.size());
        for (uint32_t axis = 0; axis < ndim; ++axis) {
            const bool time = spec.m_time_axis.has_value() && axis == *spec.m_time_axis;
            const bool marked =
                spec.m_data_dependent_axis.has_value() && axis == *spec.m_data_dependent_axis;
            if (time) {
                // A Streamed slot's stretch is any length (cut into windows); a Buffer's one
                // inference at most the effective maximum.
                ANIRA_CAPI_REQUIRE_AT(
                    entry,
                    shape[axis] > 0 && (spec.streamed() || spec.m_window_max == ANIRA_UNBOUNDED ||
                                        shape[axis] <= spec.m_window_max),
                    err,
                    ANIRA_ERROR_CONFIG,
                    "axis %u: extent %lld, the slot's Time extents run to %lld",
                    axis,
                    static_cast<long long>(shape[axis]),
                    static_cast<long long>(spec.m_window_max));
            } else if (marked) {
                ANIRA_CAPI_REQUIRE_AT(entry,
                                      shape[axis] > 0,
                                      err,
                                      ANIRA_ERROR_CONFIG,
                                      "axis %u: a capacity of %lld",
                                      axis,
                                      static_cast<long long>(shape[axis]));
            } else {
                ANIRA_CAPI_REQUIRE_AT(entry,
                                      shape[axis] == dims[axis],
                                      err,
                                      ANIRA_ERROR_CONFIG,
                                      "axis %u: extent %lld, the spec's is %lld",
                                      axis,
                                      static_cast<long long>(shape[axis]),
                                      static_cast<long long>(dims[axis]));
            }
            dims[axis] = shape[axis];
        }
    }
    const std::optional<size_t> bytes = anira::tensor_run::bytes_of(dims, spec.m_dtype);
    ANIRA_CAPI_REQUIRE_AT(entry,
                          bytes.has_value(),
                          err,
                          ANIRA_ERROR_OUT_OF_MEMORY,
                          "the tensor's bytes do not fit in this address space");
    // The largest boundary any plan's engine binds a buffer on: the chunks' (fixed at prepare; an
    // added plan that needs a coarser one is refused), read without the plan list, which a live
    // add or removal of a variant changes on its control thread.
    const size_t alignment = jobs.m_session->m_chunk_alignment;
    auto block =
        std::make_unique<anira::ChunkBlock>(anira::host_chunk_storage(), *bytes, alignment);
    *out = anira_tensor{};
    anira_tensor_init_host(out,
                           block->data(),
                           spec.m_dtype,
                           static_cast<uint32_t>(dims.size()),
                           dims.data());
    handler->m_allocated.push_back(std::move(block));
    return ANIRA_OK;
}

}  // namespace

anira_status ANIRA_CALL anira_handler_allocate_input(anira_handler* handler,
                                                     uint32_t slot,
                                                     anira_domain domain,
                                                     uint32_t ndim,
                                                     const int64_t* shape,
                                                     anira_tensor* out,
                                                     anira_error* err) ANIRA_NOEXCEPT try {
    return allocate_tensor(handler, true, slot, domain, ndim, shape, out, err, __func__);
} catch (...) { return anira::capi::translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_handler_allocate_output(anira_handler* handler,
                                                      uint32_t slot,
                                                      anira_domain domain,
                                                      uint32_t ndim,
                                                      const int64_t* shape,
                                                      anira_tensor* out,
                                                      anira_error* err) ANIRA_NOEXCEPT try {
    return allocate_tensor(handler, false, slot, domain, ndim, shape, out, err, __func__);
} catch (...) { return anira::capi::translate_exception(err, __func__); }

anira_status ANIRA_CALL anira_handler_free_tensor(anira_handler* handler,
                                                  anira_tensor* tensor) ANIRA_NOEXCEPT try {
    if (handler == nullptr || tensor == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const JobsOf jobs = jobs_of(handler);
    if (jobs.m_session == nullptr) { return jobs.m_status; }
    const auto found =
        std::ranges::find_if(handler->m_allocated,
                             [tensor](const std::unique_ptr<anira::ChunkBlock>& block) {
                                 return block->data() == tensor->handle.host.ptr;
                             });
    if (found == handler->m_allocated.end() || tensor->domain != ANIRA_DOMAIN_HOST) {
        return ANIRA_ERROR_INVALID_ARGUMENT;
    }
    handler->m_allocated.erase(found);
    *tensor = anira_tensor{};
    return ANIRA_OK;
} catch (...) { return anira::capi::translate_exception(nullptr, __func__); }

#if defined(__EMSCRIPTEN__)
const uint32_t* ANIRA_CALL anira_em_handler_end_word(const anira_handler* handler)
    ANIRA_NOEXCEPT ANIRA_NONBLOCKING {
    if (handler == nullptr) { return nullptr; }
    // The atomic's object representation is its uint32_t: the address JavaScript's
    // Atomics.waitAsync indexes, and memory.atomic.notify's (JobTable::signal_end).
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) &&
                      std::atomic<uint32_t>::is_always_lock_free,
                  "the end word is a plain 32-bit word in the shared memory");
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the word's address for JS
    return reinterpret_cast<const uint32_t*>(&handler->m_end_word);
}
#endif
