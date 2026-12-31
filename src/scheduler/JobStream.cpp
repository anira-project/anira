#include "JobStream.h"

#include <anira/abi/enums.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "../capi/validate.h"
#include "../utils/StatusError.h"
#include "JobTable.h"
#include "TensorRun.h"

namespace anira::scheduler {

namespace {

/// The last stream epoch: the loss word holds 31 bits of it (JobStream::m_loss).
constexpr uint32_t k_last_epoch = 0x7FFF'FFFFU;
/// The loss word's mark of a report (JobStream::m_loss).
constexpr uint64_t k_reported = uint64_t{1} << 63U;
/// The cap of the report horizon (JobStream::m_report_horizon): a quarter of the windows' indices.
constexpr uint32_t k_horizon_cap = uint32_t{1} << 30U;

/// The epoch of the stream after `epoch`'s: 0 is no stream's (a NEW job's), so the count skips it
/// where it wraps, at the loss word's 31 bits.
uint32_t next_epoch(uint32_t epoch) noexcept ANIRA_NONBLOCKING {
    return epoch >= k_last_epoch ? 1U : epoch + 1U;
}

/// The loss word of stream `epoch` at the stream window `window`, a report's or a loss's.
uint64_t loss_word(uint32_t epoch, uint32_t window, bool reported) noexcept ANIRA_NONBLOCKING {
    return (reported ? k_reported : uint64_t{0}) |
           (static_cast<uint64_t>(epoch & k_last_epoch) << 32U) | window;
}

uint32_t epoch_of(uint64_t word) noexcept ANIRA_NONBLOCKING {
    return static_cast<uint32_t>(word >> 32U) & k_last_epoch;
}

uint32_t window_of(uint64_t word) noexcept ANIRA_NONBLOCKING {
    return static_cast<uint32_t>(word);
}

/// Whether the stream window `at` is at or behind the stream window `from`, modulo 2^32: by their
/// difference, which stays small between the jobs of a stream in flight at once.
bool at_or_behind(uint32_t at, uint32_t from) noexcept ANIRA_NONBLOCKING {
    return static_cast<int32_t>(at - from) >= 0;
}

}  // namespace

JobStream::JobStream(const JobForm& form, uint32_t parallel, uint32_t max_tickets)
    : m_form(form)
    , m_rings(form.m_inputs.size())
    , m_jobs(2 * static_cast<size_t>(std::max<uint32_t>(max_tickets, 1)))
    , m_trims(form.m_outputs.size(), 0)
    , m_report_horizon(k_horizon_cap) {
    if (!streams(form)) { return; }
    constexpr const char* k_too_large =
        "contract: the stream's ring of a Streamed input (2 * parallel + 2 of the anchor's largest "
        "hops and host_block_max) passes the address space: lower window_max, parallel or "
        "host_block_max";
    // The anchor's largest legal hop, 2 * parallel + 2 of them: the windows that run, as many
    // queued behind them, the stream's carried rest and a job a submit copies in; and the host's
    // block maximum beside them, for a longer job.
    const int64_t hop = form.m_hops.m_last;
    const std::optional<int64_t> hops =
        capi::checked_product(hop, (2 * static_cast<int64_t>(std::max<uint32_t>(parallel, 1))) + 2);
    if (!hops.has_value() || *hops > INT64_MAX - form.m_host_block_max) {
        throw StatusError(ANIRA_ERROR_CONFIG, k_too_large);
    }
    const int64_t kept = *hops + form.m_host_block_max;
    m_max_extent = kept - hop;
    // The windows the ring holds ahead of the oldest job still reading it (its frames, the anchor's
    // overlap with them, in the smallest hops) and a margin: a late loss lies no further behind
    // the report that covers it.
    const int64_t smallest = form.m_hops.m_first;
    const int64_t ahead =
        std::min<int64_t>(kept / smallest, k_horizon_cap) +
        std::min<int64_t>(form.anchor_slot().m_overlap / smallest, k_horizon_cap) + 3;
    m_report_horizon = static_cast<uint32_t>(std::min<int64_t>(ahead, k_horizon_cap));
    // Every slot's positions stay within int64: the anchor's are bounded by the largest ratio.
    for (const std::vector<JobSlot>* side : {&form.m_inputs, &form.m_outputs}) {
        for (const JobSlot& slot : *side) {
            if (!slot.streamed()) { continue; }
            m_ratio_bound =
                std::max(m_ratio_bound, capi::ceil_div(slot.m_ratio_num, slot.m_ratio_den));
        }
    }
    for (size_t i = 0; i < form.m_inputs.size(); ++i) {
        const JobSlot& slot = form.m_inputs[i];
        if (!slot.streamed() || !slot.m_time_axis.has_value()) { continue; }
        Ring& ring = m_rings[i];
        ring.m_slot = &slot;
        ring.m_element_size = tensor_run::dtype_size(slot.m_dtype);
        ring.m_frame_elements = 1;
        for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
            if (axis != *slot.m_time_axis) { ring.m_frame_elements *= slot.m_dims[axis]; }
        }
        // The kept hops and one window of the slot (its largest hop and its overlap), in its
        // elements, checked for every ratio (a follower's numerator may pass its denominator).
        const std::optional<int64_t> kept_frames =
            capi::checked_product(kept / slot.m_ratio_den, slot.m_ratio_num);
        const std::optional<int64_t> hop_frames =
            capi::checked_product(hop / slot.m_ratio_den, slot.m_ratio_num);
        // The ring's frames and its mirror (a window: never more than the frames) sum within
        // int64 when the frames are within half of it.
        if (!kept_frames.has_value() || !hop_frames.has_value() ||
            *kept_frames > (INT64_MAX / 2) - slot.m_overlap) {
            throw StatusError(ANIRA_ERROR_CONFIG, k_too_large);
        }
        ring.m_frames = *kept_frames + slot.m_overlap;
        ring.m_mirror = *hop_frames + slot.m_overlap;
        const std::optional<int64_t> elements =
            capi::checked_product(ring.m_frames + ring.m_mirror, ring.m_frame_elements);
        const std::optional<int64_t> ring_bytes =
            elements.has_value()
                ? capi::checked_product(*elements, static_cast<int64_t>(ring.m_element_size))
                : std::nullopt;
        if (!ring_bytes.has_value() || std::cmp_greater(*ring_bytes, SIZE_MAX)) {
            throw StatusError(ANIRA_ERROR_CONFIG, k_too_large);
        }
        const auto bytes = static_cast<size_t>(*ring_bytes);
        // NOLINTNEXTLINE(modernize-avoid-c-arrays) the ring, sized once
        ring.m_bytes = std::make_unique<std::byte[]>(bytes);
    }
}

bool JobStream::streams(const JobForm& form) noexcept {
    return form.m_streamed && form.m_anchor_is_input && !form.m_hops.unbounded() &&
           form.m_hops.m_first > 0 && form.m_hops.m_last > 0 &&
           form.m_edge_cost != ANIRA_EDGE_ZERO_COPY;
}

JobStream::Fit JobStream::plan(int64_t extent,
                               bool flush,
                               int64_t flush_extent,
                               Plan& out) const noexcept ANIRA_NONBLOCKING {
    const capi::AnchorHops& hops = m_form.m_hops;
    out = Plan{};
    out.m_first_job = !m_open;
    out.m_sequence = m_open ? m_windows_planned : 0U;
    out.m_epoch = m_open ? m_epoch : next_epoch(m_epoch);
    out.m_flushes = flush;
    const int64_t first = m_open ? m_next : restart();
    out.m_origin = m_open ? m_origin : first;
    out.m_first = first;
    const int64_t begin = m_open ? m_end : first;
    // Positions stay within int64 with a window's margin, by every slot's ratio: a flush past
    // that (a head trim near int64) is never plannable.
    const int64_t room = (INT64_MAX / m_ratio_bound) - (2 * hops.m_last) - begin;
    if (extent > room || flush_extent > room - extent) { return Fit::Never; }
    out.m_data_end = begin + extent;
    // The windows the stream completes: the largest hop while it holds one, then the largest
    // legal hop the rest holds, the rest carried; a flush runs the rest and the flush as a NEW
    // job runs its stretch (window_plan), its last window over zeros.
    const int64_t available = out.m_data_end - first + (flush ? flush_extent : 0);
    int64_t windows = 0;
    if (!hops.varies()) {
        windows = flush ? capi::ceil_div(available, hops.m_first) : available / hops.m_first;
        out.m_full_hop = hops.m_first;
        out.m_last_hop = hops.m_first;
    } else {
        const int64_t full = available / hops.m_last;
        const int64_t rest = available - (full * hops.m_last);
        windows = full;
        out.m_full_hop = hops.m_last;
        out.m_last_hop = hops.m_last;
        const int64_t last = rest == 0 ? 0
                             : flush   ? hops.at_or_above(rest)
                                       : hops.at_or_below(rest);
        if (last > 0) {
            ++windows;
            out.m_last_hop = last;
            if (full == 0) { out.m_full_hop = last; }
        }
    }
    if (std::cmp_greater(windows, UINT32_MAX)) { return Fit::Never; }
    out.m_windows = static_cast<uint32_t>(windows);
    out.m_windows_end =
        windows == 0 ? first : first + ((windows - 1) * out.m_full_hop) + out.m_last_hop;
    out.m_stream_end = std::min(out.m_windows_end, out.m_data_end + (flush ? flush_extent : 0));
    // A job with windows joins the list of the jobs that may read a ring.
    if (windows > 0 && m_tail - m_head >= m_jobs.size()) { return Fit::Full; }
    // The rings keep what a job on the list may read, from its first window's start less the
    // slot's overlap (the job's own first window's for an empty list): the job's elements behind.
    const int64_t kept = m_head != m_tail ? m_jobs[m_head % m_jobs.size()].m_first : first;
    for (const Ring& ring : m_rings) {
        if (ring.m_slot == nullptr) { continue; }
        if (at(ring, out.m_data_end) - (at(ring, kept) - ring.m_slot->m_overlap) > ring.m_frames) {
            return Fit::Full;
        }
    }
    return Fit::Planned;
}

bool JobStream::covers(uint64_t word,
                       uint32_t epoch,
                       uint32_t end) const noexcept ANIRA_NONBLOCKING {
    return word != 0 && epoch_of(word) == epoch && window_of(word) - end < m_report_horizon;
}

void JobStream::drop_stale_report() noexcept ANIRA_NONBLOCKING {
    const uint64_t word = m_loss.load(std::memory_order::relaxed);
    if ((word & k_reported) == 0U || !m_open || epoch_of(word) != m_epoch ||
        m_windows_planned - window_of(word) < m_report_horizon) {
        return;
    }
    // That exact marker alone: a word a note or a take wrote meanwhile stays.
    uint64_t expected = word;
    static_cast<void>(m_loss.compare_exchange_strong(expected, 0, std::memory_order::relaxed));
}

void JobStream::note_loss(uint32_t epoch, uint32_t end) noexcept ANIRA_NONBLOCKING {
    assert(epoch != 0 && epoch <= k_last_epoch && "a stream's epoch");
    const uint64_t loss = loss_word(epoch, end, false);
    uint64_t waiting = m_loss.load(std::memory_order::relaxed);
    for (;;) {
        // The same stream's word at or past this loss's end covers it: an unreported loss (the job
        // that reports it is behind both), or the last report (this loss lies ahead of the
        // reporter, whose break it is part of: a job ahead of it that ended behind its report).
        if (covers(waiting, epoch, end)) { return; }
        if (m_loss.compare_exchange_weak(waiting, loss, std::memory_order::relaxed)) { return; }
    }
}

bool JobStream::take_loss(uint32_t epoch, uint32_t sequence) noexcept ANIRA_NONBLOCKING {
    assert(epoch != 0 && epoch <= k_last_epoch && "a stream's epoch");
    // Relaxed throughout: the word publishes itself alone. A stateful session's job reads it
    // behind the lost job's end: the run list's hold orders the two, whether the job ended behind
    // a window of its own (that window's let-go of the hold) or at a removal with no window in
    // flight (its session's return to its run list). In a stateless one the first window behind
    // the lost job's that runs after the end takes it, and a job ahead of the reporter that ends
    // behind the report finds the report's marker (note_loss).
    uint64_t waiting = m_loss.load(std::memory_order::relaxed);
    while (waiting != 0 && (waiting & k_reported) == 0U && epoch_of(waiting) == epoch &&
           at_or_behind(sequence, window_of(waiting))) {
        if (m_loss.compare_exchange_weak(waiting,
                                         loss_word(epoch, sequence, true),
                                         std::memory_order::relaxed)) {
            return true;
        }
    }
    return false;
}

int64_t JobStream::restart() const noexcept ANIRA_NONBLOCKING {
    const int64_t grid = m_form.m_hops.m_first;
    return capi::ceil_div(m_end, grid) * grid;
}

int64_t JobStream::at(const Ring& ring, int64_t anchor) noexcept ANIRA_NONBLOCKING {
    return ring.m_slot->at_anchor(anchor);
}

anira_tensor JobStream::frame_run(const Ring& ring,
                                  int64_t frame,
                                  int64_t count) noexcept ANIRA_NONBLOCKING {
    const JobSlot& slot = *ring.m_slot;
    const size_t time = slot.m_time_axis.value_or(0);  // a ring's slot has one (the constructor)
    const auto ndim = static_cast<uint32_t>(slot.m_dims.size());
    std::array<int64_t, ANIRA_MAX_RANK> shape{};
    for (uint32_t axis = 0; axis < ndim; ++axis) {
        shape.at(axis) = axis == time ? count : slot.m_dims[axis];
    }
    anira_tensor tensor{};
    std::byte* const first =
        ring.m_bytes.get() +
        (static_cast<size_t>(frame * ring.m_frame_elements) * ring.m_element_size);
    anira_tensor_init_host(&tensor, first, slot.m_dtype, ndim, shape.data());
    // Time-major: a frame per Time position, the other axes packed inside it in their order.
    int64_t stride = 1;
    for (uint32_t axis = ndim; axis-- > 0;) {
        if (axis == time) { continue; }
        tensor.strides[axis] = stride;
        stride *= slot.m_dims[axis];
    }
    tensor.strides[time] = ring.m_frame_elements;
    return tensor;
}

void JobStream::write(size_t i,
                      const anira_tensor& tensor,
                      int64_t begin) noexcept ANIRA_NONBLOCKING {
    const Ring& ring = m_rings[i];
    const size_t time = ring.m_slot->m_time_axis.value_or(0);
    const int64_t count = tensor.shape[time];
    const int64_t frame = at(ring, begin) % ring.m_frames;
    // The job's elements [from, to) into the ring's frames from `to_frame` on (no wrap).
    const auto copy = [&](int64_t from, int64_t to, int64_t to_frame) noexcept {
        if (to <= from) { return; }
        const anira_tensor part = job_tensor::slice(tensor, time, from, to, ring.m_element_size);
        const anira_tensor target = frame_run(ring, to_frame, to - from);
        job_tensor::copy_box(part, target, part.shape, ring.m_element_size);
    };
    // Up to the ring's end, the rest from its start (plan() found room for all of it).
    const int64_t before_wrap = std::min(count, ring.m_frames - frame);
    copy(0, before_wrap, frame);
    copy(before_wrap, count, 0);
    // The frames below m_mirror once more behind the ring's end.
    if (frame < ring.m_mirror) {
        copy(0, std::min(before_wrap, ring.m_mirror - frame), ring.m_frames + frame);
    }
    copy(before_wrap, before_wrap + std::min(count - before_wrap, ring.m_mirror), ring.m_frames);
}

void JobStream::commit(const Plan& plan,
                       uint32_t slot,
                       uint32_t generation) noexcept ANIRA_NONBLOCKING {
    if (plan.m_first_job) {
        m_origin = plan.m_origin;
        m_open = true;
        m_epoch = plan.m_epoch;
        m_windows_planned = 0;
    }
    m_windows_planned += plan.m_windows;
    m_end = plan.m_data_end;
    m_next = plan.m_windows_end;
    if (plan.m_windows > 0) {
        m_jobs[m_tail % m_jobs.size()] =
            Entry{.m_slot = slot, .m_generation = generation, .m_first = plan.m_first};
        ++m_tail;
    }
    // A flush ends the stream: the next continued job starts one (restart()).
    if (plan.m_flushes) { m_open = false; }
}

anira_tensor JobStream::view(size_t i,
                             int64_t begin,
                             int64_t end) const noexcept ANIRA_NONBLOCKING {
    const Ring& ring = m_rings[i];
    return frame_run(ring, begin % ring.m_frames, end - begin);
}

}  // namespace anira::scheduler
