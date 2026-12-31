#ifndef ANIRA_SCHEDULER_JOBVIEW_H
#define ANIRA_SCHEDULER_JOBVIEW_H

#include <anira/abi/tensor.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace anira::scheduler {

/**
 * @brief The host end of one slot in one window of an Async job (#346): what
 * anira_processor_input_view and anira_processor_output_view hand a processor
 *
 * An input's view is the part of the job's tensor the window reads: the window's span of the
 * slot's stream clipped to the job (a Streamed slot), or the whole tensor (a Buffer slot of a
 * model without a Streamed anchor). An output's view is the part of the job's destination the
 * window writes: its hop at its stream position, past the head trim and inside the destination (a
 * Streamed slot), or the whole destination (such a Buffer slot). The descriptor is the host's
 * memory in the host's dtype, its strides explicit, its Time extent the part the window moves;
 * m_offset is the index along the model end's Time axis that the view's first element answers (an
 * input window that starts ahead of the job, an output's overlap). JobTable::run fills one per
 * slot of a chunk before its pre_process and post_process; the frame of those phases names them
 * (capi::ProcessorFrame).
 */
struct JobView {
    anira_tensor m_tensor{};
    int64_t m_offset = 0;
    /// The Time axis the view is a part of, and m_offset counts along; none for a view of a whole
    /// tensor without one (a Buffer slot without a Time axis the job sets).
    std::optional<size_t> m_axis;
    /// The slot has a view in this window: a slot with a view (JobForm::has_view) and a tensor in
    /// the job (an empty output, which the job discards, has none). The view may be empty (a
    /// window past the job's end, or outside what the destination takes): its Time extent 0 and
    /// m_offset 0, nothing to move.
    bool m_present = false;
    /// The model end is the view itself: the engine reads or writes the job's memory in place,
    /// and the default bodies move nothing.
    bool m_in_place = false;
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_JOBVIEW_H
