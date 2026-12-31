#ifndef ANIRA_SCHEDULER_JOBSTREAM_H
#define ANIRA_SCHEDULER_JOBSTREAM_H
/*
 * The stream an Async handler's continued jobs feed (M3-S, #350, D5 amended, D30): one ring per
 * Streamed input slot, which a continued job's Streamed inputs are copied into at its submit, and
 * the cursors of the stream they make.
 *
 * Continued jobs (ANIRA_JOB_STREAM_CONTINUE) of a model whose Streamed anchor is an input form the
 * stream. Its first job (the handler's first continued one, the first behind a job that flushed
 * its tail, or the first behind a NEW job: a NEW job is a stretch of its own, which ends the
 * stream) starts it with zero history, and every later one continues it. A job's Streamed inputs
 * are copied into the rings at its submit, so the host may reuse their memory when submit returns,
 * and the windows the stream completes then are the job's: the incremental-arrival rule on the
 * anchor's legal hops (windows of the largest hop while the stream holds one, then one of the
 * largest legal hop the rest holds, the rest carried to the next job; a flushing job runs the
 * rest and its flush as a NEW job runs its stretch). Each window reads its slot's ring at the
 * stream's positions, the overlap of the windows before it included, zeros ahead of the stream's
 * first element and past its last. NEW jobs never touch the rings: they bind in place (D10).
 *
 * Positions are the anchor's elements since the session's prepare (a slot's are at_anchor() of
 * them: every legal hop, and every continued job's extent, is a multiple of each Streamed input's
 * ratio denominator; a stream that starts begins on the smallest hop's grid, which every Streamed
 * slot's denominator divides). A ring holds its slot's elements time-major (a frame per Time
 * position: the slot's other extents, packed), m_frames frames, and a mirror of its first m_mirror
 * frames behind them, which a write of one of those frames writes too, so that any window of the
 * slot (at most m_mirror frames) is one run of the ring's memory wherever it starts.
 *
 * Who writes what. One continued submit at a time (claim_submit(): a second at once is refused):
 * it lets go of what no job reads any more (release()), plans the job's windows behind what is
 * kept (plan()), copies the job's inputs behind the stream's end (write()) and moves the cursors
 * once the job is on the run list (commit()). An inference thread reads a ring at the positions
 * its job's record names, written before the job's publication; a frame is written again only
 * once every job that could read its position has ended (a job keeps its first window's start
 * less the slot's overlap). A NEW job's submit marks the stream ended (end_by_new(), an atomic
 * flag the next continued submit takes). A continued job with windows that ends cancelled or
 * failed notes its loss (note_loss(), its ender's: the stream's epoch and the window behind the
 * job's, one atomic word), and the first window of a job of that stream at or behind it takes
 * the loss (take_loss(), its runner's: one compare-and-swap turns the word into the report's
 * marker), so one job reports each loss and the stream goes on; a loss that a job ahead of the
 * reporter notes behind the report finds it covered. Nothing here allocates after the constructor,
 * nothing locks.
 */
#include <anira/abi/export.h>
#include <anira/abi/tensor.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace anira::scheduler {

struct JobForm;
struct JobSlot;

/**
 * @brief The stream of an Async handler's continued jobs: its rings and its cursors (see the
 * file's comment)
 */
class JobStream {
public:
    /// The windows a continued job's submit planned, in the anchor's stream positions.
    struct Plan {
        uint32_t m_windows = 0;     ///< how many (0: the job completes none)
        int64_t m_first = 0;        ///< where the first starts
        int64_t m_full_hop = 0;     ///< the hop of every one but the last
        int64_t m_last_hop = 0;     ///< the last one's
        int64_t m_data_end = 0;     ///< the end of the stream's elements, the job's included
        int64_t m_windows_end = 0;  ///< where the last ends (m_first for none): the next's start
        /// The end of what the windows make: their end, at most the data's and the flush's.
        int64_t m_stream_end = 0;
        int64_t m_origin = 0;      ///< where the stream began (zeros ahead of it)
        bool m_first_job = false;  ///< the stream's first job: its head trims apply
        bool m_flushes = false;    ///< its tail flush ends the stream
        /// The index of the job's first window in its stream (anira_ticket_info.sequence), and
        /// the stream the job belongs to (a number per stream since the prepare, never 0: a NEW
        /// job's), which a loss of one of its jobs names (note_loss).
        uint32_t m_sequence = 0;
        uint32_t m_epoch = 0;
    };

    /**
     * @param form The jobs' form (the table's, which outlives the stream): each Streamed input
     * slot gets a ring
     * @param parallel The handler's parallel inferences: a ring holds (2 * parallel + 2) of the
     * anchor's largest legal hops, the host's block maximum (JobForm::m_host_block_max) and the
     * slot's overlap
     * @param max_tickets The handler's open tickets: the list of jobs that may read a ring holds
     * twice as many
     * @throws StatusError ANIRA_ERROR_CONFIG when a ring's size passes the address space
     */
    JobStream(const JobForm& form, uint32_t parallel, uint32_t max_tickets);
    ~JobStream() = default;
    JobStream(const JobStream&) = delete;
    JobStream& operator=(const JobStream&) = delete;
    JobStream(JobStream&&) = delete;
    JobStream& operator=(JobStream&&) = delete;

    /// Whether a form's jobs can continue a stream: a Streamed anchor that is an input, every
    /// window bounded (the rings' size), and an edge cost other than ANIRA_EDGE_ZERO_COPY (a
    /// continued job's inputs are copied).
    static bool streams(const JobForm& form) noexcept;

    /// Claims the stream for one continued submit; false while another holds it.
    bool claim_submit() noexcept ANIRA_NONBLOCKING {
        bool held = false;
        return m_submitting.compare_exchange_strong(held,
                                                    true,
                                                    std::memory_order::acquire,
                                                    std::memory_order::relaxed);
    }
    /// Gives the stream back (behind the job's push, or its refusal).
    void release_submit() noexcept ANIRA_NONBLOCKING {
        m_submitting.store(false, std::memory_order::release);
    }
    /// A NEW job is on the run list: the stream ends, the next continued job starts one. Any
    /// submit's.
    void end_by_new() noexcept ANIRA_NONBLOCKING {
        m_ended_by_new.store(true, std::memory_order::relaxed);
    }
    /// A continued job of stream `epoch` with windows ended CANCELLED or FAILED: the output of its
    /// windows, up to the stream's window `end` (the index behind its last), is missing, and the
    /// stream goes on (D9). The ender's (JobTable::end_job). One loss waits for its report at a
    /// time. The word of the same stream at or past `end`, within the report horizon, covers this
    /// one: an unreported loss (the job that reports it is behind both), or the last report (the
    /// reporter is behind this loss too: the loss of a job ahead of it that ended behind its
    /// report, in a session whose windows run in parallel). This one replaces any other word (an
    /// unreported loss of another stream is then not reported, and a job between two losses of one
    /// stream reports neither).
    void note_loss(uint32_t epoch, uint32_t end) noexcept ANIRA_NONBLOCKING;
    /// Whether the first window of a job of stream `epoch` that starts at the stream's window
    /// `sequence` reports the loss waiting (one taker per loss): a job at or behind the lost one's
    /// windows, never one ahead of them; the report's marker takes the loss's place. The job's
    /// runner's (JobTable::run_window).
    bool take_loss(uint32_t epoch, uint32_t sequence) noexcept ANIRA_NONBLOCKING;

    /**
     * @brief The claimed submit's look at the stream ahead of its plan: ends it when a NEW job
     * came since, then lets go of the positions no job reads any more (the jobs at the head of
     * the stream's list that `ended(slot, generation)` answers for)
     */
    template <class Ended>
    void release(const Ended& ended) noexcept ANIRA_NONBLOCKING {
        if (m_ended_by_new.exchange(false, std::memory_order::relaxed)) { m_open = false; }
        while (m_head != m_tail) {
            const Entry& entry = m_jobs[m_head % m_jobs.size()];
            if (!ended(entry.m_slot, entry.m_generation)) { break; }
            ++m_head;
        }
        drop_stale_report();
    }

    /// The longest continued job, in the anchor's elements: (2 * parallel + 1) of its largest
    /// hops and the host's block maximum, what the rings take behind the rest a stream carries (a
    /// longer one never fits).
    int64_t max_extent() const noexcept ANIRA_NONBLOCKING { return m_max_extent; }

    /// Whether the next continued job starts a stream. The claimed submit's, behind release().
    bool starts() const noexcept ANIRA_NONBLOCKING { return !m_open; }
    /// Where the stream the next continued job joins began (or begins, one it starts). The
    /// claimed submit's, behind release().
    int64_t next_origin() const noexcept ANIRA_NONBLOCKING { return m_open ? m_origin : restart(); }

    /// What plan() found: the job planned; the rings full behind what the jobs ahead read
    /// (ANIRA_ERROR_CAPACITY: back-pressure); never plannable (ANIRA_ERROR_CONFIG: its flush
    /// passes int64, or its windows 2^32 - 1).
    enum class Fit : uint8_t { Planned, Full, Never };

    /**
     * @brief Plans a continued job of `extent` anchor elements (the claimed submit's, behind
     * release()): whether its inputs fit the rings behind what the stream keeps, and its windows
     *
     * `flush` is the tail flush the job asks for, `flush_extent` the anchor elements the flush
     * runs past the stream's data (the largest head trim of the stream, in the anchor's
     * elements). Nothing changes: commit() moves the cursors once the job is on the run list.
     *
     * @return Fit::Planned, or why not (Fit)
     */
    Fit plan(int64_t extent,
             bool flush,
             int64_t flush_extent,
             Plan& out) const noexcept ANIRA_NONBLOCKING;

    /// Copies input slot `i`'s `tensor` (the job's stretch) into its ring from the anchor's
    /// stream position `begin` on (the plan's data end less the job's extent). The claimed
    /// submit's, behind plan().
    void write(size_t i, const anira_tensor& tensor, int64_t begin) noexcept ANIRA_NONBLOCKING;

    /// The job of ticket slot `slot` and generation `generation` is on the run list: the
    /// stream's cursors and its list of jobs move on, its head trims set by its first job. The
    /// claimed submit's.
    void commit(const Plan& plan, uint32_t slot, uint32_t generation) noexcept ANIRA_NONBLOCKING;

    /// The head trim of output `o` of the open stream, in that slot's elements (its first job's).
    int64_t trim(size_t o) const noexcept ANIRA_NONBLOCKING { return m_trims[o]; }
    /// The claimed submit's: the head trims of the stream its job starts (behind its push).
    void set_trim(size_t o, int64_t trim) noexcept ANIRA_NONBLOCKING { m_trims[o] = trim; }

    /// Input slot `i`'s elements at its stream positions [begin, end) (end - begin at most the
    /// slot's largest window, every position kept): one run of the ring's memory.
    anira_tensor view(size_t i, int64_t begin, int64_t end) const noexcept ANIRA_NONBLOCKING;

private:
    /// One Streamed input slot's ring: its slot (the form's: dtype, extents, Time axis, overlap,
    /// ratio) and its memory.
    struct Ring {
        const JobSlot* m_slot = nullptr;       ///< null: no ring
        std::unique_ptr<std::byte[]> m_bytes;  // NOLINT(modernize-avoid-c-arrays) sized once
        int64_t m_frames = 0;                  ///< its frames (Time positions)
        int64_t m_mirror = 0;                  ///< the frames mirrored behind them
        int64_t m_frame_elements = 0;          ///< the elements of one frame
        size_t m_element_size = 0;
    };
    /// A continued job with windows, which may read a ring: its ticket's slot and generation,
    /// its first window's start.
    struct Entry {
        uint32_t m_slot = 0;
        uint32_t m_generation = 0;
        int64_t m_first = 0;
    };

    /// A run of `count` frames of a ring from frame `frame` on (no wrap), as a tensor of its
    /// slot.
    static anira_tensor frame_run(const Ring& ring,
                                  int64_t frame,
                                  int64_t count) noexcept ANIRA_NONBLOCKING;
    /// Where a stream that starts begins: the end of the stream before it, its data's, on the
    /// anchor's smallest hop's grid (every Streamed slot's ratio denominator divides each legal
    /// hop). No window of a stream before it reads there: its reads end at its data's end, the
    /// zero windows of its flush aside.
    int64_t restart() const noexcept ANIRA_NONBLOCKING;
    /// A ring's positions at the anchor's stream position `anchor` (JobSlot::at_anchor).
    static int64_t at(const Ring& ring, int64_t anchor) noexcept ANIRA_NONBLOCKING;

    const JobForm& m_form;
    std::vector<Ring> m_rings;
    std::vector<Entry> m_jobs;  ///< the list of jobs, a ring of entries: [m_head, m_tail)
    uint64_t m_head = 0;
    uint64_t m_tail = 0;
    std::vector<int64_t> m_trims;
    int64_t m_max_extent = 0;
    /// The largest Streamed slot's ratio, rounded up (1 at least): positions stay below int64
    /// divided by it, so that every slot's at_anchor() of them does too.
    int64_t m_ratio_bound = 1;
    // The cursors, in the anchor's stream positions: where the open stream began, the end of its
    // elements, the next window's start; whether a stream is open.
    int64_t m_origin = 0;
    int64_t m_end = 0;
    int64_t m_next = 0;
    bool m_open = false;
    std::atomic<bool> m_submitting{false};
    std::atomic<bool> m_ended_by_new{false};
    /// Whether the word `word` covers a loss of stream `epoch` whose windows end at `end`: the
    /// same stream's, at or past `end` within the report horizon (note_loss).
    bool covers(uint64_t word, uint32_t epoch, uint32_t end) const noexcept ANIRA_NONBLOCKING;
    /// The claimed submit's (release()): the open stream's report marker goes once the stream
    /// planned the horizon's windows past it, when no job ahead of the reporter can end any more
    /// (the ring bounds how far the stream runs ahead of a job still reading it), so no marker
    /// lives until the windows' indices wrap around it.
    void drop_stale_report() noexcept ANIRA_NONBLOCKING;

    /// The loss no job reported yet, or the last report (note_loss, take_loss): bit 63 set for a
    /// report, the stream's epoch in bits 32 to 62, a stream window in the low 32 (behind the lost
    /// job's windows; for a report, the reporter's first); 0 for none (no stream's epoch is 0).
    std::atomic<uint64_t> m_loss{0};
    /// The most windows a job that still reads the ring can lie ahead of a later job's first: the
    /// windows the ring holds (its hops, the host's block maximum, the anchor's overlap). A loss
    /// lies at most this far behind a word it is covered by, and the open stream's marker goes
    /// once the stream planned this many windows past it (drop_stale_report()). Capped at 2^30.
    uint32_t m_report_horizon = 0;
    /// The open stream's epoch and the windows it planned (the next job's sequence). The claimed
    /// submit's.
    uint32_t m_epoch = 0;
    uint32_t m_windows_planned = 0;
};

}  // namespace anira::scheduler

#endif  // ANIRA_SCHEDULER_JOBSTREAM_H
