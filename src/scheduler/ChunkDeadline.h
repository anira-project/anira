#ifndef ANIRA_CHUNKDEADLINE_H
#define ANIRA_CHUNKDEADLINE_H

#include <anira/abi/export.h>

#include <chrono>
#include <cstdint>

namespace anira {

namespace capi {
/// What the validator derives for a model config and the Hard half of a contract (src/capi/
/// validate.h and src/capi/handles.h, private): ChunkDeadline::of reads both by reference.
struct Derived;
struct HardContract;
}  // namespace capi

/// Anchor elements of the reference stream as the driver thread reads them: one figure
/// (exactly()) where it reads the stream itself, a range where it reads it through inputs that do
/// not show every element (HardStream::waiting_anchor_elements).
struct ElementRange {
    double m_least = 0.0;
    double m_most = 0.0;

    static ElementRange exactly(double elements) noexcept {
        return ElementRange{.m_least = elements, .m_most = elements};
    }
};

/**
 * @brief When the driver thread will collect a Hard chunk: its deadline, counted from the start of
 * the call that forms it (D15, #336)
 *
 * Positions are anchor elements of the reference stream (the anchor, the stream the contract's
 * host blocks count in), fractional where the grid's blocks are; times are seconds at the host
 * rate @f$f_s@f$. A call brings a block @f$b@f$ of the contract's grid and ends the stream at
 * @f$P_f@f$; the window of a chunk it forms starts @f$A@f$ elements behind that end (the elements
 * waiting when it forms, the window's own first among them). The stream's outputs are primed with
 * the session's latency: a call needs the window once its block ends at or past @f$s + \Lambda^+@f$
 * (@f$s = P_f - A@f$ the window's start), @f$\Lambda^+@f$ the session's lead, the zeros an output's
 * ring is primed with plus one sample, over the output's samples per anchor element, the least over
 * the Streamed outputs (a session without one: its latency in elements plus one). So the window is
 * needed by the first call whose block ends at least @f$g = \Lambda^+ - A@f$ past this call's end,
 * and its deadline is when that call collects: its start plus @f$\beta@f$ of its own block's
 * period (the driver ratio).
 *
 * The host's later blocks are unknown at the forming call, so the deadline is the earliest any host
 * of the contract's grid may need the window, the burst host of the latency's sequences (#228,
 * LatencyCalculator, "Sequences of blocks"), which bounds a paced one: blocks of @f$M@f$ to
 * @f$X@f$ elements, a device period of at most @f$X@f$ in all, its calls made one when the one
 * before returned, every position a multiple of the lattice @f$q@f$ (the greatest common divisor
 * of the grid's blocks). Counted from the forming call's start:
 * - @f$g \le 0@f$, the forming call needs the window itself: @f$\beta b@f$;
 * - @f$b + \max(g, M) \le X@f$, a later call of the same period may need it, at once after this
 *   call returns: @f$\beta M@f$;
 * - otherwise a later period needs it, which starts no earlier than this call's block has passed
 *   and than its own end less @f$X@f$, on the lattice: @f$b + q \lceil (g - X)^+ / q \rceil +
 *   \beta M@f$.
 *
 * A fixed contract (@f$M = X = b@f$) has one block per period, so the third case alone, and its
 * calls are each one block's period apart: @f$\lceil g / b \rceil b + \beta b@f$, exact under a
 * paced and a burst host alike. A range's rule is the earliest need over every sequence of its
 * blocks, exact where its lattice reaches the positions the bound names and the calls before the
 * needing one return at once; for every other host later. Where the calls vary in length (D22,
 * per-call windows) each window is placed by its own @f$A@f$, so windows of different extents
 * follow the same rule. All of it holds in the latency's model, which the host's timing meets
 * when no call starts later than its block's position in the stream: a call that starts late
 * (callback jitter, other work ahead of it in the same device callback) moves its chunks'
 * deadlines later by as much. Under that model every chunk completed by its deadline is collected
 * in time; the run list (#337) serves the earliest first within one priority.
 *
 * @f$A@f$ and @f$b@f$ are the reference stream's (HardStream::waiting_anchor_elements,
 * InferenceManager::reference_block_of_call): an input reference's ring and count, a generator's
 * demand and request, so a slot the host feeds at another rate or on another call moves neither.
 * An output reference (an input-driven session whose anchor is an output) has no ring of its own
 * to read: in the latency's model of the host (every Streamed input at the call's position, each
 * count the floor of that position's), its @f$A@f$ is the range every Streamed input's ring allows
 * (up to unseen_through() beyond what the slot's count shows: 0 where the lattice's positions are
 * whole elements of the slot), and its @f$b@f$ the call's request on it, or, for a call that
 * carries none (a push), the least the inputs' counts allow. Where the reading is a range the rule
 * takes the earliest over it (after_call_of_elements()). A host that feeds a slot ahead of the
 * call's position, like one that passes a block outside its contract's range, is outside that
 * model and moves the deadline as it moves the latency.
 */
class ChunkDeadline {
public:
    /// The session's figures the rule reads, derived at prepare (of()).
    struct Facts {
        /// @f$\Lambda^+@f$: the elements past a window's first one at which a call needs it.
        double m_lead = 0.0;
        double m_smallest_block = 0.0;  ///< @f$M@f$, host_block_min of a range, else @f$X@f$
        double m_largest_block = 0.0;   ///< @f$X@f$, host_block_max
        /// @f$q@f$: every stream position is a multiple of it, the greatest common divisor of the
        /// grid's blocks (a fixed contract's block itself).
        double m_lattice = 0.0;
        /// The most of an element a position may hold beyond the whole elements the rings show,
        /// @f$1 - 1/d@f$ where @f$d@f$ is the denominator of @f$q@f$ in elements (0 where every
        /// block is whole elements): what after_call_of_elements() takes as unknown.
        double m_fraction = 0.0;
        double m_driver_ratio = 0.0;  ///< @f$\beta@f$, as the prepare resolved it
        double m_host_rate = 0.0;     ///< @f$f_s@f$, anchor elements per second
    };

    ChunkDeadline() = default;
    explicit ChunkDeadline(const Facts& facts) noexcept : m_facts(facts) {}

    /**
     * @brief The rule over the contract's grid and a session's lead
     *
     * @param derived What the validator derived for the model config (the anchor and its hop)
     * @param hard The contract's Hard half as the prepare resolved it (its host blocks, quantum,
     * host rate and driver ratio)
     * @param lead @f$\Lambda^+@f$ in anchor elements (HardStream::prepare: the primed zeros of the
     * Streamed outputs)
     * @throws std::invalid_argument as LatencyCalculator::block_grid() does
     */
    static ChunkDeadline of(const capi::Derived& derived,
                            const capi::HardContract& hard,
                            double lead);

    /**
     * @brief The deadline of a window, in seconds after the start of the call that forms it
     *
     * @param waiting @f$A@f$: the elements from the window's first one to the call's end
     * @param block @f$b@f$: the call's block in elements
     * @return The seconds; 0 when the host rate is not positive
     */
    double after_call(double waiting, double block) const noexcept ANIRA_NONBLOCKING;

    /**
     * @brief after_call() from what the driver thread sees: elements of the reference stream, a
     * range where it cannot see every one
     *
     * @f$A@f$ may be anywhere in @p waiting, and where the grid's blocks are fractional elements
     * up to Facts::m_fraction of an element more than its most; a call that carries
     * @p call_block whole elements brought at least that less the fraction (and at least
     * @f$M@f$, at most @f$X@f$). The rule takes the earliest over all of them: the smallest such
     * block and, as the rule falls from the forming call's own collection (@f$g \le 0@f$,
     * @f$\beta b@f$) to a later call's of its period (@f$g@f$ just past 0, @f$\beta M@f$) and
     * rises with @f$g@f$ from there, the most @f$A@f$, or a later call's where the range holds
     * both. Exact where @p waiting is one figure and every block is whole elements.
     *
     * @param waiting The elements waiting when the window forms, its own first among them
     * @param call_block The whole elements the call carries
     * @return The deadline after the call's start, from 0 to a year
     */
    std::chrono::nanoseconds after_call_of_elements(const ElementRange& waiting, double call_block)
        const noexcept ANIRA_NONBLOCKING;

    /**
     * @brief The forming call's own deadline: @f$\beta b@f$, what a hybrid call's offered chunks
     * carry (D15), from the call's whole elements as after_call_of_elements() reads them
     */
    std::chrono::nanoseconds call_share_of_elements(double call_block) const noexcept
        ANIRA_NONBLOCKING;

    /**
     * @brief How far a stream's position may lie beyond what a floored count of another stream
     * shows, in anchor elements
     *
     * A stream of @p elements elements per @p anchor_elements anchor elements counts a position on
     * the lattice @f$q@f$ as the floor of @f$P r@f$, @f$r@f$ its elements per anchor element: the
     * position lies up to @f$p (1 - 1/d)@f$ beyond @f$p@f$ times the count, @f$p = 1/r@f$ and
     * @f$d@f$ the denominator of @f$q r@f$ (0 where @f$q r@f$ is whole). Of the reference stream
     * itself (@f$r = 1@f$) that is Facts::m_fraction.
     */
    double unseen_through(int64_t elements,
                          int64_t anchor_elements) const noexcept ANIRA_NONBLOCKING;

    /// The figures of the rule (what prepare derived).
    const Facts& facts() const noexcept { return m_facts; }

private:
    /// The rule at the gap @f$g@f$ (seconds; after_call() at @f$g = \Lambda^+ - A@f$).
    double after_gap(double gap, double block) const noexcept ANIRA_NONBLOCKING;

    /// The call's block from its whole elements: at least @f$M@f$, at most @f$X@f$.
    double block_of(double call_block) const noexcept ANIRA_NONBLOCKING;

    Facts m_facts;
};

}  // namespace anira

#endif  // ANIRA_CHUNKDEADLINE_H
