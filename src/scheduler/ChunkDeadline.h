#ifndef ANIRA_CHUNKDEADLINE_H
#define ANIRA_CHUNKDEADLINE_H

#include <anira/abi/export.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>

namespace anira {

namespace capi {
/// What the validator derives for a model config and the Hard half of a contract (src/capi/
/// validate.h and src/capi/handles.h, private): ChunkDeadline::of reads both by reference.
struct Derived;
struct HardContract;
}  // namespace capi

/// Anchor elements of the reference stream as the driver thread reads them: one figure
/// (exactly()) where a count shows every position, a range where it does not
/// (HardStream::waiting_anchor_elements, ChunkDeadline::floor_shortfall).
struct ElementRange {
    double m_least = 0.0;
    double m_most = 0.0;

    static ElementRange exactly(double elements) noexcept {
        return ElementRange{.m_least = elements, .m_most = elements};
    }

    /// @p elements within @p shortfall either way; a range that is one also takes the rounding of
    /// the conversion that gave @p elements (a relative 1e-9) on either side, so that no figure
    /// rounded inwards narrows it.
    static ElementRange around(double elements, double shortfall) noexcept {
        if (!(shortfall > 0.0)) { return exactly(elements); }
        const double reach = shortfall + (1e-9 * std::max(1.0, std::abs(elements)));
        return ElementRange{.m_least = elements - reach, .m_most = elements + reach};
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
 * to read: its @f$A@f$ is the range every Streamed input's ring allows, and its @f$b@f$ the call's
 * request on it, or, for a call that carries none (a push), the least the inputs' counts allow. A
 * count the host floors shows the position within floor_shortfall() either way (0 where the
 * lattice's positions are whole elements of the stream counted; either way, whatever phase the
 * host's rounding of an input keeps across a reset), the reference stream's own on a fractional
 * grid as well (reference_range()); where the reading is a range the rule takes the earliest over
 * it (after_call_of_elements()). It assumes every Streamed input at the call's position and every
 * output counted from the stream's start, as the latency's model does: a host that feeds a slot
 * ahead of it or keeps an output's phase across a reset, like one that passes a block outside its
 * contract's range, moves the deadline as it moves the latency.
 */
class ChunkDeadline {
public:
    /// The session's figures the rule reads, derived at prepare (of()).
    struct Facts {
        /// @f$\Lambda^+@f$: the elements past a window's first one at which a call needs it.
        double m_lead = 0.0;
        double m_smallest_block = 0.0;  ///< @f$M@f$, host_block_min of a range, else @f$X@f$
        double m_largest_block = 0.0;   ///< @f$X@f$, host_block_max
        /// @f$q@f$ in elements as a reduced fraction: every stream position is a multiple of it,
        /// the greatest common divisor of the grid's blocks (a fixed contract's block itself). A
        /// numerator of 0: no lattice.
        int64_t m_lattice_numerator = 0;
        int64_t m_lattice_denominator = 1;
        double m_driver_ratio = 0.0;  ///< @f$\beta@f$, as the prepare resolved it
        double m_host_rate = 0.0;     ///< @f$f_s@f$, anchor elements per second
    };

    ChunkDeadline() noexcept : ChunkDeadline(Facts{}) {}
    explicit ChunkDeadline(const Facts& facts) noexcept
        : m_facts(facts), m_reference_shortfall(floor_shortfall(1, 1)) {}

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
     * @brief after_call() from what the driver thread reads: the elements waiting as a range, the
     * call's block as the least it may be
     *
     * @f$A@f$ may be anywhere in @p waiting. The rule takes the earliest over it: as the rule
     * falls from the forming call's own collection (@f$g \le 0@f$, @f$\beta b@f$) to a later
     * call's of its period (@f$g@f$ just past 0, @f$\beta M@f$) and rises with @f$g@f$ from
     * there, at the most @f$A@f$, or a later call's where the range holds both. The block, which
     * the rule does not fall with, is the least the call may carry, at least @f$M@f$ and at most
     * @f$X@f$. Exact where @p waiting is one figure.
     *
     * @param waiting The elements waiting when the window forms, its own first among them
     * @param call_block The least elements the call may carry
     * @return The deadline after the call's start, from 0 to a year
     */
    std::chrono::nanoseconds after_call_of_elements(const ElementRange& waiting, double call_block)
        const noexcept ANIRA_NONBLOCKING;

    /**
     * @brief The forming call's own deadline: @f$\beta b@f$, what a hybrid call's offered chunks
     * carry (D15), from the call's block as after_call_of_elements() reads it
     */
    std::chrono::nanoseconds call_share_of_elements(double call_block) const noexcept
        ANIRA_NONBLOCKING;

    /**
     * @brief How far a position may lie from what a floored count of a stream shows, in anchor
     * elements
     *
     * A stream of @p elements elements per @p anchor_elements anchor elements (@f$r@f$ per anchor
     * element, @f$p = 1/r@f$) counts a position @f$P@f$ on the lattice @f$q@f$ as the floor of
     * @f$P r@f$; @f$P r@f$ is a multiple of @f$q r@f$, so it lies up to @f$1 - 1/d@f$ beyond its
     * floor, @f$d@f$ the denominator of @f$q r@f$, and the position up to @f$p (1 - 1/d)@f$ beyond
     * @f$p@f$ times the count: 0 where @f$q r@f$ is whole (@f$d = 1@f$). One element of the stream,
     * @f$p@f$, where the product overflows or there is no lattice. Of the reference stream itself
     * (@f$r = 1@f$): the fraction of an element a position on a fractional grid may hold.
     */
    double floor_shortfall(int64_t elements,
                           int64_t anchor_elements) const noexcept ANIRA_NONBLOCKING;

    /// A whole count of the reference stream itself as the positions it allows: within the
    /// fraction of an element a position on the grid may hold either way (floor_shortfall(1, 1),
    /// fixed with the facts), one figure on a grid of whole elements.
    ElementRange reference_range(double count) const noexcept {
        return ElementRange::around(count, m_reference_shortfall);
    }

    /// The figures of the rule (what prepare derived).
    const Facts& facts() const noexcept { return m_facts; }

private:
    /// The rule at the gap @f$g@f$ (seconds; after_call() at @f$g = \Lambda^+ - A@f$).
    double after_gap(double gap, double block) const noexcept ANIRA_NONBLOCKING;

    /// The call's block: at least @f$M@f$, at most @f$X@f$.
    double block_of(double call_block) const noexcept ANIRA_NONBLOCKING;

    Facts m_facts;
    double m_reference_shortfall = 0.0;  ///< floor_shortfall(1, 1), fixed with m_facts
};

}  // namespace anira

#endif  // ANIRA_CHUNKDEADLINE_H
