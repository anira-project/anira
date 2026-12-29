#ifndef ANIRA_SCHEDULER_WARMUP_H
#define ANIRA_SCHEDULER_WARMUP_H
/*
 * The warm-up pass's estimator: when one plan's pass stops and the figure it gives. A prepare
 * whose contract warms up (anira_warmup_mode, anira_contract_hard_set_warmup) runs every plan
 * through the session on the inference threads (Core::warm_up_plan); each inference's time is
 * the job's on its thread (SessionElement::ThreadSafeStruct::m_inference_ns), never below one
 * step of the clock that took it. The warm-up pass also measures the inference time; a measured
 * budget is the maximum of its last four inferences; under an explicit budget the timings are
 * only reported.
 *
 * - UNTIL_STABLE stops at the first inference i >= 4 whose last four times all lie within
 *   max(20 % of their median, one clock step) of that median (STABLE), or at i = 32 without that
 *   (CAPPED).
 * - FIXED n runs n inferences (FIXED); the figure of n < 4 is the maximum of all n, the cold
 *   start included.
 * - The figure is the maximum of the last min(4, i) times, unrounded, with no margin; their
 *   median is reported beside it.
 * - The processor's own call of each inference hook is timed inside its inference
 *   (InferenceTimes): the figure carries, per hook, the maximum over the same last min(4, i)
 *   inferences, as the clock gave it. The stop reads the whole times alone.
 *
 * Why the window and not the pass's maximum: the first inferences carry the cold start
 * (allocations, a runtime's profiling, caches), which a maximum over the pass would turn into
 * latency. Why the clock-step floor: a model of a few microseconds on a clock of 5 us (a browser's
 * coarsened timer) gives times like 5, 10, 10, 15 us, which a pure 20 % rule never accepts.
 */
#include <anira/abi/enums.h>

#include <array>
#include <chrono>
#include <cstdint>

namespace anira {

/// The times of one inference of a pass, in ns of steady_clock, each taken on the inference
/// thread that ran the job: the whole job (SessionElement::ThreadSafeStruct::m_inference_ns)
/// and, inside it, the processor's own call of each inference hook (m_before_inference_ns,
/// m_after_inference_ns of the same struct; 0 for a hook the processor does not fill).
struct InferenceTimes {
    int64_t m_inference_ns = 0;
    int64_t m_before_inference_ns = 0;
    int64_t m_after_inference_ns = 0;
};

/// One window length a plan's warm-up measured (D34): the anchor's window there and the figure
/// of the pass at it.
struct MeasuredPoint {
    int64_t m_window = 0;  ///< the anchor's window, in anchor elements; 0: no such point
    double m_ms = 0.0;     ///< the pass's figure there (its WarmupFigure::m_measured_ms), in ms
};

/// The window lengths a plan's warm-up measured (D34), what anira_plan_info's six tail fields
/// report. Where the calls of the session vary in length (capi::CallAnchorHops::varies): the
/// smallest legal window (m_low), the largest a call runs (m_high) and the legal window nearest
/// their middle (m_mid; none where no legal window lies between the two). A session whose calls
/// run one window: that window as both m_low and m_high, no middle. Nothing without a pass.
struct MeasuredPoints {
    MeasuredPoint m_low;
    MeasuredPoint m_mid;
    MeasuredPoint m_high;
};

/// What one plan's warm-up measured: one pass, or where the calls vary in length one pass per
/// window length of m_points (Core::warm_up_plan), the times of the pass at the largest window.
struct WarmupFigure {
    /// The inferences the pass ran; every pass's together where it ran several.
    uint32_t m_iterations = 0;
    /// How it ended: ANIRA_WARMUP_OUTCOME_FIXED, _STABLE or _CAPPED (a pass never ends NONE or
    /// REUSED, which are the plan row's words for no pass at all); of several passes CAPPED where
    /// one of them did not settle.
    anira_warmup_outcome m_outcome = ANIRA_WARMUP_OUTCOME_FIXED;
    double m_measured_ms = 0.0;  ///< the maximum of the last min(4, m_iterations) times, in ms
    double m_median_ms = 0.0;    ///< their median, in ms
    double m_fastest_ms = 0.0;   ///< their minimum, in ms (what a CAPPED pass's record spans)
    /// The processor's inference hooks inside those times, each on its own: the maximum of the
    /// hook's time over the same last min(4, m_iterations) inferences, in ms, not raised to the
    /// clock step (0: the processor does not fill the hook, or the hook is faster than one step).
    /// The three maxima may come from different inferences: m_measured_ms is at least each of
    /// the two, and not always their sum.
    double m_before_inference_ms = 0.0;
    double m_after_inference_ms = 0.0;
    /// The window lengths measured (D34): set by Core::warm_up_plan, never by the estimator,
    /// whose figure is one pass's at one length.
    MeasuredPoints m_points;
};

/// A model's figure: what a warm-up measured for one key of the core's figure index
/// (FigureKey), kept while the core lives.
struct ModelFigure {
    WarmupFigure m_figure;                                 ///< the passes' figure and outcome
    anira_warmup_mode m_mode = ANIRA_WARMUP_UNTIL_STABLE;  ///< the warm-up that measured it
    /// FIXED's count of that warm-up, the inferences each of its passes ran (a figure of several
    /// passes ran more in all); not read for UNTIL_STABLE.
    uint32_t m_fixed_iterations = 0;
    std::chrono::steady_clock::time_point m_when;  ///< when (for the log)
};

/**
 * @brief One plan's warm-up pass: when it stops, and the figure it gives
 *
 * Fed the times of one inference at a time, in the order the pass ran them; the contract's
 * warm-up decides the stop from the whole times (the file comment), and the hooks' times ride
 * along into the figure. Plain arithmetic: no clock is read here.
 */
class WarmupEstimator {
public:
    static constexpr uint32_t k_window = 4;  ///< the times the criterion and the figure look at
    static constexpr uint32_t k_cap = 32;    ///< UNTIL_STABLE's last inference
    static constexpr double k_spread = 0.2;  ///< the share of the median the window may stray

    /**
     * @brief The estimator of one pass
     *
     * @param mode The contract's warm-up: ANIRA_WARMUP_UNTIL_STABLE or ANIRA_WARMUP_FIXED (a pass
     * runs for no other)
     * @param iterations FIXED's count (not read for UNTIL_STABLE); 0 is a pass that is done
     * before its first inference
     * @param clock_step_ns The clock's step (clock_step_ns()): the floor of every time and of
     * the criterion's spread
     */
    WarmupEstimator(anira_warmup_mode mode, uint32_t iterations, int64_t clock_step_ns) noexcept;

    /**
     * @brief Adds the times of the pass's next inference
     *
     * @param inference The inference's times on its thread, in ns: the whole (raised to the
     * clock step), which alone decides the stop, and the two inference hooks' (kept as taken)
     * @return true when the pass stops with it; nothing may be added after
     */
    bool add(const InferenceTimes& inference) noexcept;

    /// Whether the pass stopped (also true before the first inference of a FIXED 0 pass).
    bool done() const noexcept { return m_done; }

    /// The pass's figure so far: final once done() is true; all zeros before the first time.
    WarmupFigure figure() const noexcept;

private:
    /// The last min(k_window, m_count) times, oldest first, in `window`; returns their count.
    uint32_t window(std::array<int64_t, k_window>& window) const noexcept;

    anira_warmup_mode m_mode;
    uint32_t m_iterations;
    int64_t m_clock_step_ns;
    std::array<int64_t, k_window> m_last{};  ///< a ring of the last k_window times
    /// The two inference hooks' times of the same inferences, at the same positions of two more
    /// rings; a position no inference has written yet holds 0.
    std::array<int64_t, k_window> m_last_before{};
    std::array<int64_t, k_window> m_last_after{};
    uint32_t m_count = 0;
    bool m_done;
    anira_warmup_outcome m_outcome;
};

/**
 * @brief The step of std::chrono::steady_clock, in ns, as this process sees it
 *
 * The smallest positive difference of successive readings over several steps, measured once per
 * process at the first call (thread-safe): the clock's resolution together with the cost of one
 * reading, natively tens of nanoseconds; in a browser its coarsening (microseconds). Never below
 * 1 ns.
 */
int64_t clock_step_ns();

}  // namespace anira

#endif  // ANIRA_SCHEDULER_WARMUP_H
