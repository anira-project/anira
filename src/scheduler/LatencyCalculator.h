#ifndef ANIRA_LATENCYCALCULATOR_H
#define ANIRA_LATENCYCALCULATOR_H

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

namespace anira {

class TimeEstimate;

namespace capi {
/// What the validator derives for a model config and the Hard half of a contract
/// (src/capi/validate.h and src/capi/handles.h, private): the constructor reads both by
/// reference, and no public header includes their definitions.
struct Derived;
struct HardContract;
struct CallAnchorHops;
}  // namespace capi

/**
 * @brief Latency, inference-slot count and ring-buffer sizing of a session, in closed form
 *
 * Everything a SessionElement needs to size itself for a Hard contract is a function of
 * six numbers, all read from what the validator derived for the model config
 * (capi::Derived), the contract's Hard half (capi::HardContract), the session's instance
 * count and its pickup margin:
 *
 * - @f$\rho = B / R@f$, the host block measured in hops: @f$B@f$ is the host buffer size
 *   in samples of the reference stream (the contract's host_block_max) and @f$R@f$ that
 *   stream's samples per inference (the hop of the model config's anchor, which the
 *   validator resolves). @f$\rho@f$ is stored as a reduced fraction
 *   @f$p / q@f$ (see rationalize()).
 * - @f$\kappa = T \cdot f_s / (1000 \cdot R)@f$, the inference time @f$T@f$ (ms: the
 *   contract's explicit budget, or what a warm-up pass measured under a MEASURED one)
 *   measured in hop periods (@f$f_s@f$ is the contract's host_rate, in samples of the reference
 *   stream per second).
 * - @f$\kappa_\mu@f$, the pickup @f$\mu@f$ (ms: the session's pickup margin, the longest an idle
 *   inference thread takes to pick a chunk up; 0 for a session whose inferences no inference
 *   thread runs) in hop periods, by the same formula.
 * - @f$\beta@f$, the contract's driver ratio as the prepare resolved it: the driver thread
 *   waits @f$\beta@f$ host block periods for results inside every callback.
 * - @f$n@f$, the session's instance count (the model config's max_instances, resolved
 *   against the thread pool by Core::create_session).
 * - The blocks the contract allows (block_grid()): host_block_max alone for a fixed contract,
 *   else the two ends of the range and every multiple of its quantum between them.
 *
 * The model is the scheduler's actual worst case: every inference takes exactly
 * @f$T@f$, at most @f$n@f$ run at once in submission order, an inference is submitted by
 * the host callback that completes its hop, an inference that finds a processor idle starts
 * @f$\mu@f$ after its submission (the idle thread's pickup) and one that waits for a busy
 * processor starts when that one is done, results are collected once per callback
 * (after the blocking wait), and the host pushes and pops a sample only once a whole
 * one has accumulated in its block (the documented fractional-block convention, so that
 * per-stream block sizes may be fractional).
 *
 * @par Buffer adaptation (Rath & Geier, LAC 2026)
 * Repackaging a stream from constant host blocks of @f$b@f$ samples into blocks of
 * @f$P@f$ samples needs a delay of exactly @f$\Delta = P - \gcd(b, P)@f$ samples
 * (their corollary 3.8, replacing the PortAudio-style LCM loop). In hop units this is
 * @f$1 - 1/q@f$ for every stream at once, because @f$\gcd(\rho P, P) = P / q@f$
 * whenever @f$\rho P@f$ is an integer. When the host block may vary
 * (the contract's host_block_min below its host_block_max) or is fractional on a stream, the worst
 * case is
 * @f$P - 1@f$ samples (their section 5).
 *
 * @par Inference queue
 * Let @f$\tau = \kappa / \rho@f$ be the inference time in host blocks, @f$\tau_\mu =
 * \kappa_\mu / \rho@f$ the pickup in host blocks and
 * @f$d_m = \max(0, \lceil (m + 1)\tau + \tau_\mu - \beta \rceil)@f$ the number of callbacks after
 * which the @f$(m+1)@f$-th batch of @f$n@f$ inferences submitted together is collected.
 * The receive ring never runs dry iff its zero priming @f$L@f$ (in hops) satisfies
 * @f$L \ge (k+1)\rho - C(k)@f$ for every callback @f$k@f$, where @f$C(k)@f$ counts the
 * inferences collected by callback @f$k@f$. With FIFO departures
 * @f$F_j = \max(a_j + \tau_\mu, F_{j-n}) + \tau@f$ and submissions
 * @f$a_j = \lceil (j+1)/\rho \rceil - 1@f$ (by induction the schedule without the pickup shifted
 * by @f$\tau_\mu@f$: the pickup is counted once, not once per batch, and costs no throughput)
 * this gives @f$C(k) = \min_m [\lfloor \rho (k + 1 - d_m) \rfloor + m n]@f$, hence
 * @f[
 *   \Lambda = \max_k [(k+1)\rho - C(k)] = \frac{q-1}{q} + \max_{m \ge 0} [\rho\, d_m - m n],
 * @f]
 * the first term being the buffer adaptation above. The maximum over @f$m@f$ exists iff
 * @f$\kappa < n@f$ (the pool keeps up with the stream); only
 * @f$m < \rho / (n - \kappa)@f$ can contribute, so the search is finite. The latency of
 * output tensor @f$i@f$ in its own samples is @f$P_i \Lambda@f$ (see
 * get_output_latencies()), rounded down because the host pops whole samples only. Several
 * streamed outputs are then raised to the least delay they share in whole samples, a multiple
 * of @f$1/\gcd_i P_i@f$ hops (sync_latencies()), so that they stay coherent.
 *
 * @par Inference slots
 * By the same recursion the number of inferences submitted but not yet collected right
 * after the submissions of a callback is at most
 * @f[
 *   S = \max_{m \ge 0} \left[ \lceil (d_m + 1)\rho \rceil - m n \right],
 * @f]
 * the steady-state slot count (get_num_structs()); the session allocates twice as many
 * ThreadSafeStructs so that a wait-free reset, which strands the in-flight inferences
 * in their slots until the workers finish, never starves the fresh schedule.
 *
 * @par One grid of blocks
 * With the contract's host_block_min below its host_block_max the host may pass any block of the
 * range's grid (block_grid()): the two ends as they are and every multiple of the quantum
 * @f$s@f$ between them, the declared host_block_quantum or, without one, one anchor element, or
 * host_block_min where that is smaller. In units of @f$1/G@f$ hops, @f$G@f$ the least common
 * denominator of the blocks in hops, a block of @f$j@f$ units is @f$\rho' = j / G@f$ hops, with
 * @f$\tau' = \kappa / \rho'@f$ and @f$\tau'_\mu = \kappa_\mu / \rho'@f$. The worst case over the
 * grid uses the flexible-host adaptation @f$(G - 1)/G@f$ (sums of the blocks reach every position
 * @f$1/G@f$ apart within a hop: the greatest common divisor of @f$G@f$ and the blocks is 1) and
 * the maximum of @f$\rho' d_m(\rho') - m n@f$ and of the slot count over the blocks. On every
 * interval of the multiples where @f$\lceil (m+1)\tau' + \tau'_\mu - \beta \rceil@f$ is a constant
 * @f$c@f$ both are increasing in @f$j@f$, so the maximum is attained at the last multiple of the
 * interval, below @f$((m+1)\kappa + \kappa_\mu) G / (c - 1 + \beta)@f$, and the remaining intervals
 * are bounded by @f$((m+1)\kappa + \kappa_\mu)\, c / (c - 1 + \beta)@f$ (grid_worst_case()); the
 * two ends count as the blocks they are. Every figure of the class counts exactly these blocks:
 * the worker's latency and slots here, the inline load (inline_load_factor()) and hybrid
 * execution's share and delay (hybrid_driver_share(), hybrid_delay()).
 *
 * @par Sequences of blocks (#228)
 * Over a range the host may also pass its blocks in any order, and a burst host calls the blocks of
 * one device period (at most host_block_max in all) at the period's start, each when the one
 * before returned; a paced host, each call one block's period after the one before, is the burst
 * host with one block per period. Measured in units of @f$1/U@f$ hops (@f$U = G@f$, or
 * @f$\mathrm{lcm}(G, R)@f$ where the calls vary in length), a window is formed by a call that
 * starts at most when its first element arrived plus the @f$W = U - 1@f$ before it that may wait
 * (@f$W = 0@f$ where nothing ever waits, nothing_waits(): every block of the grid is consumed
 * exactly by its call's windows, so each window is formed by the call that brings its first
 * element), and needed first by a call that starts no earlier than its own device period: from
 * @f$X@f$ blocks back, waiting @f$\beta b@f$ of its own block. When every call's windows, run from
 * an idle pool, end inside the call's own wait at every block of the grid (the share
 * largest_windows_share() or hybrid's driver share forms, at most @f$\beta@f$), every call collects
 * what it formed, for it waits for that (calls_collect_what_they_form()), and the chunking's
 * latency and slots hold every sequence. Otherwise the latency is at
 * least @f$W + X@f$ where a later call of the window's own period may need it, and
 * @f[
 *   \Lambda U = W - 1 + \Omega + Q, \qquad \Omega = X - \beta M \;(2M \le X),\; (1 - \beta) X
 *   \;\text{else},
 * @f]
 * where @f$Q@f$ is the first queue of windows ahead of the needed one whose end passes the smallest
 * block's wait @f$\beta M@f$: the needed window's own time (the estimate's peak over the windows a
 * call runs, D34) and the pickup @f$\mu@f$ once, then each window ahead adding its time over
 * @f$n@f$ less the stream's time of its elements (for one window per hop the lane of @f$n@f$ it
 * falls to: @f$(m + 1)\kappa U - m n U@f$). Every later queue adds less while the pool keeps up, so
 * the first decides, and none counts where it ends within one period of the needed window's start
 * (@f$Q \le \beta M - X + 1@f$). The slots then cover every window formed after the first not yet
 * done at the last collection: at most @f$(2X + \delta + U - 1)/U@f$ windows, @f$\delta@f$ the
 * longest a window takes from its submission to its end (size_for_block_sequences()). A fixed
 * contract's one block is its only sequence.
 *
 * All of this is computed once, in the constructor; the getters are trivial. The class
 * is public so that the formulas can be unit-tested against a brute-force simulation.
 */
class LatencyCalculator {
public:
    /**
     * @brief A non-negative rational number
     */
    struct Rational {
        int64_t m_numerator = 0;    ///< Numerator
        int64_t m_denominator = 1;  ///< Denominator, always > 0
    };

    /**
     * @brief The blocks of a host block range under its quantum, in exact integers
     *
     * In units of @f$1/G@f$ hops of the reference stream: the smallest block @f$M@f$ and the
     * largest @f$X@f$, each the block it is, and every multiple @f$kS@f$ of the quantum strictly
     * between them (the multiples rule). @f$G@f$ is the least common denominator of the blocks
     * present: the greatest common divisor of @f$G@f$ and every block is 1, so sums of the
     * blocks reach every position @f$1/G@f$ apart within a hop. Where one multiple or none lies
     * between the ends, @f$S@f$ is that multiple or @f$X@f$, the same blocks.
     */
    struct BlockGrid {
        int64_t m_first = 1;    ///< The smallest block, host_block_min, @f$M@f$
        int64_t m_quantum = 1;  ///< The quantum, host_block_quantum, @f$S@f$
        int64_t m_last = 1;     ///< The largest block, host_block_max, @f$X@f$
        int64_t m_hop = 1;      ///< Units per hop, @f$G@f$

        /// The smallest multiple of the quantum above the smallest block,
        /// @f$(\lfloor M/S \rfloor + 1) S@f$.
        int64_t first_multiple() const noexcept { return (m_first / m_quantum + 1) * m_quantum; }
        /// The largest multiple of the quantum below the largest block,
        /// @f$\lfloor (X - 1)/S \rfloor S@f$.
        int64_t last_multiple() const noexcept { return (m_last - 1) / m_quantum * m_quantum; }
        /// Whether a multiple of the quantum lies strictly between the two ends.
        bool has_multiples() const noexcept { return first_multiple() <= last_multiple(); }
        /// The greatest common divisor of the blocks: every sum of them, so every position of a
        /// stream of these blocks, is a multiple of it (ChunkDeadline's lattice).
        int64_t lattice() const noexcept {
            int64_t divisor = std::gcd(m_first, m_last);
            if (has_multiples()) {
                divisor = std::gcd(divisor, first_multiple());
                if (first_multiple() < last_multiple()) { divisor = std::gcd(divisor, m_quantum); }
            }
            return divisor;
        }
    };

    /**
     * @brief Computes every quantity for one Hard contract at a resolved inference time and
     * pickup
     *
     * The host blocks are the contract's own, in double precision: a fractional host_block_max
     * reaches rationalize() as the host stated it. The inference time @p budget_ms is what a
     * session is sized for (HardStream::m_budget_ms), the measured figure of a warm-up pass
     * under a MEASURED budget, which the contract does not hold. The pickup @p pickup_ms is the
     * session's margin (HardStream::m_pickup_margin_ms), a delay of every job's start that the
     * latency counts once (@f$\tau_\mu@f$ in @f$d_m@f$), not part of @f$T@f$: it moves no
     * feasibility and no worker verdict (a hybrid verdict counts it in the driver thread's share,
     * hybrid_driver_share()). Both are explicit: no caller sizes without the margin unawares.
     *
     * @param derived What the validator derived for the model config: the hop and channel
     * count of every tensor, its extents (the history an input peeks at), the anchor
     * @param hard The contract's Hard half: host_block_max and host_rate (samples of the anchor's
     * stream), host_block_min and host_block_quantum (below host_block_max: the range's grid,
     * block_grid()) and the resolved driver ratio; its budget is not read
     * @param num_instances The session's instance count, @f$n@f$ (at least 1 is used)
     * @param budget_ms The inference time @f$T@f$ in ms
     * @param pickup_ms The pickup @f$\mu@f$ in ms, 0 for none (an inline session)
     * @throws std::invalid_argument if the anchor has no stream, if host_block_max or host_rate
     * is not positive or a block too small to represent, or if the blocks share no grid
     * block_grid() can represent
     */
    LatencyCalculator(const capi::Derived& derived,
                      const capi::HardContract& hard,
                      uint32_t num_instances,
                      double budget_ms,
                      double pickup_ms);

    /**
     * @brief The same at each window's own inference time: what a session whose calls vary in
     * length (D22) is sized for
     *
     * @p times is the session's estimate of an inference at each window in ms (D34: under a
     * MEASURED budget the covering estimate of its plans, TimeEstimate::covering; one figure for
     * every window otherwise, which the other constructor takes). Where the calls run one window
     * its value there is @f$T@f$; where they vary every figure reads each window's estimate: a band
     * of blocks the peak over the windows its calls hold, a block sequence the windows' own times.
     *
     * @param times The inference time at each window in ms
     * @see LatencyCalculator(const capi::Derived&, const capi::HardContract&, uint32_t, double,
     * double) for the other parameters and the exceptions
     */
    LatencyCalculator(const capi::Derived& derived,
                      const capi::HardContract& hard,
                      uint32_t num_instances,
                      const TimeEstimate& times,
                      double pickup_ms);

    /**
     * @brief The worst-case latency in hops, @f$\Lambda@f$ (fixed host block)
     *
     * @return Latency in hops, as a floating-point number
     */
    double get_latency_hops() const;

    /**
     * @brief The worst-case latency in hops over every block of the contract's grid, each held
     * from call to call
     *
     * Equal to get_latency_hops() for a fixed contract, whose grid is its one block, and where the
     * calls vary in length, whose bound covers every block of the grid already.
     *
     * @return Latency in hops, as a floating-point number
     */
    double get_latency_hops_over_grid() const;

    /**
     * @brief The worst-case latency in hops over every sequence of the grid's blocks under a burst
     * host, which bounds a paced one (#228): the latency the session reports
     *
     * At least get_latency_hops_over_grid() (a block held from call to call is one sequence);
     * equal to it for a fixed contract and wherever every call's windows end inside its own wait.
     *
     * @return Latency in hops, as a floating-point number
     */
    double get_latency_hops_over_sequences() const;

    /**
     * @brief Per-output float latency in samples of that output
     *
     * @f$P_i \Lambda@f$ for every streamable output tensor @f$i@f$, 0 for a non-streamable
     * one, over every sequence of the blocks of the contract's grid
     * (get_latency_hops_over_sequences()). Index-aligned with the output tensor list.
     *
     * @return Latency values in samples, one per output tensor
     */
    std::vector<float> get_output_latencies() const;

    /**
     * @brief Per-output integer latency, synchronized across outputs
     *
     * @f$\lfloor P_i \Lambda \rfloor@f$ per streamable output; with more than one streamed
     * output the latencies are then raised to the least common delay on the grid of
     * @f$1/g@f$ hops, @f$g@f$ the gcd of their hops (see sync_latencies()). Over a range, the
     * largest block, the range's grid and the sequences of its blocks are each synchronized and the
     * largest is taken per output, which stays coherent. Non-streamable outputs
     * (Static values, the output half of a State pair) report 0 and never trigger that
     * rounding. This is what SessionElement primes its receive rings with, before the internal
     * model latency and any custom latency are applied.
     *
     * @return Latency values in samples, one per output tensor
     */
    std::vector<unsigned int> get_synced_output_latencies() const;

    /**
     * @brief The steady-state number of inference slots, @f$S@f$
     *
     * The maximum number of inferences submitted but not yet collected at any callback, over
     * every sequence of the contract's blocks (get_latency_hops_over_sequences()).
     * SessionElement allocates twice this many ThreadSafeStructs: a wait-free reset
     * leaves the in-flight inferences in their slots until the workers finish, while
     * the fresh schedule needs @f$S@f$ slots of its own.
     *
     * @return Maximum number of inferences in flight at any callback, @f$S@f$
     */
    size_t get_num_structs() const;

    /**
     * @brief The slots of every block of the grid held from call to call: the closed forms'
     * figure, which get_num_structs() raises to the sequences' where they need more, and a fixed
     * contract's to the windows a call returning early can leave (size_for_early_returns())
     *
     * @return The slots over the grid's constant blocks
     */
    size_t get_num_structs_over_grid() const;

    /**
     * @brief Send ring sizes per input tensor
     *
     * One host block plus the largest leftover the adaptation can leave in the ring
     * (@f$P - \gcd(\lceil b \rceil, P)@f$ for a constant integer block, @f$P - 1@f$ for a
     * fractional or variable one) plus the history a receptive-field model peeks at.
     * 0 for a non-streamable input.
     *
     * @return Ring sizes in samples, one per input tensor
     */
    std::vector<size_t> get_send_buffer_sizes() const;

    /**
     * @brief Whether the inference pool can keep up with the stream
     *
     * False when @f$\kappa \ge n@f$: every hop of audio brings @f$\kappa@f$ hop periods
     * of inference work for @f$n@f$ processors, so the queue grows without bound and no
     * finite latency covers it. The other getters then describe one host block processed
     * by an idle pool, the best that can be said.
     *
     * @return True if the configuration is feasible
     */
    bool is_feasible() const;

    /**
     * @brief Whether nothing ever waits between two calls, where the calls vary in length (D22's
     * plugin case)
     *
     * True where every block of the contract's grid brings whole anchor elements and, from nothing
     * waiting, the windows a call forms of them consume them exactly: by induction no call of any
     * sequence of the grid's blocks leaves an element waiting, each window is formed by the call
     * that brings its first element, and the latency counts no adaptation (an inline session then
     * reports 0). False for a grid of more than 2^20 blocks, which is not walked, and where the
     * calls do not vary in length (a fixed window, or a flexible one whose calls hold one legal
     * window), whose adaptation is the closed forms' (0 where every block is a whole number of
     * hops).
     *
     * @return True if no call of the session's grid leaves an element waiting
     */
    bool nothing_waits() const noexcept { return m_nothing_waits; }

    /**
     * @brief Whether the figures count on every call collecting the windows it formed before it
     * returns
     *
     * True over a range where every call's windows, run from an idle pool, end inside the call's
     * own wait at every block of the grid: the sequences then add nothing to the grid's latency and
     * slots, because each call collects what it formed and the next call finds the pool idle. That
     * holds only where a call waits for them: a call of such a session waits until the windows it
     * formed are collected, at most to its deadline, even where its block is deliverable sooner
     * (InferenceManager::wait_for_block). A call that waited only for its block would leave the
     * rest in flight: the next call of a burst host's period could need them within its own,
     * shorter wait (a miss at the reported latency), and more windows than the slots could be in
     * flight. A pop waits for what the push before it formed; a call that requests no Streamed
     * output still never waits in the ordinary entries (later calls collect its windows). False for
     * a fixed contract and wherever the sequences' bound sizes the range
     * (size_for_block_sequences()), whose calls wait for their block alone.
     *
     * @return True if a call of the session waits until the windows it formed are collected
     */
    bool calls_collect_what_they_form() const noexcept { return m_calls_collect_what_they_form; }

    /**
     * @brief An inference time in hop periods of the reference stream, @f$\kappa = T \cdot f_s /
     * (1000 \cdot R)@f$
     *
     * The one formula of @f$\kappa@f$: what the constructor sizes for, and the real-time factor of
     * a plan row (anira_plan_info.rt_factor), its inference time over the anchor's hop period. A
     * configuration keeps up while it stays below the instance count @f$n@f$ (is_feasible()).
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host_rate)
     * @param time_ms The inference time @f$T@f$ in ms
     * @return @f$\kappa@f$; 0 for an anchor without a stream
     */
    static double hop_periods(const capi::Derived& derived,
                              const capi::HardContract& hard,
                              double time_ms) noexcept;

    /**
     * @brief The budget a MEASURED prepare sizes the session for before its warm-up pass, in ms
     *
     * One clock step (clock_step_ns()), the smallest figure a pass can measure; or, when the
     * clock steps finer, twice the largest inference time the sizing treats as an instant one
     * (the batch delay's ceiling tolerance, 1e-6 host blocks of host_block_max: every time at
     * or below it sizes the session as no inference time does). Every time a pass measures lies
     * above that tolerance, so this budget sizes the session as every figure below the first
     * struct edge does, and the sizing after the pass usually keeps the entry count.
     *
     * @param hard The contract's Hard half (its host_block_max and host_rate)
     * @return The budget in ms, at least one clock step
     */
    static double pass_sizing_ms(const capi::HardContract& hard);

    /**
     * @brief The blocks the contract allows, the one source of blocks of every figure
     *
     * host_block_min, the quantum and host_block_max over the reference stream's hop @f$R@f$,
     * each the rational rationalize() recovers from it in hops: the two ends and every multiple of
     * the quantum between them (BlockGrid), on the least common denominator @f$G@f$ of those
     * blocks. The quantum is host_block_quantum where it is declared below host_block_max; one at
     * or above it has no multiple between the ends, and the largest block stands for it, whatever
     * its size. Without one it is one anchor element, or host_block_min where that is smaller
     * (blocks of 1/2048 to 512/2048: the quantum 1/2048, default_quantum_is_host_block_min()),
     * so the blocks are counted from host_block_min on every path. A fixed contract
     * (host_block_min equal to host_block_max, or unset), and two ends a relative 1e-6 apart, are
     * one block, the largest (@f$M = S = X@f$), whatever the quantum.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and quantum)
     * @return The grid
     * @throws std::invalid_argument for an anchor without a stream or a host_block_max that is not
     * positive (no blocks to count: the callers check both first), when the denominators of the
     * ends and the quantum (declared below host_block_max, or the default) would need more than
     * @f$2^{31}@f$ units per hop, when the largest block would take more than @f$2^{48}@f$ units,
     * or when a figure is too small to represent (the validator refuses such a contract at
     * prepare)
     */
    static BlockGrid block_grid(const capi::Derived& derived, const capi::HardContract& hard);

    /// The largest host_block_max the calculation takes, in anchor elements, 2^48: every block in
    /// hops then lies far inside the integers rationalize() forms (its cast is defined only below
    /// 2^63). The validator refuses a larger one before anything rationalises it
    /// (ANIRA_ERROR_CONFIG at prepare); 2^48 samples at 48 kHz are about 186 years.
    static constexpr double k_max_host_block = 0x1p48;

    /**
     * @brief Whether a range's default quantum is its smallest block: no host_block_quantum
     * declared and a host_block_min above 0 and below one anchor element (a declared quantum equal
     * to host_block_min answers false: it is no default), what block_grid() takes then
     *
     * What prepare's Warning reads (a host with blocks finer than host_block_min must declare its
     * quantum); a fixed contract, whose one block has no steps, answers it too, so the caller
     * checks the grid.
     *
     * @param hard The contract's Hard half (its host_block_min and quantum)
     * @return True when the default quantum is host_block_min
     */
    static bool default_quantum_is_host_block_min(const capi::HardContract& hard) noexcept;

    /**
     * @brief The inline load of an inference time of one hop period: the largest share of a host
     * block's period the inferences that block completes take, @f$\lambda / \kappa@f$
     *
     * Under inline execution the call that completes a hop runs its inference in its own
     * callback. A call of a block of @f$b@f$ samples of the reference stream (hop @f$R@f$)
     * carries at most @f$\lceil b \rceil@f$ of them and completes at most
     * @f$\lceil b/R \rceil@f$ hops (a leftover holds at most @f$R - 1@f$ samples), inside its
     * own period @f$b / f_s@f$; every inference the block completes is counted, over every block
     * the contract allows. So the inline load of a plan is its real-time factor times
     * @f$\max_b R \lceil b/R \rceil / b@f$ over the contract's grid (block_grid(),
     * inline_load_factor(const BlockGrid&)), the blocks the worker's latency counts: a fixed
     * contract's one block, or a range's two ends and the multiples of its quantum between them.
     * A fixed block and the two ends of a range count as the blocks they are, a fractional one
     * included (@f$\lceil \rho \rceil / \rho@f$, @f$\rho@f$ the block in hops as rationalize()
     * recovers it). Where the calls vary in length (D22) a call runs its windows instead, each
     * counted here as one inference of one hop period: the most windows a call of a block forms
     * over its elements and the fewer than @f$R@f$ that may wait, @f$\max_b r(b) R / b@f$, below 1
     * where a call's one window spans several hops of @f$R@f$. A plan's inline load, each window at
     * its own length's estimate, is worst_inline_block()'s with the plan's TimeEstimate.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and quantum)
     * @return The factor, at least 1 where the calls run one anchor hop; 1 for an anchor without a
     * stream
     */
    static double inline_load_factor(const capi::Derived& derived, const capi::HardContract& hard);

    /**
     * @brief inline_load_factor() over the blocks of a grid: @f$\max_b G \lceil b/G \rceil / b@f$
     * over the two ends and the multiples of @p grid
     *
     * On each stretch of blocks that complete the same number of hops the share falls as the
     * block grows, so only the first block of a stretch can be the maximum: the smallest block,
     * the largest, and the first multiple past each hop edge. That first multiple lies at least
     * @f$r@f$ past its edge, @f$r@f$ the smallest positive distance the multiples keep from a
     * multiple of @f$G@f$ (@f$\gcd(S, G)@f$), so every stretch after the @f$c@f$-th has a share of
     * at most @f$(c + 1) G / (c G + r)@f$; the walk over the stretches stops once the maximum
     * found reaches that bound, which is no later than one period of the distances: about
     * @f$\min(S, E) / \gcd(S, E)@f$ visited stretches, never more than the range has (@f$E = G@f$
     * here, @f$E = kG@f$ for hybrid's figures). Every share is a quotient of exact integers. One
     * walk serves every range: the multiples of a quantum of one unit (@f$S = 1@f$, which stops at
     * its first block), and hybrid's figures over stretches of @f$k@f$ hops, each stretch an
     * inference time and every block one pickup more, which keeps both arguments
     * (hybrid_driver_share(), hybrid_delay()).
     *
     * @param grid The blocks (block_grid())
     * @return The factor, at least 1
     */
    static double inline_load_factor(const BlockGrid& grid);

    /**
     * @brief The block whose call's inferences take the largest share of its period, and that
     * share
     */
    struct InlineBlock {
        /// The share: the inline load of the estimate given, inline_load_factor() at one hop
        /// period per inference
        double m_load = 1.0;
        double m_block = 0.0;  ///< the block, in samples of the reference stream (the anchor)
        /// The inferences a call of it runs at most: the hops it completes, or where the calls
        /// vary in length (D22) the windows of the call whose estimated times take the share
        int64_t m_inferences = 0;
    };

    /**
     * @brief A plan's inline load with the block that has it (InlineBlock), what a refusal names:
     * the largest share of a host block's period the inferences of its call take, over every block
     * of the contract's grid, each inference at its window's estimate
     *
     * Where the calls run one anchor hop, the estimate's one figure in hop periods times
     * inline_load_factor(). Where the calls vary in length (D22, D34), a call of a block of
     * @f$b@f$ samples runs the largest legal windows over its elements and the fewer than the
     * smallest anchor hop that may wait, at most @f$h = R - 1 + \lceil b \rceil@f$ anchor
     * elements: the share is the largest sum of @p times over the windows the calls form from at
     * most @f$h@f$ elements (capi::CallAnchorHops::next_hop one after the other), over the block's
     * period. That sum is exact where the step between two legal windows is at most the smallest,
     * and else bounds a call's short windows of a remainder below the step by their most; between
     * two legal windows the estimate's peak bounds the windows of one length. The blocks are
     * walked in the bands of hybrid's share, each bounded by its largest block's elements over its
     * smallest block's period.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks, quantum and host rate)
     * @param times The plan's estimate of an inference at each window, in ms (TimeEstimate: the
     * measured points, or one figure for every window)
     * @return The load, the block and its inferences; the estimate's peak in hop periods and no
     * block (0) without a host block, nothing for an anchor without a stream
     */
    static InlineBlock worst_inline_block(const capi::Derived& derived,
                                          const capi::HardContract& hard,
                                          const TimeEstimate& times);

    /**
     * @brief worst_inline_block() at one hop period per inference: inline_load_factor() with the
     * block that has it
     *
     * @return The factor, the block and its inferences; the factor 1 and no block (0) for an
     * anchor without a stream or no host block
     */
    static InlineBlock worst_inline_block(const capi::Derived& derived,
                                          const capi::HardContract& hard);

    /**
     * @brief The real-time factor of a plan: the largest inference time per hop period over the
     * windows the calls run, @f$\max_h \kappa(h)@f$
     *
     * Where the calls run one anchor hop, hop_periods() of the estimate's one figure. Where they
     * vary in length (D34), @f$\max_h T(h) f_s / (1000 h)@f$ over the legal anchor hops @f$h@f$ a
     * call runs, @f$T(h)@f$ the estimate at the anchor's window there
     * (TimeEstimate::largest_per_hop): usually at the smallest, where an inference's overhead
     * weighs most. The pool keeps up with a stream of any of those windows while it stays below
     * the parallel inferences.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and host rate)
     * @param times The plan's estimate, in ms
     * @return The factor; 0 for an anchor without a stream
     */
    static double real_time_factor(const capi::Derived& derived,
                                   const capi::HardContract& hard,
                                   const TimeEstimate& times);

    /**
     * @brief The most inferences one call of the contract runs: the hops it completes,
     * @f$\lceil \lceil b_{max} \rceil / R \rceil@f$, or its windows
     *
     * A call carries at most @f$\lceil b_{max} \rceil@f$ samples of the reference stream (hop
     * @f$R@f$) on top of a leftover of at most @f$R - 1@f$, so it completes at most that many
     * hops. Where the calls vary in length (D22) it runs its windows instead, at most
     * capi::CallAnchorHops::most_windows of @f$\lceil b_{max} \rceil@f$. Below 2, no call shares
     * anything under hybrid execution: prepare resolves a forced hybrid to inline.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host_block_max)
     * @return The inferences; 0 for an anchor without a stream or no host block
     */
    static int64_t most_inferences_per_call(const capi::Derived& derived,
                                            const capi::HardContract& hard);

    /**
     * @brief The driver thread's share of a block under hybrid execution, the worst over the
     * contract's range: @f$\max_b (\lceil c/k \rceil \kappa + \kappa_\mu) R / b@f$
     *
     * A call of a block of @f$b@f$ samples completes at most @f$c = \lceil b/R \rceil@f$ hops,
     * which @f$k@f$ executors run in @f$\lceil c/k \rceil@f$ batches: when every inference
     * thread takes its chunk, the driver thread runs one chunk of each batch,
     * @f$\lceil c/k \rceil@f$ inference times @f$T@f$ inside its call, whose period is @f$b/R@f$
     * hop periods, and the inference threads' chunks end at most one pickup @f$\mu@f$ later (an
     * idle thread's, counted once per call; an inference thread that takes none leaves the driver
     * thread more meanwhile). With @f$\kappa@f$ and @f$\kappa_\mu@f$ the two in hop periods
     * this is the share of the block's period from the call's start to its last batch's end: what
     * hybrid's verdict holds against the driver ratio beside the worker's verdict of its @f$k@f$
     * parallel inferences (the C handler's set_real_time), and what hybrid_delay() rounds into
     * calls. It no longer factors into the real-time factor times a factor of the blocks: the
     * pickup weighs more in a smaller block. The blocks are the contract's grid (block_grid()),
     * which inline_load_factor() and the worker's latency count: the two ends as the blocks they
     * are and every multiple of the quantum between them. The share falls as the block grows at a
     * fixed @f$\lceil c/k \rceil@f$, so between the ends only the first multiple past a multiple
     * of @f$k@f$ hops can decide, the one the walk of inline_load_factor() finds over stretches of
     * @f$k@f$ hops, each stretch @f$\kappa@f$ and every block @f$\kappa_\mu@f$ more, in a few
     * steps rather than one per block; a fixed contract is its one block. Where the calls vary in
     * length (D22) @f$c@f$ is a call's windows instead, at most capi::CallAnchorHops::most_windows
     * of the elements a block brings, @f$R@f$ the smallest anchor hop, each window at most the
     * largest the estimate gives a length from the smallest window to the largest the call can hold
     * (D34: the driver thread runs one window
     * of each batch, which one unknown); at @f$k = 1@f$, the driver thread running every window,
     * the call's windows at their own lengths' estimates, as worst_inline_block() sums them. The
     * blocks walked in the bands worst_inline_block() walks, each bounded by its largest block's
     * windows over its smallest block.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and host rate)
     * @param parallel k, the hybrid session's parallel inferences
     * @param times The estimate of an inference at each window in ms: the plan's (a verdict), or
     * the budget the session is sized for (HardStream::m_budget_ms) for every window
     * @param pickup_ms The pickup @f$\mu@f$ in ms (HardStream::m_pickup_margin_ms), 0 for
     * none
     * @return The share; 0 for an anchor without a stream
     */
    static double hybrid_driver_share(const capi::Derived& derived,
                                      const capi::HardContract& hard,
                                      uint32_t parallel,
                                      const TimeEstimate& times,
                                      double pickup_ms);

    /// hybrid_driver_share() of one inference time @p time_ms for every window.
    static double hybrid_driver_share(const capi::Derived& derived,
                                      const capi::HardContract& hard,
                                      uint32_t parallel,
                                      double time_ms,
                                      double pickup_ms);

    /**
     * @brief Hybrid execution's largest delay: the calls after its own that a call's last batch
     * is collected, over every block of the contract's range, @f$\max_b d(b)@f$
     *
     * The latency model of a worker session with the driver thread as one more parallel
     * inference (@f$n = k@f$) and the driver ratio as the wait (@f$\beta@f$): a call of a block
     * of @f$b@f$ samples completes at most @f$c = \lceil b/R \rceil@f$ hops, which @f$k@f$
     * executors run in @f$\lceil c/k \rceil@f$ batches of one inference time @f$T@f$ each, the
     * last done @f$(\lceil c/k \rceil \kappa + \kappa_\mu) R / b@f$ blocks of @f$b@f$ after the
     * call (@f$\kappa@f$ the inference time and @f$\kappa_\mu@f$ an idle inference thread's
     * pickup in hop periods, the pickup once per call: hybrid_driver_share()) and collected
     * @f$d(b) = \max(0, \lceil (\lceil c/k \rceil \kappa + \kappa_\mu) R / b - \beta
     * \rceil)@f$ calls later (batch_delay()), the batch's own call's block deciding. 0: every
     * batch fits the driver ratio's share of its call, the latency is inline's. The batch delay is
     * non-decreasing in the share, so the worst block is hybrid_driver_share()'s, over the same
     * blocks. What the measurement record of a hybrid plan prints; the latency itself is the
     * calculator's worker term at @f$n = k@f$ (the constructor), for the same @f$T@f$ and
     * @f$\mu@f$: a hybrid session's budget and pickup margin (HardStream::m_budget_ms,
     * HardStream::m_pickup_margin_ms).
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks, host rate and resolved driver ratio)
     * @param parallel k, the hybrid session's parallel inferences
     * @param times The estimate of an inference at each window in ms (hybrid_driver_share())
     * @param pickup_ms The pickup @f$\mu@f$ in ms, 0 for none
     * @return The calls; 0 for an anchor without a stream
     */
    static int64_t hybrid_delay(const capi::Derived& derived,
                                const capi::HardContract& hard,
                                uint32_t parallel,
                                const TimeEstimate& times,
                                double pickup_ms);

    /// hybrid_delay() of one inference time @p time_ms for every window.
    static int64_t hybrid_delay(const capi::Derived& derived,
                                const capi::HardContract& hard,
                                uint32_t parallel,
                                double time_ms,
                                double pickup_ms);

    /**
     * @brief The blocks whose figures the walks over a range (inline_load_factor(),
     * hybrid_driver_share(), hybrid_delay()) have evaluated in the process so far
     *
     * A test seam: counted in a build with tests (ANIRA_TEST_SEAMS, which the library gets with
     * ANIRA_WITH_TESTS or ANIRA_WITH_ABI_TESTS), 0 in any other build. Relaxed.
     *
     * @return The visits so far
     */
    static uint64_t walk_visits() noexcept;

    /**
     * @brief The host block in hops, @f$\rho = B/R@f$ as a reduced fraction
     */
    Rational get_block_hops() const;

    /**
     * @brief The inference time in hop periods, @f$\kappa@f$
     */
    double get_inference_hop_periods() const;

    /**
     * @brief One host block in samples of a stream, @f$\lceil \rho P \rceil@f$
     *
     * What a host block may carry on a Streamed slot (the most samples its port admits per
     * call) and what a held output block is sized by: floor(b) and ceil(b) of a fractional
     * block b both fit. The block of the send ring's size (get_send_buffer_sizes()) is the
     * same figure.
     *
     * @param block_hops The host block in hops, @f$\rho@f$ (get_block_hops())
     * @param stream_size Samples per inference of the stream, @f$P@f$
     * @return The block in samples of the stream; 0 for a stream size of 0 (no stream)
     */
    static size_t block_samples(const Rational& block_hops, size_t stream_size);

    /**
     * @brief Greatest common divisor
     *
     * @param a First non-negative integer
     * @param b Second non-negative integer
     * @return gcd(a, b), with gcd(0, b) = b
     */
    static int64_t greatest_common_divisor(int64_t a, int64_t b);

    /**
     * @brief Least common multiple, overflow-safe
     *
     * Divides before multiplying, @f$a / \gcd(a, b) \cdot b@f$, so the intermediate never
     * exceeds the result; the former `a * b / gcd` overflowed `int` once the product
     * passed @f$2^{31}@f$.
     *
     * @param a First non-negative integer
     * @param b Second non-negative integer
     * @return lcm(a, b), 0 if either is 0
     */
    static int64_t least_common_multiple(int64_t a, int64_t b);

    /**
     * @brief Minimum delay for repackaging constant host blocks into stream blocks
     *
     * Rath & Geier, corollary 3.8: @f$\Delta = P - \gcd(b, P)@f$. Replaces the
     * PortAudio-style loop over all multiples of @f$b@f$ below @f$\mathrm{lcm}(b, P)@f$.
     *
     * @param host_block_size Host block size in samples of the stream, @f$b > 0@f$
     * @param stream_size Samples per inference of the stream, @f$P > 0@f$
     * @return The delay in samples
     */
    static int64_t buffer_adaptation(int64_t host_block_size, int64_t stream_size);

    /**
     * @brief Minimum delay when the host block size varies or is fractional
     *
     * Rath & Geier, section 5: with flexible host blocks the last overlapping host block
     * may start one sample before the stream block ends, so @f$\Delta = P - 1@f$.
     *
     * @param stream_size Samples per inference of the stream, @f$P > 0@f$
     * @return The delay in samples
     */
    static int64_t buffer_adaptation_flexible(int64_t stream_size);

    /**
     * @brief Best rational approximation of a non-negative value
     *
     * Continued-fraction convergents, stopping at the first within a relative tolerance
     * of 1e-6 (the precision of the float host buffer size) or at the denominator bound.
     *
     * @param value The value to approximate, >= 0
     * @param max_denominator Largest denominator to consider
     * @return The approximation as a reduced fraction
     */
    static Rational rationalize(double value, int64_t max_denominator = 1 << 20);

    /**
     * @brief Synchronizes integer latencies across several output tensors
     *
     * Raises the streamed outputs (@f$P_i > 0@f$) to the least coherent latencies at or
     * above their own: every streamed output is delayed by the same number of hops, so that
     * the outputs stay aligned. The delays that are a whole number of samples of every
     * streamed output are exactly the multiples of @f$1/g@f$ hops, @f$g = \gcd_i P_i@f$
     * (Bezout), so the result is
     * @f[
     *   k = \max_i \left\lceil \frac{g L_i}{P_i} \right\rceil, \qquad
     *   \text{result}_i = \frac{P_i}{g} k,
     * @f]
     * in exact integer arithmetic (64-bit for @f$g L_i@f$). Equal hops keep their values
     * (@f$g = P@f$); coprime hops meet at a whole number of hops (@f$g = 1@f$). The one
     * formula covers the edge cases: one streamed output: @f$g = P@f$, @f$k = L@f$, so its
     * floor passes unchanged; no streamed output: every entry 0. A non-streamable output (a
     * Static value, the output half of a State pair) reports 0, takes no part in @f$g@f$ and
     * @f$k@f$, and the result has one entry per output tensor.
     *
     * @param latencies Integer latencies in samples, one per output tensor
     * @param output_sizes Postprocess output sizes (hops), one per output tensor
     * @return Synchronized latencies in samples, one per output tensor
     * @throws std::invalid_argument for a synchronized latency past what an unsigned int holds
     */
    static std::vector<unsigned int> sync_latencies(const std::vector<unsigned int>& latencies,
                                                    const std::vector<size_t>& output_sizes);

    /**
     * @brief An output's latency in its samples: @f$\lfloor P \cdot n / d \rfloor@f$ for an
     * output of hop @f$P@f$ at a latency of @f$n / d@f$ hops
     *
     * Reduced by @f$\gcd(P, d)@f$ first, so that a large hop over units that share it (a hop of
     * @f$2^{32}@f$ samples over @f$U = 2^{32}@f$ units) forms no product past int64; exact in int64
     * where the reduced product fits, else rounded up in long double, so that a latency only errs
     * long. What get_synced_output_latencies() takes per output before it synchronises them.
     *
     * @param size The output's hop, @f$P \ge 0@f$
     * @param numerator The latency's numerator, @f$n \ge 0@f$
     * @param denominator Its units per hop, @f$d \ge 1@f$ (0 for none answers 0)
     * @return The latency in samples
     * @throws std::invalid_argument past what an unsigned int holds (@f$2^{32} - 1@f$ samples)
     */
    static unsigned int latency_samples(int64_t size, int64_t numerator, int64_t denominator);

private:
    /**
     * @brief The timing of one constant host block
     */
    struct Timing {
        int64_t m_p = 1;          ///< Host block in hops, numerator
        int64_t m_q = 1;          ///< Host block in hops, denominator
        double m_kappa = 0.0;     ///< Inference time in hop periods
        double m_pickup = 0.0;    ///< Pickup in hop periods, @f$\kappa_\mu@f$
        double m_beta = 0.0;      ///< Driver ratio
        int64_t m_n = 1;          ///< Parallel processors
        int64_t m_batch_cap = 0;  ///< Batches to consider; 0 = until the bound closes

        /// A time in hop periods in host blocks: times q / p.
        double in_host_blocks(double hop_periods) const noexcept {
            return hop_periods * static_cast<double>(m_q) / static_cast<double>(m_p);
        }
        /// The inference time in host blocks, @f$\tau@f$.
        double tau() const noexcept { return in_host_blocks(m_kappa); }
        /// The pickup in host blocks, @f$\tau_\mu@f$.
        double tau_pickup() const noexcept { return in_host_blocks(m_pickup); }
        /// Batch @p m's end after its call in host blocks, @f$(m+1)\tau + \tau_\mu@f$.
        double batch_end(int64_t m) const noexcept {
            return (static_cast<double>(m + 1) * tau()) + tau_pickup();
        }
    };

    /**
     * @brief Callbacks after submission at which a batch is collected, @f$d_m@f$
     *
     * @param host_blocks Time from the submission to the batch's end in host blocks,
     * @f$(m+1)\tau + \tau_\mu@f$
     * @param beta Driver ratio
     * @return @f$\max(0, \lceil host\_blocks - \beta \rceil)@f$
     */
    static int64_t batch_delay(double host_blocks, double beta);

    /**
     * @brief Batches of one host block's inferences, the horizon for an infeasible config
     */
    static int64_t burst_batches(const Timing& timing);

    /**
     * @brief @f$\max_m [\rho d_m - m n]@f$ as a numerator over @f$q@f$
     */
    static int64_t inference_latency_numerator(const Timing& timing);

    /**
     * @brief @f$\max_m [\lceil (d_m + 1) \rho \rceil - m n]@f$
     */
    static int64_t num_structs(const Timing& timing);

    /**
     * @brief Worst case over the blocks @f$j / G@f$ hops of the progression
     * @f$j = M, M + S, \ldots \le J@f$
     *
     * The multiples of a grid's quantum are its BlockGrid's progression, beside its two ends,
     * each a progression of one block.
     *
     * @param first_block Smallest block of the progression, @f$M \ge 1@f$
     * @param quantum Its step, the grid's quantum, @f$S \ge 1@f$
     * @param max_block Largest block on the progression, @f$J@f$
     * @param grid_hop The grid's units per hop, @f$G@f$
     * @param kappa Inference time in hop periods
     * @param pickup Pickup in hop periods, @f$\kappa_\mu@f$
     * @param beta Driver ratio
     * @param n Parallel processors
     * @param batch_cap Batches to consider: 0 while @f$\kappa < n@f$ (until the bound closes),
     * else the batches of the largest block's burst
     * @param latency_numerator Out: @f$\max_{m, j} [j\, d_m - m n G]@f$ (over @f$G@f$)
     * @param structs Out: the maximum slot count over the progression
     */
    static void grid_worst_case(int64_t first_block,
                                int64_t quantum,
                                int64_t max_block,
                                int64_t grid_hop,
                                double kappa,
                                double pickup,
                                double beta,
                                int64_t n,
                                int64_t batch_cap,
                                int64_t& latency_numerator,
                                int64_t& structs);

    /**
     * @brief The worst case of a band of blocks where the calls vary in length (D22)
     */
    struct WindowsWorstCase {
        int64_t m_delay = 0;     ///< @f$\max D_j j@f$: the late calls times the block, in units
        int64_t m_structs = 0;   ///< the most chunks formed and not yet collected
        bool m_feasible = true;  ///< the pool keeps up with every block
    };

    /**
     * @brief The bound over the blocks @f$j \in [low, high]@f$ (units of @f$1/G@f$ hops of the
     * smallest anchor hop @f$R@f$) of a session whose calls vary in length
     *
     * Each call runs the largest legal windows its elements allow (capi::CallAnchorHops), so its
     * windows are of different lengths and their count per call is not a hop count. The bound
     * counts windows instead: a call of a block of the band forms at most @f$r@f$ of them
     * (capi::CallAnchorHops::most_windows of the elements the band's largest block brings),
     * @f$w@f$ calls at most @f$\min(w r, \lceil w j / G \rceil)@f$ (each at least @f$R@f$), so the
     * @f$x@f$ windows from one to another span at least @f$g(x) = \max(\lceil x / r \rceil,
     * \lfloor (x - 1) G / j \rfloor + 1) - 1@f$ calls. With every window's time @f$\tau@f$ the
     * largest the session's estimate gives a window a call of the band holds (in blocks of the
     * band's smallest; D34: a safe bound for each window's own, the time of a queue of equal
     * windows bounding one of shorter ones) and the scheduler's model (n lanes, a pickup per lane
     * start), a window is done at
     * most @f$\delta = \max_m [(m + 1)\tau + \tau_\mu - g(mn + 1)]@f$ blocks after its call and
     * collected @f$D = \max(0, \lceil \delta - \beta \rceil)@f$ calls later (batch_delay()). By
     * then the host has popped @f$D@f$ blocks more than the call brought, and the call left fewer
     * than @f$R@f$ elements waiting, so a latency of @f$(U - 1)/U + D j / G@f$ hops covers it
     * (@f$U@f$ the units of size_for_varying_windows(), which drops the @f$(U - 1)/U@f$ where
     * nothing ever waits, nothing_waits()), and @f$\min((D + 1) r, \lceil (D + 1)
     * j / G \rceil)@f$ chunks are formed and not collected at most. The search over @f$m@f$ is
     * finite while @f$\tau \min(r, j / G) < n@f$; a band beyond it is capped at one call's burst,
     * as burst_batches() caps a hop, and reported not feasible.
     *
     * @return The band's worst case
     */
    static WindowsWorstCase windows_worst_case(const capi::CallAnchorHops& calls,
                                               int64_t low,
                                               int64_t high,
                                               int64_t grid_hop,
                                               double kappa,
                                               double pickup,
                                               double beta,
                                               int64_t n);

    /**
     * @brief windows_worst_case() over a band of the grid's blocks into `worst`, a band that does
     * not keep up split in two until every block that keeps up is its own band's; each band's
     * window time the peak of `periods` over the windows its largest block's call holds
     */
    void windows_over_band(const capi::CallAnchorHops& calls,
                           const BlockGrid& grid,
                           int64_t low,
                           int64_t high,
                           const TimeEstimate& periods,
                           const capi::Derived& derived,
                           double pickup,
                           WindowsWorstCase& worst) const;

    /**
     * @brief The latency, the slots and the feasibility of a session whose calls vary in length
     * (D22): windows_worst_case() over every block of the grid, its two ends each the block it is
     * and its multiples in bands of less than one part in 4096 (one block each up to the 4096th),
     * the bound of a band its largest block's elements and its smallest block's time
     *
     * @param calls The anchor hops the calls run
     * @param grid The contract's blocks (block_grid())
     * @param periods The session's estimate in hop periods (D34)
     * @param derived What the validator derived (the anchor's window at each hop)
     * @param pickup The pickup in hop periods, @f$\kappa_\mu@f$
     * @throws std::invalid_argument when the units @f$U = \mathrm{lcm}(G, R)@f$ or the latency
     * would pass @f$2^{48}@f$ per hop
     */
    void size_for_varying_windows(const capi::CallAnchorHops& calls,
                                  const BlockGrid& grid,
                                  const TimeEstimate& periods,
                                  const capi::Derived& derived,
                                  double pickup);

    /**
     * @brief The latency and the slots over every sequence of a range's blocks under a burst host
     * (#228), into m_sequence_numerator and m_sequence_structs (the class comment's "Sequences of
     * blocks"); nothing where every call's windows end inside its own wait, and nothing for a
     * session that does not keep up, which is flagged
     *
     * @param calls The anchor hops the calls run
     * @param grid The contract's blocks (block_grid())
     * @param periods The session's estimate in hop periods (D34)
     * @param derived What the validator derived (the anchor's window at each hop)
     * @param pickup The pickup in hop periods, @f$\kappa_\mu@f$
     * @throws std::invalid_argument when the latency would pass @f$2^{48}@f$ units
     */
    void size_for_block_sequences(const capi::CallAnchorHops& calls,
                                  const BlockGrid& grid,
                                  const TimeEstimate& periods,
                                  const capi::Derived& derived,
                                  double pickup);

    /**
     * @brief The closed forms of a session whose calls run one anchor hop: the fixed block's
     * timing and, over a range, the grid's worst case (grid_worst_case())
     *
     * @param grid The contract's blocks (block_grid())
     * @param pickup The pickup in hop periods, @f$\kappa_\mu@f$
     */
    void size_for_one_hop(const BlockGrid& grid, double pickup);

    /**
     * @brief A fixed contract's slots where a call returns before the windows its block does not
     * need are done
     *
     * The closed form @f$S@f$ collects a window at the end of the wait of the call that needs it.
     * A call returns once its block is deliverable, and one that needs nothing returns at once (a
     * fractional block that brings no sample), so a window can outlast the call the closed form
     * collects it by. Every window held right after a call formed its own lies after the last one
     * the call before needed: within @f$D + 1/P@f$ hops of that call's position (@f$D@f$ the
     * synced latency of an output, @f$1/P@f$ one of its samples, which it pops whole) and the
     * block of @f$\rho@f$ hops this call brought, each window a hop: fewer than
     * @f$\rho + D + 1/P@f$, at most @f$\lceil \rho + D + 1/P \rceil - 1@f$ windows, the most over
     * the Streamed outputs (a call that pops one of them alone waits for that one's block). That
     * equals @f$S@f$ for one Streamed output with @f$P \ge q@f$ (every whole block) and is
     * @f$S + 1@f$ at some fractional blocks, more where synchronizing several outputs raises their
     * latencies (sync_latencies()); get_num_structs() takes it where it is more. Windows of one hop
     * only (the calls do not vary, so each window is one hop); a fixed contract's flexible windows
     * keep the closed form's count, and a range's sequences are size_for_block_sequences()'s.
     */
    void size_for_early_returns();

    std::vector<size_t> m_input_sizes;    ///< Preprocess input sizes (hops), 0 = non-streamable
    std::vector<size_t> m_output_sizes;   ///< Postprocess output sizes (hops), 0 = non-streamable
    std::vector<size_t> m_input_history;  ///< Past samples a receptive-field input peeks at
    Rational m_rho;                       ///< Host block in hops
    double m_kappa = 0.0;                 ///< Inference time in hop periods
    double m_beta = 0.0;                  ///< Driver ratio
    int64_t m_n = 1;                      ///< Parallel processors
    int64_t m_grid_hop = 1;               ///< Units per hop of the range's grid, @f$G@f$
    bool m_feasible = true;               ///< @f$\kappa < n@f$
    bool m_is_range = false;          ///< Whether the grid holds more blocks than host_block_max
    int64_t m_latency_numerator = 0;  ///< Fixed block: @f$\Lambda = numerator / q@f$
    int64_t m_grid_numerator = 0;     ///< Grid: @f$\Lambda' = numerator / m\_grid\_hop@f$
    /// Whether the calls vary in length (capi::CallAnchorHops::varies): the figures are the bound
    /// of size_for_varying_windows(), m_varying_numerator over m_varying_units hops
    bool m_calls_vary = false;
    /// Where the calls vary in length: whether nothing ever waits between two calls
    /// (nothing_waits()), so that the adaptation, what may wait, is 0 instead of @f$(U-1)/U@f$ in
    /// size_for_varying_windows() and size_for_block_sequences()
    bool m_nothing_waits = false;
    int64_t m_varying_units = 1;      ///< @f$U = \mathrm{lcm}(G, R)@f$ units per hop
    int64_t m_varying_numerator = 0;  ///< Varying calls: @f$\Lambda = numerator / U@f$
    /// Sequences of a range's blocks (size_for_block_sequences()): @f$\Lambda = numerator /
    /// units@f$, the units those of the grid (one window per hop) or m_varying_units; 0 units where
    /// no sequence needs more than a block held from call to call
    int64_t m_sequence_units = 0;
    int64_t m_sequence_numerator = 0;
    size_t m_num_structs = 0;       ///< Slots, max over fixed block and grid
    size_t m_sequence_structs = 0;  ///< Slots over the sequences of a range's blocks
    /// A fixed contract's slots where a call returns before the windows its block does not need
    /// are done (size_for_early_returns()); 0 elsewhere
    size_t m_early_return_structs = 0;
    /// Whether the figures count on every call collecting the windows it formed
    /// (calls_collect_what_they_form()): size_for_block_sequences() found nothing to add
    bool m_calls_collect_what_they_form = false;
    std::vector<size_t> m_send_buffer_sizes;  ///< Send ring sizes per input tensor
};

}  // namespace anira

#endif  // ANIRA_LATENCYCALCULATOR_H
