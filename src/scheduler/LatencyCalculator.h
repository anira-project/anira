#ifndef ANIRA_LATENCYCALCULATOR_H
#define ANIRA_LATENCYCALCULATOR_H

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace anira {

namespace capi {
/// What the validator derives for a model config and the Hard half of a contract
/// (src/capi/validate.h and src/capi/handles.h, private): the constructor reads both by
/// reference, and no public header includes their definitions.
struct Derived;
struct HardContract;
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
 *   inference thread takes to dequeue a job; 0 for a session whose inferences no inference
 *   thread runs) in hop periods, by the same formula.
 * - @f$\beta@f$, the contract's driver ratio as the prepare resolved it: the driver thread
 *   waits @f$\beta@f$ host block periods for results inside every callback.
 * - @f$n@f$, the session's instance count (the model config's max_instances, resolved
 *   against the thread pool by Core::create_session).
 * - @f$H@f$, the largest hop of any streamable tensor: the stream in which the host's
 *   block size is finest, and the unit of the smaller-block grid.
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
 * @par Smaller host blocks
 * With the contract's host_block_min below its host_block_max the host may use any block of @f$j@f$
 * samples of the finest stream,
 * @f$1 \le j \le \lfloor \rho H \rfloor@f$, i.e. @f$\rho' = j / H@f$ hops, with
 * @f$\tau' = \kappa / \rho'@f$ and @f$\tau'_\mu = \kappa_\mu / \rho'@f$. The worst case over that
 * grid uses the flexible-host adaptation @f$(H - 1)/H@f$ and the maximum of
 * @f$\rho' d_m(\rho') - m n@f$ and of the slot count over @f$j@f$. On every interval where
 * @f$\lceil (m+1)\tau' + \tau'_\mu - \beta \rceil@f$ is a constant @f$c@f$ both are increasing in
 * @f$j@f$, so the maximum is attained at the last grid point of the interval,
 * @f$j_c = \lceil ((m+1)\kappa + \kappa_\mu) H / (c - 1 + \beta) \rceil - 1@f$, and the remaining
 * intervals are bounded by @f$((m+1)\kappa + \kappa_\mu)\, c / (c - 1 + \beta)@f$.
 * This replaces the former countdown over every block size.
 *
 * @par A declared quantum
 * A contract that declares host_block_quantum @f$s@f$ (in samples of the reference stream) names
 * the blocks of its range: the two ends as they are and every multiple @f$k s@f$ between them
 * (block_grid()). Those blocks take the place of the grid above: in units of @f$1/G@f$ hops,
 * @f$G@f$ the least common denominator of the blocks in hops, the same breakpoint evaluation
 * runs over the smallest block @f$M@f$, the progression of multiples @f$kS@f$ and the largest
 * block @f$X@f$, and the adaptation is @f$(G - 1)/G@f$: sums of those blocks reach every position
 * @f$1/G@f$ apart within a hop (the greatest common divisor of @f$G@f$ and the blocks is 1 for a
 * least common denominator; @f$(H - 1)/H@f$ above is the case @f$M = S = 1@f$). Without a
 * quantum (0, the default) the grid above applies. The inline load and hybrid execution's
 * figures count the same blocks (inline_load_factor(), hybrid_driver_share(), hybrid_delay()).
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
     * stream), host_block_min (below host_block_max: the smaller-block grid applies, or the blocks
     * of host_block_quantum where it is declared) and the resolved driver ratio; its budget is not
     * read
     * @param num_instances The session's instance count, @f$n@f$ (at least 1 is used)
     * @param budget_ms The inference time @f$T@f$ in ms
     * @param pickup_ms The pickup @f$\mu@f$ in ms, 0 for none (an inline session)
     * @throws std::invalid_argument if the anchor has no stream, if host_block_max or host_rate
     * is not positive or the block too small to represent, or if a declared quantum's blocks share
     * no grid block_grid() can represent
     */
    LatencyCalculator(const capi::Derived& derived,
                      const capi::HardContract& hard,
                      uint32_t num_instances,
                      double budget_ms,
                      double pickup_ms);

    /**
     * @brief The worst-case latency in hops, @f$\Lambda@f$ (fixed host block)
     *
     * @return Latency in hops, as a floating-point number
     */
    double get_latency_hops() const;

    /**
     * @brief The worst-case latency in hops over the smaller-block grid
     *
     * Equal to get_latency_hops() unless the contract's host_block_min is below its host_block_max.
     *
     * @return Latency in hops, as a floating-point number
     */
    double get_latency_hops_smaller_buffers() const;

    /**
     * @brief Per-output float latency in samples of that output
     *
     * @f$P_i \Lambda@f$ for every streamable output tensor @f$i@f$, 0 for a non-streamable
     * one; the smaller-block grid is included when the host config allows smaller buffers.
     * Index-aligned with the output tensor list.
     *
     * @return Latency values in samples, one per output tensor
     */
    std::vector<float> get_output_latencies() const;

    /**
     * @brief Per-output integer latency, synchronized across outputs
     *
     * @f$\lfloor P_i \Lambda \rfloor@f$ per streamable output; with more than one streamed
     * output the latencies are then raised to the least common delay on the grid of
     * @f$1/g@f$ hops, @f$g@f$ the gcd of their hops (see sync_latencies()). With smaller host
     * blocks allowed, the fixed block and the smaller-block grid are each synchronized and the
     * larger of the two is taken per output, which stays coherent. Non-streamable outputs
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
     * The maximum number of inferences submitted but not yet collected at any callback.
     * SessionElement allocates twice this many ThreadSafeStructs: a wait-free reset
     * leaves the in-flight inferences in their slots until the workers finish, while
     * the fresh schedule needs @f$S@f$ slots of its own.
     *
     * @return Maximum number of inferences in flight at any callback, @f$S@f$
     */
    size_t get_num_structs() const;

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
     * @brief The blocks of the contract's range under its declared quantum, or none
     *
     * host_block_min, host_block_quantum and host_block_max over the reference stream's hop
     * @f$R@f$, each the rational rationalize() recovers from it in hops, on a common denominator:
     * the two ends and every multiple of the quantum between them (BlockGrid), on the least
     * common denominator @f$G@f$ of those blocks. None for a contract without a quantum
     * (host_block_quantum 0, the default: the blocks are whole samples of the finest stream), for
     * a fixed contract (host_block_min equal to host_block_max, whose one block the quantum does
     * not change) and for an anchor without a stream.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and quantum)
     * @return The grid, or std::nullopt
     * @throws std::invalid_argument when the three's common denominator would exceed @f$2^{31}@f$
     * units per hop, or a figure is too small to represent (the validator refuses such a contract
     * at prepare)
     */
    static std::optional<BlockGrid> block_grid(const capi::Derived& derived,
                                               const capi::HardContract& hard);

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
     * @f$\max_b R \lceil b/R \rceil / b@f$, over the block of a fixed contract (host_block_min
     * equal to host_block_max) or the blocks of a range from host_block_min to host_block_max.
     * A fixed block and the two ends of a range count as the blocks they are, a fractional one
     * included (@f$\lceil \rho \rceil / \rho@f$, @f$\rho@f$ the block in hops as rationalize()
     * recovers it). Between the ends, a declared quantum's multiples @f$k s@f$ count
     * (block_grid(), inline_load_factor(const BlockGrid&)); without a quantum the blocks count as
     * whole samples of the finest stream (the stream of the largest hop; the reference stream
     * where every stream has its hop), the grid the worker's latency counts a range's smaller
     * blocks on then.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host blocks and quantum)
     * @return The factor, at least 1; 1 for an anchor without a stream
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
     * walk serves every range: the grid of whole samples (@f$S = 1@f$, which stops at its first
     * block), and hybrid's figures over stretches of @f$k@f$ hops, each stretch an inference time
     * and every block one pickup more, which keeps both arguments (hybrid_driver_share(),
     * hybrid_delay()).
     *
     * @param grid The blocks (block_grid())
     * @return The factor, at least 1
     */
    static double inline_load_factor(const BlockGrid& grid);

    /**
     * @brief inline_load_factor() over the blocks from @p block_min to @p block_max of a stream
     * of hop @p hop: @f$\max_b R \lceil b/R \rceil / b@f$
     *
     * The two ends count as the blocks they are, a fractional one included; the blocks between
     * them lie on the grid of whole samples of the finest stream (hop @f$H@f$), one step
     * @f$R/H@f$ of the reference stream. On each stretch of blocks that complete the same number
     * of hops the share falls as the block grows, and from one stretch to the next the first grid
     * block's share falls too, so the maximum lies at one of three blocks: the smallest,
     * @f$b_{min}@f$; the first grid block past the hop edge of the smallest,
     * @f$\lceil b_{min}/R \rceil R + R/H@f$, where it lies in the range (its share computed in
     * integers, @f$(c + 1) H / (c H + 1)@f$ for @f$c = \lceil b_{min}/R \rceil@f$); and the
     * largest, @f$b_{max}@f$, which past that edge may complete one hop more than the grid block
     * before it (a fractional largest block). Three evaluations; a fixed block (@p block_min
     * equal to @p block_max), or a range inside one stretch, is the first alone.
     *
     * @param hop The reference stream's hop @f$R@f$, a whole number of samples, at least 1
     * @param block_min The smallest block in samples, above 0, fractional or whole
     * @param block_max The largest block in samples, at least block_min
     * @param finest_hop The hop @f$H@f$ of the finest stream, whose whole samples the range's
     * blocks are, a whole number at least @p hop (@p hop itself where every stream has it)
     * @return The factor, at least 1
     */
    static double inline_load_factor(double hop,
                                     double block_min,
                                     double block_max,
                                     double finest_hop);

    /**
     * @brief The most hops one call of the contract completes: @f$\lceil \lceil b_{max} \rceil /
     * R \rceil@f$
     *
     * A call carries at most @f$\lceil b_{max} \rceil@f$ samples of the reference stream (hop
     * @f$R@f$) on top of a leftover of at most @f$R - 1@f$, so it completes at most that many
     * hops. Below 2, no call shares anything under hybrid execution: prepare resolves a forced
     * hybrid to inline.
     *
     * @param derived What the validator derived (the anchor and its hop)
     * @param hard The contract's Hard half (its host_block_max)
     * @return The hops; 0 for an anchor without a stream or no host block
     */
    static int64_t most_hops_per_call(const capi::Derived& derived, const capi::HardContract& hard);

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
     * pickup weighs more in a smaller block. Over a range the blocks are those
     * inline_load_factor() and the worker's latency count: the two ends as the blocks they are and
     * between them every multiple of the declared quantum (block_grid()) or, without a quantum,
     * every whole sample of the finest stream (the largest hop @f$H@f$, @f$1/H@f$ hops). The share
     * falls as the block grows at a fixed @f$\lceil c/k \rceil@f$, so between the ends only the
     * first block past a multiple of @f$k@f$ hops can decide, the one the walk of
     * inline_load_factor() finds over stretches of @f$k@f$ hops, each stretch @f$\kappa@f$ and
     * every block @f$\kappa_\mu@f$ more, in a few steps rather than one per block; a fixed
     * contract is its one block.
     *
     * @param derived What the validator derived (the anchor and its hop, the finest stream)
     * @param hard The contract's Hard half (its host blocks and host rate)
     * @param parallel k, the hybrid session's parallel inferences
     * @param time_ms The inference time @f$T@f$ in ms: the plan's figure (a verdict), or the
     * budget the session is sized for (HardStream::m_budget_ms)
     * @param pickup_ms The pickup @f$\mu@f$ in ms (HardStream::m_pickup_margin_ms), 0 for
     * none
     * @return The share; 0 for an anchor without a stream
     */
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
     * @param derived What the validator derived (the anchor and its hop, the finest stream)
     * @param hard The contract's Hard half (its host blocks, host rate and resolved driver ratio)
     * @param parallel k, the hybrid session's parallel inferences
     * @param time_ms The inference time @f$T@f$ in ms
     * @param pickup_ms The pickup @f$\mu@f$ in ms, 0 for none
     * @return The calls; 0 for an anchor without a stream
     */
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
     */
    static std::vector<unsigned int> sync_latencies(const std::vector<unsigned int>& latencies,
                                                    const std::vector<size_t>& output_sizes);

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
     * @brief Worst case over the blocks @f$j / H@f$ hops of the progression
     * @f$j = M, M + S, \ldots \le J@f$
     *
     * The grid of whole samples of the finest stream is @f$M = S = 1@f$; a declared quantum's
     * multiples are its BlockGrid's progression (@f$H = G@f$), beside its two ends, each a
     * progression of one block.
     *
     * @param first_block Smallest block of the progression, @f$M \ge 1@f$
     * @param block_step Its step, @f$S \ge 1@f$
     * @param max_block Largest block on the progression, @f$J@f$
     * @param grid_hop The grid unit, @f$H@f$
     * @param kappa Inference time in hop periods
     * @param pickup Pickup in hop periods, @f$\kappa_\mu@f$
     * @param beta Driver ratio
     * @param n Parallel processors
     * @param batch_cap Batches to consider: 0 while @f$\kappa < n@f$ (until the bound closes),
     * else the batches of the largest block's burst
     * @param latency_numerator Out: @f$\max_{m, j} [j\, d_m - m n H]@f$ (over @f$H@f$)
     * @param structs Out: the maximum slot count over the grid
     */
    static void smaller_buffers_worst_case(int64_t first_block,
                                           int64_t block_step,
                                           int64_t max_block,
                                           int64_t grid_hop,
                                           double kappa,
                                           double pickup,
                                           double beta,
                                           int64_t n,
                                           int64_t batch_cap,
                                           int64_t& latency_numerator,
                                           int64_t& structs);

    std::vector<size_t> m_input_sizes;    ///< Preprocess input sizes (hops), 0 = non-streamable
    std::vector<size_t> m_output_sizes;   ///< Postprocess output sizes (hops), 0 = non-streamable
    std::vector<size_t> m_input_history;  ///< Past samples a receptive-field input peeks at
    Rational m_rho;                       ///< Host block in hops
    double m_kappa = 0.0;                 ///< Inference time in hop periods
    double m_beta = 0.0;                  ///< Driver ratio
    int64_t m_n = 1;                      ///< Parallel processors
    int64_t m_max_hop = 1;                ///< Largest streamable hop, @f$H@f$
    int64_t m_grid_hop = 1;  ///< Units per hop of the grid: @f$H@f$, or a quantum's @f$G@f$
    bool m_feasible = true;  ///< @f$\kappa < n@f$
    bool m_allow_smaller_buffers = false;     ///< Whether the smaller-block grid applies
    int64_t m_latency_numerator = 0;          ///< Fixed block: @f$\Lambda = numerator / q@f$
    int64_t m_smaller_numerator = 0;          ///< Grid: @f$\Lambda' = numerator / m\_grid\_hop@f$
    size_t m_num_structs = 0;                 ///< Slots, max over fixed block and grid
    std::vector<size_t> m_send_buffer_sizes;  ///< Send ring sizes per input tensor
};

}  // namespace anira

#endif  // ANIRA_LATENCYCALCULATOR_H
