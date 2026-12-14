/*
 * anira_backoff_probe: what a backoff schedule (src/utils/Backoff.h) gives and costs on the
 * machine it runs on. Not a test (the suites never measure a time) and not registered with
 * ctest: a measurement, run by hand (contributing/testing.rst) and by the dispatch of
 * build_benchmark.yml on the CI's images. It writes one CSV row per shape, metric and condition.
 *
 * A shape is a detail::BackoffSchedule, spelled on the command line as
 * immediate:paused:yield:first_sleep_us:factor:cap_us (the library's own is
 * "library"), or "blocking": the reference, an inference thread on ANIRA_WAIT_BLOCKING and a
 * driver-thread wait on the semaphore a chunk's completion releases (anira::Semaphore), or
 * "std": the driver-thread wait on the standard library's std::binary_semaphore, which backed
 * anira::Semaphore on Linux and Apple platforms before #281 (completion, driver_cpu and deadline
 * alone, and with libstdc++ the std_spin metric).
 *
 * The metrics, each over the events of its condition as p50, p99 and max (a rate as % of one
 * core):
 *   pickup      an idle inference thread's latency from an enqueue to the job's dequeue, after
 *               an idle gap since its last job (condition gap_ms): the library's
 *               scheduler::InferenceThread over a queue of the probe's, on the shape's schedule,
 *               running placeholder jobs (a job without a chunk, which the thread counts down
 *               on its session at once) of a stand-in session; the probe's thread enqueues and
 *               watches the count, spinning.
 *   gap_cpu     the inference thread's CPU time over each of those idle gaps and pickups, per
 *               wall time: what an idle period between two jobs costs (the process's CPU
 *               clock less the probe thread's own; nothing else runs).
 *   completion  a driver-thread wait's overshoot past the completion it waits for (condition
 *               after_ms: the completion comes that long after the wait started): from the
 *               store of the done flag on another thread to the waiter's return.
 *   driver_cpu  the waiting thread's CPU time per wall time of each of those waits.
 *   deadline    a driver-thread wait for a completion that never comes: from its deadline
 *               (condition deadline_ms after its start) to its return.
 *   idle_cpu    the CPU time of `threads` idle inference threads per wall second, per thread,
 *               sampled in windows of 100 ms over --idle-seconds.
 *   std_spin    (the std shape, libstdc++ only) how long libstdc++'s timed semaphore wait spins
 *               before its backoff policy first reads the clock: 16 rounds of a load and a CPU
 *               pause hint (rounds 1 to 12, x86_64 only) or a sched_yield (bits/atomic_wait.h,
 *               __atomic_spin). Above 4 us the wait never reaches its futex and sleeps half the
 *               time waited so far per round instead (bits/atomic_timed_wait.h,
 *               __timed_backoff_spin_policy; src/utils/NativeSemaphore.h, #281).
 *
 * Each event's gap, delay or deadline is its condition's times a factor drawn from [0.5, 1.5),
 * so that no fixed time locks onto a schedule's grid of wake-ups.
 *
 * --rounds N splits every condition into N rounds, each of which runs every shape in turn, and
 * writes the rows once all ran: a load that comes and goes then falls on every shape alike.
 *
 * The driver-thread wait is a stand-in for Core::wait_for_chunk's SPIN_BACKOFF branch as the
 * PR 4b digest specifies it (section 4.9): the completion flag polled with a detail::Backoff of
 * the shape, each sleep the schedule's or the time left to the deadline, whichever is shorter.
 * Once that function exists the probe calls it instead.
 */
#include <anira/abi/enums.h>
#include <concurrentqueue.h>
#include <tanh/core/threading/Thread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

// The std shape where the standard library offers its semaphore (libc++ defines
// __cpp_lib_semaphore only where the deployment target has it).
#if __has_include(<semaphore>)
#include <semaphore>
#endif

#if defined(__GLIBCXX__)
#include <sched.h>
#endif

#include "capi/handles.h"
#include "capi/port.h"
#include "capi/processor.h"
#include "capi/validate.h"
#include "scheduler/Core.h"
#include "scheduler/InferenceThread.h"
#include "scheduler/QueueCapacity.h"
#include "scheduler/SessionElement.h"
#include "utils/Backoff.h"
#include "utils/Semaphore.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <time.h>  // NOLINT(modernize-deprecated-headers) clock_gettime and its clocks are POSIX
#endif

namespace {

using anira::InferenceData;
using anira::InferenceQueue;
using anira::SessionElement;
using anira::detail::Backoff;
using anira::detail::BackoffSchedule;
using Clock = std::chrono::steady_clock;
using std::chrono::nanoseconds;

constexpr double k_ns_per_us = 1e3;
constexpr double k_ns_per_ms = 1e6;
constexpr double k_percent = 100.0;
/// Every condition starts with a few events that are not counted (first touches, the
/// thread's first look).
constexpr int k_warmup_events = 5;
/// Below this an idle gap is waited by spinning, above by a sleep that ends this early and a
/// spin: the gaps are the probe's own and must not take the OS's sleep granularity.
constexpr nanoseconds k_spin_margin = std::chrono::milliseconds(2);
/// How long a set of idle threads settles before its CPU is counted.
constexpr nanoseconds k_idle_settle = std::chrono::milliseconds(200);
/// The window over which an idle rate is sampled.
constexpr nanoseconds k_idle_window = std::chrono::milliseconds(100);

/// Every gap, delay and deadline of an event is its condition's times a factor drawn uniformly
/// from [0.5, 1.5): fixed times lock onto a schedule's grid of wake-ups (a 50 us sleep, which the
/// kernel's 50 us timer slack makes about 100 us, ends right at a 0.1 ms gap every time), and a
/// job comes at any phase of the sleep it ends.
class Jitter {
public:
    nanoseconds operator()(nanoseconds nominal) {
        return nanoseconds(
            static_cast<int64_t>(static_cast<double>(nominal.count()) * m_factor(m_random)));
    }

private:
    std::mt19937_64 m_random{0x5eedU};  // a fixed seed: a run draws the same times as the last
    std::uniform_real_distribution<double> m_factor{0.5, 1.5};
};

// ---- clocks ----------------------------------------------------------------------------

#if defined(_WIN32)
int64_t filetime_ns(const FILETIME& time) {
    const auto ticks = (static_cast<uint64_t>(time.dwHighDateTime) << 32U) | time.dwLowDateTime;
    return static_cast<int64_t>(ticks) * 100;  // FILETIME counts 100 ns
}
/// The CPU time of the calling thread. Windows counts it at the scheduler's tick.
int64_t thread_cpu_ns() {
    FILETIME created{};
    FILETIME exited{};
    FILETIME kernel{};
    FILETIME user{};
    GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user);
    return filetime_ns(kernel) + filetime_ns(user);
}
/// The CPU time of every thread of the process.
int64_t process_cpu_ns() {
    FILETIME created{};
    FILETIME exited{};
    FILETIME kernel{};
    FILETIME user{};
    GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user);
    return filetime_ns(kernel) + filetime_ns(user);
}
#else
int64_t timespec_ns(const timespec& time) {
    return (static_cast<int64_t>(time.tv_sec) * 1'000'000'000) + time.tv_nsec;
}
/// The CPU time of the calling thread.
int64_t thread_cpu_ns() {
    timespec time{};
    // NOLINTNEXTLINE(misc-include-cleaner) glibc defines the clock ids in <bits/time.h>
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
    return timespec_ns(time);
}
/// The CPU time of every thread of the process.
int64_t process_cpu_ns() {
    timespec time{};
    // NOLINTNEXTLINE(misc-include-cleaner) glibc defines the clock ids in <bits/time.h>
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &time);
    return timespec_ns(time);
}
#endif

/// Waits until `until`, by a sleep that ends k_spin_margin early and a spin, so that the probe's
/// own waits end where they should whatever the OS's sleep does.
void wait_until(Clock::time_point until) {
    const Clock::time_point now = Clock::now();
    if (until - now > k_spin_margin) { std::this_thread::sleep_until(until - k_spin_margin); }
    while (Clock::now() < until) {}
}

// ---- statistics ------------------------------------------------------------------------

/// p50, p99 and max of a sample (nearest rank), and its mean.
struct Summary {
    size_t m_events = 0;
    double m_p50 = 0.0;
    double m_p99 = 0.0;
    double m_max = 0.0;
    double m_mean = 0.0;
};

Summary summarise(std::vector<double> sample) {
    Summary summary;
    summary.m_events = sample.size();
    if (sample.empty()) { return summary; }
    std::ranges::sort(sample);
    const auto rank = [&sample](double quantile) {
        const auto index =
            static_cast<size_t>(std::ceil(quantile * static_cast<double>(sample.size())));
        return sample[std::clamp<size_t>(index, 1, sample.size()) - 1];
    };
    summary.m_p50 = rank(0.50);
    summary.m_p99 = rank(0.99);
    summary.m_max = sample.back();
    double sum = 0.0;
    for (const double value : sample) { sum += value; }
    summary.m_mean = sum / static_cast<double>(sample.size());
    return summary;
}

// ---- shapes ----------------------------------------------------------------------------

/// What one run measures: a schedule, the BLOCKING reference, or the standard library's
/// semaphore.
struct Shape {
    std::string m_name;
    bool m_blocking = false;
    /// The driver-thread wait on std::binary_semaphore instead of anira::Semaphore (with
    /// m_blocking): the completion, driver_cpu and deadline metrics alone.
    bool m_std = false;
    BackoffSchedule m_schedule = anira::detail::k_backoff_schedule;
};

std::string format_us(nanoseconds time) {
    const double micros = static_cast<double>(time.count()) / k_ns_per_us;
    std::string text = std::to_string(micros);
    // "100.000000" -> "100", "0.500000" -> "0.5"
    if (text.find('.') != std::string::npos) {
        while (text.back() == '0') { text.pop_back(); }
        if (text.back() == '.') { text.pop_back(); }
    }
    return text;
}

std::string spell(const BackoffSchedule& schedule) {
    return std::to_string(schedule.m_immediate) + ":" + std::to_string(schedule.m_paused) + ":" +
           (schedule.m_yield ? "1" : "0") + ":" + format_us(schedule.m_first_sleep) + ":" +
           std::to_string(schedule.m_factor) + ":" + format_us(schedule.m_cap);
}

/// The fields of a shape's spelling, split at ':'.
std::vector<std::string> split(std::string_view text, char separator) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t end = text.find(separator, start);
        fields.emplace_back(text.substr(start, end - start));
        if (end == std::string_view::npos) { break; }
        start = end + 1;
    }
    return fields;
}

std::optional<double> parse_number(const std::string& text) {
    if (text.empty()) { return std::nullopt; }
    char* end = nullptr;
    const double value = std::strtod(text.c_str(), &end);
    if (end != text.c_str() + text.size() || !std::isfinite(value) || value < 0.0) {
        return std::nullopt;
    }
    return value;
}

/// The library's schedule, by its spelling.
Shape library_shape() {
    return Shape{.m_name = spell(anira::detail::k_backoff_schedule),
                 .m_schedule = anira::detail::k_backoff_schedule};
}

/// The BLOCKING reference.
Shape blocking_shape() {
    return Shape{.m_name = "blocking", .m_blocking = true};
}

std::optional<Shape> parse_shape(const std::string& text) {
    if (text == "blocking") { return blocking_shape(); }
#if defined(__cpp_lib_semaphore)
    if (text == "std") { return Shape{.m_name = "std", .m_blocking = true, .m_std = true}; }
#endif
    if (text == "library") { return library_shape(); }
    const std::vector<std::string> fields = split(text, ':');
    if (fields.size() != 6) { return std::nullopt; }
    std::vector<double> values;
    for (const std::string& field : fields) {
        const std::optional<double> value = parse_number(field);
        if (!value) { return std::nullopt; }
        values.push_back(*value);
    }
    const auto micros = [](double value) {
        return nanoseconds(static_cast<int64_t>(std::llround(value * k_ns_per_us)));
    };
    const BackoffSchedule schedule{.m_immediate = static_cast<int>(values[0]),
                                   .m_paused = static_cast<int>(values[1]),
                                   .m_yield = values[2] != 0.0,
                                   .m_first_sleep = micros(values[3]),
                                   .m_factor = static_cast<int>(values[4]),
                                   .m_cap = micros(values[5])};
    if (schedule.m_factor < 1 || schedule.m_first_sleep.count() <= 0 ||
        schedule.m_cap.count() <= 0) {
        return std::nullopt;
    }
    return Shape{.m_name = spell(schedule), .m_schedule = schedule};
}

// ---- the output ------------------------------------------------------------------------

class Csv {
public:
    Csv(std::FILE* file, std::string machine) : m_file(file), m_machine(std::move(machine)) {
        std::fprintf(m_file, "machine,shape,metric,condition,events,p50,p99,max,mean,unit\n");
    }
    void row(const Shape& shape,
             const char* metric,
             const std::string& condition,
             const Summary& summary,
             const char* unit) {
        std::fprintf(m_file,
                     "%s,%s,%s,%s,%zu,%.3f,%.3f,%.3f,%.3f,%s\n",
                     m_machine.c_str(),
                     shape.m_name.c_str(),
                     metric,
                     condition.c_str(),
                     summary.m_events,
                     summary.m_p50,
                     summary.m_p99,
                     summary.m_max,
                     summary.m_mean,
                     unit);
        std::fflush(m_file);
        std::fprintf(stderr,
                     "%-22s %-10s %-18s n=%-5zu p50=%10.3f p99=%10.3f max=%10.3f mean=%10.3f %s\n",
                     shape.m_name.c_str(),
                     metric,
                     condition.c_str(),
                     summary.m_events,
                     summary.m_p50,
                     summary.m_p99,
                     summary.m_max,
                     summary.m_mean,
                     unit);
    }
    void comment(const std::string& text) { std::fprintf(m_file, "# %s\n", text.c_str()); }

private:
    std::FILE* m_file;
    std::string m_machine;
};

/// The samples of every shape, metric and condition, gathered over the rounds (--rounds) and
/// written once all ran: a round runs every shape in turn, so a load that comes and goes falls on
/// every shape alike.
class Samples {
public:
    void add(const Shape& shape,
             const char* metric,
             const std::string& condition,
             const char* unit,
             const std::vector<double>& values) {
        const std::string key = shape.m_name + "\n" + metric + "\n" + condition;
        auto found = std::ranges::find(m_keys, key);
        if (found == m_keys.end()) {
            m_keys.push_back(key);
            m_series.push_back(Series{.m_shape = shape,
                                      .m_metric = metric,
                                      .m_condition = condition,
                                      .m_unit = unit});
            found = std::prev(m_keys.end());
        }
        std::vector<double>& series =
            m_series[static_cast<size_t>(found - m_keys.begin())].m_values;
        series.insert(series.end(), values.begin(), values.end());
    }

    void write(Csv& csv) const {
        for (const Series& series : m_series) {
            csv.row(series.m_shape,
                    series.m_metric,
                    series.m_condition,
                    summarise(series.m_values),
                    series.m_unit);
        }
    }

private:
    struct Series {
        Shape m_shape;
        const char* m_metric = "";
        std::string m_condition;
        const char* m_unit = "";
        std::vector<double> m_values;
    };
    std::vector<std::string> m_keys;
    std::vector<Series> m_series;
};

std::string condition(const char* key, double value) {
    std::string text = std::to_string(value);
    if (text.find('.') != std::string::npos) {
        while (text.back() == '0') { text.pop_back(); }
        if (text.back() == '.') { text.pop_back(); }
    }
    return std::string(key) + "=" + text;
}

// ---- the stand-in session --------------------------------------------------------------

/// A session of no tensors, no processor and no engine, over the probe's own queue: what a
/// placeholder job needs (the session's count of jobs in flight). Its producer holds the blocks
/// for one job in the queue (Core::reserve_inference_capacity's reservation), so every enqueue
/// below is the real-time path's try_enqueue, which never allocates.
class StandInSession {
public:
    explicit StandInSession(InferenceQueue& queue)
        : m_queue(queue)
        , m_session(std::make_shared<SessionElement>(0,
                                                     m_runner,
                                                     std::vector<size_t>{},
                                                     m_derived,
                                                     m_hard,
                                                     1,
                                                     moodycamel::ProducerToken(queue))) {}

    /// Reserves the producer's blocks: one placeholder, which a running inference thread takes.
    bool reserve() {
        const size_t count = anira::detail::reservation_size<InferenceQueue>(1);
        m_session->m_active_inferences->fetch_add(static_cast<int>(count));
        if (!anira::detail::reserve_capacity(m_queue,
                                             m_session->m_producer_token,
                                             count,
                                             placeholder())) {
            m_session->m_active_inferences->fetch_sub(static_cast<int>(count));
            return false;
        }
        anira::scheduler::InferenceThread::notify_work();
        wait_for_pickup();
        return true;
    }

    /// One placeholder into the queue, counted first, as the library's dispatch does.
    bool submit() {
        m_session->m_active_inferences->fetch_add(1, std::memory_order::seq_cst);
        if (!m_queue.try_enqueue(m_session->m_producer_token, placeholder())) {
            m_session->m_active_inferences->fetch_sub(1, std::memory_order::release);
            return false;
        }
        anira::scheduler::InferenceThread::notify_work();
        return true;
    }

    /// Spins until an inference thread took every job of the session.
    void wait_for_pickup() const {
        while (m_session->m_active_inferences->load(std::memory_order::acquire) != 0) {}
    }

private:
    InferenceData placeholder() const {
        return InferenceData{.m_session = m_session, .m_thread_safe_struct = nullptr};
    }

    InferenceQueue& m_queue;
    anira::capi::Ports m_inputs{0};
    anira::capi::Ports m_outputs{0};
    anira::capi::ProcessorRunner m_runner{nullptr, m_inputs, m_outputs};
    anira::capi::Derived m_derived;
    anira::capi::HardContract m_hard;
    std::shared_ptr<SessionElement> m_session;
};

anira_wait_strategy strategy_of(const Shape& shape) {
    return shape.m_blocking ? ANIRA_WAIT_BLOCKING : ANIRA_WAIT_SPIN_BACKOFF;
}

// ---- pickup and gap_cpu ----------------------------------------------------------------

struct Budget {
    int m_events = 1000;
    double m_seconds = 60.0;
    int m_rounds = 1;

    /// The events one round gives a condition whose event takes about `per_event_ms`: of
    /// m_events, or as many as fit m_seconds (at least 10), the round's share.
    [[nodiscard]] int events_for(double per_event_ms) const {
        int total = m_events;
        if (per_event_ms > 0.0) {
            const double fit = m_seconds * 1e3 / per_event_ms;
            total = std::max(10, std::min(m_events, static_cast<int>(fit)));
        }
        return (total + m_rounds - 1) / m_rounds;
    }
};

void measure_pickup(Samples& samples,
                    const Shape& shape,
                    const std::vector<double>& gaps_ms,
                    const Budget& budget) {
    Jitter jitter;
    InferenceQueue queue{0};
    StandInSession session(queue);
    anira::scheduler::InferenceThread thread(queue, strategy_of(shape), shape.m_schedule);
    if (!thread.start()) {
        std::fprintf(stderr, "pickup: the inference thread did not start\n");
        return;
    }
    if (!session.reserve()) {
        std::fprintf(stderr, "pickup: the queue's reservation failed\n");
        thread.stop();
        return;
    }
    for (const double gap_ms : gaps_ms) {
        const nanoseconds gap(static_cast<int64_t>(gap_ms * k_ns_per_ms));
        const int events = budget.events_for(gap_ms);
        std::vector<double> pickup_us;
        std::vector<double> cpu_percent;
        pickup_us.reserve(static_cast<size_t>(events));
        cpu_percent.reserve(static_cast<size_t>(events));
        Clock::time_point last = Clock::now();
        for (int event = -k_warmup_events; event < events; ++event) {
            const int64_t process_before = process_cpu_ns();
            const int64_t own_before = thread_cpu_ns();
            wait_until(last + jitter(gap));
            const Clock::time_point submitted = Clock::now();
            if (!session.submit()) {
                std::fprintf(stderr, "pickup: the queue refused a job\n");
                break;
            }
            session.wait_for_pickup();
            const Clock::time_point taken = Clock::now();
            const int64_t own_after = thread_cpu_ns();
            const int64_t process_after = process_cpu_ns();
            if (event >= 0) {
                pickup_us.push_back(static_cast<double>((taken - submitted).count()) / k_ns_per_us);
                const auto wall = static_cast<double>((taken - last).count());
                const auto others = static_cast<double>((process_after - process_before) -
                                                        (own_after - own_before));
                cpu_percent.push_back(wall > 0.0 ? std::max(0.0, others) / wall * k_percent : 0.0);
            }
            last = taken;
        }
        samples.add(shape, "pickup", condition("gap_ms", gap_ms), "us", pickup_us);
        samples.add(shape, "gap_cpu", condition("gap_ms", gap_ms), "%core", cpu_percent);
    }
    thread.stop();
}

// ---- completion, driver_cpu and deadline -----------------------------------------------

/// The completion the driver thread waits for: a flag (SPIN_BACKOFF) or a semaphore (the
/// BLOCKING reference: anira's, or the standard library's for the std shape), set by the
/// completer thread at a time the waiter names.
class Completer {
public:
    explicit Completer(const Shape& shape) : m_blocking(shape.m_blocking), m_std(shape.m_std) {
        m_thread = std::thread([this] { run(); });
    }
    ~Completer() {
        m_quit.store(true, std::memory_order::release);
        m_thread.join();
    }
    Completer(const Completer&) = delete;
    Completer& operator=(const Completer&) = delete;
    Completer(Completer&&) = delete;
    Completer& operator=(Completer&&) = delete;

    /// Arms the completion for `at` (Clock ticks), or never.
    void arm(std::optional<Clock::time_point> at) {
        m_done.store(false, std::memory_order::relaxed);
        if (!at) { return; }
        m_completed_ns.store(0, std::memory_order::relaxed);
        m_at_ns.store(at->time_since_epoch().count(), std::memory_order::release);
    }
    /// The time of the completion's store, once the waiter saw it.
    [[nodiscard]] Clock::time_point completed() const {
        while (m_completed_ns.load(std::memory_order::acquire) == 0) {}
        return Clock::time_point(nanoseconds(m_completed_ns.load(std::memory_order::acquire)));
    }

    [[nodiscard]] const std::atomic<bool>& done() const { return m_done; }
    anira::Semaphore& semaphore() { return m_semaphore; }
#if defined(__cpp_lib_semaphore)
    std::binary_semaphore& std_semaphore() { return m_std_semaphore; }
#endif

private:
    void run() {
        while (!m_quit.load(std::memory_order::acquire)) {
            const int64_t at = m_at_ns.exchange(0, std::memory_order::acq_rel);
            if (at == 0) { continue; }
            const Clock::time_point when{nanoseconds(at)};
            while (Clock::now() < when) {}
            const Clock::time_point stored = Clock::now();
            if (m_std) {
#if defined(__cpp_lib_semaphore)
                m_std_semaphore.release();
#endif
            } else if (m_blocking) {
                m_semaphore.release();
            } else {
                m_done.store(true, std::memory_order::release);
            }
            m_completed_ns.store(stored.time_since_epoch().count(), std::memory_order::release);
        }
    }

    bool m_blocking;
    bool m_std;
    std::atomic<bool> m_quit{false};
    std::atomic<bool> m_done{false};
    std::atomic<int64_t> m_at_ns{0};
    std::atomic<int64_t> m_completed_ns{0};
    anira::Semaphore m_semaphore;
#if defined(__cpp_lib_semaphore)
    std::binary_semaphore m_std_semaphore{0};
#endif
    std::thread m_thread;
};

/// The stand-in for Core::wait_for_chunk's SPIN_BACKOFF branch (see the file's comment): polls
/// the flag with a Backoff of the schedule, no sleep past the deadline. Whether it completed.
bool spin_wait(const std::atomic<bool>& done,
               Clock::time_point deadline,
               const BackoffSchedule& schedule) {
    Backoff backoff(schedule);
    while (!done.load(std::memory_order::acquire)) {
        const Clock::time_point now = Clock::now();
        if (now >= deadline) { return false; }
        const nanoseconds left = deadline - now;
        if (backoff.in_last_phase() && backoff.next_sleep() > left) {
            if (schedule.m_yield) { std::this_thread::yield(); }
            std::this_thread::sleep_for(left);
            continue;
        }
        backoff.pause();
    }
    return true;
}

/// One driver-thread wait by the shape: until the completion or the deadline.
bool driver_wait(const Shape& shape, Completer& completer, Clock::time_point deadline) {
#if defined(__cpp_lib_semaphore)
    if (shape.m_std) { return completer.std_semaphore().try_acquire_until(deadline); }
#endif
    if (shape.m_blocking) { return completer.semaphore().try_acquire_until(deadline); }
    return spin_wait(completer.done(), deadline, shape.m_schedule);
}

void measure_completion(Samples& samples,
                        const Shape& shape,
                        const std::vector<double>& after_ms,
                        const Budget& budget) {
    Jitter jitter;
    Completer completer(shape);
    // A deadline far behind every completion: the wait ends by the completion.
    constexpr nanoseconds k_far = std::chrono::seconds(10);
    for (const double after : after_ms) {
        const nanoseconds delay(static_cast<int64_t>(after * k_ns_per_ms));
        const int events = budget.events_for(after);
        std::vector<double> overshoot_us;
        std::vector<double> cpu_percent;
        for (int event = -k_warmup_events; event < events; ++event) {
            const Clock::time_point start = Clock::now();
            completer.arm(start + jitter(delay));
            const int64_t cpu_before = thread_cpu_ns();
            const bool completed = driver_wait(shape, completer, start + k_far);
            const Clock::time_point returned = Clock::now();
            const int64_t cpu_after = thread_cpu_ns();
            if (!completed) {
                std::fprintf(stderr, "completion: a wait ran to its deadline\n");
                break;
            }
            const Clock::time_point stored = completer.completed();
            if (event < 0) { continue; }
            overshoot_us.push_back(static_cast<double>((returned - stored).count()) / k_ns_per_us);
            const auto wall = static_cast<double>((returned - start).count());
            cpu_percent.push_back(
                wall > 0.0 ? static_cast<double>(cpu_after - cpu_before) / wall * k_percent : 0.0);
        }
        samples.add(shape, "completion", condition("after_ms", after), "us", overshoot_us);
        samples.add(shape, "driver_cpu", condition("after_ms", after), "%core", cpu_percent);
    }
}

void measure_deadline(Samples& samples,
                      const Shape& shape,
                      const std::vector<double>& deadlines_ms,
                      const Budget& budget) {
    Jitter jitter;
    Completer completer(shape);
    for (const double deadline_ms : deadlines_ms) {
        const nanoseconds timeout(static_cast<int64_t>(deadline_ms * k_ns_per_ms));
        const int events = budget.events_for(deadline_ms);
        std::vector<double> overshoot_us;
        for (int event = -k_warmup_events; event < events; ++event) {
            completer.arm(std::nullopt);
            const Clock::time_point deadline = Clock::now() + jitter(timeout);
            const bool completed = driver_wait(shape, completer, deadline);
            const Clock::time_point returned = Clock::now();
            if (completed) {
                std::fprintf(stderr, "deadline: a wait completed without a completion\n");
                break;
            }
            if (event >= 0) {
                overshoot_us.push_back(static_cast<double>((returned - deadline).count()) /
                                       k_ns_per_us);
            }
        }
        samples.add(shape, "deadline", condition("deadline_ms", deadline_ms), "us", overshoot_us);
    }
}

// ---- std_spin --------------------------------------------------------------------------

#if defined(__GLIBCXX__)
/// How long libstdc++'s timed semaphore wait spins before its backoff policy first reads the
/// clock (see the file's comment): __atomic_spin's 16 rounds of the semaphore's load, then a
/// CPU pause hint in rounds 1 to 12 on x86_64 and a sched_yield in every other round. The policy
/// hands the wait to the futex only when they took 4 us or less.
void measure_std_spin(Samples& samples, const Shape& shape, const Budget& budget) {
    constexpr int k_rounds = 16;
    constexpr int k_relaxed_rounds = 12;  // __atomic_spin_count_relax
    const std::atomic<int> word{0};
    std::vector<double> spin_us;
    const int events = budget.events_for(0.0);
    spin_us.reserve(static_cast<size_t>(events));
    for (int event = -k_warmup_events; event < events; ++event) {
        const Clock::time_point start = Clock::now();
        for (int round = 0; round < k_rounds; ++round) {
            if (word.load(std::memory_order::acquire) != 0) { break; }
#if defined(__x86_64__)
            if (round < k_relaxed_rounds) {
                __builtin_ia32_pause();
                continue;
            }
#endif
            sched_yield();
        }
        const Clock::time_point end = Clock::now();
        if (event >= 0) {
            spin_us.push_back(static_cast<double>((end - start).count()) / k_ns_per_us);
        }
    }
    samples.add(shape, "std_spin", condition("rounds", k_rounds), "us", spin_us);
}
#endif

// ---- idle_cpu --------------------------------------------------------------------------

void measure_idle(Samples& samples,
                  const Shape& shape,
                  const std::vector<unsigned int>& counts,
                  double seconds) {
    for (const unsigned int count : counts) {
        InferenceQueue queue{0};
        std::vector<std::unique_ptr<anira::scheduler::InferenceThread>> threads;
        for (unsigned int i = 0; i < count; ++i) {
            threads.push_back(
                std::make_unique<anira::scheduler::InferenceThread>(queue,
                                                                    strategy_of(shape),
                                                                    shape.m_schedule));
            if (!threads.back()->start()) {
                std::fprintf(stderr, "idle: an inference thread did not start\n");
                return;
            }
        }
        std::this_thread::sleep_for(k_idle_settle);
        const auto windows = static_cast<int>(
            std::llround(seconds * 1e9 / static_cast<double>(k_idle_window.count())));
        std::vector<double> rates;
        int64_t process_last = process_cpu_ns();
        int64_t own_last = thread_cpu_ns();
        Clock::time_point last = Clock::now();
        for (int window = 0; window < windows; ++window) {
            std::this_thread::sleep_until(last + k_idle_window);
            const int64_t process_now = process_cpu_ns();
            const int64_t own_now = thread_cpu_ns();
            const Clock::time_point now = Clock::now();
            const auto wall = static_cast<double>((now - last).count());
            const auto others =
                static_cast<double>((process_now - process_last) - (own_now - own_last));
            rates.push_back(std::max(0.0, others) / wall / count * k_percent);
            process_last = process_now;
            own_last = own_now;
            last = now;
        }
        for (const auto& thread : threads) { thread->request_stop(); }
        threads.clear();  // joins
        samples.add(shape, "idle_cpu", condition("threads", count), "%core", rates);
    }
}

// ---- the command line ------------------------------------------------------------------

std::optional<std::vector<double>> parse_list(const std::string& text) {
    std::vector<double> values;
    for (const std::string& field : split(text, ',')) {
        const std::optional<double> value = parse_number(field);
        if (!value) { return std::nullopt; }
        values.push_back(*value);
    }
    return values;
}

std::string default_machine() {
    std::string os = "unknown";
#if defined(_WIN32)
    os = "windows";
#elif defined(__APPLE__)
    os = "macos";
#elif defined(__linux__)
    os = "linux";
#endif
#if defined(__x86_64__) || defined(_M_X64) || defined(_M_AMD64)
    return os + "-x86_64";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return os + "-arm64";
#else
    return os;
#endif
}

void usage() {
    std::fprintf(
        stderr,
        "usage: anira_backoff_probe [--shape S]... [options]\n"
        "  --shape S          immediate:paused:yield:first_sleep_us:factor:cap_us, 'library'\n"
        "                     (the library's schedule), 'blocking' (the reference) or 'std'\n"
        "                     (the driver-thread wait on std::binary_semaphore);\n"
        "                     default: library and blocking\n"
        "  --metrics LIST     of pickup,completion,deadline,idle (default all)\n"
        "  --gaps MS,...      pickup's idle gaps (default 0,0.1,1,10,100,1000)\n"
        "  --after MS,...     completion's delays (default 0.01,0.1,1,10)\n"
        "  --deadlines MS,... deadline's timeouts (default 1,10)\n"
        "  --idle-threads N,..  idle_cpu's thread counts, 0 = the library's default (default "
        "1,4,0)\n"
        "  --idle-seconds S   idle_cpu's time per count (default 10)\n"
        "  --events N         events per condition (default 1000)\n"
        "  --budget S         the most seconds a condition takes, which shortens the long ones\n"
        "                     (default 60)\n"
        "  --rounds N         split every condition's events and idle time into N rounds, each\n"
        "                     running every shape in turn, so that a passing load falls on all\n"
        "                     shapes alike (default 1)\n"
        "  --machine NAME     the CSV's machine column (default os-arch)\n"
        "  --out FILE         the CSV (default stdout)\n");
}

struct Options {
    std::vector<Shape> m_shapes;
    bool m_pickup = true;
    bool m_completion = true;
    bool m_deadline = true;
    bool m_idle = true;
    std::vector<double> m_gaps{0.0, 0.1, 1.0, 10.0, 100.0, 1000.0};
    std::vector<double> m_after{0.01, 0.1, 1.0, 10.0};
    std::vector<double> m_deadlines{1.0, 10.0};
    std::vector<unsigned int> m_idle_threads{1, 4, 0};
    double m_idle_seconds = 10.0;
    Budget m_budget;
    std::string m_machine = default_machine();
    std::string m_out;
};

std::optional<Options> parse(const std::vector<std::string>& args) {
    Options options;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& arg = args[i];
        if (i + 1 >= args.size()) { return std::nullopt; }
        const std::string& value = args[++i];
        if (arg == "--shape") {
            const std::optional<Shape> shape = parse_shape(value);
            if (!shape) { return std::nullopt; }
            options.m_shapes.push_back(*shape);
        } else if (arg == "--metrics") {
            options.m_pickup = options.m_completion = options.m_deadline = options.m_idle = false;
            for (const std::string& metric : split(value, ',')) {
                if (metric == "pickup") {
                    options.m_pickup = true;
                } else if (metric == "completion") {
                    options.m_completion = true;
                } else if (metric == "deadline") {
                    options.m_deadline = true;
                } else if (metric == "idle") {
                    options.m_idle = true;
                } else {
                    return std::nullopt;
                }
            }
        } else if (arg == "--gaps" || arg == "--after" || arg == "--deadlines" ||
                   arg == "--idle-threads") {
            std::optional<std::vector<double>> list = parse_list(value);
            if (!list) { return std::nullopt; }
            if (arg == "--gaps") {
                options.m_gaps = *list;
            } else if (arg == "--after") {
                options.m_after = *list;
            } else if (arg == "--deadlines") {
                options.m_deadlines = *list;
            } else {
                options.m_idle_threads.clear();
                for (const double count : *list) {
                    options.m_idle_threads.push_back(static_cast<unsigned int>(count));
                }
            }
        } else if (arg == "--idle-seconds" || arg == "--events" || arg == "--budget" ||
                   arg == "--rounds") {
            const std::optional<double> number = parse_number(value);
            if (!number) { return std::nullopt; }
            if (arg == "--idle-seconds") {
                options.m_idle_seconds = *number;
            } else if (arg == "--events") {
                options.m_budget.m_events = static_cast<int>(*number);
            } else if (arg == "--rounds") {
                options.m_budget.m_rounds = std::max(1, static_cast<int>(*number));
            } else {
                options.m_budget.m_seconds = *number;
            }
        } else if (arg == "--machine") {
            options.m_machine = value;
        } else if (arg == "--out") {
            options.m_out = value;
        } else {
            return std::nullopt;
        }
    }
    if (options.m_shapes.empty()) {
        options.m_shapes.push_back(library_shape());
        options.m_shapes.push_back(blocking_shape());
    }
    for (unsigned int& count : options.m_idle_threads) {
        if (count == 0) { count = anira::Core::default_num_threads(); }
    }
    return options;
}

int run(const Options& options) {
    std::FILE* file = stdout;
    if (!options.m_out.empty()) {
        file = std::fopen(options.m_out.c_str(), "w");
        if (file == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", options.m_out.c_str());
            return 2;
        }
    }
    // The probe's thread drives the jobs and waits as a host's audio thread does: at real-time
    // priority where the system grants it (the inference threads ask for it too).
    const bool realtime =
        thl::core::Thread::set_current_priority(thl::core::ThreadPriority::RealTime);
    Csv csv(file, options.m_machine);
    csv.comment("anira_backoff_probe; hardware threads " +
                std::to_string(std::thread::hardware_concurrency()) + "; real-time priority " +
                (realtime ? "granted" : "denied") + "; library schedule " +
                spell(anira::detail::k_backoff_schedule));
    const Budget& budget = options.m_budget;
    const double idle_seconds = options.m_idle_seconds / budget.m_rounds;
    Samples samples;
    for (int round = 0; round < budget.m_rounds; ++round) {
        for (const Shape& shape : options.m_shapes) {
            std::fprintf(stderr,
                         "round %d of %d: %s\n",
                         round + 1,
                         budget.m_rounds,
                         shape.m_name.c_str());
            // The std shape is a driver-thread wait alone: no inference thread waits on it.
            if (options.m_pickup && !shape.m_std) {
                measure_pickup(samples, shape, options.m_gaps, budget);
            }
            if (options.m_completion) {
                measure_completion(samples, shape, options.m_after, budget);
            }
            if (options.m_deadline) {
                measure_deadline(samples, shape, options.m_deadlines, budget);
            }
            if (options.m_idle && !shape.m_std) {
                measure_idle(samples, shape, options.m_idle_threads, idle_seconds);
            }
#if defined(__GLIBCXX__)
            if (shape.m_std) { measure_std_spin(samples, shape, budget); }
#endif
        }
    }
    samples.write(csv);
    if (file != stdout) { std::fclose(file); }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        const std::optional<Options> options = parse(args);
        if (!options) {
            usage();
            return 2;
        }
        return run(*options);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "anira_backoff_probe: %s\n", e.what());
        return 1;
    } catch (...) {
        std::fprintf(stderr, "anira_backoff_probe: an unknown exception\n");
        return 1;
    }
}
