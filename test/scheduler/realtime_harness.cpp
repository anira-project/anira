/*
 * anira_realtime_harness: how many blocks a host paced at its device period misses on the
 * machine it runs on, and how long its calls take. Not a test and not registered with ctest: a
 * measurement, run by hand (contributing/testing.rst), as the backoff probe is.
 *
 * The host: --hosts threads, each an audio callback woken at its block's period (an absolute
 * sleep, as a device's callback comes; every host on the same phase, the worst case for the
 * inference threads), which processes --sessions Hard handlers in turn per block, each
 * anira::InferenceHandler::process() with one block of --block samples at --rate. The model: one
 * mono Streamed input and output of --block samples (the window is the block), on an engine of
 * the harness's that needs no model file and spins its inference for --load times the block's
 * period of the thread's CPU time (so that a preemption delays it as it would a model), copying
 * its input to its output. With --spike-every N one inference of every Nth block spins
 * --spike-factor times as long: a transient overload of a known size, on the same blocks on both
 * sides of a comparison. The handlers run under worker execution (the engine makes no real-time
 * promise) on --threads realtime threads of one context, which idle under --wait (and run at
 * SCHED_FIFO --thread-fifo where the release lets a host set it), with the latency their prepare
 * computes.
 *
 * Each block's samples are its call's index plus one, so that a block delivered on time carries
 * the index of the call its latency names: a block whose samples are anything else (zeros of a
 * miss or of a dropped hop, a stale result) is wrong, whatever its status said.
 *
 * Per run it writes one CSV row: the process calls counted (after --warmup seconds), the calls
 * that returned ANIRA_MISSED, the blocks delivered wrong (misses included), any other status
 * (errors), the callbacks counted, those that ran past their period (overruns), the periods the
 * host skipped behind one (a device drops them), and p50, p99 and max (nearest rank) of one
 * process() call, of one callback, and of a callback's wake past its period's start. The stderr
 * line says whether the host threads got their real-time class (--host-fifo, SCHED_FIFO on Linux
 * and macOS; without rtprio rights they run in the normal class), and the library's log what the
 * inference threads got. On Linux the host threads have a timer slack of 1 ns.
 *
 * It builds against anira 3.0.0-alpha.5 as well (that release's thread-count setter), so that one
 * source measures both sides of a change (#338: the run list against main's job queue).
 */
#include <anira/abi/enums.h>
#include <anira/abi/status.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <pthread.h>
#include <sched.h>
#include <time.h>  // NOLINT(modernize-deprecated-headers) clock_nanosleep and clock_gettime
#endif
#if defined(__linux__)
#include <linux/prctl.h>
#include <sys/prctl.h>
#endif

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::nanoseconds;

constexpr const char* k_engine_id = "org.anira.harness.busy";
constexpr double k_ns_per_s = 1e9;
constexpr double k_ns_per_us = 1e3;
/// A block's sample value is its call's index modulo this less one, plus one: 1 to 2^24 - 1, which
/// a float holds exactly.
constexpr int64_t k_index_modulo = 1 << 24;

/// The value of every sample of the block of call `index`.
float value_of(int64_t index) {
    return static_cast<float>((index % (k_index_modulo - 1)) + 1);
}

/// The calling thread's CPU time; the wall clock where the platform has no such clock here.
int64_t thread_cpu_ns() noexcept {
#if defined(__linux__) || defined(__APPLE__)
    timespec time{};
    // NOLINTNEXTLINE(misc-include-cleaner) <time.h>'s (glibc defines it in a bits header)
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time);
    return (static_cast<int64_t>(time.tv_sec) * 1'000'000'000) + time.tv_nsec;
#else
    return Clock::now().time_since_epoch().count();
#endif
}

// ---- the engine ------------------------------------------------------------------------

/// What an inference costs, shared by every session's engine: the base, and for one inference of
/// every m_spike_every-th block (whichever comes first) m_spike_factor times it.
struct Cost {
    nanoseconds m_base{0};
    int64_t m_spike_every = 0;
    double m_spike_factor = 8.0;
    std::atomic<int64_t> m_spiked_block{-1};

    /// The CPU time the inference of the block of call `index` spins.
    nanoseconds of(int64_t index) noexcept {
        if (m_spike_every <= 0 || index <= 0 || index % m_spike_every != 0) { return m_base; }
        if (m_spiked_block.exchange(index, std::memory_order_relaxed) == index) { return m_base; }
        return nanoseconds(
            static_cast<int64_t>(static_cast<double>(m_base.count()) * m_spike_factor));
    }
};

/// Spins its cost of the thread's CPU time, then copies its input to its output.
class BusyEngine final : public anira::Engine {
public:
    explicit BusyEngine(Cost& cost) : anira::Engine(k_engine_id), m_cost(cost) {}

    uint32_t flags() const noexcept override { return ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL; }

    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& /*info*/) override {
        return std::make_unique<Loaded>(m_cost);
    }

private:
    class Prepared final : public anira::Engine::Prepared {
    public:
        explicit Prepared(Cost& cost) : m_cost(cost) {}

        anira_status process(anira::EngineContext& ctx) noexcept override {
            const anira::Tensor& in = ctx.inputs()[0];
            const anira::Tensor& out = ctx.outputs()[0];
            const float* source = in.data_f32();
            float* target = out.data_f32();
            if (source == nullptr || target == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            // The block's call index from its first sample (0 for the warm-up's zeros).
            const auto index = static_cast<int64_t>(source[0]) - 1;
            const int64_t until = thread_cpu_ns() + m_cost.of(index).count();
            std::copy_n(source, in.num_elements(), target);
            while (thread_cpu_ns() < until) {}
            return ANIRA_OK;
        }

    private:
        Cost& m_cost;
    };

    class Loaded final : public anira::Engine::Loaded {
    public:
        explicit Loaded(Cost& cost) : m_cost(cost) {}

        std::unique_ptr<anira::Engine::Prepared> prepare(
            const anira::PrepareInfo& /*info*/) override {
            return std::make_unique<Prepared>(m_cost);
        }

    private:
        Cost& m_cost;
    };

    Cost& m_cost;
};

// ---- statistics ------------------------------------------------------------------------

/// p50, p99 and max of a sample, nearest rank (as the backoff probe's).
struct Summary {
    double m_p50 = 0.0;
    double m_p99 = 0.0;
    double m_max = 0.0;
};

Summary summarise(std::vector<double> sample) {
    Summary summary;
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
    return summary;
}

// ---- the options -----------------------------------------------------------------------

struct Options {
    unsigned int m_hosts = 1;
    unsigned int m_sessions = 4;
    unsigned int m_block = 128;
    double m_rate = 48000.0;
    double m_load = 0.2;
    int64_t m_spike_every = 0;
    double m_spike_factor = 8.0;
    unsigned int m_threads = 2;
    anira_wait_strategy m_wait = ANIRA_WAIT_BLOCKING;
    int m_thread_fifo = 0;
    double m_seconds = 20.0;
    double m_warmup = 2.0;
    int m_host_fifo = 70;
    std::string m_label = "run";
    std::string m_out;
};

void usage() {
    std::fprintf(stderr,
                 "usage: anira_realtime_harness [options]\n"
                 "  --hosts N        host threads, each paced at its block's period (default 1)\n"
                 "  --sessions N     Hard handlers per host thread, processed in turn (default 4)\n"
                 "  --block N        samples per block and per inference (default 128)\n"
                 "  --rate HZ        the host's sample rate (default 48000)\n"
                 "  --load F         each inference's CPU time over the block's period (default "
                 "0.2)\n"
                 "  --spike-every N  one inference of every Nth block spins --spike-factor times\n"
                 "                   as long (default 0: none)\n"
                 "  --spike-factor F the spike's multiple of an inference's time (default 8)\n"
                 "  --threads N      the context's realtime threads, 1 or more (default 2)\n"
                 "  --wait W         their idle wait: blocking or spin (default blocking)\n"
                 "  --thread-fifo P  their SCHED_FIFO priority, 1 to 99 (default 0: the\n"
                 "                   library's; 3.0.0-alpha.5 sets 50 itself and refuses it)\n"
                 "  --seconds S      the time counted (default 20)\n"
                 "  --warmup S       the time run first and not counted (default 2)\n"
                 "  --host-fifo P    the host threads' SCHED_FIFO priority, 0 for none (default "
                 "70)\n"
                 "  --label NAME     the CSV's label column (default run)\n"
                 "  --out FILE       append the CSV row to FILE (default stdout)\n");
}

std::optional<double> number_of(const std::string& text) {
    try {
        size_t used = 0;
        const double value = std::stod(text, &used);
        if (used != text.size()) { return std::nullopt; }
        return value;
    } catch (const std::exception&) { return std::nullopt; }
}

std::optional<Options> parse(const std::vector<std::string>& args) {
    Options options;
    if (args.size() % 2 != 0) { return std::nullopt; }
    for (size_t i = 0; i + 1 < args.size(); i += 2) {
        const std::string& arg = args[i];
        const std::string& value = args[i + 1];
        if (arg == "--wait") {
            if (value == "blocking") {
                options.m_wait = ANIRA_WAIT_BLOCKING;
            } else if (value == "spin") {
                options.m_wait = ANIRA_WAIT_SPIN_BACKOFF;
            } else {
                return std::nullopt;
            }
            continue;
        }
        if (arg == "--label") {
            options.m_label = value;
            continue;
        }
        if (arg == "--out") {
            options.m_out = value;
            continue;
        }
        const std::optional<double> number = number_of(value);
        if (!number || *number < 0.0) { return std::nullopt; }
        if (arg == "--hosts") {
            options.m_hosts = static_cast<unsigned int>(*number);
        } else if (arg == "--sessions") {
            options.m_sessions = static_cast<unsigned int>(*number);
        } else if (arg == "--block") {
            options.m_block = static_cast<unsigned int>(*number);
        } else if (arg == "--rate") {
            options.m_rate = *number;
        } else if (arg == "--load") {
            options.m_load = *number;
        } else if (arg == "--spike-every") {
            options.m_spike_every = static_cast<int64_t>(*number);
        } else if (arg == "--spike-factor") {
            options.m_spike_factor = *number;
        } else if (arg == "--threads") {
            options.m_threads = static_cast<unsigned int>(*number);
        } else if (arg == "--thread-fifo") {
            options.m_thread_fifo = static_cast<int>(*number);
        } else if (arg == "--seconds") {
            options.m_seconds = *number;
        } else if (arg == "--warmup") {
            options.m_warmup = *number;
        } else if (arg == "--host-fifo") {
            options.m_host_fifo = static_cast<int>(*number);
        } else {
            return std::nullopt;
        }
    }
    if (options.m_hosts == 0 || options.m_sessions == 0 || options.m_block == 0 ||
        options.m_threads == 0 || options.m_rate <= 0.0 || options.m_thread_fifo > 99) {
        return std::nullopt;
    }
    return options;
}

// ---- the host --------------------------------------------------------------------------

/// The host thread's class: SCHED_FIFO at `priority` where the system grants it, and on Linux a
/// timer slack of 1 ns, as an audio thread's. Whether the real-time class was granted.
bool become_audio_thread(int priority) {
#if defined(__linux__)
    static_cast<void>(prctl(PR_SET_TIMERSLACK, 1UL, 0UL, 0UL, 0UL));
#endif
#if defined(__linux__) || defined(__APPLE__)
    if (priority <= 0) { return false; }
    // NOLINTNEXTLINE(misc-include-cleaner) <sched.h>'s (glibc defines it in a bits header)
    sched_param param{};
    param.sched_priority = priority;
    return pthread_setschedparam(pthread_self(), SCHED_FIFO, &param) == 0;
#else
    static_cast<void>(priority);
    return false;
#endif
}

/// Sleeps until `until`, an absolute time on the steady clock.
void sleep_until(Clock::time_point until) {
#if defined(__linux__)
    const auto since_epoch = until.time_since_epoch();
    const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(since_epoch);
    timespec time{};
    time.tv_sec = static_cast<time_t>(seconds.count());
    time.tv_nsec = static_cast<long>((since_epoch - seconds).count());
    // NOLINTNEXTLINE(misc-include-cleaner) <time.h>'s (glibc defines both in a bits header)
    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &time, nullptr) != 0) {}
#else
    std::this_thread::sleep_until(until);
#endif
}

/// One host thread's handlers and buffers, and what its callbacks saw. The vectors hold every
/// counted figure from the start (reserved before the loop): the paced thread allocates nothing.
struct Host {
    std::vector<std::unique_ptr<anira::InferenceHandler>> m_handlers;
    std::vector<float> m_in;
    std::vector<float> m_out;
    uint64_t m_calls = 0;
    uint64_t m_missed = 0;
    uint64_t m_wrong = 0;
    uint64_t m_errors = 0;
    uint64_t m_callbacks = 0;
    uint64_t m_overruns = 0;
    uint64_t m_skipped = 0;
    std::vector<double> m_call_us;
    std::vector<double> m_callback_us;
    std::vector<double> m_wake_us;
    bool m_realtime = false;
};

/// What every host's callbacks saw.
struct Totals {
    uint64_t m_calls = 0;
    uint64_t m_missed = 0;
    uint64_t m_wrong = 0;
    uint64_t m_errors = 0;
    uint64_t m_callbacks = 0;
    uint64_t m_overruns = 0;
    uint64_t m_skipped = 0;
    std::vector<double> m_call_us;
    std::vector<double> m_callback_us;
    std::vector<double> m_wake_us;
    bool m_realtime = true;

    void add(const Host& host) {
        m_calls += host.m_calls;
        m_missed += host.m_missed;
        m_wrong += host.m_wrong;
        m_errors += host.m_errors;
        m_callbacks += host.m_callbacks;
        m_overruns += host.m_overruns;
        m_skipped += host.m_skipped;
        m_call_us.insert(m_call_us.end(), host.m_call_us.begin(), host.m_call_us.end());
        m_callback_us.insert(m_callback_us.end(),
                             host.m_callback_us.begin(),
                             host.m_callback_us.end());
        m_wake_us.insert(m_wake_us.end(), host.m_wake_us.begin(), host.m_wake_us.end());
        m_realtime = m_realtime && host.m_realtime;
    }
};

/// Whether every sample of `block` is `value`.
bool all_equal(const std::vector<float>& block, float value) {
    return std::ranges::all_of(block, [value](float sample) { return sample == value; });
}

void run_host(Host& host,
              const Options& options,
              int64_t delay_blocks,
              Clock::time_point start,
              Clock::time_point end) {
    host.m_realtime = become_audio_thread(options.m_host_fifo);
    const nanoseconds period(
        static_cast<int64_t>(static_cast<double>(options.m_block) / options.m_rate * k_ns_per_s));
    const Clock::time_point counted_from =
        start + nanoseconds(static_cast<int64_t>(options.m_warmup * k_ns_per_s));
    const auto periods = static_cast<size_t>((end - start) / period) + 2;
    // Sized and touched here, then emptied: no allocation and no first touch of a page inside
    // the paced loop.
    host.m_call_us.resize(periods * options.m_sessions);
    host.m_callback_us.resize(periods);
    host.m_wake_us.resize(periods);
    host.m_call_us.clear();
    host.m_callback_us.clear();
    host.m_wake_us.clear();
    const std::array<int64_t, 2> shape = {1, static_cast<int64_t>(options.m_block)};
    const anira::Tensor in = anira::Tensor::from_host(host.m_in.data(), ANIRA_DTYPE_F32, shape);
    const anira::Tensor out = anira::Tensor::from_host(host.m_out.data(), ANIRA_DTYPE_F32, shape);
    int64_t index = 0;  // the stream's call index, every handler's the same
    Clock::time_point next = start;
    while (next < end) {
        sleep_until(next);
        const Clock::time_point woke = Clock::now();
        const bool counted = next >= counted_from;
        std::ranges::fill(host.m_in, value_of(index));
        for (const std::unique_ptr<anira::InferenceHandler>& handler : host.m_handlers) {
            // Zeros first: a call that wrote nothing fails the check.
            std::ranges::fill(host.m_out, 0.0F);
            const Clock::time_point before = Clock::now();
            size_t delivered = 0;
            const anira_status status = handler->process(in, 0, out, 0, &delivered);
            const Clock::time_point after = Clock::now();
            if (!counted) { continue; }
            ++host.m_calls;
            host.m_call_us.push_back(static_cast<double>((after - before).count()) / k_ns_per_us);
            if (status == ANIRA_MISSED) {
                ++host.m_missed;
            } else if (status != ANIRA_OK) {
                ++host.m_errors;
            }
            if (delay_blocks >= 0 && index >= delay_blocks &&
                !all_equal(host.m_out, value_of(index - delay_blocks))) {
                ++host.m_wrong;
            }
        }
        const Clock::time_point done = Clock::now();
        if (counted) {
            ++host.m_callbacks;
            host.m_callback_us.push_back(static_cast<double>((done - woke).count()) / k_ns_per_us);
            host.m_wake_us.push_back(static_cast<double>((woke - next).count()) / k_ns_per_us);
            if (done > next + period) { ++host.m_overruns; }
        }
        ++index;
        next += period;
        // A callback that ran past the next period's start: the device would have dropped the
        // periods it missed, so the host carries on at the next period still to come.
        while (next < done) {
            next += period;
            if (counted) { ++host.m_skipped; }
        }
    }
}

const char* wait_word(anira_wait_strategy wait) {
    return wait == ANIRA_WAIT_BLOCKING ? "blocking" : "spin";
}

/// The context's configuration: the realtime threads' count, idle wait and, where asked, FIFO
/// priority. Empty where this release cannot set what the options ask.
std::optional<anira::ContextConfig> context_config(const Options& options) {
    anira::ContextConfig config;
#if defined(ANIRA_THREAD_REALTIME)
    config.realtime_threads(options.m_threads).realtime_idle_wait(options.m_wait);
    if (options.m_thread_fifo > 0) {
        anira::ThreadPolicy policy;
        policy.priority = ANIRA_THREAD_PRIORITY_REALTIME;
        policy.linux_fifo_priority = options.m_thread_fifo;
        config.realtime_thread_policy(policy);
    }
#else
    // 3.0.0-alpha.5 (its build info carries ABI 0.0 as the release after it does, so the thread
    // groups' macro tells the two apart): one pool of inference threads, its count and idle wait
    // in one setter, at SCHED_FIFO 50 where granted, a priority it does not let a host set.
    if (options.m_thread_fifo > 0) {
        std::fprintf(stderr, "--thread-fifo: this release sets its threads' priority itself\n");
        return std::nullopt;
    }
    config.threads(options.m_threads, options.m_wait);
#endif
    return config;
}

/// Appends the run's CSV row to `file`, its header first where `header`.
void write_row(std::FILE* file,
               bool header,
               const Options& options,
               uint32_t latency,
               const Totals& total) {
    const Summary call = summarise(total.m_call_us);
    const Summary callback = summarise(total.m_callback_us);
    const Summary wake = summarise(total.m_wake_us);
    if (header) {
        std::fprintf(file,
                     "label,hosts,sessions,block,rate,load,spike_every,spike_factor,threads,wait,"
                     "thread_fifo,latency,calls,missed,wrong,errors,callbacks,overruns,skipped,"
                     "call_p50_us,call_p99_us,call_max_us,callback_p50_us,callback_p99_us,"
                     "callback_max_us,wake_p50_us,wake_p99_us,wake_max_us\n");
    }
    std::fprintf(file,
                 "%s,%u,%u,%u,%.0f,%.3f,%lld,%.1f,%u,%s,%d,%u,%llu,%llu,%llu,%llu,%llu,%llu,%llu,"
                 "%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f,%.1f\n",
                 options.m_label.c_str(),
                 options.m_hosts,
                 options.m_sessions,
                 options.m_block,
                 options.m_rate,
                 options.m_load,
                 static_cast<long long>(options.m_spike_every),
                 options.m_spike_factor,
                 options.m_threads,
                 wait_word(options.m_wait),
                 options.m_thread_fifo,
                 latency,
                 static_cast<unsigned long long>(total.m_calls),
                 static_cast<unsigned long long>(total.m_missed),
                 static_cast<unsigned long long>(total.m_wrong),
                 static_cast<unsigned long long>(total.m_errors),
                 static_cast<unsigned long long>(total.m_callbacks),
                 static_cast<unsigned long long>(total.m_overruns),
                 static_cast<unsigned long long>(total.m_skipped),
                 call.m_p50,
                 call.m_p99,
                 call.m_max,
                 callback.m_p50,
                 callback.m_p99,
                 callback.m_max,
                 wake.m_p50,
                 wake.m_p99,
                 wake.m_max);
}

int run(const Options& options) {
    Cost cost;
    cost.m_base = nanoseconds(static_cast<int64_t>(
        options.m_load * static_cast<double>(options.m_block) / options.m_rate * k_ns_per_s));
    cost.m_spike_every = options.m_spike_every;
    cost.m_spike_factor = options.m_spike_factor;
    std::optional<anira::ContextConfig> config = context_config(options);
    if (!config) { return 2; }
    anira::Context context{*config};

    anira::ModelConfig model;
    model.add_model(k_engine_id);
    const auto block = static_cast<int64_t>(options.m_block);
    model.input(anira::TensorSpec("audio_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                    .axis(0, ANIRA_AXIS_BATCH, 1)
                    .axis(1, ANIRA_AXIS_CHANNEL, 1)
                    .axis(2, ANIRA_AXIS_TIME, block));
    model.output(anira::TensorSpec("audio_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                     .axis(0, ANIRA_AXIS_BATCH, 1)
                     .axis(1, ANIRA_AXIS_CHANNEL, 1)
                     .axis(2, ANIRA_AXIS_TIME, block));
    anira::Hard hard;
    hard.host_block_min = static_cast<double>(options.m_block);
    hard.host_block_max = static_cast<double>(options.m_block);
    hard.host_rate = options.m_rate;

    std::vector<Host> hosts(options.m_hosts);
    uint32_t latency = 0;
    for (Host& host : hosts) {
        host.m_in.assign(options.m_block, 0.0F);
        host.m_out.assign(options.m_block, 0.0F);
        for (unsigned int i = 0; i < options.m_sessions; ++i) {
            anira::Pipeline pipeline;
            pipeline.add_engine(std::make_shared<BusyEngine>(cost));
            pipeline.add_inference(model);
            auto handler = std::make_unique<anira::InferenceHandler>(context, pipeline);
            static_cast<void>(handler->prepare(hard));
            latency = std::max(latency, handler->get_latency(0));
            host.m_handlers.push_back(std::move(handler));
        }
    }
    // The block a call delivers is the input of this many calls before (the content check); none
    // where the latency is not a whole number of blocks.
    const int64_t delay_blocks =
        latency % options.m_block == 0 ? static_cast<int64_t>(latency / options.m_block) : -1;

    const Clock::time_point start = Clock::now() + std::chrono::milliseconds(100);
    const Clock::time_point end =
        start +
        nanoseconds(static_cast<int64_t>((options.m_warmup + options.m_seconds) * k_ns_per_s));
    std::vector<std::thread> threads;
    threads.reserve(hosts.size());
    for (Host& host : hosts) {
        threads.emplace_back([&host, &options, delay_blocks, start, end] {
            run_host(host, options, delay_blocks, start, end);
        });
    }
    for (std::thread& thread : threads) { thread.join(); }

    Totals total;
    for (const Host& host : hosts) { total.add(host); }

    // The CSV: appended to --out (its header once, into a new file), else on stdout.
    std::FILE* opened = nullptr;
    bool header = true;
    if (!options.m_out.empty()) {
        std::FILE* existing = std::fopen(options.m_out.c_str(), "r");
        header = existing == nullptr;
        if (existing != nullptr) { static_cast<void>(std::fclose(existing)); }
        opened = std::fopen(options.m_out.c_str(), "a");
        if (opened == nullptr) {
            std::fprintf(stderr, "cannot write %s\n", options.m_out.c_str());
            return 2;
        }
    }
    write_row(opened != nullptr ? opened : stdout, header, options, latency, total);
    if (opened != nullptr) { static_cast<void>(std::fclose(opened)); }
    std::fprintf(stderr,
                 "%s: %llu calls (%u sessions on %u hosts), %llu missed, %llu wrong, %llu errors; "
                 "%llu callbacks, %llu overruns, %llu periods skipped; latency %u samples%s; "
                 "host threads %s\n",
                 options.m_label.c_str(),
                 static_cast<unsigned long long>(total.m_calls),
                 options.m_sessions,
                 options.m_hosts,
                 static_cast<unsigned long long>(total.m_missed),
                 static_cast<unsigned long long>(total.m_wrong),
                 static_cast<unsigned long long>(total.m_errors),
                 static_cast<unsigned long long>(total.m_callbacks),
                 static_cast<unsigned long long>(total.m_overruns),
                 static_cast<unsigned long long>(total.m_skipped),
                 latency,
                 delay_blocks < 0 ? " (not whole blocks: no content check)" : "",
                 total.m_realtime ? "SCHED_FIFO" : "in the normal class");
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
    } catch (const std::exception& error) {
        std::fprintf(stderr, "anira_realtime_harness: %s\n", error.what());
        return 1;
    }
}
