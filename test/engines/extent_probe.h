#ifndef ANIRA_TEST_ENGINES_EXTENT_PROBE_H
#define ANIRA_TEST_ENGINES_EXTENT_PROBE_H

// The shared part of the engine extent probes (#322, the first ticket of M3-B, digest D3, D4, D31,
// D33): what every built-in engine's runtime does with a Time extent that changes from call to
// call, asked of the runtime itself through its own API, over memory of the caller's, as an adapter
// binds a chunk's; and, for the engines whose adapter sets ANIRA_ENGINE_FLAG_DYNAMIC_TIME (#323),
// asked of anira's adapter over it (AdapterRunner). Each test file (test_Extents<Engine>.cpp)
// implements an ExtentRunner for its runtime and runs the procedures below on it:
//
// - a bounded template (the effective maximum k_max is known at load, as prepare knows it for a
//   finite window): the runner is told the maximum at load and warmed at both ends of the legal
//   range (k_min and k_max); then four kinds of call are counted: at the length of the call before
//   (steady), at another length already run (a change), at a length no call ran before (unseen),
//   and at those lengths once more. D33's question, whether an engine runs any legal length without
//   allocating after a warm-up at both ends, is whether the last three allocate more than the
//   first;
// - an unbounded template (no maximum at load, D3's pass-through case): no warm-up, the three
//   extents in increasing order, then each again;
// - after creation (the adapter's runner, whose executor warmed up when it was made, at both ends
//   of a record whose Time axis varies): no warm-up of the probe's own, the same kinds of call as
//   the bounded procedure counted from the first call on.
//
// Every call is checked (the model doubles its input, exactly in float32, and writes nothing past
// the call's extent) and its allocation requests are counted with support/malloc_probe.h. What a
// probe pins is the runtime's answer the plan of M3-B's tickets rests on, as a relation between
// the kinds of call; the counts themselves are printed (one "[extents]" line per run), since they
// differ between runtime versions and builds. The steady call of every engine but TensorFlow Lite
// allocates today (#273 to #277; TensorFlow Lite's allocates nothing with the bundled model's
// kernels, while other kernels allocate in every invoke, #276): what a length adds to it is the
// question here.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "../support/malloc_probe.h"
#include "engine_test_support.h"
#include "engines/Adapter.h"
#include "gtest/gtest.h"

namespace anira_test::extents {

/// The model every engine runs: the "double" variant of the bundled VariantGainNetwork
/// (anira_test::variant_gain_double_path: processed_data = 2 * data, [1, 1, N] in and out,
/// float32, N dynamic in every format; the ExecuTorch export bounds it at 65536, its memory
/// plan's upper bound). Every product is exact in float32.
inline std::string model_path(const char* extension) {
    return anira_test::variant_gain_double_path(extension);
}
inline constexpr float k_weight = 2.0F;

/// The legal range of the bounded template: its smallest and largest window. The three extents of
/// the record are P3's (the digest's probe of ONNX Runtime 1.26 in Python): the smallest, one in
/// the middle and the largest (the per-call cases' range, anira_test::k_call_min and
/// k_call_max).
inline constexpr int64_t k_min = anira_test::k_call_min;
inline constexpr int64_t k_mid = 512;
inline constexpr int64_t k_max = anira_test::k_call_max;
inline constexpr std::array<int64_t, 3> k_record_extents{k_mid, k_min, k_max};

/// Legal lengths inside [k_min, k_max] that no warm-up runs: "any legal length" (D33). k_mid is
/// among them, unseen until the probe runs it.
inline constexpr std::array<int64_t, 7> k_unseen_extents{38, 100, k_mid, 1000, 2047, 3001, 4095};

/// Calls at one length after the first: the fixed-length baseline.
inline constexpr int k_fixed_calls = 8;

/// The elements a buffer holds past k_max: the guard the check reads for writes past the extent.
inline constexpr size_t k_guard = 64;
inline constexpr float k_guard_value = -1234.5F;

/// anira's chunk alignment: what every built-in engine binds a chunk's buffer at.
inline constexpr size_t k_alignment = anira::engine::Loaded::k_default_buffer_alignment;

/// One engine's call at an extent of the caller's choosing, over the caller's memory.
class ExtentRunner {
public:
    ExtentRunner() = default;
    virtual ~ExtentRunner() = default;
    ExtentRunner(const ExtentRunner&) = delete;
    ExtentRunner& operator=(const ExtentRunner&) = delete;
    ExtentRunner(ExtentRunner&&) = delete;
    ExtentRunner& operator=(ExtentRunner&&) = delete;

    /// Runs one inference of Time extent `extent` over `input` ([1, 1, extent] float32) and
    /// leaves the result in `output` (capacity k_max + k_guard). Returns true when the runtime
    /// wrote the result into `output` itself (in place), false when the runner copied it there
    /// from the runtime's own memory. Throws std::runtime_error with the runtime's text.
    virtual bool run(int64_t extent, const float* input, float* output) = 0;
};

/// A 64-byte aligned float buffer of k_max + k_guard elements.
class AlignedFloats {
public:
    AlignedFloats() : m_data(static_cast<float*>(std::aligned_alloc(k_alignment, k_bytes))) {
        if (m_data == nullptr) { throw std::bad_alloc(); }
    }
    float* data() noexcept { return m_data.get(); }
    const float* data() const noexcept { return m_data.get(); }
    float& operator[](size_t index) noexcept { return m_data.get()[index]; }
    float operator[](size_t index) const noexcept { return m_data.get()[index]; }

private:
    // A multiple of the alignment, as aligned_alloc takes it.
    static constexpr size_t k_bytes =
        ((k_max + k_guard) * sizeof(float) + k_alignment - 1) / k_alignment * k_alignment;
    struct Free {
        void operator()(float* data) const noexcept { std::free(data); }
    };
    std::unique_ptr<float, Free> m_data;
};

/// The most allocation requests (of the process: every thread) and bytes one call of a group asked
/// for, and whether any of its calls allocated on a thread other than the caller's.
struct CallCost {
    uint64_t m_requests = 0;
    uint64_t m_bytes = 0;
    bool m_other_threads = false;

    /// Takes one call's counts into the group's maxima.
    void note(const MallocCount& process, uint64_t thread_requests) noexcept {
        m_requests = std::max(m_requests, process.m_requests);
        m_bytes = std::max(m_bytes, process.m_bytes);
        m_other_threads = m_other_threads || process.m_requests > thread_requests;
    }
};

/// What one procedure found.
struct ExtentRecord {
    bool m_correct = true;  ///< every call doubled its input and wrote nothing past its extent
    uint32_t m_calls = 0;   ///< the calls the procedure ran
    uint32_t m_in_place_calls = 0;  ///< of them, the runtime wrote the result into the output
    int64_t m_failed_extent = 0;    ///< the first extent that failed the check, 0 for none
    /// Bounded, after the warm-up at both ends:
    CallCost m_steady;        ///< a call at the length of the call before it
    CallCost m_change;        ///< a call at another length than the call before, one already run
    CallCost m_unseen;        ///< a call at a length no call ran before (k_unseen_extents)
    CallCost m_unseen_again;  ///< the same lengths once more, each a change
    /// Unbounded: the first call at k_min, k_mid and k_max (in that order, no warm-up), and a
    /// call when each runs again.
    std::array<CallCost, 3> m_first{};
    /// After creation (probe_first_call): the first call at k_max after the runner's own warm-up.
    CallCost m_first_call;
    CallCost m_again;
};

/// The input ramp of a call: small integers and halves, so 2 * x is exact.
inline void fill_input(AlignedFloats& input, int64_t extent) {
    for (int64_t n = 0; n < extent; ++n) {
        input[static_cast<size_t>(n)] = static_cast<float>((n % 64) - 32) * 0.5F;
    }
}

/// The output before a call: the guard value everywhere.
inline void fill_guard(AlignedFloats& output) {
    for (size_t n = 0; n < k_max + k_guard; ++n) { output[n] = k_guard_value; }
}

/// Whether the call doubled its input and left everything past its extent alone.
inline bool check_call(const AlignedFloats& input, const AlignedFloats& output, int64_t extent) {
    for (int64_t n = 0; n < extent; ++n) {
        const auto index = static_cast<size_t>(n);
        if (output[index] != k_weight * input[index]) { return false; }
    }
    for (auto n = static_cast<size_t>(extent); n < k_max + k_guard; ++n) {
        if (output[n] != k_guard_value) { return false; }
    }
    return true;
}

/// One call: fills the buffers, runs it inside a MallocCounter, checks it into the record and
/// adds its allocations to `cost` (none: not counted).
inline void call(ExtentRunner& runner,
                 int64_t extent,
                 AlignedFloats& input,
                 AlignedFloats& output,
                 ExtentRecord& record,
                 CallCost* cost = nullptr) {
    fill_input(input, extent);
    fill_guard(output);
    MallocCount process;
    uint64_t thread_requests = 0;
    bool in_place = false;
    {
        const MallocCounter counter;
        in_place = runner.run(extent, input.data(), output.data());
        process = counter.process();
        thread_requests = counter.this_thread().m_requests;
    }
    if (cost != nullptr) { cost->note(process, thread_requests); }
    ++record.m_calls;
    if (in_place) { ++record.m_in_place_calls; }
    if (!check_call(input, output, extent) && record.m_correct) {
        record.m_correct = false;
        record.m_failed_extent = extent;
    }
}

/// The bounded procedure: the runner was built with the template's maximum (k_max). The warm-up
/// at both ends (k_min, k_max, twice); a steady length (one call at each end, then k_fixed_calls
/// more counted); changes between the ends (k_fixed_calls counted, alternating); each unseen
/// length once, counted, then each once more, counted; the three extents once more.
inline ExtentRecord probe_bounded(ExtentRunner& runner) {
    ExtentRecord record;
    AlignedFloats input;
    AlignedFloats output;
    for (int pass = 0; pass < 2; ++pass) {
        call(runner, k_min, input, output, record);
        call(runner, k_max, input, output, record);
    }
    for (const int64_t extent : {k_min, k_max}) {
        call(runner, extent, input, output, record);
        for (int n = 0; n < k_fixed_calls; ++n) {
            call(runner, extent, input, output, record, &record.m_steady);
        }
    }
    for (int n = 0; n < k_fixed_calls; ++n) {
        call(runner, n % 2 == 0 ? k_min : k_max, input, output, record, &record.m_change);
    }
    for (const int64_t extent : k_unseen_extents) {
        call(runner, extent, input, output, record, &record.m_unseen);
    }
    for (const int64_t extent : k_unseen_extents) {
        call(runner, extent, input, output, record, &record.m_unseen_again);
    }
    for (const int64_t extent : k_record_extents) { call(runner, extent, input, output, record); }
    return record;
}

/// The unbounded procedure: the runner was built without a maximum. The three extents in
/// increasing order, each counted at its first call, then each again twice, the second counted.
inline ExtentRecord probe_unbounded(ExtentRunner& runner) {
    ExtentRecord record;
    AlignedFloats input;
    AlignedFloats output;
    const std::array<int64_t, 3> increasing{k_min, k_mid, k_max};
    for (size_t i = 0; i < increasing.size(); ++i) {
        call(runner, increasing[i], input, output, record, &record.m_first[i]);
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (const int64_t extent : increasing) {
            call(runner, extent, input, output, record, pass == 1 ? &record.m_again : nullptr);
        }
    }
    return record;
}

/// The procedure after creation: the runner's own warm-up ran when it was made (an adapter's
/// executor), and the probe runs none. The first call at each end (k_min, then k_max), counted as
/// changes; each unseen length once, counted, then each once more, counted; one call at k_max,
/// then k_fixed_calls more at it, counted as steady.
inline ExtentRecord probe_after_creation(ExtentRunner& runner) {
    ExtentRecord record;
    AlignedFloats input;
    AlignedFloats output;
    for (const int64_t extent : {k_min, k_max}) {
        call(runner, extent, input, output, record, &record.m_change);
    }
    for (const int64_t extent : k_unseen_extents) {
        call(runner, extent, input, output, record, &record.m_unseen);
    }
    for (const int64_t extent : k_unseen_extents) {
        call(runner, extent, input, output, record, &record.m_unseen_again);
    }
    call(runner, k_max, input, output, record);
    for (int n = 0; n < k_fixed_calls; ++n) {
        call(runner, k_max, input, output, record, &record.m_steady);
    }
    return record;
}

/// The first call after creation at k_max, counted (m_first_call), then k_fixed_calls more at it,
/// counted as steady: what a fixed record's runner asks of its executor's own warm-up.
inline ExtentRecord probe_first_call(ExtentRunner& runner) {
    ExtentRecord record;
    AlignedFloats input;
    AlignedFloats output;
    call(runner, k_max, input, output, record, &record.m_first_call);
    for (int n = 0; n < k_fixed_calls; ++n) {
        call(runner, k_max, input, output, record, &record.m_steady);
    }
    return record;
}

/// anira's adapter of a built-in engine over the double variant, as the inference thread drives
/// it: the record's template at k_max and its Time axis from `smallest` (k_min: a record whose
/// calls vary in length; k_max: one whose calls do not, as a Hard prepare makes every record
/// today; anira_test::variant_gain_double_record), its loaded model, and a session with an
/// executor of its own (anira_test::OwnExecutorSession); every call is Prepared::run_own over
/// descriptors of [1, 1, extent] kept here. A result is in place where the executor counted no
/// copy of it.
class AdapterRunner final : public ExtentRunner {
public:
    AdapterRunner(anira_engine engine, const char* extension, int64_t smallest = k_min)
        : m_session(anira_test::variant_gain_double_record(engine, extension, smallest, k_max)) {}

    /// Whether the engine is in the build and the session has its own executor.
    bool ready() const noexcept { return m_session.own() != nullptr; }

    bool run(int64_t extent, const float* input, float* output) override {
        const std::array<int64_t, 3> dims{1, 1, extent};
        anira_tensor_init_host(&m_inputs[0],
                               const_cast<float*>(input),
                               ANIRA_DTYPE_F32,
                               3,
                               dims.data());
        anira_tensor_init_host(&m_outputs[0], output, ANIRA_DTYPE_F32, 3, dims.data());
        const uint64_t copies = m_session.own()->copies_out();
        if (m_session.run(m_inputs, m_outputs) != ANIRA_OK) {
            throw std::runtime_error("the adapter refused a call at " + std::to_string(extent));
        }
        return m_session.own()->copies_out() == copies;
    }

private:
    anira_test::OwnExecutorSession m_session;
    std::vector<anira_tensor> m_inputs = std::vector<anira_tensor>(1);
    std::vector<anira_tensor> m_outputs = std::vector<anira_tensor>(1);
};

/// The record's line in the test log: "[extents] <engine> <case> bounded: ...".
inline void print_bounded(const char* engine, const char* label, const ExtentRecord& record) {
    const auto requests = [](const CallCost& cost) {
        return static_cast<unsigned long long>(cost.m_requests);
    };
    std::printf(
        "[extents] %s %s bounded: correct %d, in place %u of %u calls; allocation requests per "
        "call after the "
        "warm-up at both ends: steady %llu, a change between run lengths %llu, an unseen length "
        "%llu (%llu bytes), the unseen lengths again %llu; on other threads %d\n",
        engine,
        label,
        static_cast<int>(record.m_correct),
        record.m_in_place_calls,
        record.m_calls,
        requests(record.m_steady),
        requests(record.m_change),
        requests(record.m_unseen),
        static_cast<unsigned long long>(record.m_unseen.m_bytes),
        requests(record.m_unseen_again),
        static_cast<int>(record.m_steady.m_other_threads || record.m_change.m_other_threads ||
                         record.m_unseen.m_other_threads || record.m_unseen_again.m_other_threads));
}

/// The record's line in the test log: "[extents] <engine> <case> unbounded: ...".
inline void print_unbounded(const char* engine, const char* label, const ExtentRecord& record) {
    std::printf(
        "[extents] %s %s unbounded: correct %d, in place %u of %u calls; allocation requests of "
        "the first call "
        "at %lld / %lld / %lld: %llu / %llu / %llu (%llu / %llu / %llu bytes), of a call again "
        "%llu\n",
        engine,
        label,
        static_cast<int>(record.m_correct),
        record.m_in_place_calls,
        record.m_calls,
        static_cast<long long>(k_min),
        static_cast<long long>(k_mid),
        static_cast<long long>(k_max),
        static_cast<unsigned long long>(record.m_first[0].m_requests),
        static_cast<unsigned long long>(record.m_first[1].m_requests),
        static_cast<unsigned long long>(record.m_first[2].m_requests),
        static_cast<unsigned long long>(record.m_first[0].m_bytes),
        static_cast<unsigned long long>(record.m_first[1].m_bytes),
        static_cast<unsigned long long>(record.m_first[2].m_bytes),
        static_cast<unsigned long long>(record.m_again.m_requests));
}

/// The expectations every engine's record takes: every call doubled its input and wrote nothing
/// past its extent, and every result was written by the runtime into the caller's memory
/// (`in_place`) or none was (the runner copied each from the runtime's own).
inline void expect_every_extent(const ExtentRecord& record, bool in_place) {
    EXPECT_TRUE(record.m_correct) << "extent " << record.m_failed_extent;
    EXPECT_GT(record.m_calls, 0U);
    EXPECT_EQ(record.m_in_place_calls, in_place ? record.m_calls : 0U)
        << (in_place ? "a result was not in the caller's memory" : "a result was in place");
}

/// The relation an adapter's record pins: a change of length, a length no call ran before and
/// those lengths again ask for no more allocations than a call at a steady length.
inline void expect_no_length_allocates_more(const ExtentRecord& record) {
    EXPECT_LE(record.m_change.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen.m_requests, record.m_steady.m_requests);
    EXPECT_LE(record.m_unseen_again.m_requests, record.m_steady.m_requests);
}

/// That the counting malloc sees the runtime: a call at a steady length allocates on every engine
/// whose steady call this checks (#273 to #277), so a count of 0 means the interposition did not
/// reach the runtime and every "no more than a steady call" below it would hold for nothing. When
/// an engine's steady call stops allocating, this line fails and the record changes with it.
inline void expect_the_counter_sees_the_runtime(const ExtentRecord& record) {
    EXPECT_GT(record.m_steady.m_requests, 0U)
        << "the counting malloc saw no request of the runtime's steady call";
}

}  // namespace anira_test::extents

#endif  // ANIRA_TEST_ENGINES_EXTENT_PROBE_H
