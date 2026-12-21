#include <benchmark/benchmark.h>
#include <gtest/gtest.h>
#include <tanh/core/threading/Thread.h>

TEST(Benchmark, Advanced) {
    // Elevate this thread's priority for more consistent timing. On Apple platforms without the
    // time-constraint policy: a thread that computes about 1 s without blocking under it is
    // demoted for about 2 s, which would skew the measurement.
    thl::core::Thread::set_current_priority(thl::core::ThreadPriority::RealTime,
                                            thl::core::RealtimeConstraint{.m_enabled = false});

    benchmark::RunSpecifiedBenchmarks();
}