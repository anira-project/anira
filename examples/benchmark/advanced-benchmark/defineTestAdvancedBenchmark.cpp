#include <benchmark/benchmark.h>
#include <gtest/gtest.h>
#include <tanh/core/threading/Thread.h>

TEST(Benchmark, Advanced) {
    // Elevate this thread's priority for more consistent timing, at VeryHigh (nice -10, the
    // user-interactive QoS class, HIGHEST): below the inference threads' real-time class, and on
    // Apple platforms without the time-constraint policy, under which a thread that computes
    // about 1 s without blocking is demoted for about 2 s, which would skew the measurement.
    thl::core::Thread::set_current_policy({.m_priority = thl::core::ThreadPriority::VeryHigh});

    benchmark::RunSpecifiedBenchmarks();
}