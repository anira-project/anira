#ifndef ANIRA_TEST_SUPPORT_CLOCK_PROBE_H
#define ANIRA_TEST_SUPPORT_CLOCK_PROBE_H

// The clock of the clock suites (the executable test_clock; test/CMakeLists.txt says where it is
// built and why not everywhere). clock_probe.cpp defines clock_gettime and gettimeofday in that
// executable, and ELF symbol interposition binds every call of the process to them, the C++
// runtime's included (libstdc++'s steady_clock::now and system_clock::now call clock_gettime
// through the PLT). Each counts the call for the calling thread and forwards it to the C
// library's own function, which dlsym(RTLD_NEXT) finds before main. What the C library reads
// inside itself (the clock of a timed wait in glibc) is not seen: a count of 0 says that no code
// of anira, of tanh-lib or of the C++ runtime asked for the time on that thread.

#include <cstdint>

namespace anira_test {

/// The clock reads (clock_gettime and gettimeofday) the calling thread made since it started.
/// Thread-local and constant-initialised, so reading it reads no clock and allocates nothing.
uint64_t clock_reads() noexcept;

}  // namespace anira_test

#endif  // ANIRA_TEST_SUPPORT_CLOCK_PROBE_H
