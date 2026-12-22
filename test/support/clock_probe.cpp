// The clock of the clock suites: clock_probe.h says what it counts and what it does not see.

#include "clock_probe.h"

// glibc's own headers of the two types, which no standard header provides.
#include <bits/types/clockid_t.h>
#include <bits/types/struct_timeval.h>
#include <dlfcn.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <unistd.h>

#include <cstdint>
#include <ctime>

namespace {

using ClockGettime = int (*)(clockid_t, timespec*);
using GetTimeOfDay = int (*)(timeval*, void*);

constinit thread_local uint64_t t_clock_reads = 0;

// The C library's functions, found once before main. A call that comes earlier (another static
// initialiser's) makes the system call itself.
constinit ClockGettime g_clock_gettime = nullptr;
constinit GetTimeOfDay g_gettimeofday = nullptr;

__attribute__((constructor(101))) void find_the_c_librarys_clocks() {
    g_clock_gettime = reinterpret_cast<ClockGettime>(dlsym(RTLD_NEXT, "clock_gettime"));
    g_gettimeofday = reinterpret_cast<GetTimeOfDay>(dlsym(RTLD_NEXT, "gettimeofday"));
}

}  // namespace

uint64_t anira_test::clock_reads() noexcept {
    return t_clock_reads;
}

// The two interposed functions, declared by <ctime> and <sys/time.h> (noexcept there: glibc's
// __THROW).
extern "C" int clock_gettime(clockid_t clock_id, timespec* now) noexcept {
    ++t_clock_reads;
    if (g_clock_gettime != nullptr) { return g_clock_gettime(clock_id, now); }
    return static_cast<int>(syscall(SYS_clock_gettime, clock_id, now));
}

extern "C" int gettimeofday(timeval* now, void* zone) noexcept {
    ++t_clock_reads;
    if (g_gettimeofday != nullptr) { return g_gettimeofday(now, zone); }
    return static_cast<int>(syscall(SYS_gettimeofday, now, zone));
}
