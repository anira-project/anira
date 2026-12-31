// The allocator count of the engine extent probes: malloc_probe.h says what it counts and why.

#include "malloc_probe.h"

#include <malloc.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

// glibc's own allocator, which every interposed entry below forwards to: exported by the C
// library for exactly this (a replacement allocator that wraps the default one), and calling it
// never re-enters the entries of this file. posix_memalign and aligned_alloc have no exported
// twin; both are memalign with their own argument checks.
// NOLINTBEGIN(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming)
extern "C" void* __libc_malloc(std::size_t size) noexcept;
extern "C" void* __libc_calloc(std::size_t count, std::size_t size) noexcept;
extern "C" void* __libc_realloc(void* block, std::size_t size) noexcept;
extern "C" void* __libc_memalign(std::size_t alignment, std::size_t size) noexcept;
extern "C" void* __libc_valloc(std::size_t size) noexcept;
extern "C" void* __libc_pvalloc(std::size_t size) noexcept;
extern "C" void __libc_free(void* block) noexcept;
// NOLINTEND(bugprone-reserved-identifier,cert-dcl37-c,cert-dcl51-cpp,readability-identifier-naming)

namespace {

// Whether a counter lives, and the process's counts since it was made. Constant-initialised
// atomics: reading or bumping them allocates nothing, before main included.
constinit std::atomic<bool> g_counting{false};
constinit std::atomic<uint64_t> g_requests{0};
constinit std::atomic<uint64_t> g_bytes{0};

// The calling thread's counts since it started, kept whether or not a counter lives (a
// counter subtracts what its thread had at its construction). The executable's own TLS: static,
// so touching it from inside malloc allocates nothing.
constinit thread_local uint64_t t_requests = 0;
constinit thread_local uint64_t t_bytes = 0;

void count(std::size_t bytes) noexcept {
    ++t_requests;
    t_bytes += bytes;
    if (g_counting.load(std::memory_order_relaxed)) {
        g_requests.fetch_add(1, std::memory_order_relaxed);
        g_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

bool is_power_of_two(std::size_t value) noexcept {
    return value != 0 && (value & (value - 1)) == 0;
}

}  // namespace

namespace anira_test {

MallocCounter::MallocCounter() noexcept
    : m_thread_start{.m_requests = t_requests, .m_bytes = t_bytes} {
    // The totals are cleared before counting starts, so that no request of another thread in
    // between is lost to the clearing. Counters are made on one thread at a time (the tests').
    if (g_counting.load(std::memory_order_acquire)) { std::abort(); }
    g_requests.store(0, std::memory_order_relaxed);
    g_bytes.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_release);
}

MallocCounter::~MallocCounter() {
    g_counting.store(false, std::memory_order_release);
}

MallocCount MallocCounter::process() const noexcept {
    return MallocCount{.m_requests = g_requests.load(std::memory_order_relaxed),
                       .m_bytes = g_bytes.load(std::memory_order_relaxed)};
}

MallocCount MallocCounter::this_thread() const noexcept {
    return MallocCount{.m_requests = t_requests - m_thread_start.m_requests,
                       .m_bytes = t_bytes - m_thread_start.m_bytes};
}

}  // namespace anira_test

// The interposed entries, declared by <cstdlib> and <malloc.h> (noexcept there: glibc's __THROW).
extern "C" void* malloc(std::size_t size) noexcept {
    count(size);
    return __libc_malloc(size);
}

extern "C" void* calloc(std::size_t count_of, std::size_t size) noexcept {
    count(count_of * size);
    return __libc_calloc(count_of, size);
}

extern "C" void* realloc(void* block, std::size_t size) noexcept {
    // A realloc to 0 bytes of a block frees it; every other call asks for memory.
    if (block == nullptr || size != 0) { count(size); }
    return __libc_realloc(block, size);
}

extern "C" void* reallocarray(void* block, std::size_t count_of, std::size_t size) noexcept {
    std::size_t bytes = 0;
    if (__builtin_mul_overflow(count_of, size, &bytes)) {
        errno = ENOMEM;
        return nullptr;
    }
    return realloc(block, bytes);
}

extern "C" int posix_memalign(void** block, std::size_t alignment, std::size_t size) noexcept {
    if (!is_power_of_two(alignment) || alignment % sizeof(void*) != 0) { return EINVAL; }
    count(size);
    void* const made = __libc_memalign(alignment, size);
    if (made == nullptr) { return ENOMEM; }
    *block = made;
    return 0;
}

extern "C" void* aligned_alloc(std::size_t alignment, std::size_t size) noexcept {
    if (!is_power_of_two(alignment)) {
        errno = EINVAL;
        return nullptr;
    }
    count(size);
    return __libc_memalign(alignment, size);
}

extern "C" void* memalign(std::size_t alignment, std::size_t size) noexcept {
    count(size);
    return __libc_memalign(alignment, size);
}

extern "C" void* valloc(std::size_t size) noexcept {
    count(size);
    return __libc_valloc(size);
}

extern "C" void* pvalloc(std::size_t size) noexcept {
    count(size);
    return __libc_pvalloc(size);
}

extern "C" void free(void* block) noexcept {
    __libc_free(block);
}
