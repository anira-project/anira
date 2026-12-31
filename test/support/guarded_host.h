#ifndef ANIRA_TEST_GUARDED_HOST_H
#define ANIRA_TEST_GUARDED_HOST_H

// Host buffers a test hands anira as a call's output, on pages of their own, so that a write into
// them from anywhere but the call names itself (#340, the x86_64 single-process failures of the
// macOS legs, where samples a call had returned read differently a moment later).
//
// A GuardedFloats lies at the end of its own anonymous mapping, a PROT_NONE guard page right
// behind its last element: a write past the end faults at once. seal() makes it read-only (the
// test seals it as the call returns): a write from another thread while the test reads it faults.
// Its destructor keeps the pages reserved and unwritable (PROT_NONE, the memory given back), for
// the last k_quarantine buffers: a late write through a pointer kept from the call faults too,
// where a heap buffer would have been reused by the next allocation. A fault prints its address,
// the guarded buffer it hits, the faulting thread's id and name (anira's are anira-realtime and
// anira-normal) and a backtrace to stderr, then the previous handler takes the fault again.
//
// POSIX with execinfo only (Apple platforms, Linux with glibc). Elsewhere (Windows, WebAssembly,
// Android) a GuardedFloats is plain memory and seal() does nothing.

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#if defined(__APPLE__) || (defined(__linux__) && defined(__GLIBC__) && !defined(__ANDROID__) && \
                           !defined(__EMSCRIPTEN__))
#define ANIRA_TEST_GUARDED_HOST 1
#include <execinfo.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#else
#define ANIRA_TEST_GUARDED_HOST 0
#endif

namespace anira_test {

#if ANIRA_TEST_GUARDED_HOST
namespace guarded_detail {

/// A guarded buffer's whole mapping (its data pages and its guard page), for the fault report.
struct Region {
    std::atomic<uintptr_t> m_begin{0};
    std::atomic<uintptr_t> m_end{0};
};

/// The regions the fault report knows, the first k_max_regions of the process.
inline constexpr size_t k_max_regions = size_t{1} << 14U;

inline std::array<Region, k_max_regions>& regions() noexcept {
    static std::array<Region, k_max_regions> table;
    return table;
}

inline std::atomic<size_t>& region_count() noexcept {
    static std::atomic<size_t> count{0};
    return count;
}

inline void remember(const void* base, size_t length) noexcept {
    const size_t index = region_count().fetch_add(1, std::memory_order_acq_rel);
    if (index >= k_max_regions) { return; }
    Region& region = regions().at(index);
    region.m_begin.store(reinterpret_cast<uintptr_t>(base), std::memory_order_release);
    region.m_end.store(reinterpret_cast<uintptr_t>(base) + length, std::memory_order_release);
}

/// Async-signal-safe output: write(2) of a string, a hexadecimal and a decimal number.
inline void put(const char* text) noexcept {
    size_t length = 0;
    while (text[length] != '\0') { ++length; }
    static_cast<void>(::write(STDERR_FILENO, text, length));
}

inline void put_number(uint64_t value, unsigned base) noexcept {
    std::array<char, 32> digits{};
    size_t at = digits.size() - 1;
    do {
        const auto digit = static_cast<unsigned>(value % base);
        digits.at(--at) = static_cast<char>(digit < 10 ? '0' + digit : 'a' + (digit - 10));
        value /= base;
    } while (value != 0 && at > 0);
    put(digits.data() + at);
}

inline uint64_t thread_id() noexcept {
#if defined(__APPLE__)
    uint64_t id = 0;
    pthread_threadid_np(nullptr, &id);
    return id;
#else
    return static_cast<uint64_t>(::syscall(SYS_gettid));
#endif
}

/// The handlers the report replaced, restored behind it so the fault is taken again there.
inline struct sigaction& previous(int signal) noexcept {
    static struct sigaction segv{};
    static struct sigaction bus{};
    return signal == SIGBUS ? bus : segv;
}

inline void report(int signal, siginfo_t* info, void* /*context*/) noexcept {
    const auto address = reinterpret_cast<uintptr_t>(info->si_addr);
    put("\nanira_test::GuardedFloats: a fault at 0x");
    put_number(address, 16);
    const size_t known = std::min(region_count().load(std::memory_order_acquire), k_max_regions);
    for (size_t i = 0; i < known; ++i) {
        const Region& region = regions().at(i);
        if (address >= region.m_begin.load(std::memory_order_acquire) &&
            address < region.m_end.load(std::memory_order_acquire)) {
            put(", inside guarded host buffer #");
            put_number(i, 10);
            break;
        }
    }
    put(", on thread ");
    put_number(thread_id(), 10);
    std::array<char, 64> name{};
    if (pthread_getname_np(pthread_self(), name.data(), name.size()) == 0 && name[0] != '\0') {
        put(" '");
        put(name.data());
        put("'");
    }
    put("; its backtrace:\n");
    std::array<void*, 64> frames{};
    const int depth = ::backtrace(frames.data(), static_cast<int>(frames.size()));
    ::backtrace_symbols_fd(frames.data(), depth, STDERR_FILENO);
    // The previous handler takes the fault again when the access repeats.
    sigaction(signal, &previous(signal), nullptr);
}

inline void install() noexcept {
    static const bool installed = [] {
        // The unwinder loaded here, outside a handler (glibc loads it on the first backtrace).
        std::array<void*, 1> frame{};
        static_cast<void>(::backtrace(frame.data(), 1));
        struct sigaction action{};
        action.sa_sigaction = &report;
        sigemptyset(&action.sa_mask);
        action.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &action, &previous(SIGSEGV));
        sigaction(SIGBUS, &action, &previous(SIGBUS));
        return true;
    }();
    static_cast<void>(installed);
}

inline size_t page_size() noexcept {
    static const size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    return page;
}

/// The released buffers whose pages stay reserved and unwritable, the oldest unmapped beyond it.
inline constexpr size_t k_quarantine = 1024;

inline void quarantine(std::byte* base, size_t length) noexcept {
    static std::mutex mutex;
    static std::vector<std::pair<std::byte*, size_t>> released;
    static size_t next = 0;
    const std::scoped_lock lock(mutex);
    if (released.size() < k_quarantine) {
        released.emplace_back(base, length);
        return;
    }
    std::pair<std::byte*, size_t>& oldest = released.at(next);
    ::munmap(oldest.first, oldest.second);
    oldest = {base, length};
    next = (next + 1) % k_quarantine;
}

}  // namespace guarded_detail
#endif

/// `count` floats of host memory a test hands anira as a call's output (see the file's comment).
class GuardedFloats {
public:
    GuardedFloats(size_t count, float fill) : m_count(count) {
#if ANIRA_TEST_GUARDED_HOST
        guarded_detail::install();
        const size_t page = guarded_detail::page_size();
        // The data's bytes on a 64-byte boundary, ending at the guard page.
        const size_t bytes = ((std::max<size_t>(count, 1) * sizeof(float)) + 63U) & ~size_t{63};
        m_data_pages = ((bytes + page - 1) / page) * page;
        m_length = m_data_pages + page;
        void* base =
            ::mmap(nullptr, m_length, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) { throw std::bad_alloc(); }
        m_base = static_cast<std::byte*>(base);
        ::mprotect(m_base + m_data_pages, page, PROT_NONE);
        m_data = reinterpret_cast<float*>(m_base + m_data_pages - bytes);
        guarded_detail::remember(m_base, m_length);
#else
        m_plain.resize(std::max<size_t>(count, 1));
        m_data = m_plain.data();
#endif
        std::fill_n(m_data, count, fill);
    }

    ~GuardedFloats() {
#if ANIRA_TEST_GUARDED_HOST
        // The same addresses, unwritable and without memory behind them.
        ::mmap(m_base, m_length, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
        guarded_detail::quarantine(m_base, m_length);
#endif
    }

    GuardedFloats(const GuardedFloats&) = delete;
    GuardedFloats& operator=(const GuardedFloats&) = delete;
    GuardedFloats(GuardedFloats&&) = delete;
    GuardedFloats& operator=(GuardedFloats&&) = delete;

    float* data() noexcept { return m_data; }
    const float* data() const noexcept { return m_data; }
    size_t size() const noexcept { return m_count; }
    const float* begin() const noexcept { return m_data; }
    const float* end() const noexcept { return m_data + m_count; }
    float& operator[](size_t index) noexcept { return m_data[index]; }
    const float& operator[](size_t index) const noexcept { return m_data[index]; }

    /// Read-only from here: a write into the buffer faults, with the writer's backtrace.
    void seal() noexcept {
#if ANIRA_TEST_GUARDED_HOST
        ::mprotect(m_base, m_data_pages, PROT_READ);
#endif
        m_sealed = true;
    }
    /// Writable again (the next call into the same buffer).
    void unseal() noexcept {
#if ANIRA_TEST_GUARDED_HOST
        ::mprotect(m_base, m_data_pages, PROT_READ | PROT_WRITE);
#endif
        m_sealed = false;
    }
    /// Whether the buffer is sealed: where guarded memory exists, nothing can have written it
    /// since.
    bool sealed() const noexcept { return m_sealed && ANIRA_TEST_GUARDED_HOST != 0; }

private:
    size_t m_count = 0;
    float* m_data = nullptr;
    bool m_sealed = false;
#if ANIRA_TEST_GUARDED_HOST
    std::byte* m_base = nullptr;
    size_t m_data_pages = 0;
    size_t m_length = 0;
#else
    std::vector<float> m_plain;
#endif
};

}  // namespace anira_test

#endif  // ANIRA_TEST_GUARDED_HOST_H
