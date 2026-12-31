// Whether the machine the suite runs on keeps the C++ memory model for this binary's code: a
// message-passing litmus under release/acquire (#340).
//
// The macOS legs' x86_64 slice runs under Rosetta in a virtual machine, and its single-process
// pass failed in tests that share nothing but that pass, each the same way: a value read wrong
// and read right a moment later, or a wake that never came (a lost unit). x86 code publishes
// with plain stores and loads, relying on the processor's total store order (a release store and
// an acquire load are each a MOV); Rosetta keeps that order on Apple silicon only while the
// processor runs the thread in its TSO mode. Where it does not, a release/acquire hand-off can
// read a stale payload, which anira's lock-free hand-offs (rings, completion words, run lists)
// and the tests' own would show exactly as above. This test measures it directly: one thread
// writes a payload and then a flag (release), another spins on the flag (acquire) and reads the
// payload. Under the C++ memory model the payload is never stale; native x86_64 and arm64 code
// never sees one.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <thread>
#include <vector>

namespace {

/// A word on a cache line of its own (no false sharing between payload and flag).
struct alignas(64) Line {
    std::atomic<uint32_t> m_word{0};
};

/// One round of message passing over `slots` slots: the writer publishes slot i with
/// payload i + 1 + round * slots, then its flag (release); the reader waits for each flag
/// (acquire) and counts the payloads it reads stale.
struct Litmus {
    explicit Litmus(size_t slots) : m_payload(slots), m_flag(slots) {}

    size_t round(uint32_t round) {
        const auto slots = static_cast<uint32_t>(m_payload.size());
        std::atomic<bool> go{false};
        std::thread writer([&] {
            while (!go.load(std::memory_order_acquire)) {}
            for (uint32_t i = 0; i < slots; ++i) {
                m_payload[i].m_word.store(i + 1 + (round * slots), std::memory_order_relaxed);
                m_flag[i].m_word.store(round, std::memory_order_release);
            }
        });
        size_t stale = 0;
        go.store(true, std::memory_order_release);
        for (uint32_t i = 0; i < slots; ++i) {
            while (m_flag[i].m_word.load(std::memory_order_acquire) != round) {}
            if (m_payload[i].m_word.load(std::memory_order_relaxed) != i + 1 + (round * slots)) {
                ++stale;
            }
        }
        writer.join();
        return stale;
    }

    std::vector<Line> m_payload;
    std::vector<Line> m_flag;
};

}  // namespace

// Message passing under release/acquire never reads a stale payload: run for a fixed time on
// two threads, every stale read counted. A machine that fails this runs no lock-free code
// correctly, anira's included: the failure names the environment, not a test.
TEST(MemoryOrder, ReleaseAcquireMessagePassingNeverReadsAStalePayload) {
    if (std::thread::hardware_concurrency() < 2) { GTEST_SKIP() << "one core: nothing races"; }
    constexpr size_t k_slots = size_t{1} << 14U;
    auto litmus = std::make_unique<Litmus>(k_slots);
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    size_t stale = 0;
    size_t messages = 0;
    for (uint32_t round = 1; std::chrono::steady_clock::now() < until; ++round) {
        stale += litmus->round(round);
        messages += k_slots;
    }
    EXPECT_EQ(stale, 0U) << stale << " of " << messages
                         << " messages read a stale payload behind their release/acquire flag: "
                            "this machine does not keep the C++ memory model for this binary "
                            "(x86_64 code under Rosetta without the processor's TSO mode?)";
}
