#include "CompletionWord.h"

#include <atomic>
#include <cstdint>

namespace anira {

namespace {
// The polls of every completion word of the process (CompletionWord::poll), a test seam that
// counts only in a build with tests (ANIRA_TEST_SEAMS). Of static storage duration and defined
// here, not an inline static member: an exported inline variable would be bound STB_GNU_UNIQUE
// by GCC (see InferenceThread.h).
std::atomic<uint32_t> s_polls{0};
}  // namespace

uint32_t CompletionWord::polls() noexcept {
    return s_polls.load(std::memory_order::relaxed);
}

void CompletionWord::count_poll() noexcept {
    s_polls.fetch_add(1, std::memory_order::relaxed);
}

}  // namespace anira
