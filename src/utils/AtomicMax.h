#ifndef ANIRA_ATOMICMAX_H
#define ANIRA_ATOMICMAX_H

/**
 * @file AtomicMax.h
 * @brief Raising an atomic to a value, never lowering it: a compare-and-swap loop.
 */

#include <anira/abi/export.h>

#include <atomic>

namespace anira::detail {

/// Raises `word` to `value` when it is below: lock-free, and a concurrent raise to a larger value
/// wins (the loop stops once the word is at least `value`). Relaxed: a maximum that orders
/// nothing else (a high-water mark, a fair share's virtual time).
template <typename T>
void raise_to(std::atomic<T>& word, T value) noexcept ANIRA_NONBLOCKING {
    T seen = word.load(std::memory_order::relaxed);
    while (seen < value && !word.compare_exchange_weak(seen, value, std::memory_order::relaxed)) {}
}

}  // namespace anira::detail

#endif  // ANIRA_ATOMICMAX_H
