// The allocator of the allocation suites: allocation_probe.h says what it counts and fails.

#include "allocation_probe.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>

namespace anira_test {

constinit thread_local AllocationProbe t_probe;

}  // namespace anira_test

namespace {

using anira_test::t_probe;

constinit std::atomic<int64_t> g_live_blocks{0};

bool request_fails() noexcept {
    ++t_probe.m_requests;
    if (t_probe.m_exempt) {
        ++t_probe.m_exempted;
        return false;
    }
    if (t_probe.m_fail_in == 0) { return false; }
    --t_probe.m_fail_in;
    return t_probe.m_fail_in == 0;
}

void* counted(void* block) noexcept {
    if (block != nullptr) { g_live_blocks.fetch_add(1, std::memory_order_relaxed); }
    return block;
}

void* allocate(std::size_t size) noexcept {
    if (request_fails()) { return nullptr; }
    return counted(std::malloc(std::max<std::size_t>(size, 1)));
}

void* allocate(std::size_t size, std::align_val_t alignment) noexcept {
    if (request_fails()) { return nullptr; }
    // std::aligned_alloc takes a size that is a multiple of the alignment.
    const std::size_t at_least_a_pointer =
        std::max(static_cast<std::size_t>(alignment), sizeof(void*));
    const std::size_t whole = (std::max<std::size_t>(size, 1) + at_least_a_pointer - 1) /
                              at_least_a_pointer * at_least_a_pointer;
    return counted(std::aligned_alloc(at_least_a_pointer, whole));
}

void release(void* block) noexcept {
    if (block == nullptr) { return; }
    g_live_blocks.fetch_sub(1, std::memory_order_relaxed);
    std::free(block);
}

void* or_bad_alloc(void* block) {
    if (block == nullptr) { throw std::bad_alloc(); }
    return block;
}

}  // namespace

int64_t anira_test::live_blocks() noexcept {
    return g_live_blocks.load(std::memory_order_relaxed);
}

// Every replaceable form, so that no allocation of this executable goes around the probe and no
// block is freed by another allocator than the one it is from.
void* operator new(std::size_t size) {
    return or_bad_alloc(allocate(size));
}
void* operator new[](std::size_t size) {
    return or_bad_alloc(allocate(size));
}
void* operator new(std::size_t size, const std::nothrow_t& /*tag*/) noexcept {
    return allocate(size);
}
void* operator new[](std::size_t size, const std::nothrow_t& /*tag*/) noexcept {
    return allocate(size);
}
void* operator new(std::size_t size, std::align_val_t alignment) {
    return or_bad_alloc(allocate(size, alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return or_bad_alloc(allocate(size, alignment));
}
void* operator new(std::size_t size,
                   std::align_val_t alignment,
                   const std::nothrow_t& /*tag*/) noexcept {
    return allocate(size, alignment);
}
void* operator new[](std::size_t size,
                     std::align_val_t alignment,
                     const std::nothrow_t& /*tag*/) noexcept {
    return allocate(size, alignment);
}

void operator delete(void* block) noexcept {
    release(block);
}
void operator delete[](void* block) noexcept {
    release(block);
}
void operator delete(void* block, std::size_t /*size*/) noexcept {
    release(block);
}
void operator delete[](void* block, std::size_t /*size*/) noexcept {
    release(block);
}
void operator delete(void* block, const std::nothrow_t& /*tag*/) noexcept {
    release(block);
}
void operator delete[](void* block, const std::nothrow_t& /*tag*/) noexcept {
    release(block);
}
void operator delete(void* block, std::align_val_t /*alignment*/) noexcept {
    release(block);
}
void operator delete[](void* block, std::align_val_t /*alignment*/) noexcept {
    release(block);
}
void operator delete(void* block, std::size_t /*size*/, std::align_val_t /*alignment*/) noexcept {
    release(block);
}
void operator delete[](void* block, std::size_t /*size*/, std::align_val_t /*alignment*/) noexcept {
    release(block);
}
void operator delete(void* block,
                     std::align_val_t /*alignment*/,
                     const std::nothrow_t& /*tag*/) noexcept {
    release(block);
}
void operator delete[](void* block,
                       std::align_val_t /*alignment*/,
                       const std::nothrow_t& /*tag*/) noexcept {
    release(block);
}
