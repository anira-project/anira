#include "ChunkMark.h"

#include <anira/abi/export.h>
#include <anira/abi/status.h>

#include <cassert>

#include "SessionElement.h"

namespace anira {

namespace {

/// The calling thread's innermost mark (ChunkMark), nullptr while it runs no chunk. Trivially
/// typed and constant-initialised: no destructor is registered for it and no first access
/// runs an initialiser.
thread_local const ChunkMark* t_innermost_mark = nullptr;

}  // namespace

ChunkMark::ChunkMark(const SessionElement& session) noexcept ANIRA_NONBLOCKING
    : m_session(session),
      m_outer(t_innermost_mark) {
    t_innermost_mark = this;
}

ChunkMark::~ChunkMark() {
    // Marks end in the reverse order they were made in: they live on the thread's stack.
    assert(t_innermost_mark == this && "a chunk mark ended out of order");
    t_innermost_mark = m_outer;
}

bool ChunkMark::runs_chunk_of(const anira_handler& handler) noexcept {
    for (const ChunkMark* mark = t_innermost_mark; mark != nullptr; mark = mark->m_outer) {
        if (mark->m_session.m_handler == &handler) { return true; }
    }
    return false;
}

void ChunkMark::prime_this_thread() noexcept {
    // A volatile read, which no optimiser drops: the access itself is the point, its value is
    // not.
    const volatile auto* const innermost = &t_innermost_mark;
    static_cast<void>(*innermost);
}

}  // namespace anira
