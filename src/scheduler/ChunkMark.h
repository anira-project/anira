#ifndef ANIRA_SCHEDULER_CHUNKMARK_H
#define ANIRA_SCHEDULER_CHUNKMARK_H

/**
 * @file ChunkMark.h
 * @brief Whether the calling thread runs a chunk of a handler's session: the mark an inference
 * thread makes around each chunk, which refuses a control entry of that handler called inside it
 *
 * An inference thread runs every chunk of a session inside a ChunkMark of the session
 * (InferenceThread::run_taken, a worker chunk and a hybrid offer it took alike): the processor's
 * inference hooks and the engine call of the chunk run inside it, and so does whatever a later
 * kind of work runs there for the session. A control entry of a handler (anira_handler_prepare,
 * anira_handler_add_variant, anira_handler_remove_variant, anira_handler_destroy) asks
 * runs_chunk_of() before it takes the handler's control lock: called on an inference thread
 * inside a chunk of the handler's session, it could wait for that very chunk (a removal of the
 * chunk's variant for its plan slot, a prepare or a destroy for the session's drain, any of them
 * behind a control entry of another thread that waits for the chunk), so it is refused instead,
 * whatever it names (#307). The driver thread is not marked here: a driver-thread entry marks
 * the handler itself (DriverEntry, src/capi/hard.cpp), and a chunk it runs inline runs inside
 * that entry.
 *
 * The marks of a thread form a chain on its stack, the innermost first, each holding the one
 * outside it: one thread-local pointer to the innermost mark, set by the constructor and given
 * back to the outer one by the destructor. Only the thread itself reads or writes its chain, and
 * a mark's session lives as long as the mark (the job that holds the mark holds the session), so
 * nothing is atomic and nothing waits: a mark is two stores of a thread-local pointer and a
 * query a walk of the chain. A first access to a library's thread-local storage may allocate on
 * some platforms (an Apple dynamic library's thread-local variables, a dlopen'ed library's on
 * glibc), so a thread makes that first access before its first job (prime_this_thread():
 * InferenceThread::run_loop before its loop, InferenceThread::execute before its dequeue), and a
 * mark makes none. glibc may still update a thread's table of thread-local blocks once at its next
 * access after the process loaded or unloaded another library with thread-local storage, as for
 * every thread-local variable of a dynamically linked library.
 */

#include <anira/abi/status.h>

namespace anira {

class SessionElement;

/**
 * @brief The mark of the calling thread while it runs a chunk of a session: made by the thread
 * that runs the job, on its stack, for the length of the job's work on the session
 */
class ChunkMark {
public:
    /// Marks the calling thread as running a chunk of `session`, which outlives the mark. Two
    /// thread-local stores, wait-free and allocation-free on a primed thread
    /// (prime_this_thread()); not declared nonblocking, which forbids thread-local storage.
    explicit ChunkMark(const SessionElement& session) noexcept;
    /// Gives the thread's chain back to the mark outside this one (none for the outermost).
    ~ChunkMark();
    ChunkMark(const ChunkMark&) = delete;
    ChunkMark& operator=(const ChunkMark&) = delete;
    ChunkMark(ChunkMark&&) = delete;
    ChunkMark& operator=(ChunkMark&&) = delete;

    /**
     * @brief Whether the calling thread runs a chunk of a session of `handler`
     *
     * One of the thread's marks names a session made for the handler
     * (SessionElement::m_handler): its playing session, or the session an add builds for its
     * variant. A thread without a mark (a control thread, the driver thread) answers false at
     * once. Reads the thread's own chain and the const handler of each marked session, never the
     * handler. Not nonblocking: it runs on control threads, whose first access to the library's
     * thread-local storage may allocate.
     *
     * @param handler The handler whose control entry asks
     */
    static bool runs_chunk_of(const anira_handler& handler) noexcept;

    /**
     * @brief Makes the calling thread's first access to its chain, so that no mark makes it
     *
     * What a platform allocates for a thread at the first access to the library's thread-local
     * storage (an Apple dynamic library's, a dlopen'ed library's on glibc) it allocates here.
     * InferenceThread::run_loop calls it before its loop, InferenceThread::execute before its
     * dequeue: one thread-local read.
     */
    static void prime_this_thread() noexcept;

private:
    const SessionElement& m_session;
    const ChunkMark* m_outer;  ///< the thread's innermost mark when this one was made; nullptr
};

}  // namespace anira

#endif  // ANIRA_SCHEDULER_CHUNKMARK_H
