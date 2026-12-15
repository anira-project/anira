#ifndef ANIRA_THREADIDENTITY_H
#define ANIRA_THREADIDENTITY_H

/**
 * @file ThreadIdentity.h
 * @brief Which thread is calling: the one way an owner check of anira asks it
 *
 * Every "does the calling thread hold this?" of anira (the handler's control lock, the driver
 * thread's entry of a handler, the core's lifecycle lock) stores the holder's identity while it
 * holds and compares the caller's with it. Natively that is the thread's id. On WebAssembly it is
 * not: pthread_self() is 0 on every Wasm Worker and on the audio worklet (emsdk 4.0.23 starts
 * them with a null thread pointer, libwasm_worker.js), so std::this_thread::get_id() there is the
 * id of no thread, which equals the "nobody holds it" value and every other Worker's. There the
 * identity is the address of a byte of the calling thread's own TLS block: the main thread's is
 * the module's static one, a pthread's is made by pthread_create, and a Wasm Worker's and the
 * worklet's lie at the low end of the stack region each was started on (__wasm_init_tls in
 * _emscripten_wasm_worker_initialize, which the worklet's boot runs too, libwebaudio.js). So it is
 * distinct per running thread, never 0, set up when the thread starts (nothing is allocated at the
 * first read), and read without a system call, a lock or a JavaScript import. Natively the read
 * stays the thread id: a first access to thread-local storage may allocate there (on macOS, and
 * for a dlopen'ed library), which no ANIRA_NONBLOCKING path may.
 */

#include <anira/abi/export.h>

#include <cstdint>
#include <thread>

namespace anira::detail {

#ifdef __EMSCRIPTEN__
/// The address of the calling thread's own byte of TLS (this_thread_identity); 0 names no thread.
using ThreadIdentity = std::uintptr_t;

/// The byte whose address is a thread's identity on WebAssembly: trivially typed, so its TLS
/// needs no destructor registration (which would go through the pthread of a Wasm Worker, 0).
inline thread_local char t_thread_identity_anchor = 0;

/// The calling thread's identity, never the value-initialised one.
inline ThreadIdentity this_thread_identity() noexcept ANIRA_NONBLOCKING {
    return reinterpret_cast<std::uintptr_t>(&t_thread_identity_anchor);
}
#else
/// The thread's id; the value-initialised one names no thread.
using ThreadIdentity = std::thread::id;

/// The calling thread's identity, never the value-initialised one.
inline ThreadIdentity this_thread_identity() noexcept ANIRA_NONBLOCKING {
    return std::this_thread::get_id();
}
#endif

}  // namespace anira::detail

#endif  // ANIRA_THREADIDENTITY_H
