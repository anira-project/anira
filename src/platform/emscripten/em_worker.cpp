// The Wasm Workers of InferenceThread::start on WebAssembly: see em_worker.h.
#include "em_worker.h"

#include <anira/abi/status.h>
#include <emscripten/em_js.h>
#include <emscripten/emscripten.h>
#include <emscripten/eventloop.h>
#include <emscripten/wasm_worker.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "../../utils/Logger.h"
#include "../../utils/StatusError.h"

namespace {

constexpr size_t k_align = 16;

constexpr uint32_t k_booting = 0;
constexpr uint32_t k_entered = 1;
constexpr uint32_t k_cancelled = 2;

// How often the reaper looks at the cancelled workers, and how long a cancelled worker may take
// to finish its boot before it is terminated where it stands (its region then leaked).
constexpr double k_reap_interval_ms = 100.0;
constexpr double k_reap_timeout_ms = 10000.0;

// The bytes of a boot failure's message, its NUL included; a longer one is cut at a character.
constexpr size_t k_failure_bytes = 1024;

// What the worker's bootstrap reads: the entry, its argument, the module to import first, the
// state the entry and a cancel race on, and the word the bootstrap stores 1 to once the entry
// returned or was skipped; and what it writes: the message of a failed boot (UTF-8, NUL-ended),
// which record_failure() hands on. Owned by the main thread, freed with the worker's region; it
// outlives the thread object of the entry's argument, which a cancelled worker never touches.
struct Boot {
    void (*m_enter)(void*) = nullptr;
    void* m_arg = nullptr;
    std::string m_module_url;
    std::atomic<uint32_t> m_state{k_booting};
    std::atomic<int32_t> m_left{0};
    std::array<char, k_failure_bytes> m_failure{};
};

// The boot failure the main thread reads (boot_failure()): the first one a worker of the thread
// groups recorded, kept until the groups stop (clear_boot_failure()). The word says whether the
// message is there; a worker writes the message only while it holds the word at k_failure_writing.
constexpr uint32_t k_failure_none = 0;
constexpr uint32_t k_failure_writing = 1;
constexpr uint32_t k_failure_recorded = 2;
std::atomic<uint32_t> s_failure_state{k_failure_none};
std::array<char, k_failure_bytes> s_failure{};

// Called back by the bootstrap when the worker's module failed to load or its registry's boot
// failed, with the message in the record, before the entry: the first failure of the thread
// groups is kept, and later ones are dropped silently (nothing logs them: the first is what
// ready() and the prepare hand back). A cancelled worker records nothing (its groups stopped, and
// nobody waits for it). Its cancel and this record race, and so do the clear of stopped groups
// and this record: the word goes to k_failure_writing before the boot's state is looked at
// again, all in one total order (seq_cst), so either this call sees the cancel and gives the
// word back, or the clear, which comes after the cancel, sees the word taken and waits for it.
void record_failure(void* boot) {
    const Boot& b = *static_cast<const Boot*>(boot);
    while (true) {
        if (b.m_state.load() == k_cancelled) { return; }
        uint32_t state = s_failure_state.load();
        if (state == k_failure_recorded) { return; }
        if (state == k_failure_writing) { continue; }  // another worker's write, a few bytes
        if (s_failure_state.compare_exchange_strong(state, k_failure_writing)) { break; }
    }
    if (b.m_state.load() == k_cancelled) {
        s_failure_state.store(k_failure_none);
        return;
    }
    std::memcpy(s_failure.data(), b.m_failure.data(), s_failure.size());
    s_failure.back() = '\0';
    s_failure_state.store(k_failure_recorded);
}

// Called back by the bootstrap once the module and the registry's boot are done: the entry,
// unless cancel_boot() won the race (then the argument may be gone already).
void enter_booted(void* boot) {
    Boot& b = *static_cast<Boot*>(boot);
    uint32_t expected = k_booting;
    if (!b.m_state.compare_exchange_strong(expected, k_entered, std::memory_order::acq_rel)) {
        return;
    }
    b.m_enter(b.m_arg);
}

void reap(void* user_data);

// A main-thread timer. emscripten_set_timeout's callback ends in the runtime's maybeExit, which
// leaves the runtime alive because the module links noExitRuntime (cmake/build-wasm.cmake).
void arm_reaper() {
    emscripten_set_timeout(&reap, k_reap_interval_ms, nullptr);
}

// The cancelled workers that have not finished their boot yet, on the main thread.
struct Cancelled {
    anira::em::Worker m_worker;
    double m_since = 0.0;
};
std::vector<Cancelled> s_cancelled;
bool s_reaper_armed = false;

// The one place a cancelled worker's memory goes: a main-thread timer, every 100 ms while any
// remain. A worker that stored its left word is terminated (idle by then: its boot is over)
// and its region and record freed; one still booting after 10 s is terminated where it stands
// and its region left allocated, since it may be inside a C frame.
void reap(void* /*user_data*/) {
    s_reaper_armed = false;
    const double now = emscripten_get_now();
    std::vector<Cancelled> waiting;
    for (Cancelled& c : s_cancelled) {
        if (anira::em::has_left(c.m_worker)) {
            anira::em::terminate_worker(c.m_worker, true);
        } else if (now - c.m_since > k_reap_timeout_ms) {
            ANIRA_LOG_WARNING(anira::log_group::k_scheduler,
                              "inference thread: a cancelled Wasm Worker did not finish its boot "
                              "(its module's import or an engine's init) within %.0f ms; it is "
                              "terminated where it stands and its %zu-byte region is leaked, "
                              "since it may be inside a C frame",
                              k_reap_timeout_ms,
                              anira::em::k_worker_stack_bytes);
            anira::em::terminate_worker(c.m_worker, false);
        } else {
            waiting.push_back(c);
        }
    }
    s_cancelled = std::move(waiting);
    if (!s_cancelled.empty()) {
        s_reaper_armed = true;
        arm_reaper();
    }
}

size_t round_up(size_t bytes, size_t align) {
    return (bytes + align - 1) / align * align;
}

}  // namespace

// The worker's first JavaScript: give the scope's Module its memory (the package's heap views are
// rebuilt from it after a growth, heap() of web/src/abi/bindings.ts; a Worker's Module starts
// without it, and it is a runtime export so that a Debug build's ASSERTIONS put no getter-only
// trap there, cmake/build-wasm.cmake), import the module (the engines and processors it defines on
// the scope's registry, globalThis[Symbol.for('anira.registry')]), await the registry's boot over
// this instance (its JavaScript engines' init), then call the entry through the table, and once it
// returned store 1 to `left` from JavaScript, after the last C frame of the worker. The import and
// the boot are asynchronous: the entry runs from a later task of the worker. A failed import or
// boot writes its message into the record's buffer (`failure`, `failure_bytes`), calls `fail` with
// the record (record_failure: the main thread reads it, Context.ready() rejects with it, a prepare
// refuses with it) and enters the loop all the same: the stop and the reaper count on every worker
// that was not cancelled entering it. It logs nothing: the failure is handed back (ready(), the
// prepare), and a call that hands a failure back stays quiet (logging.rst, "The rule"). A failure
// that loses to the thread groups' first one, and a cancelled worker's, is dropped without a word.
// `failed` renders the error as errorText() of web/src/errorText.ts does (an Error's message after
// its name unless that is the plain Error, else String(e)), which this body cannot import: change
// the two together.
EM_JS_DEPS(anira_em_worker, "$getWasmTableEntry,$UTF8ToString,$stringToUTF8");

EM_JS(void,
      anira_em_js_boot_worker,
      (const char* module_url,
       uintptr_t enter,
       uintptr_t fail,
       void* boot,
       char* failure,
       uint32_t failure_bytes,
       int32_t* left),
      {
          Module['wasmMemory'] = wasmMemory;
          var url = module_url ? UTF8ToString(module_url) : "";
          var failed = function(what, e) {
              var text = e instanceof Error ? (e.name != 'Error' ? e.name + ': ' : "") + e.message
                                            : String(e);
              var message =
                  'the inference Worker module ' + (url || '(none)') + ' ' + what + ': ' + text;
              stringToUTF8(message, failure, failure_bytes);
              getWasmTableEntry(fail)(boot);
          };
          // A template literal: Vite's dev server rewrites a dynamic import of a bare variable
          // into one through its client, which a worklet scope cannot load. Vite cannot analyse
          // either form and warns of it unless the call carries a @vite-ignore comment, which
          // cannot be written here (the preprocessor strips the comments of an EM_JS body):
          // cmake/wasm-glue-rewrite.cmake inserts it into the linked glue. clang-format would
          // split `${url}` into `$ { url }`, which is no longer an interpolation.
          // clang-format off
          var loaded = url ? import(`${url}`) : Promise.resolve();
          // clang-format on
          var enter_loop = function() {
              try {
                  getWasmTableEntry(enter)(boot);
              } finally { Atomics.store(HEAP32, left >> 2, 1); }
          };
          loaded
              .then(
                  function() {
                      var registry = globalThis[Symbol.for ('anira.registry')];
                      return Promise
                          .resolve(registry && registry.boot ? registry.boot(Module) : undefined)
                          .catch(function(e) { failed('failed its boot', e); });
                  },
                  function(e) { failed('failed to load', e); })
              .then(enter_loop, enter_loop);
      });

namespace {

// The worker's entry, posted by start_worker.
void boot_worker(int boot) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr) the posted argument is the record's address
    auto* b = reinterpret_cast<Boot*>(static_cast<uintptr_t>(boot));
    anira_em_js_boot_worker(b->m_module_url.empty() ? nullptr : b->m_module_url.c_str(),
                            reinterpret_cast<uintptr_t>(&enter_booted),
                            reinterpret_cast<uintptr_t>(&record_failure),
                            b,
                            b->m_failure.data(),
                            static_cast<uint32_t>(b->m_failure.size()),
                            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
                            reinterpret_cast<int32_t*>(&b->m_left));
}

}  // namespace

namespace anira::em {

static_assert(sizeof(std::atomic<int32_t>) == sizeof(int32_t) &&
                  std::atomic<int32_t>::is_always_lock_free,
              "the bootstrap stores to the word through Atomics.store");

Worker start_worker(const std::string& module_url, void (*enter)(void*), void* arg) {
    const size_t tls_align =
        __builtin_wasm_tls_align() > k_align ? __builtin_wasm_tls_align() : k_align;
    const size_t bytes = round_up(k_worker_stack_bytes + __builtin_wasm_tls_size(), tls_align);
    // Out of memory is the caller's status, named here: a NULL region would otherwise read as
    // the browser refusing the worker.
    void* region = std::aligned_alloc(tls_align, bytes);
    if (region == nullptr) {
        throw StatusError(ANIRA_ERROR_OUT_OF_MEMORY,
                          "inference thread: no memory for the Wasm Worker's region (" +
                              std::to_string(bytes) + " bytes: its stack and thread-locals)");
    }
    Boot* boot = nullptr;
    try {
        boot = new Boot();  // NOLINT(cppcoreguidelines-owning-memory)
    } catch (const std::bad_alloc&) {
        std::free(region);  // NOLINT(cppcoreguidelines-no-malloc)
        throw StatusError(ANIRA_ERROR_OUT_OF_MEMORY,
                          "inference thread: no memory for the Wasm Worker's boot record");
    }
    boot->m_enter = enter;
    boot->m_arg = arg;
    boot->m_module_url = module_url;
    const emscripten_wasm_worker_t id = emscripten_create_wasm_worker(region, bytes);
    if (id == 0) {
        delete boot;        // NOLINT(cppcoreguidelines-owning-memory)
        std::free(region);  // NOLINT(cppcoreguidelines-no-malloc)
        return {};
    }
    emscripten_wasm_worker_post_function_vi(id,
                                            &boot_worker,
                                            static_cast<int>(reinterpret_cast<uintptr_t>(boot)));
    return Worker{id, region, boot};
}

bool cancel_boot(Worker& worker) {
    if (worker.m_id == 0) { return false; }
    auto& boot = *static_cast<Boot*>(worker.m_boot);
    uint32_t expected = k_booting;
    // seq_cst: record_failure() and clear_boot_failure() order their looks against this cancel.
    if (!boot.m_state.compare_exchange_strong(expected, k_cancelled)) { return false; }
    s_cancelled.push_back(Cancelled{worker, emscripten_get_now()});
    worker = Worker{};
    if (!s_reaper_armed) {
        s_reaper_armed = true;
        arm_reaper();
    }
    return true;
}

bool has_left(const Worker& worker) {
    return worker.m_boot != nullptr &&
           static_cast<const Boot*>(worker.m_boot)->m_left.load(std::memory_order::acquire) != 0;
}

const char* boot_failure() noexcept {
    return s_failure_state.load() == k_failure_recorded ? s_failure.data() : nullptr;
}

void clear_boot_failure() noexcept {
    // Every worker of the stopped thread groups left its loop or was cancelled; a cancelled one
    // still booting either sees its cancel and records nothing, or holds the word for its few
    // bytes (record_failure).
    while (true) {
        uint32_t state = s_failure_state.load();
        if (state == k_failure_none) { return; }
        if (state == k_failure_recorded &&
            s_failure_state.compare_exchange_strong(state, k_failure_none)) {
            return;
        }
    }
}

void terminate_worker(Worker& worker, bool free_memory) {
    if (worker.m_id == 0) { return; }
    emscripten_terminate_wasm_worker(worker.m_id);
    if (free_memory) {
        std::free(worker.m_region);                // NOLINT(cppcoreguidelines-no-malloc)
        delete static_cast<Boot*>(worker.m_boot);  // NOLINT(cppcoreguidelines-owning-memory)
    }
    worker = Worker{};
}

}  // namespace anira::em
