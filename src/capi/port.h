#ifndef ANIRA_CAPI_PORT_H
#define ANIRA_CAPI_PORT_H
/*
 * The ports of a C-created handler: what each tensor of the model config IS inside the handler.
 * anira_handler holds one vector of ports per side, indexed by slot (the tensor's position in
 * the model config's list of its side), and the role of the tensor's spec decides the arm:
 *
 *   Streamed -> StreamPort: the session's ring, and what a host block of the slot must carry.
 *   Static   -> StaticPort: the stored whole-tensor value in the spec's shape and dtype, an
 *               input's (StaticInputSlot) or an output's (StaticOutputSlot).
 *   State    -> StatePort: the input half holds the state, a StateSlot (two buffers in the
 *               spec's shape and dtype, one read and one written per inference, swapped by a
 *               flip) and the generation it was last bound under; the output half names the
 *               input slot it feeds (m_partner). The processor runner binds the model's State
 *               input to the read buffer and the model's State output to the write buffer
 *               ahead of before_inference and flips them behind after_inference, on the
 *               inference thread; no Hard entry carries it.
 *   Buffer   -> BufferPort: nothing. A Buffer tensor is a per-job payload of the Async
 *               contract and is refused under a Hard one at prepare.
 *
 * The vectors are built once, at anira_handler_create, and never resized; an arm never changes.
 * prepare fills the fields of a StreamPort; every per-call path only reads (std::get_if, which
 * cannot throw). The entries of the handler and the processor runner ask the port: which entry
 * takes a slot, what a multi form's element must be, what the chain materialises and captures.
 * Private to src/capi (and the tests through the src/ include directory): header-inline, not
 * installed, not exported.
 *
 * The Static value: sized and zeroed once, at anira_handler_create, untouched by prepare and by
 * reset: what anira_handler_set_static_input stores and the processor runner materialises into the
 * model's input tensors, and what the chain captures from the model's output tensors and
 * anira_handler_get_static_output returns.
 *
 * The two sides of a Static value have opposite readers and writers, and each has the latch
 * that lets its real-time side run without a wait:
 *
 * - An input (StaticInputSlot) is stored by a host, on any thread (a UI thread, the driving
 *   thread through a multi form, a web node's render callback for an AudioParam), and read by
 *   the chain's pre_process, one reader. It has three buffers and one word that says which is
 *   the middle one and whether it is fresh. A writer copies into the buffer that is its own
 *   and exchanges it with the middle one; the reader exchanges its buffer with the middle one
 *   when that is fresh, and copies its own. No buffer is ever both sides': the reader never
 *   waits for a writer and never retries, and a tensor never tears. Two writers would share
 *   the writer's buffer, so a store claims the writer's side first (one compare-and-swap) and
 *   a second one that finds it claimed stores nothing: ANIRA_ERROR_CONCURRENT_CALL.
 * - An output (StaticOutputSlot) is written by the chain's post_process, one writer, and read
 *   by a host on any thread, any number of readers. It has a sequence counter: odd while the
 *   write runs; a reader copies and takes the copy only when the counter was even and is
 *   unchanged afterwards, so a reader never sees a torn tensor. The values sit in atomic
 *   64-bit words, so a read that overlaps the write is a read of atomics (no data race) whose
 *   result is dropped; two fences order the words against the counter (StaticOutputSlot has
 *   the rule). The writer never waits. A reader on another thread copies again for as long as
 *   writes land inside its copy: it takes no lock and holds the writer up by nothing, but it
 *   has no fixed bound (the captures of one block's chunks follow one another closely, and a
 *   writer preempted inside a write keeps it going), so it must not be a thread that keeps
 *   the driving thread from running. On the driving thread (the Hard entries and the chain
 *   run there) nothing retries.
 *
 * The State value has no latch: only the inference thread touches its two buffers, one chunk at
 * a time under the run list's hold of the session (a pair makes the session exclusive), except
 * at prepare, which zeroes
 * them while no chunk exists, and a white-box reader at quiescence. An engine binds them as
 * plain memory: the read buffer is the model's State input of an inference and the write
 * buffer its State output, and a successful inference flips the two, so the state moves by
 * pointer and never by a copy of anira's (an engine that copies its tensors copies, as for
 * every other slot). Zeroed at create and at every prepare; the read buffer is re-zeroed at
 * the first inference of a new generation (a reset).
 *
 * Nothing here allocates, locks or calls the system after construction, so every member but
 * the constructors is legal on the driving thread. Nothing converts: a tensor's dtype is the
 * slot's.
 */

#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "../scheduler/TensorRun.h"
#include "../utils/Backoff.h"
#include "../utils/RingBuffer.h"

namespace anira::capi {

/// What a Static tensor is: the spec's shape and dtype, the sizes that follow from them, and the
/// check of a host tensor against them. The base of the two stored values: an input's
/// (StaticInputSlot) and an output's (StaticOutputSlot).
class StaticLayout {
public:
    /// `shape` is the spec's (every extent above 0, at most ANIRA_MAX_RANK of them), `dtype`
    /// the spec's.
    StaticLayout(std::vector<int64_t> shape, anira_dtype dtype)
        : m_shape(std::move(shape)), m_dtype(dtype), m_element_size(tensor_run::dtype_size(dtype)) {
        // anira_tensor holds ANIRA_MAX_RANK extents, and so does a spec.
        if (m_shape.size() > ANIRA_MAX_RANK) { m_shape.resize(ANIRA_MAX_RANK); }
        m_num_elements = 1;
        for (const int64_t extent : m_shape) {
            m_num_elements *= extent > 0 ? static_cast<size_t>(extent) : 0;
        }
        m_num_bytes = m_num_elements * m_element_size;
    }
    StaticLayout(const StaticLayout&) = delete;
    StaticLayout& operator=(const StaticLayout&) = delete;
    StaticLayout(StaticLayout&&) = delete;
    StaticLayout& operator=(StaticLayout&&) = delete;

    const std::vector<int64_t>& shape() const noexcept { return m_shape; }
    anira_dtype dtype() const noexcept { return m_dtype; }
    size_t num_elements() const noexcept { return m_num_elements; }
    size_t num_bytes() const noexcept { return m_num_bytes; }

    /**
     * @brief Whether `tensor` fits the slot: the whole tensor in the spec's shape and dtype,
     * over host memory its strides can address. A check, never a clamp: there is no partial
     * tensor and no count.
     *
     * A status only: no allocation, no log. The order is fixed, so a tensor that is wrong in
     * two ways reports the earlier one: the domain, the flags, the rank and every extent, the
     * dtype, then the memory and the strides.
     *
     * @param tensor The host tensor
     * @param output Whether anira writes the memory (ANIRA_TENSOR_READ_ONLY is refused then)
     * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a domain other than ANIRA_DOMAIN_HOST
     * and ANIRA_DOMAIN_HOST_PINNED, a read-only output, a rank or an extent other than the
     * spec's (an empty tensor and a zeroed record are another shape), NULL memory, a
     * byte_offset beyond size_t, a negative stride, a stride of 0 on an axis longer than 1
     * (all-zero strides are packed row-major), memory that does not start on a multiple of
     * the element size; ANIRA_ERROR_NOT_SUPPORTED for ANIRA_TENSOR_PLANAR (a Static tensor is
     * one block) and for a flag bit this library does not know; ANIRA_ERROR_CONFIG for a
     * dtype other than the spec's (nothing converts)
     */
    anira_status check(const anira_tensor& tensor, bool output) const noexcept {
        if (tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST) &&
            tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST_PINNED)) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        constexpr uint32_t k_accepted_flags = static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY) |
                                              static_cast<uint32_t>(ANIRA_TENSOR_DISCARD_CONTENTS) |
                                              static_cast<uint32_t>(ANIRA_TENSOR_HOST_COHERENT);
        if ((tensor.flags & ~k_accepted_flags) != 0U) { return ANIRA_ERROR_NOT_SUPPORTED; }
        if (output && (tensor.flags & static_cast<uint32_t>(ANIRA_TENSOR_READ_ONLY)) != 0U) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        if (static_cast<size_t>(tensor.ndim) != m_shape.size()) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        for (size_t axis = 0; axis < m_shape.size(); ++axis) {
            if (tensor.shape[axis] != m_shape[axis]) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        }
        if (tensor.dtype != m_dtype) { return ANIRA_ERROR_CONFIG; }

        const auto offset = static_cast<size_t>(tensor.byte_offset);
        if (static_cast<uint64_t>(offset) != tensor.byte_offset) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        if (!is_packed(tensor)) {
            for (size_t axis = 0; axis < m_shape.size(); ++axis) {
                const int64_t stride = tensor.strides[axis];
                if (stride < 0 || (stride == 0 && m_shape[axis] > 1)) {
                    return ANIRA_ERROR_INVALID_ARGUMENT;
                }
            }
        }
        const void* base = tensor.handle.host.ptr;
        if (base == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
        if (m_element_size > 1 &&
            (reinterpret_cast<uintptr_t>(base) + offset) % m_element_size != 0) {
            return ANIRA_ERROR_INVALID_ARGUMENT;
        }
        return ANIRA_OK;
    }

protected:
    ~StaticLayout() = default;

    size_t element_size() const noexcept { return m_element_size; }

    /// All-zero strides: packed row-major.
    bool is_packed(const anira_tensor& tensor) const noexcept {
        for (size_t axis = 0; axis < m_shape.size(); ++axis) {
            if (tensor.strides[axis] != 0) { return false; }
        }
        return true;
    }

    /// Every element in row-major order with its offset, in elements, from the first: an
    /// odometer over the slot's axes (at most ANIRA_MAX_RANK of them).
    template <typename Visit>
    void walk(const anira_tensor& tensor, Visit&& visit) const noexcept {
        std::array<int64_t, ANIRA_MAX_RANK> index{};
        const size_t rank = std::min<size_t>(m_shape.size(), ANIRA_MAX_RANK);
        ptrdiff_t offset = 0;
        for (size_t element = 0; element < m_num_elements; ++element) {
            visit(element, offset);
            for (size_t axis = rank; axis-- > 0;) {
                offset += static_cast<ptrdiff_t>(tensor.strides[axis]);
                if (++index[axis] < m_shape[axis]) { break; }
                offset -= static_cast<ptrdiff_t>(tensor.strides[axis] * m_shape[axis]);
                index[axis] = 0;
            }
        }
    }

private:
    std::vector<int64_t> m_shape;
    anira_dtype m_dtype;
    size_t m_element_size;
    size_t m_num_elements = 0;
    size_t m_num_bytes = 0;
};

/// The stored value of one Static output: one writer, any number of readers, behind a sequence
/// counter (the file comment has the rule). Allocates at construction only; the values are
/// all-zero bits, the zero of every dtype.
class StaticOutputSlot final : public StaticLayout {
public:
    static_assert(std::atomic<uint64_t>::is_always_lock_free,
                  "a Static output is captured on the driving thread: it requires lock-free "
                  "64-bit words");

    StaticOutputSlot(std::vector<int64_t> shape, anira_dtype dtype)
        : StaticLayout(std::move(shape), dtype) {
        // Value-initialised: all-zero bits. Never resized afterwards (an atomic does not move).
        m_words = std::vector<std::atomic<uint64_t>>((num_bytes() + k_word - 1) / k_word);
    }
    ~StaticOutputSlot() = default;

    /// The writer over packed row-major memory of `num_bytes` bytes at most (the chain's
    /// capture of a model output); the slot's own size bounds the copy. One writer at a time.
    void write_packed(const void* source, size_t num_bytes) noexcept {
        begin_write();
        store_bytes(0,
                    static_cast<const unsigned char*>(source),
                    std::min(num_bytes, this->num_bytes()));
        end_write();
    }

    /// A reader: the whole tensor into the memory of `tensor`, written by its strides.
    /// `tensor` passed check() as an output. Never a torn tensor, on any thread.
    void read(const anira_tensor& tensor) const noexcept {
        auto* base = static_cast<unsigned char*>(tensor.handle.host.ptr) +
                     static_cast<size_t>(tensor.byte_offset);
        const bool packed = is_packed(tensor);
        for (;;) {
            const uint64_t before = begin_read();
            if (packed) {
                load_bytes(0, base, num_bytes());
            } else {
                walk(tensor, [&](size_t element, ptrdiff_t offset) {
                    load_bytes(element * element_size(),
                               base + (offset * static_cast<ptrdiff_t>(element_size())),
                               element_size());
                });
            }
            if (end_read(before)) { return; }
        }
    }

    /// A reader into packed row-major memory of `num_bytes` bytes at most.
    void read_packed(void* destination, size_t num_bytes) const noexcept {
        const size_t count = std::min(num_bytes, this->num_bytes());
        for (;;) {
            const uint64_t before = begin_read();
            load_bytes(0, static_cast<unsigned char*>(destination), count);
            if (end_read(before)) { return; }
        }
    }

private:
    static constexpr size_t k_word = sizeof(uint64_t);

    // The order of the counter and the words. The words are relaxed atomics, and no memory
    // order of a counter operation orders them, however strong: as another thread sees it, the
    // word stores that follow a store of the counter may land ahead of it, and the word loads
    // that precede a load of the counter may run behind it. arm64 reorders both; x86 and
    // WebAssembly do not, which hides a missing order there. Two fences do order them (Boehm, "Can
    // Seqlocks Get Along With Programming Language Memory Models?", MSPC 2012): the writer's
    // release fence between the odd counter and its first word, a reader's acquire fence
    // between its last word and its second look at the counter. A reader that loaded one word
    // of a write has then seen that write's odd counter by its second look, which differs from
    // its first, and it copies again. The even store is a release and the first look an
    // acquire, so a reader that starts on an even counter sees every word of the writes up to
    // it.
    //
    // A load and a store of the counter, not an increment: the slot has one writer, the
    // driving thread (one driving thread hands the counter to the next through its lease on
    // the plan table).
    void begin_write() noexcept {
        m_sequence.store(m_sequence.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
    }
    void end_write() noexcept {
        m_sequence.store(m_sequence.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }

    /// A reader's first look: the counter once no write runs, which is even. While one runs,
    /// the reader looks again behind a pause of the CPU (detail::cpu_pause(), which is empty on
    /// WebAssembly: there it looks again at once): no system call, so a reader may be a
    /// real-time thread, and no bound, so it must not be one that keeps the writer from
    /// running.
    uint64_t begin_read() const noexcept {
        for (;;) {
            const uint64_t before = m_sequence.load(std::memory_order_acquire);
            if ((before & 1U) == 0U) { return before; }
            anira::detail::cpu_pause();
        }
    }

    /// A reader's second look, behind its copy: whether no write began since the first one,
    /// so that the copy is one whole value.
    bool end_read(uint64_t before) const noexcept {
        std::atomic_thread_fence(std::memory_order_acquire);
        return m_sequence.load(std::memory_order_relaxed) == before;
    }

    void store_bytes(size_t byte_offset, const unsigned char* source, size_t count) noexcept {
        while (count > 0) {
            const size_t word = byte_offset / k_word;
            const size_t within = byte_offset % k_word;
            const size_t chunk = std::min(count, k_word - within);
            std::array<unsigned char, k_word> bytes{};
            if (chunk < k_word) {
                const uint64_t held = m_words[word].load(std::memory_order_relaxed);
                std::memcpy(bytes.data(), &held, k_word);
            }
            std::memcpy(bytes.data() + within, source, chunk);
            uint64_t value = 0;
            std::memcpy(&value, bytes.data(), k_word);
            m_words[word].store(value, std::memory_order_relaxed);
            byte_offset += chunk;
            source += chunk;
            count -= chunk;
        }
    }

    void load_bytes(size_t byte_offset, unsigned char* destination, size_t count) const noexcept {
        while (count > 0) {
            const size_t word = byte_offset / k_word;
            const size_t within = byte_offset % k_word;
            const size_t chunk = std::min(count, k_word - within);
            const uint64_t held = m_words[word].load(std::memory_order_relaxed);
            std::array<unsigned char, k_word> bytes{};
            std::memcpy(bytes.data(), &held, k_word);
            std::memcpy(destination, bytes.data() + within, chunk);
            byte_offset += chunk;
            destination += chunk;
            count -= chunk;
        }
    }

    std::atomic<uint64_t> m_sequence{0};         ///< Odd while a write runs
    std::vector<std::atomic<uint64_t>> m_words;  ///< The values, eight bytes per word
};

/// The stored value of one Static input: writers on any thread, one at a time, and one reader
/// that never waits, over three buffers (the file comment has the rule). Allocates at
/// construction only; the values are all-zero bits, the zero of every dtype.
class StaticInputSlot final : public StaticLayout {
public:
    static_assert(std::atomic<uint8_t>::is_always_lock_free &&
                      std::atomic<bool>::is_always_lock_free,
                  "a Static input is stored and read on real-time threads: it requires lock-free "
                  "words");

    StaticInputSlot(std::vector<int64_t> shape, anira_dtype dtype)
        : StaticLayout(std::move(shape), dtype) {
        // Each buffer takes whole blocks of k_alignment bytes, so that the writer's buffer and
        // the reader's never share a cache line; one block more lets the first one start on a
        // boundary whatever the allocator handed out. Value-initialised: zeros.
        const size_t block = std::max<size_t>(num_bytes(), 1);
        const size_t stride = ((block + k_alignment - 1) / k_alignment) * k_alignment;
        m_storage = std::vector<unsigned char>((k_buffers * stride) + k_alignment);
        const auto base = reinterpret_cast<uintptr_t>(m_storage.data());
        const uintptr_t aligned =
            (base + k_alignment - 1) & ~static_cast<uintptr_t>(k_alignment - 1);
        for (size_t i = 0; i < k_buffers; ++i) {
            m_buffers[i] = m_storage.data() + (aligned - base) + (i * stride);
        }
    }
    ~StaticInputSlot() = default;

    /// The writer's side of the slot for one store: claimed by a compare-and-swap, given back
    /// by the destructor's release store, which the next claim's acquire reads, so everything
    /// one writer did to its buffer happens before the next writer's first step. Neither
    /// copied nor moved. Made by claim_writer() alone.
    class WriterClaim {
        struct Key {
            explicit Key() = default;
        };
        friend class StaticInputSlot;

    public:
        WriterClaim(Key /*only the slot*/, std::atomic<bool>& writing) noexcept
            : m_writing(&writing) {}
        ~WriterClaim() { m_writing->store(false, std::memory_order_release); }
        WriterClaim(const WriterClaim&) = delete;
        WriterClaim& operator=(const WriterClaim&) = delete;
        WriterClaim(WriterClaim&&) = delete;
        WriterClaim& operator=(WriterClaim&&) = delete;

    private:
        std::atomic<bool>* m_writing;
    };

    /// Claims the writer's side: one compare-and-swap, no wait, no loop. Nothing while another
    /// writer holds it. What write() does first; a test holds one to stand for a writer inside
    /// its store. The claim lasts as long as the returned object.
    [[nodiscard]] std::optional<WriterClaim> claim_writer() noexcept {
        bool writing = false;
        if (!m_writing.compare_exchange_strong(writing,
                                               true,
                                               std::memory_order_acquire,
                                               std::memory_order_relaxed)) {
            return std::nullopt;
        }
        return std::optional<WriterClaim>(std::in_place, WriterClaim::Key{}, m_writing);
    }

    /**
     * @brief A writer: the whole tensor out of `tensor`, read by its strides, becomes the value
     * the reader takes next
     *
     * On any thread. Copies into the buffer no reader can see and publishes it with one
     * exchange; never waits, never retries, allocates nothing.
     *
     * @param tensor The host tensor; it passed check() as an input
     * @return ANIRA_OK; ANIRA_ERROR_CONCURRENT_CALL, with nothing stored, while another writer
     * is inside its store
     */
    anira_status write(const anira_tensor& tensor) noexcept {
        const std::optional<WriterClaim> claim = claim_writer();
        if (!claim.has_value()) { return ANIRA_ERROR_CONCURRENT_CALL; }
        const auto* base = static_cast<const unsigned char*>(tensor.handle.host.ptr) +
                           static_cast<size_t>(tensor.byte_offset);
        unsigned char* back = m_buffers[m_back];
        if (is_packed(tensor)) {
            std::memcpy(back, base, num_bytes());
        } else {
            walk(tensor, [&](size_t element, ptrdiff_t offset) {
                std::memcpy(back + (element * element_size()),
                            base + (offset * static_cast<ptrdiff_t>(element_size())),
                            element_size());
            });
        }
        // The buffer just written becomes the middle one, marked fresh; the one that was there
        // (a value the reader took already, or one it never came for) is the next to write.
        const uint8_t previous =
            m_middle.exchange(static_cast<uint8_t>(m_back | k_fresh), std::memory_order_acq_rel);
        m_back = static_cast<uint8_t>(previous & k_index);
        return ANIRA_OK;
    }

    /**
     * @brief The reader: the value stored last, into packed row-major memory of `num_bytes`
     * bytes at most (the chain's materialisation of a model input)
     *
     * One reader at a time, its calls ordered (the entries of the driving thread are, by their
     * lease on the plan table). One load, an exchange when a writer stored since the last
     * read, and the copy: no wait and no retry, whatever the writers do. Never a torn tensor:
     * the buffer it copies is no writer's. Not const: a read that finds a fresh value takes
     * it, which changes the buffer that is the reader's, so a const view of the slot cannot
     * read (and two holders of one could not both be the one reader).
     */
    void read_packed(void* destination, size_t num_bytes) noexcept {
        if ((m_middle.load(std::memory_order_acquire) & k_fresh) != 0U) {
            // Take the fresh buffer and hand the one read until now back as the middle one,
            // not fresh: a writer overwrites it next.
            const uint8_t previous = m_middle.exchange(m_front, std::memory_order_acq_rel);
            m_front = static_cast<uint8_t>(previous & k_index);
        }
        std::memcpy(destination, m_buffers[m_front], std::min(num_bytes, this->num_bytes()));
    }

private:
    static constexpr size_t k_buffers = 3;
    /// The buffers' boundary and block: 128 bytes, the cache line the arm64 cores of Apple's
    /// machines report (hw.cachelinesize) and two lines of the other targets, so that a
    /// writer's buffer and the reader's share a line on none of them.
    static constexpr size_t k_alignment = 128;
    static constexpr uint8_t k_index = 0x3U;  ///< the middle buffer's index in the word
    static constexpr uint8_t k_fresh = 0x4U;  ///< set by a store, cleared by the read that takes it

    std::vector<unsigned char> m_storage;  ///< the three buffers plus one alignment block
    std::array<unsigned char*, k_buffers> m_buffers{};
    /// Which buffer is whose. The reader owns m_front and a writer, under its claim, m_back;
    /// the third one is the middle, named by the word the two sides exchange.
    uint8_t m_front = 0;
    uint8_t m_back = 2;
    std::atomic<uint8_t> m_middle{1};
    std::atomic<bool> m_writing{false};  ///< a writer is inside its store
};

/// A Streamed tensor. The fields are prepare's (the contract resolves the ring dtype, the
/// validator the channel count, the session sizes the ring); create leaves the defaults.
struct StreamPort {
    uint32_t m_channels = 1;                     ///< shape[0] a host block of the slot must have
    anira_dtype m_ring_dtype = ANIRA_DTYPE_F32;  ///< the dtype a host block of the slot must carry
    /// The most samples a host block of the slot may carry, shape[1]: one host block of the
    /// contract's host_block_max on the slot's stream, ceil(rho * P) with rho the block in hops and
    /// P the slot's samples per hop (LatencyCalculator), what the latency and the rings were
    /// sized for. 0 before prepare.
    size_t m_max_samples = 0;
    /// The slot's ring: the port's for the handler's life, sized and re-initialised in place by
    /// every session prepare (HardStream::prepare), so its address never changes; empty
    /// (no channel) before the first prepare. Mutable: the stream moves through it while the
    /// port itself (its arm, its fields) stays what prepare made it, so a const view of the
    /// ports (a processor frame's) still hands out the ring.
    mutable anira_ring m_ring;
};

/// A Static tensor: the typed whole-tensor value of its side, an input's (three buffers, any
/// thread may store) or an output's (a sequence counter, any thread may read). The side is the
/// arm of m_value: the constructor names it (std::in_place_type<StaticInputSlot> or
/// <StaticOutputSlot>) and nothing changes it afterwards, since neither arm can be assigned or
/// moved (both hold atomics). So the port is constructed in place and always holds exactly one
/// of the two.
struct StaticPort {
    template <typename Side>
    StaticPort(std::in_place_type_t<Side> side, std::vector<int64_t> shape, anira_dtype dtype)
        : m_value(side, std::move(shape), dtype) {}

    /// The stored value of an input; NULL on the output side.
    StaticInputSlot* input() noexcept { return std::get_if<StaticInputSlot>(&m_value); }
    const StaticInputSlot* input() const noexcept { return std::get_if<StaticInputSlot>(&m_value); }

    /// The stored value of an output; NULL on the input side.
    StaticOutputSlot* output() noexcept { return std::get_if<StaticOutputSlot>(&m_value); }
    const StaticOutputSlot* output() const noexcept {
        return std::get_if<StaticOutputSlot>(&m_value);
    }

    /// The shape, the dtype and the check of the port's tensor, whichever side it is on.
    const StaticLayout& layout() const noexcept {
        const StaticInputSlot* stored = input();
        if (stored != nullptr) { return *stored; }
        return *output();  // the other arm: there are two, and one is always held
    }

    std::variant<StaticInputSlot, StaticOutputSlot> m_value;
};

/// The value of one declared state pair: two buffers in the spec's shape and dtype, each
/// starting on a 64-byte boundary (explicit over-allocation of one block), one read and one
/// written per inference. The processor runner binds the model's State input to read() and the
/// model's State output of the pair to write() ahead of the inference and flips the two behind
/// a successful one, so the produced state is the next inference's input without a copy of
/// anira's; a failed inference leaves the read buffer the last good state. Under a plan whose
/// engine keeps its own aliasing (ANIRA_ENGINE_FLAG_STATE_ALIAS) both halves are bound to
/// read() and nothing flips: the engine updates the state in place, every address stays put
/// across calls (what a captured graph needs), and the one buffer is the state a plan without
/// the flag reads next (a plan switch keeps the state either way). The pair is the model's:
/// every plan of the one variant runs the same pair, in the pair's domain (domain()). Nothing
/// here allocates after construction. Non-copyable and non-movable: the ports name its memory.
class StateSlot {
public:
    /// `shape` is the spec's (every extent above 0, at most ANIRA_MAX_RANK of them), `dtype`
    /// the spec's. Allocates; both buffers are all-zero bits, the zero of every dtype.
    StateSlot(std::vector<int64_t> shape, anira_dtype dtype)
        : m_shape(std::move(shape)), m_dtype(dtype), m_element_size(tensor_run::dtype_size(dtype)) {
        if (m_shape.size() > ANIRA_MAX_RANK) { m_shape.resize(ANIRA_MAX_RANK); }
        m_num_elements = 1;
        for (const int64_t extent : m_shape) {
            m_num_elements *= extent > 0 ? static_cast<size_t>(extent) : 0;
        }
        m_num_bytes = m_num_elements * m_element_size;
        // Each buffer takes whole blocks of k_alignment bytes, so that the second one starts
        // on a boundary too; one block more lets the first one start on a boundary whatever
        // the allocator handed out. Value-initialised: zeros.
        const size_t block = std::max<size_t>(m_num_bytes, 1);
        m_stride = ((block + k_alignment - 1) / k_alignment) * k_alignment;
        m_storage = std::vector<unsigned char>((2 * m_stride) + k_alignment);
        const auto base = reinterpret_cast<uintptr_t>(m_storage.data());
        const uintptr_t aligned =
            (base + k_alignment - 1) & ~static_cast<uintptr_t>(k_alignment - 1);
        m_buffers[0] = m_storage.data() + (aligned - base);
        m_buffers[1] = m_buffers[0] + m_stride;
    }
    ~StateSlot() = default;
    StateSlot(const StateSlot&) = delete;
    StateSlot& operator=(const StateSlot&) = delete;
    StateSlot(StateSlot&&) = delete;
    StateSlot& operator=(StateSlot&&) = delete;

    /// Every buffer starts on a multiple of this many bytes (what the engines that bind caller
    /// memory ask for at most).
    static constexpr size_t k_alignment = 64;

    const std::vector<int64_t>& shape() const noexcept { return m_shape; }
    anira_dtype dtype() const noexcept { return m_dtype; }
    size_t num_elements() const noexcept { return m_num_elements; }
    size_t num_bytes() const noexcept { return m_num_bytes; }

    /// The domain the two buffers live in, which the bound descriptors report: the engine
    /// domain of the plans that run the pair, the declared host-end domain of the slot
    /// (anira_contract_set_host_domain) overriding it; host memory for every engine of this
    /// pre-release, so the buffers above are the pair wherever it runs. Set at prepare, while
    /// no chunk exists; read on the inference thread.
    anira_domain domain() const noexcept { return m_domain; }
    void set_domain(anira_domain domain) noexcept { m_domain = domain; }

    /// The buffer the next inference reads its State input from: the last promoted state.
    void* read() noexcept { return m_buffers[m_read]; }
    /// The same for a reader at quiescence (a white-box check; no latch guards it).
    const void* read() const noexcept { return m_buffers[m_read]; }
    /// The buffer the next inference writes its State output into.
    void* write() noexcept { return m_buffers[1 - m_read]; }

    /// The promotion: what was written is what the next inference reads, and the buffer it
    /// read becomes the one it writes. A pointer swap.
    void flip() noexcept { m_read = 1 - m_read; }

    /// The re-initialisation of the state at the first inference of a new generation: the read
    /// buffer to all-zero bits; the write buffer is about to be overwritten anyway.
    void zero_read() noexcept { std::memset(read(), 0, m_num_bytes); }

    /// Both buffers to all-zero bits: create and prepare, while no chunk exists.
    void zero_both() noexcept {
        std::memset(m_buffers[0], 0, m_num_bytes);
        std::memset(m_buffers[1], 0, m_num_bytes);
    }

private:
    std::vector<int64_t> m_shape;
    anira_dtype m_dtype;
    size_t m_element_size;
    size_t m_num_elements = 0;
    size_t m_num_bytes = 0;
    size_t m_stride = 0;                   ///< the bytes from one buffer's start to the other's
    std::vector<unsigned char> m_storage;  ///< both buffers plus one alignment block
    std::array<unsigned char*, 2> m_buffers{};
    size_t m_read = 0;  ///< which of the two is read; the other is written
    anira_domain m_domain = ANIRA_DOMAIN_HOST;
};

/// One half of a declared state pair. The INPUT half holds the state: a StateSlot in the
/// spec's shape and dtype, whose read buffer the processor runner binds to the model's State
/// input ahead of before_inference and whose write buffer it binds to the model's State output
/// of the pair, flipping the two behind a successful after_inference, and the generation the
/// value was last bound under and the state epoch beside it (a chunk stamped with another
/// generation is the first of a new stream, one stamped with another state epoch the first
/// behind a switch to another variant under ANIRA_VARIANT_STATE_FRESH: the read buffer starts
/// over at zeros). The OUTPUT half holds no value: its `m_partner`
/// names the input slot whose write buffer it is bound to. On both halves `m_partner` is the
/// slot of the other half, on the other side. Constructed in place (the ports name the
/// buffers). The value and the generation are the inference thread's, under the run list's hold
/// of the session (a pair makes the session exclusive), except at prepare, which zeroes them
/// while no chunk exists, and a white-box reader at quiescence.
struct StatePort {
    /// The input half: the two buffers, all-zero bits, in `shape` and `dtype` (the spec's).
    StatePort(std::vector<int64_t> shape, anira_dtype dtype)
        : m_value(std::in_place, std::move(shape), dtype) {}
    /// The output half: no value.
    StatePort() = default;

    /// No chunk carries this stamp: the first bind after a prepare re-initialises.
    static constexpr uint64_t k_no_generation = UINT64_MAX;

    std::optional<StateSlot> m_value;  ///< engaged on the input half only
    uint32_t m_partner = 0;            ///< the slot of the other half, on the other side
    /// The generation the value was last bound under; k_no_generation after prepare. Plain
    /// field: the inference thread's, under the run list's hold, like the value.
    uint64_t m_generation = k_no_generation;
    /// The state epoch the value was last bound under (SessionElement::m_state_epoch as the
    /// chunk carried it), adopted with the generation. The inference thread's, like it.
    uint64_t m_state_epoch = 0;
};

/// A Buffer tensor holds nothing: prepare refuses the spec under a Hard contract, so no
/// per-call path ever meets the arm.
struct BufferPort {};

/// What the tensor of a slot is inside the handler. The arm follows the spec's role and never
/// changes after anira_handler_create.
using Port = std::variant<StreamPort, StaticPort, StatePort, BufferPort>;

/// The ports of one side of a handler, indexed by slot: one per tensor of the model config's
/// list of that side. Made once, with its count, by anira_handler_create (which then sets each
/// arm by the spec's role), and never resized, copied or moved: no port moves for the handler's
/// life, so neither does the ring of a stream port or the value of a static or a state port,
/// whose addresses the session (HardStream::send_ring / receive_ring), the processor runner
/// and every processor frame hold across calls. The guarantee is the type's: nothing here
/// resizes.
class Ports {
public:
    /// `count` stream ports.
    explicit Ports(size_t count) : m_ports(count) {}
    ~Ports() = default;
    Ports(const Ports&) = delete;
    Ports& operator=(const Ports&) = delete;
    Ports(Ports&&) = delete;
    Ports& operator=(Ports&&) = delete;

    size_t size() const noexcept { return m_ports.size(); }
    bool empty() const noexcept { return m_ports.empty(); }
    Port& operator[](size_t slot) noexcept { return m_ports[slot]; }
    const Port& operator[](size_t slot) const noexcept { return m_ports[slot]; }
    std::vector<Port>::iterator begin() noexcept { return m_ports.begin(); }
    std::vector<Port>::iterator end() noexcept { return m_ports.end(); }
    std::vector<Port>::const_iterator begin() const noexcept { return m_ports.begin(); }
    std::vector<Port>::const_iterator end() const noexcept { return m_ports.end(); }

private:
    std::vector<Port> m_ports;  ///< sized by the constructor, never again
};

/// The role a port's arm stands for: a plain read of the variant's index.
inline anira_role port_role(const Port& port) noexcept {
    if (std::holds_alternative<StreamPort>(port)) { return ANIRA_ROLE_STREAMED; }
    if (std::holds_alternative<StaticPort>(port)) { return ANIRA_ROLE_STATIC; }
    if (std::holds_alternative<StatePort>(port)) { return ANIRA_ROLE_STATE; }
    return ANIRA_ROLE_BUFFER;
}

/// The stream port of a slot, or NULL for a tensor of another role and for a slot at or beyond
/// the side's count.
inline const StreamPort* stream_port(const Ports& ports, size_t slot) noexcept {
    return slot < ports.size() ? std::get_if<StreamPort>(&ports[slot]) : nullptr;
}

/// The static port of a slot, or NULL for a tensor of another role and for a slot at or beyond
/// the side's count.
inline const StaticPort* static_port(const Ports& ports, size_t slot) noexcept {
    return slot < ports.size() ? std::get_if<StaticPort>(&ports[slot]) : nullptr;
}

/// What the Static tensor of a slot is (shape, dtype, check), on either side; NULL as
/// static_port().
inline const StaticLayout* static_layout(const Ports& ports, size_t slot) noexcept {
    const StaticPort* port = static_port(ports, slot);
    return port != nullptr ? &port->layout() : nullptr;
}

/// The stored value of a Static input slot of the input side's ports; NULL as static_port(),
/// and for a port of the output side.
inline StaticInputSlot* static_input_slot(Ports& ports, size_t slot) noexcept {
    StaticPort* port = slot < ports.size() ? std::get_if<StaticPort>(&ports[slot]) : nullptr;
    return port != nullptr ? port->input() : nullptr;
}

inline const StaticInputSlot* static_input_slot(const Ports& ports, size_t slot) noexcept {
    const StaticPort* port = static_port(ports, slot);
    return port != nullptr ? port->input() : nullptr;
}

/// The stored value of a Static output slot of the output side's ports; NULL as static_port(),
/// and for a port of the input side.
inline StaticOutputSlot* static_output_slot(Ports& ports, size_t slot) noexcept {
    StaticPort* port = slot < ports.size() ? std::get_if<StaticPort>(&ports[slot]) : nullptr;
    return port != nullptr ? port->output() : nullptr;
}

inline const StaticOutputSlot* static_output_slot(const Ports& ports, size_t slot) noexcept {
    const StaticPort* port = static_port(ports, slot);
    return port != nullptr ? port->output() : nullptr;
}

/// Whether the slot is one half of a declared state pair (false at or beyond the side's count).
inline bool is_state_port(const Ports& ports, size_t slot) noexcept {
    return slot < ports.size() && std::holds_alternative<StatePort>(ports[slot]);
}

}  // namespace anira::capi

#endif  // ANIRA_CAPI_PORT_H
