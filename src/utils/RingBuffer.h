#ifndef ANIRA_RINGBUFFER_H
#define ANIRA_RINGBUFFER_H

#include <anira/abi/enums.h>
#include <tanh/core/RingBuffer.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <utility>
#include <variant>

namespace anira {

struct RtLatch;

/**
 * @brief What the rings of one session know about the session that owns them.
 *
 * The C ring accessors of `abi/processor.h` receive an `anira_ring*` and nothing else, yet a
 * refused call has to land in `anira_handler_rt_error`. Every ring of a prepared session
 * therefore points at the session's one RingOwner (HardStream::m_ring_owner). A ring built
 * outside a session has none and records nothing.
 */
struct RingOwner {
    RtLatch* m_rt = nullptr;  ///< The latch a refused accessor records into: the session's
};

}  // namespace anira

// NOLINTBEGIN(readability-identifier-naming)
// The C tag: anira_ring is the type the 3.x ring accessors take (abi/processor.h), so it lives
// outside namespace anira like the other handle types; its members follow anira's C++ names.

/**
 * @brief The ring of one streamed slot, holding the element type of that slot's ring dtype.
 *
 * Every input and output ring of the inference pipeline is one instantiation of
 * thl::core::RingBuffer<T> (anira::RingBufferT<T>), with T the element type of the ring dtype
 * the host declared for the slot on the Hard contract (`anira_contract_hard_set_ring_dtype`;
 * float32 when nothing was declared). This holder owns that instantiation behind the dtype and
 * dispatches every block operation to it, so a std::vector of rings can mix element types.
 *
 * One rule: one instantiation per scalar dtype the ABI pins, with T the dtype's C type.
 * float32 -> float, float64 -> double, int8 -> int8_t, uint8 -> uint8_t, int16 -> int16_t,
 * int32 -> int32_t, int64 -> int64_t; the three dtypes without a C type are stored as their bit
 * patterns, bool8 as uint8_t and float16 and bfloat16 as uint16_t. No two dtypes share a ring:
 * a ring initialised as bool8 is a bool8 ring and refuses uint8 data. A dtype with more than one
 * lane, an opaque or complex dtype is refused at initialize_with_positions(), which is what the
 * 3.x prepare reports as a configuration error.
 *
 * The rings never convert: what the driver pushes into an input ring is what the pre-processor
 * pops out of it, and what the post-processor pushes into an output ring is what the driver pops
 * out of it, byte for byte (section 7 of the architecture document); no arithmetic happens on a
 * ring element. The block API therefore takes the caller's dtype beside the data and refuses,
 * returning 0 with nothing written, when it is not the ring's own.
 *
 * Strides. push_block(), pop_block() and peek_past_block() take the distance between two
 * consecutive elements of the caller's run as `stride`, counted in elements of the ring's dtype
 * (never in bytes) and 1 or more: element `k` of the run is `data[k * stride]`. One channel of an
 * interleaved block of `C` channels is `data = block + c`, `stride = C`, so it moves between the
 * host's memory and the ring in one copy, without a de-interleaved block in between, for any
 * `C`. A stride of 1, the default, is the packed run and takes the unit-stride path of the
 * storage (two block copies); the elements between the strided ones are neither read nor written.
 *
 * ABI. This is a private C++ type with a std::variant inside, compiled into the library alone; its
 * layout may change with any release. What crosses the ABI is the opaque `anira_ring*` and the C
 * accessors of `abi/processor.h` (`anira_ring_dtype`, `anira_ring_push_block`, ...), which are
 * implemented on top of these members inside the library; a processor pops its samples through
 * those, or through the `anira.hpp` wrapper over them (`anira::RingView`), never through this
 * struct.
 *
 * Dispatch. The arms live in a std::variant, which holds exactly one of them at a time and
 * remembers which; std::visit calls the given lambda with the active arm, instantiating the
 * lambda once per arm at compile time and selecting the arm through the variant's index at run
 * time. It is one indexed jump per block call: no virtual function, no allocation, nothing that
 * can block, so it is legal on the driver thread.
 *
 * Semantics of the storage (tanh-lib's Apache-2.0 core component, thl::core::RingBuffer):
 *  - push_block() into a full channel silently overwrites the oldest elements (the read
 *    position advances); pop_block() beyond the unread elements yields value-initialised ones
 *    (0 for arithmetic types). Neither logs.
 *  - available() is the unread count; available_past() is the number of consumed elements still
 *    retained as history (0 right after initialise/clear, growing as elements are popped), which
 *    peek_past_block() reads.
 *  - There is no direct pointer/element access to the storage.
 *
 * Every call names the dtype of the caller's memory and moves nothing when it is not the ring's
 * own; there is no float32 face beside it (the 2.x pre/post processors that used one are gone).
 * anira::RingBuffer names this type for the core's C++ headers (the session's rings).
 *
 * @see anira::RingBufferT
 */
struct anira_ring {
public:
    anira_ring() = default;

    /**
     * @brief Makes this a ring of `dtype`, `num_channels` channels and `num_samples` elements
     * each, cleared.
     *
     * @return true; false, with the ring left as it was, when `dtype` is not one of the ten
     * scalar dtypes the rings store (a dtype with more than one lane, an opaque or complex one).
     */
    bool initialize_with_positions(size_t num_channels, size_t num_samples, anira_dtype dtype) {
        size_t index = 0;
        if (!arm_index_of(dtype, index)) { return false; }
        if (m_storage.index() != index) { emplace_arm(index); }
        std::visit([&](auto& ring) { ring.initialize_with_positions(num_channels, num_samples); },
                   m_storage);
        return true;
    }

    /// Empties every channel and resets its positions; the dtype and the capacity stay.
    void clear_with_positions() {
        std::visit([](auto& ring) { ring.clear_with_positions(); }, m_storage);
    }

    /// The element type this ring stores (float32 for a ring that was never initialised).
    [[nodiscard]] anira_dtype dtype() const noexcept { return k_arm_dtypes[m_storage.index()]; }

    /// Bytes of one element of this ring: `sizeof(T)` of the instantiation behind dtype() (4 for a
    /// ring that was never initialised). What a caller that addresses its memory in bytes needs
    /// to turn an element offset or a stride into a byte offset.
    [[nodiscard]] size_t element_size() const noexcept { return k_arm_sizes[m_storage.index()]; }

    [[nodiscard]] size_t num_channels() const {
        return std::visit([](const auto& ring) { return ring.get_num_channels(); }, m_storage);
    }

    /// Elements per channel.
    [[nodiscard]] size_t capacity() const {
        return std::visit([](const auto& ring) { return ring.get_num_samples(); }, m_storage);
    }

    /// Unread elements of `channel`.
    [[nodiscard]] size_t available(size_t channel) const {
        return std::visit(
            [channel](const auto& ring) { return ring.get_available_samples(channel); },
            m_storage);
    }

    /// Consumed elements of `channel` still retained as history.
    [[nodiscard]] size_t available_past(size_t channel) const {
        return std::visit(
            [channel](const auto& ring) { return ring.get_available_past_samples(channel); },
            m_storage);
    }

    // ---- What a session's Hard stream tells its rings (HardStream::prepare); a ring built
    // elsewhere has a hop of 0 and no owner. ----------------------------------------------------

    /// Sets the hop (the elements per channel one inference consumes from, or produces into,
    /// this ring) and the owning session's RingOwner.
    void set_owner(size_t hop, const anira::RingOwner* owner) noexcept {
        m_hop = hop;
        m_owner = owner;
    }

    /// Sets the hop of the chunk whose phase moves this ring next: the processor runner, ahead of
    /// each pre_process (input rings) and post_process (output rings), the slot's hop under the
    /// chunk's anchor hop (D22, SessionElement::input_hop_at). Driver thread only.
    void set_hop(size_t hop) noexcept { m_hop = hop; }

    /// Elements per channel one inference moves through this ring: what the default processor
    /// bodies pop or push, and what the processor runner's count check expects; the hop of the
    /// chunk whose phase moves the ring (set_hop), the one prepare set until a chunk's. 0 outside
    /// a session.
    [[nodiscard]] size_t hop() const noexcept { return m_hop; }

    /// The owning session's RingOwner, nullptr outside a session.
    [[nodiscard]] const anira::RingOwner* owner() const noexcept { return m_owner; }

    // ---- The block API: dtype-checked, never converting. Every call returns the number of
    // elements it moved, and 0 with nothing written when `dtype` is not the ring's own. -------

    /**
     * @brief Pushes `count` elements of `dtype` into `channel`, read from `data[0]`,
     * `data[stride]`, `data[2 * stride]`, ... (the oldest are overwritten when the ring is full).
     *
     * A block larger than the capacity keeps its last capacity() elements, under a stride as
     * well: the elements before them are skipped, never read.
     *
     * @param channel The channel of the ring.
     * @param data The first element of the run; `count` elements of `dtype`, `stride` apart.
     * @param dtype The dtype of the caller's memory; it must be the ring's own.
     * @param count Elements to push.
     * @param stride Elements of `dtype` between two consecutive elements of the run, 1 or more;
     * 1, the default, is a packed run. One channel of an interleaved block of `C` channels is
     * `data = block + c` with `stride = C`.
     * @return `count`; 0, with nothing pushed, when `dtype` is not the ring's dtype.
     */
    size_t push_block(size_t channel,
                      const void* data,
                      anira_dtype dtype,
                      size_t count,
                      size_t stride = 1) {
        if (dtype != this->dtype()) { return 0; }
        std::visit(
            [&](auto& ring) {
                using T = element_t<decltype(ring)>;
                ring.push_block(channel, static_cast<const T*>(data), count, stride);
            },
            m_storage);
        return count;
    }

    /**
     * @brief Pops `count` elements of `dtype` from `channel` into `data[0]`, `data[stride]`,
     * `data[2 * stride]`, ...; the elements beyond the available ones are value-initialised.
     *
     * Exactly `count` elements of the caller's memory are written, the value-initialised tail
     * included; the elements between the strided ones are not touched.
     *
     * @param channel The channel of the ring.
     * @param data The first element of the run; room for `count` elements of `dtype`, `stride`
     * apart.
     * @param dtype The dtype of the caller's memory; it must be the ring's own.
     * @param count Elements to pop.
     * @param stride Elements of `dtype` between two consecutive elements of the run, 1 or more;
     * 1, the default, is a packed run.
     * @return `count`; 0, with nothing popped and nothing written, when `dtype` is not the
     * ring's dtype.
     */
    size_t pop_block(size_t channel,
                     void* data,
                     anira_dtype dtype,
                     size_t count,
                     size_t stride = 1) {
        if (dtype != this->dtype()) { return 0; }
        std::visit(
            [&](auto& ring) {
                using T = element_t<decltype(ring)>;
                ring.pop_block(channel, static_cast<T*>(data), count, stride);
            },
            m_storage);
        return count;
    }

    /**
     * @brief Copies the `count` most recently consumed elements of `channel` (history) into
     * `data[0]`, `data[stride]`, ..., oldest first, without popping:
     * `data[(count - 1) * stride]` is the element popped last.
     *
     * @param channel The channel of the ring.
     * @param data The first element of the run; room for `count` elements of `dtype`, `stride`
     * apart.
     * @param dtype The dtype of the caller's memory; it must be the ring's own.
     * @param count Elements of history to copy; the range is not checked against
     * available_past().
     * @param stride Elements of `dtype` between two consecutive elements of the run, 1 or more;
     * 1, the default, is a packed run.
     * @return `count`; 0, with nothing written, when `dtype` is not the ring's dtype.
     */
    size_t peek_past_block(size_t channel,
                           void* data,
                           anira_dtype dtype,
                           size_t count,
                           size_t stride = 1) const {
        if (dtype != this->dtype()) { return 0; }
        std::visit(
            [&](const auto& ring) {
                using T = element_t<decltype(ring)>;
                ring.peek_past_block(channel, static_cast<T*>(data), count, stride);
            },
            m_storage);
        return count;
    }

    /// Pushes `count` copies of the element of `dtype` at `value` into `channel`.
    size_t push_fill(size_t channel, const void* value, anira_dtype dtype, size_t count) {
        if (dtype != this->dtype()) { return 0; }
        std::visit(
            [&](auto& ring) {
                using T = element_t<decltype(ring)>;
                T element{};
                std::memcpy(&element, value, sizeof(T));
                ring.push_fill(channel, element, count);
            },
            m_storage);
        return count;
    }

    /// Pushes `count` value-initialised elements into `channel`: the latency priming, whatever
    /// the ring's dtype.
    size_t push_zeros(size_t channel, size_t count) {
        std::visit(
            [&](auto& ring) {
                using T = element_t<decltype(ring)>;
                ring.push_fill(channel, T{}, count);
            },
            m_storage);
        return count;
    }

    /// Drops up to `count` unread elements of `channel`; returns how many were dropped.
    size_t discard(size_t channel, size_t count) {
        return std::visit([&](auto& ring) { return ring.discard(channel, count); }, m_storage);
    }

    /**
     * @brief Pops `num_batches` overlapping windows of `channel` into `data`.
     *
     * Window `b` lands at `data + offset + b * (num_new + num_old)` (in elements) and holds
     * the `num_old` most recently consumed elements followed by `num_new` freshly popped
     * ones: the batched sliding-window layout a model with an input shape
     * `[num_batches, ..., num_new + num_old]` expects. Returns the elements written,
     * `num_batches * (num_new + num_old)`.
     */
    size_t pop_windows(size_t channel,
                       void* data,
                       anira_dtype dtype,
                       size_t num_new,
                       size_t num_old,
                       size_t offset,
                       size_t num_batches) {
        if (dtype != this->dtype()) { return 0; }
        const size_t window = num_new + num_old;
        std::visit(
            [&](auto& ring) {
                using T = element_t<decltype(ring)>;
                T* out = static_cast<T*>(data) + offset;
                for (size_t batch = 0; batch < num_batches; ++batch) {
                    T* const target = out + (batch * window);
                    // The history precedes the read position, so it is read before pop_block()
                    // advances it.
                    ring.peek_past_block(channel, target, num_old);
                    ring.pop_block(channel, target + num_old, num_new);
                }
            },
            m_storage);
        return num_batches * window;
    }

private:
    // One arm per scalar dtype, in the order of k_arm_dtypes: the variant's index is the dtype.
    using Storage = std::variant<thl::core::RingBuffer<float>,     // float32
                                 thl::core::RingBuffer<double>,    // float64
                                 thl::core::RingBuffer<uint16_t>,  // float16, as bits
                                 thl::core::RingBuffer<uint16_t>,  // bfloat16, as bits
                                 thl::core::RingBuffer<int8_t>,    // int8
                                 thl::core::RingBuffer<uint8_t>,   // uint8
                                 thl::core::RingBuffer<uint8_t>,   // bool8, as bits
                                 thl::core::RingBuffer<int16_t>,   // int16
                                 thl::core::RingBuffer<int32_t>,   // int32
                                 thl::core::RingBuffer<int64_t>>;  // int64
    static constexpr size_t k_num_arms = std::variant_size_v<Storage>;
    static constexpr std::array<anira_dtype, k_num_arms> k_arm_dtypes{ANIRA_DTYPE_F32,
                                                                      ANIRA_DTYPE_F64,
                                                                      ANIRA_DTYPE_F16,
                                                                      ANIRA_DTYPE_BF16,
                                                                      ANIRA_DTYPE_I8,
                                                                      ANIRA_DTYPE_U8,
                                                                      ANIRA_DTYPE_BOOL8,
                                                                      ANIRA_DTYPE_I16,
                                                                      ANIRA_DTYPE_I32,
                                                                      ANIRA_DTYPE_I64};
    // sizeof(T) of each arm, in the same order: what element_size() reports. A table beside
    // k_arm_dtypes and not a std::visit, so that element_size() is noexcept like dtype().
    static constexpr std::array<size_t, k_num_arms> k_arm_sizes{sizeof(float),
                                                                sizeof(double),
                                                                sizeof(uint16_t),
                                                                sizeof(uint16_t),
                                                                sizeof(int8_t),
                                                                sizeof(uint8_t),
                                                                sizeof(uint8_t),
                                                                sizeof(int16_t),
                                                                sizeof(int32_t),
                                                                sizeof(int64_t)};

    template <typename Ring>
    struct element_of;
    template <typename T>
    struct element_of<thl::core::RingBuffer<T>> {
        using type = T;
    };
    template <typename Ring>
    using element_t = typename element_of<std::remove_cvref_t<Ring>>::type;

    static bool arm_index_of(anira_dtype dtype, size_t& index) noexcept {
        for (size_t i = 0; i < k_num_arms; ++i) {
            if (k_arm_dtypes[i] == dtype) {
                index = i;
                return true;
            }
        }
        return false;
    }

    template <size_t... I>
    void emplace_arm(size_t index, std::index_sequence<I...> /*arms*/) {
        ((index == I ? (void)m_storage.emplace<I>() : void()), ...);
    }
    void emplace_arm(size_t index) { emplace_arm(index, std::make_index_sequence<k_num_arms>{}); }

    thl::core::RingBuffer<float>* f32() noexcept { return std::get_if<0>(&m_storage); }
    const thl::core::RingBuffer<float>* f32() const noexcept { return std::get_if<0>(&m_storage); }

    Storage m_storage;  ///< Default-constructed: the float32 arm, no capacity
    size_t m_hop = 0;   ///< Elements per channel per inference; set by the owning session
    const anira::RingOwner* m_owner = nullptr;  ///< The owning session's latch
};
// NOLINTEND(readability-identifier-naming)

namespace anira {

/// The ring of one streamed slot (see anira_ring): the 2.x classes' ring type in this
/// pre-release.
using RingBuffer = anira_ring;

/// Generic-element ring buffer: the storage of one arm of anira_ring.
template <typename T>
using RingBufferT = thl::core::RingBuffer<T>;

}  // namespace anira

#endif  // ANIRA_RINGBUFFER_H
