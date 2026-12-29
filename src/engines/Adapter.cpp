#include "Adapter.h"

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../capi/words.h"
#include "../scheduler/TensorRun.h"
#include "../utils/Backoff.h"
#include "../utils/StatusError.h"
#include "Adapters.h"
#include "ProcessingGuard.h"

namespace anira::engine {

bool Model::operator==(const Model& other) const {
    return m_engine == other.m_engine && m_path == other.m_path && m_bytes == other.m_bytes &&
           m_num_bytes == other.m_num_bytes && m_entry == other.m_entry &&
           m_variant == other.m_variant && m_provider == other.m_provider &&
           m_provider_id == other.m_provider_id && m_options == other.m_options &&
           m_inputs == other.m_inputs && m_outputs == other.m_outputs &&
           m_instances == other.m_instances;
}

bool Model::time_varies() const noexcept {
    const auto varies = [](const TensorInfo& tensor) { return tensor.time_varies(); };
    return std::ranges::any_of(m_inputs, varies) || std::ranges::any_of(m_outputs, varies);
}

bool Model::output_is_data_dependent(size_t slot) const noexcept {
    return slot < m_outputs.size() && m_outputs[slot].data_dependent_axis().has_value();
}

// ---- Call extents ---------------------------------------------------------------------------

namespace {

// The product of `dims`: 0 where an extent is not positive, is wider than a size_t (a 32-bit
// target) or the product passes its range.
size_t checked_product(std::span<const int64_t> dims) noexcept {
    size_t count = 1;
    for (const int64_t extent : dims) {
        if (extent <= 0 || static_cast<uint64_t>(extent) > SIZE_MAX ||
            count > SIZE_MAX / static_cast<size_t>(extent)) {
            return 0;
        }
        count *= static_cast<size_t>(extent);
    }
    return count;
}

// "[1, 2, 64]"; a negative extent prints as it is (an engine's mark of a dynamic axis, the
// record's markers).
std::string shape_text(std::span<const int64_t> dims) {
    std::string text = "[";
    for (size_t i = 0; i < dims.size(); ++i) {
        if (i > 0) { text += ", "; }
        text += std::to_string(dims[i]);
    }
    return text + "]";
}

// "onnxruntime: output slot 2": where a call's refusal names its slot.
std::string slot_text(const char* engine, const char* side, size_t slot) {
    return std::string(engine) + ": " + side + " slot " + std::to_string(slot);
}

// "onnxruntime: input slot 0 'audio_in': ": where a load's refusal names its slot.
std::string at_slot(const char* engine, const char* side, size_t slot, const TensorInfo& info) {
    return slot_text(engine, side, slot) + " '" + info.m_name + "': ";
}

}  // namespace

size_t TensorInfo::template_elements() const noexcept {
    return checked_product(m_dims);
}

std::optional<size_t> TensorInfo::data_dependent_axis() const noexcept {
    for (size_t axis = 0; axis < m_dims.size(); ++axis) {
        if (m_dims[axis] == ANIRA_DATA_DEPENDENT) { return axis; }
    }
    return std::nullopt;
}

bool TensorInfo::time_varies() const noexcept {
    // A smallest extent below 1 is 1 (call_extents reads it so).
    return m_time.has_value() && m_time->m_index < m_dims.size() &&
           std::max<int64_t>(m_time->m_min, 1) < m_dims[m_time->m_index];
}

std::string varying_time_axes_text(const Model& model) {
    std::string text;
    for (const bool is_input : {true, false}) {
        const std::vector<TensorInfo>& side = is_input ? model.m_inputs : model.m_outputs;
        for (size_t slot = 0; slot < side.size(); ++slot) {
            const TensorInfo& tensor = side[slot];
            if (!tensor.m_time.has_value() || !tensor.time_varies()) { continue; }
            const TensorInfo::TimeAxis& time = *tensor.m_time;
            text += (text.empty() ? "" : ", ") + std::string(is_input ? "input" : "output") +
                    " slot " + std::to_string(slot) + " '" + tensor.m_name + "' (Time axis " +
                    std::to_string(time.m_index) + ", " +
                    std::to_string(std::max<int64_t>(time.m_min, 1)) + " to " +
                    std::to_string(tensor.m_dims[time.m_index]) + ")";
        }
    }
    return text;
}

size_t call_extents(const TensorInfo& slot,
                    const anira_tensor& call,
                    std::span<int64_t> dims) noexcept {
    if (dims.size() < slot.m_dims.size()) { return 0; }
    const size_t elements = anira_tensor_num_elements(&call);
    if (elements == 0) { return 0; }
    if (const std::optional<size_t> data_dependent = slot.data_dependent_axis()) {
        // The call's own shape, at the engine's rank: the capacity on the data-dependent axis, a
        // Time extent within the axis's range, every other extent the template's.
        if (call.ndim != slot.m_dims.size() || call.ndim > ANIRA_MAX_RANK) { return 0; }
        const bool time_varies = slot.m_time.has_value() && slot.time_varies();
        for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
            const int64_t extent = call.shape[axis];
            bool fits = extent == slot.m_dims[axis];
            if (axis == *data_dependent) {
                fits = extent > 0;
            } else if (time_varies && axis == slot.m_time->m_index) {
                fits = extent >= std::max<int64_t>(slot.m_time->m_min, 1) &&
                       extent <= slot.m_dims[axis];
            }
            if (!fits) { return 0; }
            dims[axis] = extent;
        }
        return elements;
    }
    // The template's element count, from its own extents (an unbounded or empty extent fits no
    // call), so the dims handed on always multiply to the call's count.
    const size_t count = slot.template_elements();
    if (count == 0) { return 0; }
    std::ranges::copy(slot.m_dims, dims.begin());
    if (elements == count) { return elements; }
    if (!slot.m_time.has_value() || slot.m_time->m_index >= slot.m_dims.size()) { return 0; }
    const size_t index = slot.m_time->m_index;
    const int64_t largest = slot.m_dims[index];
    // The product of the other extents, which a call never changes.
    const size_t others = count / static_cast<size_t>(largest);
    if (elements % others != 0) { return 0; }
    const auto extent = static_cast<int64_t>(elements / others);
    if (extent < std::max<int64_t>(slot.m_time->m_min, 1) || extent > largest) { return 0; }
    dims[index] = extent;
    return elements;
}

namespace {

// The text of an adapter's refusal of a call call_extents fits on no extent.
std::string call_extents_refusal(const char* engine,
                                 const char* side,
                                 size_t slot,
                                 const TensorInfo& tensor,
                                 const anira_tensor& call) {
    std::string time_range;
    if (tensor.m_time.has_value() && tensor.time_varies()) {
        const TensorInfo::TimeAxis& time = *tensor.m_time;
        time_range = " for any Time extent (axis " + std::to_string(time.m_index) + ") from " +
                     std::to_string(std::max<int64_t>(time.m_min, 1)) + " to " +
                     std::to_string(tensor.m_dims[time.m_index]);
    }
    const std::string extents = shape_text(tensor.m_dims);
    if (const std::optional<size_t> data_dependent = tensor.data_dependent_axis()) {
        // Read by shape: the call's shape against the template's, the capacity's axis named.
        return slot_text(engine, side, slot) + " carries " +
               shape_text(std::span<const int64_t>(call.shape,
                                                   std::min<size_t>(call.ndim, ANIRA_MAX_RANK))) +
               ", which its extents " + extents + " do not give" + time_range +
               ": the data-dependent axis " + std::to_string(*data_dependent) +
               " takes any capacity above 0, every other axis the template's extent";
    }
    return slot_text(engine, side, slot) + " carries " +
           std::to_string(anira_tensor_num_elements(&call)) + " elements, which its extents " +
           extents + " do not give" + time_range;
}

}  // namespace

CallSlot::Memory CallSlot::memory_of(const anira_tensor& call) {
    if (m_record->data_dependent_axis().has_value() &&
        call.ndim != static_cast<uint32_t>(m_record->m_dims.size())) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          slot_text(m_engine, m_side, m_slot) +
                              " has a data-dependent axis, so its "
                              "descriptor carries the engine's rank (" +
                              std::to_string(m_record->m_dims.size()) + "), not " +
                              std::to_string(call.ndim));
    }
    const size_t elements = call_extents(*m_record, call, m_dims);
    if (elements == 0) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          call_extents_refusal(m_engine, m_side, m_slot, *m_record, call));
    }
    void* data = host_packed(call, m_record->m_dtype, elements);
    if (data == nullptr) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          slot_text(m_engine, m_side, m_slot) + " is not a packed " +
                              capi::dtype_word(m_record->m_dtype) + " host block of " +
                              std::to_string(elements) + " elements");
    }
    return Memory{.m_data = data, .m_elements = elements, .m_dims = m_dims};
}

size_t CallSlot::deliver_data_dependent(const Memory& memory,
                                        std::span<const int64_t> produced,
                                        const void* data,
                                        anira_tensor& descriptor) const {
    // Built on a refusal only: the delivery itself allocates nothing.
    const auto where = [this] { return slot_text(m_engine, m_side, m_slot); };
    const std::optional<size_t> marked = m_record->data_dependent_axis();
    if (!marked.has_value()) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          where() + " has no data-dependent axis: nothing is delivered there");
    }
    const size_t axis = *marked;
    bool others_match = produced.size() == memory.m_dims.size();
    for (size_t d = 0; others_match && d < produced.size(); ++d) {
        others_match = d == axis || produced[d] == memory.m_dims[d];
    }
    if (!others_match || produced[axis] < 0) {
        throw StatusError(ANIRA_ERROR_ENGINE,
                          where() + ": the model made " + shape_text(produced) +
                              ", every extent but the data-dependent axis " + std::to_string(axis) +
                              "'s the call's " + shape_text(memory.m_dims));
    }
    const int64_t capacity = memory.m_dims[axis];
    if (produced[axis] > capacity) {
        // The extent the model made goes into the descriptor, for the caller to name it (an
        // Async job's error, D4); nothing is copied.
        descriptor.shape[axis] = produced[axis];
        throw StatusError(ANIRA_ERROR_CAPACITY,
                          where() + ": the model made " + std::to_string(produced[axis]) +
                              " along the data-dependent axis " + std::to_string(axis) +
                              ", past the destination's capacity of " + std::to_string(capacity) +
                              " (it needs " + std::to_string(produced[axis]) +
                              "); nothing was copied");
    }
    // Pitched (#325, decided for M3-C): element [i, j, ...] of what the model made lands on
    // element [i, j, ...] of the destination, which keeps its own extents and row pitch: each
    // run of the axes from the marked one inward goes to the front of its row, one row per
    // index of the axes outside it; what lies behind a row's produced elements is untouched.
    size_t outer = 1;
    for (size_t d = 0; d < axis; ++d) { outer *= static_cast<size_t>(memory.m_dims[d]); }
    const size_t row_elements = memory.m_elements / outer;  // the capacity's row
    const size_t produced_row =
        row_elements / static_cast<size_t>(capacity) * static_cast<size_t>(produced[axis]);
    const size_t element_size = tensor_run::dtype_size(m_record->m_dtype);
    const size_t bytes = outer * produced_row * element_size;
    if (produced_row > 0) {
        for (size_t row = 0; row < outer; ++row) {
            std::memcpy(
                static_cast<std::byte*>(memory.m_data) + (row * row_elements * element_size),
                static_cast<const std::byte*>(data) + (row * produced_row * element_size),
                produced_row * element_size);
        }
    }
    descriptor.shape[axis] = produced[axis];
    // The descriptor describes the pitched block: the produced extent on the marked axis at the
    // capacity's row-major strides, explicit where a row lies behind another (all-zero strides
    // would read as packed at the produced extent) or where the call gave explicit ones.
    bool explicit_strides = outer > 1;
    for (uint32_t d = 0; d < descriptor.ndim; ++d) {
        explicit_strides = explicit_strides || descriptor.strides[d] != 0;
    }
    if (explicit_strides) {
        int64_t stride = 1;
        for (uint32_t d = descriptor.ndim; d-- > 0;) {
            descriptor.strides[d] = stride;
            stride *= d == axis ? capacity : descriptor.shape[d];
        }
    }
    return bytes;
}

void warm_up_scratch(const TensorInfo& record,
                     bool at_smallest,
                     std::vector<std::byte>& bytes,
                     anira_tensor& tensor) {
    std::vector<int64_t> dims = record.m_dims;
    if (const std::optional<size_t> data_dependent = record.data_dependent_axis()) {
        dims[*data_dependent] = 1;  // a capacity of 1: the warm-up discards what lands there
    }
    // The size checked: a template past the address space is refused, never a scratch smaller
    // than the descriptor below says.
    const std::optional<size_t> size = tensor_run::bytes_of(dims, record.m_dtype);
    if (!size.has_value()) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          "the warm-up's scratch of a tensor at its template does not fit this "
                          "address space");
    }
    bytes.assign(*size, std::byte{0});
    if (at_smallest && record.m_time.has_value() && record.time_varies()) {
        dims[record.m_time->m_index] = std::max<int64_t>(record.m_time->m_min, 1);
    }
    anira_tensor_init_host(&tensor,
                           bytes.data(),
                           record.m_dtype,
                           static_cast<uint32_t>(dims.size()),
                           dims.data());
}

// ---- Loaded ---------------------------------------------------------------------------------

void BuiltinEngine::ensure_init(const anira_init_info& info) {
    if (m_initialised) { return; }
    do_init(info);
    m_initialised = true;
}

std::vector<ProviderInfo> BuiltinEngine::providers() const {
    // The CPU path first, then the runtime's, each once.
    std::vector<ProviderInfo> listed;
    listed.push_back(ProviderInfo{});
    std::vector<ProviderInfo> reported = runtime_providers();
    for (ProviderInfo& provider : reported) {
        if (std::ranges::find(listed, provider) == listed.end()) {
            listed.push_back(std::move(provider));
        }
    }
    return listed;
}

void Loaded::load(const Model& model) {
    require_initialised();
    // A second load starts over: nothing of a failed or earlier one is kept.
    m_loaded = false;
    m_num_instances = 0;
    m_busy.clear();
    m_model = model;
    m_input_rule =
        provider_rule(true, m_model.m_provider, m_model.m_provider_id, m_model.m_device_memory);
    m_output_rule =
        provider_rule(false, m_model.m_provider, m_model.m_provider_id, m_model.m_device_memory);
    // The provider is checked once more at the door of every adapter (the handler checked
    // the plan's against the capabilities or the descriptor's list): an adapter that does not
    // serve it never sees the record.
    if (!serves(model.m_provider, model.m_provider_id)) {
        std::string message = "engine '";
        message += anira::capi::engine_label(model.m_engine, model.m_engine_id);
        message += "' does not serve provider '";
        message += anira::capi::provider_label(model.m_provider, model.m_provider_id);
        message += "': ";
        message += provider_reason();
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED, message);
    }
    // By position for every slot until do_load says otherwise (set_bindings).
    m_bindings.m_inputs.assign(m_model.m_inputs.size(), ANIRA_BINDING_POSITION);
    m_bindings.m_outputs.assign(m_model.m_outputs.size(), ANIRA_BINDING_POSITION);
    do_load(m_model);
    // Value-initialised: every flag starts clear. Sized once here and never grown (an atomic
    // cannot be moved). A model run by exclusive sessions alone has no shared slot.
    m_busy = std::vector<std::atomic<bool>>(m_model.m_instances);
    m_num_instances = m_model.m_instances;
    m_loaded = true;
}

std::unique_ptr<Prepared> Loaded::prepare(const PrepareRequest& request) {
    if (!m_loaded) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          "the model was never loaded: nothing to prepare a session on");
    }
    // An exclusive session's calls claim no shared slot (its model has none): without an
    // executor of its own it would run on nothing, which is anira's own bug.
    if (request.m_exclusive && !request.m_own_executor) {
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "an exclusive session was prepared without an executor of its own");
    }
    // One prepare of this loaded model at a time (a custom engine's runs on the handler's
    // thread, outside the lifecycle lock; the pooled model is every equal handler's).
    const std::scoped_lock<std::mutex> lock(m_prepare_mutex);
    return do_prepare(request);
}

anira_status Loaded::claim_and_run(Prepared& prepared,
                                   anira_engine_ctx& call,
                                   StopSignal stop) noexcept {
    // A shared call on a model without a shared slot (loaded for exclusive sessions alone) is
    // anira's own bug: the chunk fails rather than running on nothing.
    if (m_num_instances == 0) { return ANIRA_ERROR_INVALID_STATE; }
    // The claim loop: the first slot whose busy flag was clear runs this
    // call, and the flag is released on every path out of it. Between two passes over busy
    // slots the thread backs off like its loop waiting for work (it is an inference thread,
    // never the audio thread), and a thread told to stop gives up: the slots may be held by a
    // thread blocked inside an engine, and the pool's join must not wait for this one too.
    detail::Backoff backoff;
    while (true) {
        uint32_t instance = 0;
        if (try_claim(instance)) {
            const detail::ProcessingGuard guard(m_busy[instance]);
            call.instance = instance;
            return prepared.process(call);
        }
        if (stop.stopping()) { return ANIRA_ERROR_INVALID_STATE; }
        backoff.pause();
    }
}

bool Loaded::try_claim(uint32_t& instance) noexcept {
    for (uint32_t i = 0; i < m_num_instances; ++i) {
        if (m_busy[i].load(std::memory_order::seq_cst) ||
            m_busy[i].exchange(true, std::memory_order::seq_cst)) {
            continue;
        }
        instance = i;
        return true;
    }
    return false;
}

void Loaded::release(uint32_t instance) noexcept {
    m_busy[instance].store(false, std::memory_order::seq_cst);
}

uint32_t Loaded::free_instances() const noexcept {
    uint32_t free = 0;
    for (uint32_t i = 0; i < m_num_instances; ++i) {
        if (!m_busy[i].load(std::memory_order::seq_cst)) { ++free; }
    }
    return free;
}

// ---- Prepared -------------------------------------------------------------------------------

anira_status Prepared::run_own(const anira_engine_ctx& ctx, bool reset_first) noexcept {
    if (!m_loaded->m_loaded) { return ANIRA_ERROR_INVALID_STATE; }
    // A caller that chose the own executor of a session without one is anira's own bug: no
    // engine call and no reset. The one check: the flag reaches a subclass only from here.
    if (!m_own_executor) { return ANIRA_ERROR_INTERNAL; }
    anira_engine_ctx call = ctx;
    call.loaded = m_loaded->engine_loaded();
    // The session's own executor: no claim; one call on it at a time is the caller's (a
    // stateful session's hold on the run list).
    call.instance = 0;
    call.flags |= ANIRA_ENGINE_CALL_OWN_EXECUTOR;
    if (reset_first) { reset(call); }
    return process(call);
}

anira_status Prepared::run_shared(const anira_engine_ctx& ctx, StopSignal stop) noexcept {
    if (!m_loaded->m_loaded) { return ANIRA_ERROR_INVALID_STATE; }
    anira_engine_ctx call = ctx;
    call.loaded = m_loaded->engine_loaded();
    // A shared call: the flag would send it to the session's own executor.
    call.flags &= ~ANIRA_ENGINE_CALL_OWN_EXECUTOR;
    return m_loaded->claim_and_run(*this, call, stop);
}

anira_status Prepared::run_claimed(const anira_engine_ctx& ctx, uint32_t instance) noexcept {
    if (!m_loaded->m_loaded) { return ANIRA_ERROR_INVALID_STATE; }
    anira_engine_ctx call = ctx;
    call.loaded = m_loaded->engine_loaded();
    call.instance = instance;
    // A shared call: the flag would send it to the session's own executor.
    call.flags &= ~ANIRA_ENGINE_CALL_OWN_EXECUTOR;
    return process(call);
}

// ---- ExecutorLoaded -------------------------------------------------------------------------

uint32_t ExecutorLoaded::flags() const noexcept {
    return builtin_flags(m_engine->kind(), model().m_provider);
}

void ExecutorLoaded::require_initialised() const {
    if (m_engine->initialised()) { return; }
    std::string message = "engine '";
    message += anira::capi::engine_word(m_engine->kind());
    message += "' was never initialised: init runs before load";
    throw StatusError(ANIRA_ERROR_INVALID_STATE, message);
}

void ExecutorLoaded::adopt(std::unique_ptr<Executor> probe) {
    m_shared.clear();
    m_spare.reset();
    if (model().m_instances == 0) {
        // No shared slot: the probe waits for the first session with an executor of its own.
        m_spare = std::move(probe);
        m_spare->warm_up(k_creation_warm_up);
        return;
    }
    m_shared.reserve(model().m_instances);
    m_shared.push_back(std::move(probe));
    for (uint32_t i = 1; i < model().m_instances; ++i) { m_shared.push_back(make_executor()); }
    for (const std::unique_ptr<Executor>& executor : m_shared) {
        executor->warm_up(k_creation_warm_up);
    }
}

std::unique_ptr<Prepared> ExecutorLoaded::do_prepare(const PrepareRequest& request) {
    std::unique_ptr<Executor> own;
    if (request.m_own_executor) {
        // The session's own executor, never one of the shared slots': the spare of load when
        // one is left (a record without a shared slot), else one more over the loaded object,
        // warmed up here (the spare was at load).
        if (m_spare != nullptr) {
            own = std::move(m_spare);
        } else {
            own = make_executor();
            own->warm_up(k_creation_warm_up);
        }
    }
    return std::make_unique<ExecutorPrepared>(*this, request, std::move(own));
}

anira_status ExecutorPrepared::process(const anira_engine_ctx& call) noexcept {
    // The flag comes from run_own alone, which refuses a session without an own executor, so
    // the prepare built it (do_prepare: one per request that asks for one).
    if (on_own_executor(call)) { return m_own->process(call); }
    if (call.instance >= m_loaded->num_instances()) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    return m_loaded->executor(call.instance).process(call);
}

void ExecutorPrepared::reset(const anira_engine_ctx& call) noexcept {
    // Only the session's own executor keeps something per stream (run_own resets it, and only
    // for a session that has one); a shared slot's is never reset.
    if (on_own_executor(call)) { m_own->reset(call); }
}

void* host_packed(const anira_tensor& tensor, anira_dtype dtype, size_t expected) noexcept {
    if (tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST) &&
        tensor.domain != static_cast<uint32_t>(ANIRA_DOMAIN_HOST_PINNED)) {
        return nullptr;
    }
    if (tensor.dtype != dtype) { return nullptr; }
    if ((tensor.flags & static_cast<uint32_t>(ANIRA_TENSOR_PLANAR)) != 0U) { return nullptr; }
    if (tensor.ndim > ANIRA_MAX_RANK) { return nullptr; }
    size_t elements = 1;
    for (uint32_t axis = 0; axis < tensor.ndim; ++axis) {
        if (tensor.shape[axis] < 0) { return nullptr; }
        elements *= static_cast<size_t>(tensor.shape[axis]);
    }
    if (elements != expected) { return nullptr; }
    // Packed row-major: all-zero strides (this record's spelling of packed) or the row-major
    // strides themselves, an axis of extent 1 excepted (it is never stepped).
    bool all_zero = true;
    for (uint32_t axis = 0; axis < tensor.ndim; ++axis) {
        all_zero = all_zero && tensor.strides[axis] == 0;
    }
    if (!all_zero) {
        int64_t stride = 1;
        for (uint32_t axis = tensor.ndim; axis-- > 0;) {
            if (tensor.shape[axis] != 1 && tensor.strides[axis] != stride) { return nullptr; }
            stride *= tensor.shape[axis];
        }
    }
    if (tensor.handle.host.ptr == nullptr) { return nullptr; }
    return static_cast<unsigned char*>(tensor.handle.host.ptr) +
           static_cast<size_t>(tensor.byte_offset);
}

void require_dtypes(const Model& model, const char* engine, bool (*carries)(anira_dtype) noexcept) {
    const auto check = [engine, carries](const std::vector<TensorInfo>& tensors, const char* side) {
        for (const TensorInfo& tensor : tensors) {
            if (carries(tensor.m_dtype)) { continue; }
            throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                              std::string(engine) + ": " + side + " tensor '" + tensor.m_name +
                                  "' is " + capi::dtype_label(tensor.m_dtype) + ", which the " +
                                  engine + " engine does not carry");
        }
    };
    check(model.m_inputs, "input");
    check(model.m_outputs, "output");
}

void require_f32(const Model& model, const char* engine) {
    require_dtypes(model, engine, [](anira_dtype dtype) noexcept {
        return dtype == ANIRA_DTYPE_F32;
    });
}

void require_bounded(const Model& model, const char* engine) {
    const auto check = [engine](const std::vector<TensorInfo>& tensors, bool outputs) {
        const char* side = outputs ? "output" : "input";
        for (size_t slot = 0; slot < tensors.size(); ++slot) {
            const std::vector<int64_t>& dims = tensors[slot].m_dims;
            // An output's one data-dependent axis is a capacity per call, no template extent.
            const std::optional<size_t> marked =
                outputs ? tensors[slot].data_dependent_axis() : std::nullopt;
            for (size_t axis = 0; axis < dims.size(); ++axis) {
                if (dims[axis] > 0 || axis == marked) { continue; }
                throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                                  at_slot(engine, side, slot, tensors[slot]) +
                                      "the template has no positive extent on axis " +
                                      std::to_string(axis) + " (" + std::to_string(dims[axis]) +
                                      "): a built-in engine runs every call at or below its "
                                      "template, so the window needs a maximum");
            }
        }
    };
    check(model.m_inputs, false);
    check(model.m_outputs, true);
}

void require_no_data_dependent(const Model& model, const char* engine) {
    for (size_t slot = 0; slot < model.m_outputs.size(); ++slot) {
        const TensorInfo& tensor = model.m_outputs[slot];
        const std::optional<size_t> axis = tensor.data_dependent_axis();
        if (!axis.has_value()) { continue; }
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                          at_slot(engine, "output", slot, tensor) + "axis " +
                              std::to_string(*axis) +
                              " is data-dependent (ANIRA_DATA_DEPENDENT), an extent the model "
                              "decides, which the " +
                              engine + " engine does not return (ONNX Runtime and LibTorch do)");
    }
}

namespace {

// "'a', 'b'" of the engine's names; "none" for an empty side, and what a side without names
// says of itself (every name empty: it binds by position alone).
std::string list_names(const std::vector<std::string>& names) {
    std::string text;
    bool any_named = false;
    for (const std::string& name : names) {
        any_named = any_named || !name.empty();
        if (!text.empty()) { text += ", "; }
        text += "'" + name + "'";
    }
    if (names.empty()) { return "none"; }
    return any_named ? text : "unnamed: the side binds by position alone";
}

}  // namespace

std::vector<SlotBinding> bind_slots(const std::vector<TensorInfo>& slots,
                                    const std::vector<std::string>& export_names,
                                    size_t required,
                                    const char* engine,
                                    const char* side) {
    std::vector<SlotBinding> bindings(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        const TensorInfo& slot = slots[i];
        const bool named = !slot.m_export_name.empty();
        const std::string& wanted = named ? slot.m_export_name : slot.m_name;
        // A name binds where the side has it: the record's, else the canonical one.
        const auto found =
            wanted.empty() ? export_names.end() : std::ranges::find(export_names, wanted);
        if (found != export_names.end()) {
            bindings[i] = SlotBinding{.m_index = static_cast<size_t>(found - export_names.begin()),
                                      .m_binding = ANIRA_BINDING_NAME};
            continue;
        }
        if (named) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              at_slot(engine, side, i, slot) + "the tensors record names '" +
                                  wanted + "', which the " + engine + " model's " + side +
                                  "s do not have (they are " + list_names(export_names) + ")");
        }
        if (i >= export_names.size()) {
            throw StatusError(ANIRA_ERROR_CONFIG,
                              at_slot(engine, side, i, slot) + "binds by position, and the " +
                                  engine + " model has " + std::to_string(export_names.size()) +
                                  " " + side + "(s); the model config declares " +
                                  std::to_string(slots.size()));
        }
        bindings[i] = SlotBinding{.m_index = i, .m_binding = ANIRA_BINDING_POSITION};
    }
    // Exactly once: no engine tensor bound by two slots, and none below `required` unbound.
    std::vector<size_t> bound_by(export_names.size(), SIZE_MAX);
    for (size_t i = 0; i < bindings.size(); ++i) {
        const size_t index = bindings[i].m_index;
        if (bound_by[index] != SIZE_MAX) {
            const size_t first = bound_by[index];
            const auto how = [&bindings](size_t slot) {
                return bindings[slot].m_binding == ANIRA_BINDING_NAME ? "by name" : "by position";
            };
            throw StatusError(
                ANIRA_ERROR_CONFIG,
                std::string(engine) + ": " + side + " slots " + std::to_string(first) + " '" +
                    slots[first].m_name + "' (" + how(first) + ") and " + std::to_string(i) + " '" +
                    slots[i].m_name + "' (" + how(i) + ") both bind the " + engine + " model's " +
                    side + " '" + export_names[index] + "' (index " + std::to_string(index) +
                    "); name the slots in the entry's tensors record");
        }
        bound_by[index] = i;
    }
    for (size_t index = 0; index < required && index < bound_by.size(); ++index) {
        if (bound_by[index] != SIZE_MAX) { continue; }
        throw StatusError(ANIRA_ERROR_CONFIG,
                          std::string(engine) + ": the " + engine + " model's " + side + " '" +
                              export_names[index] + "' (index " + std::to_string(index) +
                              ") is bound by no slot; the model config declares " +
                              std::to_string(slots.size()) + " " + side + "(s) for " +
                              std::to_string(required) + " of the model's");
    }
    return bindings;
}

bool host_memory_provider(anira_provider provider, std::string_view provider_id) noexcept {
    if (provider_id.empty()) {
        return provider == ANIRA_PROVIDER_CPU || provider == ANIRA_PROVIDER_XNNPACK;
    }
    return provider == ANIRA_PROVIDER_CUSTOM &&
           (provider_id == "DnnlExecutionProvider" || provider_id == "ACLExecutionProvider" ||
            provider_id == "ArmNNExecutionProvider");
}

ProviderRule provider_rule(bool is_input,
                           anira_provider provider,
                           std::string_view provider_id,
                           const DeviceMemory& memory) {
    if (host_memory_provider(provider, provider_id)) { return ProviderRule{}; }
    ProviderRule rule;
    rule.m_moved_by = ANIRA_MOVER_ENGINE;
    switch (memory.m_kind) {
        case ANIRA_MEMORY_UNIFIED:
            rule.m_class = ANIRA_EDGE_UNIFIED_TRANSFER;
            rule.m_reason = "the provider's device computes in the host's memory (" + memory.m_why +
                            (is_input ? "): its runtime hands the slot over to the device within "
                                        "that memory, no bus, per call"
                                      : "): its runtime hands the results back within that "
                                        "memory, no bus, per call");
            break;
        case ANIRA_MEMORY_DEDICATED:
            rule.m_class = ANIRA_EDGE_DEDICATED_TRANSFER;
            rule.m_reason = "the provider's device computes in memory of its own (" + memory.m_why +
                            (is_input ? "): its runtime moves the slot across the bus to the "
                                        "device, per call"
                                      : "): its runtime reads the results back across the bus, "
                                        "per call");
            break;
        default:
            rule.m_class = ANIRA_EDGE_UNKNOWN;
            rule.m_reason = "memory kind not probed: " + memory.m_why;
            break;
    }
    return rule;
}

Loaded::SlotEdge Loaded::copied_by_adapter(SlotEdge provider, const char* reason) noexcept {
    return SlotEdge{.m_class = (std::max)(provider.m_class, ANIRA_EDGE_COPY),
                    .m_moved_by = provider.m_moved_by | static_cast<uint32_t>(ANIRA_MOVER_ANIRA),
                    .m_reason = reason};
}

std::string Loaded::copy_reason(std::string own, const SlotEdge& provider) {
    if (provider.m_reason != nullptr) {
        own += "; ";
        own += provider.m_reason;
    }
    return own;
}

Loaded::SlotEdge Loaded::provider_edge(bool is_input) const noexcept {
    const ProviderRule& rule = is_input ? m_input_rule : m_output_rule;
    return SlotEdge{.m_class = rule.m_class,
                    .m_moved_by = rule.m_moved_by,
                    .m_reason = rule.m_reason.empty() ? nullptr : rule.m_reason.c_str()};
}

void check_engine_tensor(const TensorInfo& slot,
                         const EngineTensor& engine_tensor,
                         ExtentRule rule,
                         const char* engine,
                         const char* side) {
    const std::string where = std::string(engine) + ": " + side + " tensor '" + slot.m_name +
                              "' bound to the model's " +
                              (engine_tensor.m_name.empty() ? std::string("unnamed ") + side
                                                            : "'" + engine_tensor.m_name + "'") +
                              ": ";
    if (engine_tensor.m_quantised) {
        throw StatusError(ANIRA_ERROR_NOT_SUPPORTED,
                          where + "the model's tensor is quantised (" + engine_tensor.m_type_word +
                              " with a scale and a zero point); quantised I/O is not supported");
    }
    if (engine_tensor.m_dtype != slot.m_dtype) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          where + "the model's element type is " + engine_tensor.m_type_word +
                              ", the spec's dtype " + capi::dtype_label(slot.m_dtype));
    }
    const std::string shapes = "the model's tensor is " + shape_text(engine_tensor.m_dims) +
                               ", the spec's engine dims are " + shape_text(slot.m_dims);
    if (engine_tensor.m_dims.size() != slot.m_dims.size()) {
        throw StatusError(ANIRA_ERROR_CONFIG,
                          where + shapes +
                              " (the ranks differ; a layout in the entry's tensors record "
                              "re-views axes of extent 1)");
    }
    for (size_t axis = 0; axis < slot.m_dims.size(); ++axis) {
        const int64_t have = engine_tensor.m_dims[axis];
        const int64_t want = slot.m_dims[axis];
        const bool ok = rule == ExtentRule::UpperBound
                            ? want <= have
                            : have < 0 || have == want || want == ANIRA_DATA_DEPENDENT;
        if (ok) { continue; }
        throw StatusError(
            ANIRA_ERROR_CONFIG,
            where + shapes + " (axis " + std::to_string(axis) + ": " + std::to_string(have) +
                (rule == ExtentRule::UpperBound ? " is the planned upper bound of " : " against ") +
                std::to_string(want) + ")");
    }
}

std::vector<std::string> names_of(const std::vector<EngineTensor>& engine_tensors) {
    std::vector<std::string> names;
    names.reserve(engine_tensors.size());
    for (const EngineTensor& tensor : engine_tensors) { names.push_back(tensor.m_name); }
    return names;
}

std::vector<SlotBinding> bind_side(const std::vector<TensorInfo>& slots,
                                   const std::vector<EngineTensor>& engine_tensors,
                                   size_t required,
                                   ExtentRule rule,
                                   const char* engine,
                                   const char* side) {
    const std::vector<SlotBinding> bindings =
        bind_slots(slots, names_of(engine_tensors), required, engine, side);
    for (size_t i = 0; i < slots.size(); ++i) {
        check_engine_tensor(slots[i], engine_tensors[bindings[i].m_index], rule, engine, side);
    }
    return bindings;
}

Bindings bindings_of(const std::vector<SlotBinding>& inputs,
                     const std::vector<SlotBinding>& outputs) {
    Bindings bindings;
    bindings.m_inputs.reserve(inputs.size());
    bindings.m_outputs.reserve(outputs.size());
    for (const SlotBinding& binding : inputs) { bindings.m_inputs.push_back(binding.m_binding); }
    for (const SlotBinding& binding : outputs) { bindings.m_outputs.push_back(binding.m_binding); }
    return bindings;
}

}  // namespace anira::engine
