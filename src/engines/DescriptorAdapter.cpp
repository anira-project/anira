#include "DescriptorAdapter.h"

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "../capi/engine.h"
#include "../capi/words.h"
#include "../utils/StatusError.h"
#include "Adapter.h"

namespace anira::engine {

namespace {

// The engine-side template of every slot of one side: the spec's dtype and the engine's
// extents of the record (the entry's layout applied) at the largest window, all-zero strides,
// ANIRA_DOMAIN_HOST, no memory. What process will be handed, minus the data.
std::vector<anira_tensor> templates_of(const std::vector<TensorInfo>& slots) {
    std::vector<anira_tensor> templates(slots.size());
    for (size_t slot = 0; slot < slots.size(); ++slot) {
        anira_tensor_init_host(&templates[slot],
                               nullptr,
                               slots[slot].m_dtype,
                               static_cast<uint32_t>(slots[slot].m_dims.size()),
                               slots[slot].m_dims.data());
    }
    return templates;
}

// The name each slot of one side binds to: the entry's tensors record where it names the
// slot, else the canonical name. Pointers into the record, which outlives the load call.
std::vector<const char*> names_of(const std::vector<TensorInfo>& slots) {
    std::vector<const char*> names;
    names.reserve(slots.size());
    for (const TensorInfo& slot : slots) {
        names.push_back(slot.m_export_name.empty() ? slot.m_name.c_str()
                                                   : slot.m_export_name.c_str());
    }
    return names;
}

// "the engine 'x' refused load: it returned 5 (ANIRA_ERROR_MODEL_LOAD)", the level named by its
// phase's word.
std::string refused(const std::string& id, anira_phase phase, anira_status status) {
    std::string message = "the engine '";
    message += id;
    message += "' refused ";
    message += anira::capi::phase_word(phase);
    message += ": it returned ";
    message += std::to_string(static_cast<int>(status));
    message += " (";
    message += anira_status_string(status);
    message += ")";
    return message;
}

}  // namespace

// ---- DescriptorLoaded -----------------------------------------------------------------------

DescriptorLoaded::DescriptorLoaded(std::shared_ptr<const anira::capi::EngineCarrier> carrier,
                                   uint32_t row,
                                   std::shared_ptr<const anira_model_config> model)
    : m_carrier(std::move(carrier)), m_row(row), m_model(std::move(model)) {}

const std::string& DescriptorLoaded::id() const noexcept {
    return m_carrier->id();
}

DescriptorLoaded::~DescriptorLoaded() {
    unload();
}

void DescriptorLoaded::init(const anira_init_info& info) {
    const anira_status status = m_carrier->ensure_init(info);
    if (status != ANIRA_OK) { throw StatusError(status, refused(id(), ANIRA_PHASE_INIT, status)); }
}

uint32_t DescriptorLoaded::flags() const noexcept {
    return m_carrier->desc().flags;
}

void DescriptorLoaded::unload() noexcept {
    if (!m_unload_owed) { return; }
    m_unload_owed = false;
    const anira_engine_desc& desc = m_carrier->desc();
    if (desc.unload != nullptr) { desc.unload(m_loaded_pointer, desc.user_data); }
    m_loaded_pointer = nullptr;
}

void DescriptorLoaded::require_initialised() const {
    if (m_carrier->initialised()) { return; }
    throw StatusError(ANIRA_ERROR_INVALID_STATE,
                      "the engine '" + id() + "' was never initialised: init runs before load");
}

void DescriptorLoaded::do_load(const Model& model) {
    // A registered engine returns no output whose extent the model decides: the engine ABI
    // states no produced extent yet (D4 names ONNX Runtime and LibTorch).
    require_no_data_dependent(model, id().c_str());
    // A second load starts over: what the first one loaded goes back to the engine first.
    unload();
    m_loaded_pointer = nullptr;
    m_input_edges.clear();
    m_output_edges.clear();
    // The engine received the names and binds the slots itself.
    Bindings bindings;
    bindings.m_inputs.assign(model.m_inputs.size(), ANIRA_BINDING_ENGINE);
    bindings.m_outputs.assign(model.m_outputs.size(), ANIRA_BINDING_ENGINE);
    set_bindings(std::move(bindings));

    const anira_engine_desc& desc = m_carrier->desc();
    if (desc.load != nullptr) { load_engine(model); }  // without one, loaded stays NULL
    if (desc.edge != nullptr) { state_edges(model); }
}

void DescriptorLoaded::load_engine(const Model& model) {
    const anira_engine_desc& desc = m_carrier->desc();

    const std::vector<anira_tensor> inputs = templates_of(model.m_inputs);
    const std::vector<anira_tensor> outputs = templates_of(model.m_outputs);
    const std::vector<const char*> input_names = names_of(model.m_inputs);
    const std::vector<const char*> output_names = names_of(model.m_outputs);
    anira_engine_load_info info = ANIRA_ENGINE_LOAD_INFO_INIT;
    info.row = m_row;
    info.model = m_model.get();
    info.inputs = inputs.data();
    info.outputs = outputs.data();
    info.input_names = input_names.data();
    info.output_names = output_names.data();
    info.num_inputs = static_cast<uint32_t>(inputs.size());
    info.num_outputs = static_cast<uint32_t>(outputs.size());
    // The shared call slots: the record's count, 0 for a model run by exclusive sessions alone
    // (their calls run on what their prepare builds and claim no slot).
    info.instances = model.m_instances;
    // The provider this load is for: a value of the enum, or DEFAULT beside the custom name.
    info.provider = static_cast<uint32_t>(model.m_provider);
    info.provider_id = model.m_provider_id.empty() ? nullptr : model.m_provider_id.c_str();
    // The provider options of this backend: the set the context's "provider_options"
    // extension carries for it, on the record only for an engine whose descriptor lists the
    // kind (the handler attached them then); two parallel arrays of the pairs.
    std::vector<const char*> option_keys;
    std::vector<const char*> option_values;
    option_keys.reserve(model.m_options.size());
    option_values.reserve(model.m_options.size());
    for (const auto& [key, value] : model.m_options) {
        option_keys.push_back(key.c_str());
        option_values.push_back(value.c_str());
    }
    info.option_keys = option_keys.empty() ? nullptr : option_keys.data();
    info.option_values = option_values.empty() ? nullptr : option_values.data();
    info.num_options = static_cast<uint32_t>(option_keys.size());

    void* loaded = nullptr;
    const anira_status status = desc.load(&info, desc.user_data, &loaded);
    // The refused load owes no unload.
    if (status != ANIRA_OK) { throw StatusError(status, refused(id(), ANIRA_PHASE_LOAD, status)); }
    m_loaded_pointer = loaded;
    m_unload_owed = true;
}

void DescriptorLoaded::state_edges(const Model& model) {
    const anira_engine_desc& desc = m_carrier->desc();
    const auto ask = [&](bool is_input, uint32_t slot) {
        // The record arrives filled with the provider rule of the slot's direction.
        const SlotEdge rule = provider_edge(is_input);
        anira_engine_edge edge = ANIRA_ENGINE_EDGE_INIT;
        edge.edge_class = static_cast<uint32_t>(rule.m_class);
        edge.reason = rule.m_reason;
        const anira_status status =
            desc.edge(m_loaded_pointer, is_input ? 1U : 0U, slot, &edge, desc.user_data);
        const std::string where =
            std::string(is_input ? "input " : "output ") + std::to_string(slot);
        if (status != ANIRA_OK) {
            throw StatusError(status,
                              "the engine '" + id() + "' refused its edge statement for " + where +
                                  ": it returned " + std::to_string(static_cast<int>(status)) +
                                  " (" + anira_status_string(status) + ")");
        }
        if (edge.edge_class > static_cast<uint32_t>(ANIRA_EDGE_DEDICATED_TRANSFER) &&
            edge.edge_class != static_cast<uint32_t>(ANIRA_EDGE_UNKNOWN)) {
            throw StatusError(ANIRA_ERROR_ENGINE,
                              "the engine '" + id() + "' stated edge class " +
                                  std::to_string(edge.edge_class) + " for " + where +
                                  ", which anira_edge_class does not name");
        }
        return Stated{.m_class = static_cast<anira_edge_class>(edge.edge_class),
                      .m_reason = edge.reason != nullptr ? edge.reason : ""};
    };
    for (uint32_t slot = 0; slot < model.m_inputs.size(); ++slot) {
        m_input_edges.push_back(ask(true, slot));
    }
    for (uint32_t slot = 0; slot < model.m_outputs.size(); ++slot) {
        m_output_edges.push_back(ask(false, slot));
    }
}

Loaded::SlotEdge DescriptorLoaded::slot_edge(bool is_input, uint32_t slot) const noexcept {
    const std::vector<Stated>& edges = is_input ? m_input_edges : m_output_edges;
    if (slot >= edges.size()) { return provider_edge(is_input); }
    const Stated& stated = edges[slot];
    return SlotEdge{.m_class = stated.m_class,
                    .m_moved_by = stated.m_class == ANIRA_EDGE_ZERO_COPY
                                      ? static_cast<uint32_t>(ANIRA_MOVER_NONE)
                                      : static_cast<uint32_t>(ANIRA_MOVER_ENGINE),
                    .m_reason = stated.m_reason.empty() ? nullptr : stated.m_reason.c_str()};
}

std::unique_ptr<Prepared> DescriptorLoaded::do_prepare(const PrepareRequest& request) {
    return std::make_unique<DescriptorPrepared>(*this, request);
}

// ---- DescriptorPrepared ---------------------------------------------------------------------

DescriptorPrepared::DescriptorPrepared(DescriptorLoaded& loaded, const PrepareRequest& request)
    : Prepared(loaded, request), m_carrier(&loaded.carrier()) {
    // The engine's view of every call: one copy of the descriptors per shared slot of the
    // loaded model (a handle's shared calls run on distinct slots at once), and one more, the
    // last, for the handle's own executor where it has one (its calls may run beside the
    // shared ones), sized here so that a call allocates nothing. Sized and indexed (view_of) by
    // the loaded model's count of shared slots alone; a call without a view is refused.
    const Model& model = loaded.model();
    const size_t own_views = request.m_own_executor ? 1U : 0U;
    m_views.resize(static_cast<size_t>(loaded.num_instances()) + own_views);
    for (View& view : m_views) {
        view.m_inputs.resize(model.m_inputs.size());
        view.m_outputs.resize(model.m_outputs.size());
    }
    const anira_engine_desc& desc = m_carrier->desc();
    if (desc.prepare == nullptr) { return; }  // nothing to prepare: prepared stays NULL
    if (request.m_info == nullptr) {
        // A custom engine is prepared by the C handler with its record; the 2.x path adds no
        // engine, so a request without one is anira's own bug.
        throw StatusError(ANIRA_ERROR_INTERNAL,
                          "the engine '" + loaded.id() +
                              "' was asked to prepare a session without a prepare record");
    }
    void* prepared = nullptr;
    const anira_status status =
        desc.prepare(request.m_info, loaded.engine_loaded(), desc.user_data, &prepared);
    // The refused prepare owes no unprepare.
    if (status != ANIRA_OK) {
        throw StatusError(status, refused(loaded.id(), ANIRA_PHASE_PREPARE, status));
    }
    m_prepared = prepared;
    m_unprepare_owed = true;
}

DescriptorPrepared::~DescriptorPrepared() {
    if (!m_unprepare_owed) { return; }
    m_unprepare_owed = false;
    const anira_engine_desc& desc = m_carrier->desc();
    // Serialised with the prepares and unprepares of the same loaded model, which outlives
    // this handle (the plan slot holds the two in that order).
    const std::scoped_lock<std::mutex> lock(loaded().prepare_mutex());
    if (desc.unprepare != nullptr) { desc.unprepare(m_prepared, desc.user_data); }
    m_prepared = nullptr;
}

namespace {

// `dst` as the `count` descriptors at `src`, each with the engine extents of the call on its
// slot of the record (call_extents: the template's where the element counts agree, which a
// layout keeps, since it reorders the spec's axes and inserts unit ones; the template's with the
// call's Time extent where the slot's Time axis takes it). A slot the record does not know, and a
// call call_extents fits on no extent, keep the caller's shape. The strides stay as the chunk's,
// all zero: packed, which a reshape of a packed block leaves packed.
void copy_with_engine_extents(std::vector<anira_tensor>& dst,
                              const anira_tensor* src,
                              uint32_t count,
                              const std::vector<TensorInfo>& slots) noexcept {
    for (size_t slot = 0; slot < dst.size() && slot < count; ++slot) {
        dst[slot] = src[slot];
        if (slot >= slots.size() || slots[slot].m_dims.size() > ANIRA_MAX_RANK) { continue; }
        std::array<int64_t, ANIRA_MAX_RANK> dims{};
        if (call_extents(slots[slot], src[slot], dims) == 0) { continue; }
        dst[slot].ndim = static_cast<uint32_t>(slots[slot].m_dims.size());
        for (size_t axis = 0; axis < ANIRA_MAX_RANK; ++axis) {
            dst[slot].shape[axis] = axis < dst[slot].ndim ? dims[axis] : 0;
        }
    }
}

}  // namespace

DescriptorPrepared::View* DescriptorPrepared::view_of(const anira_engine_ctx& call) noexcept {
    const size_t shared = loaded().num_instances();
    // The last view, the own executor's: the flag comes from Prepared::run_own alone, which
    // refuses a handle without one.
    if (on_own_executor(call)) { return &m_views[shared]; }
    return call.instance < shared ? &m_views[call.instance] : nullptr;
}

const anira_engine_ctx& DescriptorPrepared::engine_view(View& view,
                                                        const anira_engine_ctx& call) noexcept {
    view.m_ctx = call;
    const Model& model = loaded().model();
    if (call.inputs != nullptr && call.num_inputs == view.m_inputs.size()) {
        copy_with_engine_extents(view.m_inputs, call.inputs, call.num_inputs, model.m_inputs);
        view.m_ctx.inputs = view.m_inputs.data();
    }
    if (call.outputs != nullptr && call.num_outputs == view.m_outputs.size()) {
        copy_with_engine_extents(view.m_outputs, call.outputs, call.num_outputs, model.m_outputs);
        view.m_ctx.outputs = view.m_outputs.data();
    }
    return view.m_ctx;
}

anira_status DescriptorPrepared::process(const anira_engine_ctx& call) noexcept {
    View* view = view_of(call);
    // A shared slot at or above the count: no engine call, as the built-in engines refuse it.
    if (view == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
    const anira_engine_desc& desc = m_carrier->desc();
    return desc.process(&engine_view(*view, call), m_prepared, desc.user_data);
}

void DescriptorPrepared::reset(const anira_engine_ctx& call) noexcept {
    const anira_engine_desc& desc = m_carrier->desc();
    if (desc.reset == nullptr) { return; }
    View* view = view_of(call);
    if (view == nullptr) { return; }  // a call without a view resets nothing
    desc.reset(&engine_view(*view, call), m_prepared, desc.user_data);
}

}  // namespace anira::engine
