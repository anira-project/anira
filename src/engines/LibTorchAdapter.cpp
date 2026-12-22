/*
 * The LibTorch adapter: one TorchScript module per executor (a module is not shareable between
 * threads, so every executor loads its own, with its own copy of the weights; what one load
 * shares is the record and the binding tables), the entry method resolved at load, the input
 * slots bound to the method's arguments by name where the entry's tensors record or the
 * canonical name matches one and by argument position otherwise, the outputs to the method's
 * returns by position (a method returns unnamed tensors). Every input of a call is a
 * torch::from_blob view over the descriptor's memory at the extents it carries (a Time extent up
 * to the template's, ANIRA_ENGINE_FLAG_DYNAMIC_TIME: call_extents; no deleter: the view owns
 * nothing and the struct's memory is never swapped away); the result tensors are the engine's
 * own and are copied into the output descriptors' memory, at the extents those carry. Every
 * executor warms up with at least two calls, the graph executor's (k_graph_executor_calls).
 * File-local over anira::engine::Model: nothing of LibTorch enters a public header.
 */
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../utils/Logger.h"

#if defined(__linux__)
#include <dlfcn.h>
#endif

#include "../capi/words.h"
#include "../scheduler/TensorRun.h"
#include "../utils/ModelFile.h"
#include "../utils/StatusError.h"
#include "Adapter.h"
#include "Adapters.h"

// Avoid min/max macro conflicts on Windows for LibTorch compatibility
#ifdef _WIN32
#ifdef min
#undef min
#endif

#ifdef max
#undef max
#endif
#endif

// LibTorch headers trigger many warnings; disabling for cleaner build logs
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4244 4267 4996)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wall"
#endif

#include <ATen/Parallel.h>
#include <ATen/core/ATen_fwd.h>
#include <ATen/core/function_schema.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>
#include <ATen/core/jit_type_base.h>
#include <c10/core/ScalarType.h>  // IWYU pragma: keep - the c10 alias of the headeronly type
#include <c10/util/ArrayRef.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>
#include <torch/csrc/autograd/generated/variable_factories.h>
#include <torch/csrc/jit/api/method.h>
#include <torch/csrc/jit/api/module.h>
#include <torch/csrc/jit/serialization/import.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/utils.h>

#ifdef _MSC_VER
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

namespace anira::engine {

namespace {

constexpr const char* k_engine = anira::capi::engine_word(ANIRA_ENGINE_LIBTORCH);

// The anira dtype of a torch scalar type; 0 for one anira has no code for.
anira_dtype dtype_of(c10::ScalarType type) {
    switch (type) {
        case c10::ScalarType::Float: return ANIRA_DTYPE_F32;
        case c10::ScalarType::Double: return ANIRA_DTYPE_F64;
        case c10::ScalarType::Half: return ANIRA_DTYPE_F16;
        case c10::ScalarType::BFloat16: return ANIRA_DTYPE_BF16;
        case c10::ScalarType::Char: return ANIRA_DTYPE_I8;
        case c10::ScalarType::Byte: return ANIRA_DTYPE_U8;
        case c10::ScalarType::Short: return ANIRA_DTYPE_I16;
        case c10::ScalarType::Int: return ANIRA_DTYPE_I32;
        case c10::ScalarType::Long: return ANIRA_DTYPE_I64;
        case c10::ScalarType::Bool: return ANIRA_DTYPE_BOOL8;
        default: return 0;
    }
}

// The torch scalar type of an anira dtype: every dtype anira names has one (the TypedGainNetwork
// int16, int8 and float16 exports run on the pinned 2.12.0); Undefined for any other, which the
// validator refuses before a record reaches the adapter.
c10::ScalarType torch_type_of(anira_dtype dtype) noexcept {
    switch (dtype) {
        case ANIRA_DTYPE_F32: return c10::ScalarType::Float;
        case ANIRA_DTYPE_F64: return c10::ScalarType::Double;
        case ANIRA_DTYPE_F16: return c10::ScalarType::Half;
        case ANIRA_DTYPE_BF16: return c10::ScalarType::BFloat16;
        case ANIRA_DTYPE_I8: return c10::ScalarType::Char;
        case ANIRA_DTYPE_U8: return c10::ScalarType::Byte;
        case ANIRA_DTYPE_I16: return c10::ScalarType::Short;
        case ANIRA_DTYPE_I32: return c10::ScalarType::Int;
        case ANIRA_DTYPE_I64: return c10::ScalarType::Long;
        case ANIRA_DTYPE_BOOL8: return c10::ScalarType::Bool;
        default: return c10::ScalarType::Undefined;
    }
}

bool carries(anira_dtype dtype) noexcept {
    return torch_type_of(dtype) != c10::ScalarType::Undefined;
}

// "[1, 1, 512]" of a tensor's sizes.
std::string sizes_text(c10::IntArrayRef sizes) {
    std::string text = "[";
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i > 0) { text += ", "; }
        text += std::to_string(sizes[i]);
    }
    return text + "]";
}

// One argument of the entry method after self: its name, whether its type is Tensor, whether
// it carries a default value (the call may leave it out).
struct Argument {
    std::string m_name;
    bool m_tensor = false;
    bool m_defaulted = false;
};

/// LibTorch keeps its intra-op thread count per thread where the build parallelises with
/// OpenMP (the Linux x86_64 packages carry libgomp): the engine's init sets one thread on the
/// thread that ran it, and an OpenMP region on any other thread (a oneDNN primitive such as an
/// LSTM's, which sizes its team by the calling thread's count) fans out over a team of one
/// thread per core, whose workers spin beside anira's inference threads. Every thread that runs
/// a method takes the process's setting once, before its first call (at::init_num_threads, what
/// LibTorch's own threads run when they start): an inference thread at its first inference, the
/// control thread at an executor's creation warm-up. The first call on a thread may allocate
/// (the thread's OpenMP settings), like the forward that follows it.
void adopt_thread_count() {
    thread_local bool adopted = false;
    if (adopted) { return; }
    at::init_num_threads();
    adopted = true;
}

/// One module of the model: what one executor of the adapter runs on. Loads at construction
/// (a file or the bytes of the record) and resolves the entry method; binds afterwards; runs
/// every inference over the context's descriptors.
class Instance final : public Executor {
public:
    explicit Instance(const Model& model);
    ~Instance() override = default;
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;
    Instance(Instance&&) = delete;
    Instance& operator=(Instance&&) = delete;

    /// The method's arguments after self, in argument order.
    const std::vector<Argument>& arguments() const noexcept { return m_arguments; }

    /// How many tensors the method returns, when its schema says (a tuple of tensors or one
    /// tensor); nothing for a list, whose length only a result tells.
    std::optional<size_t> num_returns() const noexcept { return m_num_returns; }

    /// Keeps, per input slot, the argument it feeds and the record's tensor (its template,
    /// dtype and Time axis); per output slot, the result it copies and the record's tensor; and
    /// per slot the dims of a call at the template's rank. The bound arguments are the method's
    /// leading ones (the call passes them in argument order; a trailing argument with a default
    /// value stays with its default).
    void bind(const Model& model,
              const std::vector<SlotBinding>& inputs,
              const std::vector<SlotBinding>& outputs);

    /// The FIXED warm-up of the record over this instance's own scratch memory at the template,
    /// through the process path, at least k_graph_executor_calls calls; the first result is
    /// checked against the record (the schema carries no shapes: this is where an output's
    /// dtype and shape are known at load), a mismatch StatusError(ANIRA_ERROR_CONFIG) naming
    /// the slot and both shapes, a failing inference StatusError(ANIRA_ERROR_ENGINE) with
    /// LibTorch's text. Nothing before bind.
    void warm_up(uint32_t iterations) override;

    /// One inference over the context's descriptors, each at the extents it carries
    /// (call_extents: a Time extent up to the template's, ANIRA_ENGINE_FLAG_DYNAMIC_TIME):
    /// ANIRA_ERROR_INVALID_ARGUMENT for a descriptor this adapter cannot hand the engine,
    /// ANIRA_ERROR_ENGINE for a failing run or a result of another dtype or size than the
    /// call's output descriptor.
    anira_status process(const anira_engine_ctx& ctx) noexcept override;

    /// The calls a warm-up makes at least: TorchScript's graph executor profiles a method's
    /// first call and optimises at its second, thousands of allocations each whatever the
    /// extents (#322's probe), so no executor is handed out before both ran.
    static constexpr uint32_t k_graph_executor_calls = 2;

private:
    /// Binds every input descriptor and runs the method; throws StatusError for a descriptor
    /// it cannot bind and c10::Error for a failing run.
    c10::IValue execute(const anira_engine_ctx& ctx);
    /// The result tensor of output slot `slot`, from a tuple, a tensor list or one tensor;
    /// throws StatusError(ANIRA_ERROR_ENGINE) when the result has no such tensor.
    at::Tensor result_of(const c10::IValue& result, size_t slot) const;
    /// Copies every result tensor into its output descriptor's memory, after checking its
    /// dtype against the record and its element count against the descriptor's at the extents
    /// it carries; throws StatusError.
    void deliver(const c10::IValue& result, const anira_engine_ctx& ctx);

    torch::jit::Module m_module;
    std::optional<torch::jit::Method> m_method;
    std::vector<Argument> m_arguments;
    std::optional<size_t> m_num_returns;
    /// The record bind was given (the loaded model's, which outlives this executor): what the
    /// warm-up checks the first result against.
    const Model* m_record = nullptr;

    std::vector<c10::IValue> m_inputs;                  ///< the call's arguments, in argument order
    std::vector<size_t> m_argument_of_slot;             ///< per input slot: the argument it feeds
    std::vector<TensorInfo> m_input_slots;              ///< per input slot: the record's tensor
    std::vector<torch::TensorOptions> m_input_options;  ///< per input slot: the record's dtype
    std::vector<size_t> m_result_of_slot;    ///< per output slot: the result tensor's index
    std::vector<TensorInfo> m_output_slots;  ///< per output slot: the record's tensor
    /// Per slot: the engine dims of the call that runs, written by call_extents into storage of
    /// the template's rank made at bind (a call allocates nothing for them).
    std::vector<std::vector<int64_t>> m_input_call_dims;
    std::vector<std::vector<int64_t>> m_output_call_dims;
};

Instance::Instance(const Model& model) {
    std::string where = model_file::k_memory;
    if (model.m_bytes != nullptr) {
        try {
            std::istringstream stream(
                std::string(static_cast<const char*>(model.m_bytes), model.m_num_bytes));
            m_module = torch::jit::load(stream);
        } catch (const c10::Error& e) {
            // A model that will not load fails prepare with the engine's own text in the
            // status message; carrying on would call eval() on an empty module.
            throw StatusError(ANIRA_ERROR_MODEL_LOAD,
                              model_file::message(k_engine, where, e.what_without_backtrace()));
        }
    } else {
        where = model_file::require_readable(model.m_path, k_engine);
        try {
            m_module = torch::jit::load(where);
        } catch (const c10::Error& e) {
            throw StatusError(ANIRA_ERROR_MODEL_LOAD,
                              model_file::message(k_engine, where, e.what_without_backtrace()));
        }
    }
    m_module.eval();

    // The entry method: the record's, else forward. A module without it cannot run.
    const std::string entry = model.m_entry.empty() ? "forward" : model.m_entry;
    m_method = m_module.find_method(entry);
    if (!m_method.has_value()) {
        throw StatusError(
            ANIRA_ERROR_MODEL_LOAD,
            model_file::message(k_engine, where, "the module has no method '" + entry + "'"));
    }
    const c10::FunctionSchema& schema = m_method->function().getSchema();
    // The arguments after self: what the slots bind to.
    const std::vector<c10::Argument>& arguments = schema.arguments();
    for (size_t i = arguments.empty() ? 0 : 1; i < arguments.size(); ++i) {
        const c10::Argument& argument = arguments[i];
        m_arguments.push_back(Argument{
            .m_name = argument.name(),
            .m_tensor =
                argument.type() != nullptr && argument.type()->kind() == c10::TypeKind::TensorType,
            .m_defaulted = argument.default_value().has_value()});
    }
    // The returns: one tensor, a tuple of tensors, or a list (the length a result tells).
    const std::vector<c10::Argument>& returns = schema.returns();
    if (returns.size() == 1 && returns[0].type() != nullptr) {
        const c10::TypePtr& type = returns[0].type();
        if (type->kind() == c10::TypeKind::TensorType) {
            m_num_returns = 1;
        } else if (type->kind() == c10::TypeKind::TupleType) {
            m_num_returns = type->expect<c10::TupleType>()->elements().size();
        }
    } else if (returns.size() > 1) {
        m_num_returns = returns.size();
    }
}

void Instance::bind(const Model& model,
                    const std::vector<SlotBinding>& inputs,
                    const std::vector<SlotBinding>& outputs) {
    m_record = &model;
    m_inputs.assign(inputs.size(), c10::IValue());
    m_argument_of_slot.clear();
    m_input_slots.clear();
    m_input_call_dims.clear();
    m_input_options.clear();
    m_result_of_slot.clear();
    m_output_slots.clear();
    m_output_call_dims.clear();
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
        m_argument_of_slot.push_back(inputs[slot].m_index);
        m_input_slots.push_back(model.m_inputs[slot]);
        m_input_call_dims.push_back(model.m_inputs[slot].m_dims);
        m_input_options.push_back(torch::TensorOptions()
                                      .dtype(torch_type_of(model.m_inputs[slot].m_dtype))
                                      .requires_grad(false));
    }
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
        m_result_of_slot.push_back(outputs[slot].m_index);
        m_output_slots.push_back(model.m_outputs[slot]);
        m_output_call_dims.push_back(model.m_outputs[slot].m_dims);
    }
}

c10::IValue Instance::execute(const anira_engine_ctx& ctx) {
    adopt_thread_count();
    if (ctx.inputs == nullptr || ctx.outputs == nullptr ||
        ctx.num_inputs != m_argument_of_slot.size() || ctx.num_outputs != m_result_of_slot.size()) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          std::string(k_engine) + ": the context carries " +
                              std::to_string(ctx.num_inputs) + " inputs and " +
                              std::to_string(ctx.num_outputs) + " outputs for a model of " +
                              std::to_string(m_argument_of_slot.size()) + " and " +
                              std::to_string(m_result_of_slot.size()));
    }
    // Every argument a view over its descriptor's memory at the extents it carries, read on
    // this call: nothing is copied in, nothing is owned, and the pointers are read anew every
    // time.
    for (size_t slot = 0; slot < m_argument_of_slot.size(); ++slot) {
        const size_t elements =
            call_extents(m_input_slots[slot], ctx.inputs[slot], m_input_call_dims[slot]);
        if (elements == 0) {
            throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                              call_extents_refusal(k_engine,
                                                   "input",
                                                   slot,
                                                   m_input_slots[slot],
                                                   ctx.inputs[slot]));
        }
        const anira_dtype dtype = dtype_of(m_input_options[slot].dtype().toScalarType());
        void* data = host_packed(ctx.inputs[slot], dtype, elements);
        if (data == nullptr) {
            throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                              std::string(k_engine) + ": input slot " + std::to_string(slot) +
                                  " is not a packed " + capi::dtype_word(dtype) +
                                  " host block of " + std::to_string(elements) + " elements");
        }
        m_inputs[m_argument_of_slot[slot]] =
            torch::from_blob(data,
                             c10::IntArrayRef(m_input_call_dims[slot]),
                             m_input_options[slot]);
    }
    if (!m_method.has_value()) {
        throw StatusError(ANIRA_ERROR_INVALID_STATE,
                          std::string(k_engine) + ": no entry method was resolved at load");
    }
    const torch::NoGradGuard no_grad;
    return (*m_method)(m_inputs);
}

at::Tensor Instance::result_of(const c10::IValue& result, size_t slot) const {
    const size_t index = m_result_of_slot[slot];
    if (result.isTuple()) {
        const auto& elements = result.toTuple()->elements();
        if (index < elements.size() && elements[index].isTensor()) {
            return elements[index].toTensor();
        }
    } else if (result.isTensorList()) {
        const auto list = result.toTensorList();
        if (index < list.size()) { return list.get(index); }
    } else if (result.isTensor() && index == 0) {
        return result.toTensor();
    }
    throw StatusError(ANIRA_ERROR_ENGINE,
                      std::string(k_engine) + ": the method returned no tensor for output slot " +
                          std::to_string(slot) + " (result " + std::to_string(index) + ")");
}

void Instance::deliver(const c10::IValue& result, const anira_engine_ctx& ctx) {
    for (size_t slot = 0; slot < m_result_of_slot.size(); ++slot) {
        const at::Tensor tensor = result_of(result, slot);
        // The output at the extent its descriptor carries (its time ratio's, for a call whose
        // Time extent is not the template's).
        const size_t elements =
            call_extents(m_output_slots[slot], ctx.outputs[slot], m_output_call_dims[slot]);
        if (elements == 0) {
            throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                              call_extents_refusal(k_engine,
                                                   "output",
                                                   slot,
                                                   m_output_slots[slot],
                                                   ctx.outputs[slot]));
        }
        const anira_dtype dtype = m_output_slots[slot].m_dtype;
        if (tensor.scalar_type() != torch_type_of(dtype) ||
            std::cmp_not_equal(tensor.numel(), elements)) {
            throw StatusError(ANIRA_ERROR_ENGINE,
                              std::string(k_engine) + ": output slot " + std::to_string(slot) +
                                  ": the method returned a " +
                                  std::string(c10::toString(tensor.scalar_type())) + " tensor " +
                                  sizes_text(tensor.sizes()) + " for the call's engine dims " +
                                  sizes_text(c10::IntArrayRef(m_output_call_dims[slot])));
        }
        void* data = host_packed(ctx.outputs[slot], dtype, elements);
        if (data == nullptr) {
            throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                              std::string(k_engine) + ": output slot " + std::to_string(slot) +
                                  " is not a packed " + capi::dtype_word(dtype) +
                                  " host block of " + std::to_string(elements) + " elements");
        }
        // The result is the engine's own tensor: one copy into the descriptor's memory,
        // straight when the result is contiguous, through a view over the memory else.
        if (tensor.is_contiguous()) {
            std::memcpy(data, tensor.const_data_ptr(), elements * tensor_run::dtype_size(dtype));
        } else {
            torch::from_blob(data,
                             c10::IntArrayRef(m_output_call_dims[slot]),
                             torch::TensorOptions().dtype(torch_type_of(dtype)))
                .copy_(tensor.reshape(c10::IntArrayRef(m_output_call_dims[slot])));
        }
        count_copy_out();
    }
}

void Instance::warm_up(uint32_t iterations) {
    if (iterations == 0 || m_record == nullptr) { return; }
    const Model& model = *m_record;
    // Scratch of the record's element counts and dtypes at the template (the largest Time
    // extent): zeros in, the results discarded.
    std::vector<std::vector<std::byte>> input_scratch(m_argument_of_slot.size());
    std::vector<std::vector<std::byte>> output_scratch(m_result_of_slot.size());
    std::vector<anira_tensor> inputs(input_scratch.size());
    std::vector<anira_tensor> outputs(output_scratch.size());
    const auto scratch_over =
        [](const TensorInfo& info, std::vector<std::byte>& bytes, anira_tensor& tensor) {
            bytes.assign(info.m_num_elements * tensor_run::dtype_size(info.m_dtype), std::byte{0});
            anira_tensor_init_host(&tensor,
                                   bytes.data(),
                                   info.m_dtype,
                                   static_cast<uint32_t>(info.m_dims.size()),
                                   info.m_dims.data());
        };
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
        scratch_over(m_input_slots[slot], input_scratch[slot], inputs[slot]);
    }
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
        scratch_over(m_output_slots[slot], output_scratch[slot], outputs[slot]);
    }
    anira_engine_ctx ctx{};
    ctx.num_inputs = static_cast<uint32_t>(inputs.size());
    ctx.num_outputs = static_cast<uint32_t>(outputs.size());
    ctx.ticket = ANIRA_TICKET_INVALID;
    ctx.inputs = inputs.data();
    ctx.outputs = outputs.data();
    for (uint32_t i = 0; i < std::max(iterations, k_graph_executor_calls); ++i) {
        c10::IValue result;
        try {
            result = execute(ctx);
        } catch (const c10::Error& e) {
            // A warm-up that fails fails prepare: the model cannot run.
            throw StatusError(ANIRA_ERROR_ENGINE,
                              model_file::message(k_engine, "warm-up", e.what_without_backtrace()));
        }
        if (i == 0) {
            // The check of the binding rule on the output side, on the first result: the
            // schema carries no shapes, so this is where a result's dtype and shape meet the
            // record, at load.
            for (size_t slot = 0; slot < m_result_of_slot.size(); ++slot) {
                const at::Tensor tensor = result_of(result, slot);
                const std::vector<int64_t> sizes(tensor.sizes().begin(), tensor.sizes().end());
                EngineTensor engine_tensor;
                engine_tensor.m_dims = sizes;
                engine_tensor.m_dtype = dtype_of(tensor.scalar_type());
                engine_tensor.m_type_word = c10::toString(tensor.scalar_type());
                engine_tensor.m_quantised = tensor.is_quantized();
                check_engine_tensor(model.m_outputs[slot],
                                    engine_tensor,
                                    ExtentRule::Exact,
                                    k_engine,
                                    "output");
            }
        }
        deliver(result, ctx);
    }
}

anira_status Instance::process(const anira_engine_ctx& ctx) noexcept {
    try {
        deliver(execute(ctx), ctx);
        m_failures.succeeded();
        return ANIRA_OK;
    } catch (const StatusError& e) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_libtorch, "%s", e.what());
        }
        return e.status();
    } catch (const c10::Error& e) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_libtorch, "%s", e.what_without_backtrace());
        }
        return ANIRA_ERROR_ENGINE;
    } catch (const std::exception& e) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_libtorch, "%s", e.what());
        }
        return ANIRA_ERROR_ENGINE;
    } catch (...) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_libtorch,
                               "libtorch threw a non-std exception out of the method");
        }
        return ANIRA_ERROR_ENGINE;
    }
}

/// One thread for OpenBLAS, where the LibTorch build carries it: the BLAS of the Linux aarch64
/// package (the x86_64 packages use MKL, which torch::set_num_threads governs; macOS uses
/// Accelerate, Windows arm64 Eigen). torch::set_num_threads leaves OpenBLAS's own worker pool
/// alone, so every matrix product of an inference fans out over a pool of one thread per core,
/// whose workers wait for the next product spinning in sched_yield: beside anira's inference
/// threads they take every core, efficiency cores included, and inferences that need a fraction
/// of their budget alone miss it. OpenBLAS is looked up by name in this library's scope
/// (libtorch_cpu loads it as a dependency); a build without it has no such symbol, and nothing
/// is done. The setting is OpenBLAS's, so it holds for the whole process.
void pin_openblas_to_one_thread() {
#if defined(__linux__)
    using SetNumThreads = void (*)(int);
    using GetNumThreads = int (*)();
    void* const set_symbol = dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
    if (set_symbol == nullptr) { return; }
    void* const get_symbol = dlsym(RTLD_DEFAULT, "openblas_get_num_threads");
    const int before = get_symbol != nullptr ? reinterpret_cast<GetNumThreads>(get_symbol)() : -1;
    reinterpret_cast<SetNumThreads>(set_symbol)(1);
    ANIRA_LOG_DEBUG(log_group::k_engine_libtorch,
                    "OpenBLAS ran %d threads; pinned to one (torch::set_num_threads does not "
                    "reach its pool)",
                    before);
#endif
}

/// The engine object: what LibTorch keeps per process, set at the engine's init: one intra-op
/// thread (anira's inference threads are the parallelism), for OpenBLAS's pool too where the
/// build carries it (pin_openblas_to_one_thread), and c10's glog-style log level from anira's
/// (INFO=0, WARNING=1, ERROR=2, FATAL=3; c10 has no severity below INFO, so Debug and Info both
/// map to INFO). The core keeps one object per engine (Core::builtin_engine); every loaded model
/// holds it.
class LibTorchEngine final : public BuiltinEngine {
public:
    LibTorchEngine() : BuiltinEngine(ANIRA_ENGINE_LIBTORCH) {}

protected:
    void do_init(const anira_init_info& info) override {
        torch::set_num_threads(1);
        pin_openblas_to_one_thread();
        FLAGS_caffe2_log_level = std::max(static_cast<int>(info.log_level) - 1, 0);
    }
};

/// The loaded model: the binding read off a probe module (every module loads the same file),
/// the probe the executor of shared slot 0 or, for a record without a shared slot, the spare of
/// the first session with an executor of its own; every executor loads its own module (its own
/// functions and graph executors, and its own copy of the weights).
class LibTorchLoaded final : public ExecutorLoaded {
public:
    explicit LibTorchLoaded(std::shared_ptr<LibTorchEngine> engine)
        : ExecutorLoaded(std::move(engine)) {}

    /// The inputs are bound in place (from_blob); a method returns tensors of its own, so the
    /// adapter copies every output into the chunk.
    SlotEdge slot_edge(bool is_input, uint32_t /*slot*/) const noexcept override {
        if (is_input) { return SlotEdge{}; }
        return SlotEdge{.m_class = ANIRA_EDGE_COPY,
                        .m_moved_by = ANIRA_MOVER_ANIRA,
                        .m_reason = "libtorch: the method returns tensors of its own"};
    }

    std::string provider_reason() const override {
        return "a LibTorch device needs the device-domain edges of a later pre-release (a "
               ".to(device) per call allocates), so the adapter runs the CPU path "
               "alone";
    }

protected:
    void do_load(const Model& model) override {
        require_dtypes(model, k_engine, carries);
        auto probe = std::make_unique<Instance>(model);
        const Instance& first = *probe;

        // The input side binds to the method's arguments after self: by name (the record's,
        // else the canonical) where one matches, by argument position otherwise; every
        // argument without a default value must be bound, and the bound ones must be the
        // method's leading arguments, since the call passes them in order and leaves a
        // trailing defaulted argument to its default.
        std::vector<std::string> names;
        size_t required = 0;
        for (const Argument& argument : first.arguments()) {
            names.push_back(argument.m_name);
            if (!argument.m_defaulted) { required = names.size(); }
        }
        m_input_bindings = bind_slots(model.m_inputs, names, required, k_engine, "input");
        for (size_t slot = 0; slot < m_input_bindings.size(); ++slot) {
            const Argument& argument = first.arguments()[m_input_bindings[slot].m_index];
            if (!argument.m_tensor) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  std::string(k_engine) + ": input slot " + std::to_string(slot) +
                                      " '" + model.m_inputs[slot].m_name +
                                      "' binds the method's argument '" + argument.m_name +
                                      "', which is not a tensor");
            }
            if (m_input_bindings[slot].m_index >= m_input_bindings.size()) {
                throw StatusError(ANIRA_ERROR_CONFIG,
                                  std::string(k_engine) + ": input slot " + std::to_string(slot) +
                                      " '" + model.m_inputs[slot].m_name +
                                      "' binds the method's argument '" + argument.m_name +
                                      "' (index " + std::to_string(m_input_bindings[slot].m_index) +
                                      "), beyond the " + std::to_string(m_input_bindings.size()) +
                                      " leading arguments the model config's inputs fill; "
                                      "LibTorch is called with the method's leading arguments");
            }
        }
        // The output side binds by position to the method's returns; their count is the
        // schema's where it says (a tuple, one tensor), else the first result's.
        const size_t num_outputs = first.num_returns().value_or(model.m_outputs.size());
        m_output_bindings = bind_slots(model.m_outputs,
                                       std::vector<std::string>(num_outputs),
                                       num_outputs,
                                       k_engine,
                                       "output");
        probe->bind(model, m_input_bindings, m_output_bindings);
        // The schema carries no output shapes: the creation warm-up of the probe (adopt, below)
        // checks them against the record, so a mismatch is refused at load, not at the first
        // chunk.
        set_bindings(bindings_of(m_input_bindings, m_output_bindings));
        adopt(std::move(probe));
    }

    std::unique_ptr<Executor> make_executor() override {
        auto executor = std::make_unique<Instance>(model());
        executor->bind(model(), m_input_bindings, m_output_bindings);
        return executor;
    }

private:
    std::vector<SlotBinding> m_input_bindings;
    std::vector<SlotBinding> m_output_bindings;
};

}  // namespace

std::shared_ptr<BuiltinEngine> make_libtorch_engine() {
    return std::make_shared<LibTorchEngine>();
}

std::shared_ptr<Loaded> make_libtorch_loaded(const std::shared_ptr<BuiltinEngine>& engine) {
    std::shared_ptr<LibTorchEngine> own = std::dynamic_pointer_cast<LibTorchEngine>(engine);
    if (own == nullptr) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          "libtorch: the engine object is not this adapter's");
    }
    return std::make_shared<LibTorchLoaded>(std::move(own));
}

}  // namespace anira::engine
