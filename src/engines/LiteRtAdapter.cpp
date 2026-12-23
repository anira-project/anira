/*
 * The LiteRT adapter: one environment per process, on the engine object, created at the
 * engine's init with anira's log level, one model and one compilation options object per
 * loaded model, shared by every executor, and one compiled
 * model per executor, run through the model's first signature (LiteRT synthesizes one for a
 * file without signatures, keyed by the tensor names), the slots bound to the signature's
 * inputs and outputs by name where the entry's tensors record or the canonical name matches a
 * key and by its key order (the names sorted) otherwise, checked against the signature tensors'
 * ranked types at load. Every call hands LiteRtRunCompiledModel one tensor buffer per signature
 * tensor, typed at the extents its descriptor carries (a Time extent up to the template's,
 * ANIRA_ENGINE_FLAG_DYNAMIC_TIME: CallSlot; LiteRT plans the call's shape again at every change
 * of length): one over the descriptor's memory where it is on LiteRT's boundary, kept per memory
 * and extent, else a managed host buffer (the template's at the template's extents, one at the
 * call's otherwise) filled from or read into the descriptor's memory through a lock and a
 * memcpy. A buffer of the template's dims is never handed to a shorter call's input: its layout
 * would make the call run the template's extent. An output the runtime sizes only in the run (a
 * dynamic one) is bound in place only to memory that holds the template's count, else to the
 * template's managed buffer and copied out. File-local over anira::engine::Model: nothing of
 * LiteRT enters a public header.
 */
#ifdef USE_LITERT

#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/lifecycle.h>
#include <anira/abi/status.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../capi/words.h"
#include "../scheduler/TensorRun.h"
#include "../utils/Logger.h"
#include "../utils/ModelFile.h"
#include "../utils/StatusError.h"
#include "Adapter.h"
#include "Adapters.h"
#include "litert/c/litert_any.h"
#include "litert/c/litert_common.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_environment_options.h"
#include "litert/c/litert_layout.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_opaque_options.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"

// The accelerator query is internal to LiteRT and exported by every package but the Windows
// DLL (cmake/engines/litert.cmake defines ANIRA_LITERT_ACCELERATOR_QUERY where it is).
#if defined(ANIRA_LITERT_ACCELERATOR_QUERY)
#include "litert/c/internal/litert_accelerator.h"
#endif

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

namespace anira::engine {

namespace {

constexpr const char* k_engine = anira::capi::engine_word(ANIRA_ENGINE_LITERT);

// The accelerators LiteRT can take beyond the CPU, by the hardware they support, as the
// provider names anira gives them (custom providers, ANIRA_PROVIDER_CUSTOM with the name): "gpu",
// "npu" and, in the web build, "webnn". The CPU accelerator is ANIRA_PROVIDER_CPU.
#if defined(__EMSCRIPTEN__)
constexpr size_t k_hardware_count = 3;
#else
constexpr size_t k_hardware_count = 2;
#endif
constexpr std::array<std::pair<int, const char*>, k_hardware_count> k_hardware{{
    {kLiteRtHwAcceleratorGpu, "gpu"},
    {kLiteRtHwAcceleratorNpu, "npu"},
#if defined(__EMSCRIPTEN__)
    {kLiteRtHwAcceleratorWebNn, "webnn"},
#endif
}};

// The directory of the module that holds the LiteRT runtime (the shared library, or the binary
// a static one is linked into), where a GPU package ships its accelerator libraries
// (libLiteRtWebGpuAccelerator, libLiteRtMetalAccelerator): an environment loads them from
// kLiteRtEnvOptionTagRuntimeLibraryDir, and registers no GPU without it (probe P2g, LiteRT
// 2.2.0). Empty where the module cannot be asked (the web build), so the option is left out.
const std::string& runtime_library_dir() {
    static const std::string k_dir = [] {
        std::string path;
#if defined(_WIN32)
        HMODULE module = nullptr;
        if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                   GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                               reinterpret_cast<LPCSTR>(&LiteRtCreateEnvironment),
                               &module) != 0) {
            std::array<char, MAX_PATH> name{};
            const DWORD length = GetModuleFileNameA(module, name.data(), MAX_PATH);
            if (length > 0 && length < MAX_PATH) { path.assign(name.data(), length); }
        }
#elif !defined(__EMSCRIPTEN__)
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(&LiteRtCreateEnvironment), &info) != 0 &&
            info.dli_fname != nullptr) {
            path = info.dli_fname;
        }
#endif
        const size_t slash = path.find_last_of("/\\");
        return slash == std::string::npos ? std::string() : path.substr(0, slash);
    }();
    return k_dir;
}

// The options of an environment at `severity`: the logger's minimum severity, and the runtime
// library directory where it is known.
std::vector<LiteRtEnvOption> environment_options(int64_t severity) {
    std::vector<LiteRtEnvOption> options{
        {.tag = kLiteRtEnvOptionTagMinLoggerSeverity,
         .value = {.type = kLiteRtAnyTypeInt, .int_value = severity}},
    };
    if (!runtime_library_dir().empty()) {
        options.push_back(
            {.tag = kLiteRtEnvOptionTagRuntimeLibraryDir,
             .value = {.type = kLiteRtAnyTypeString, .str_value = runtime_library_dir().c_str()}});
    }
    return options;
}

// The hardware bit of a provider name; 0 for a name the table lacks.
int hardware_of(std::string_view provider_id) noexcept {
    for (const auto& [hardware, name] : k_hardware) {
        if (provider_id == name) { return hardware; }
    }
    return 0;
}

#if defined(ANIRA_LITERT_ACCELERATOR_QUERY)
// Whether this LiteRT library can be asked which accelerators an environment registered.
constexpr bool k_accelerator_query = true;

// The hardware every accelerator registered to an environment supports, as one set.
LiteRtHwAcceleratorSet registered_hardware(LiteRtEnvironment env) noexcept {
    LiteRtHwAcceleratorSet registered = 0;
    LiteRtParamIndex count = 0;
    if (LiteRtGetNumAccelerators(env, &count) != kLiteRtStatusOk) { return registered; }
    for (LiteRtParamIndex index = 0; index < count; ++index) {
        LiteRtAccelerator accelerator = nullptr;
        LiteRtHwAcceleratorSet support = 0;
        if (LiteRtGetAccelerator(env, index, &accelerator) == kLiteRtStatusOk &&
            LiteRtGetAcceleratorHardwareSupport(accelerator, &support) == kLiteRtStatusOk) {
            registered |= support;
        }
    }
    return registered;
}
#else
constexpr bool k_accelerator_query = false;

// The CPU accelerator alone: this LiteRT library does not export its accelerator query, so no
// accelerator beyond the CPU's (which an environment registers where the package carries it;
// the Windows arm64 static package carries none and runs on LiteRT's built-in kernels) is
// known here.
LiteRtHwAcceleratorSet registered_hardware(LiteRtEnvironment /*env*/) noexcept {
    return kLiteRtHwAcceleratorCpu;
}
#endif

// What a message adds where the library cannot be asked for its accelerators.
constexpr const char* k_no_query_note =
    "; this LiteRT library does not export its accelerator query, so no accelerator beyond "
    "the CPU is known here";

// The names of a hardware set, as a message lists them ("cpu" for the CPU accelerator).
std::string hardware_names(LiteRtHwAcceleratorSet hardware) {
    std::string text;
    if ((hardware & kLiteRtHwAcceleratorCpu) != 0) { text = "cpu"; }
    for (const auto& [bit, name] : k_hardware) {
        if ((hardware & bit) == 0) { continue; }
        if (!text.empty()) { text += ", "; }
        text += name;
    }
    return text.empty() ? "none" : text;
}

// The status names of litert/c/litert_common.h, so a message reads "kLiteRtStatusErrorFileIO"
// and not a number.
const char* litert_status_name(LiteRtStatus status) {
    switch (status) {
        case kLiteRtStatusOk: return "kLiteRtStatusOk";
        case kLiteRtStatusErrorInvalidArgument: return "kLiteRtStatusErrorInvalidArgument";
        case kLiteRtStatusErrorMemoryAllocationFailure:
            return "kLiteRtStatusErrorMemoryAllocationFailure";
        case kLiteRtStatusErrorRuntimeFailure: return "kLiteRtStatusErrorRuntimeFailure";
        case kLiteRtStatusErrorMissingInputTensor: return "kLiteRtStatusErrorMissingInputTensor";
        case kLiteRtStatusErrorUnsupported: return "kLiteRtStatusErrorUnsupported";
        case kLiteRtStatusErrorNotFound: return "kLiteRtStatusErrorNotFound";
        case kLiteRtStatusErrorTimeoutExpired: return "kLiteRtStatusErrorTimeoutExpired";
        case kLiteRtStatusErrorFileIO: return "kLiteRtStatusErrorFileIO";
        case kLiteRtStatusErrorInvalidFlatbuffer: return "kLiteRtStatusErrorInvalidFlatbuffer";
        default: return "LiteRtStatus";
    }
}

// Every LiteRT C API call returns a LiteRtStatus. A failure here means a setup or runtime
// problem, so it becomes a StatusError with the failing call and the status named; the status
// is ANIRA_ERROR_ENGINE unless the caller passes another.
void litert_check(LiteRtStatus status,
                  const char* what,
                  anira_status failure = ANIRA_ERROR_ENGINE,
                  const std::string& where = "") {
    if (status != kLiteRtStatusOk) {
        const std::string text = std::string(what) + " failed with " + litert_status_name(status) +
                                 " (" + std::to_string(static_cast<int>(status)) + ")";
        throw StatusError(failure,
                          model_file::message(k_engine, where.empty() ? what : where, text));
    }
}

// The anira dtype of a LiteRT element type; 0 for one anira has no code for.
anira_dtype dtype_of(LiteRtElementType type) {
    switch (type) {
        case kLiteRtElementTypeFloat32: return ANIRA_DTYPE_F32;
        case kLiteRtElementTypeFloat64: return ANIRA_DTYPE_F64;
        case kLiteRtElementTypeFloat16: return ANIRA_DTYPE_F16;
        case kLiteRtElementTypeBFloat16: return ANIRA_DTYPE_BF16;
        case kLiteRtElementTypeInt8: return ANIRA_DTYPE_I8;
        case kLiteRtElementTypeUInt8: return ANIRA_DTYPE_U8;
        case kLiteRtElementTypeInt16: return ANIRA_DTYPE_I16;
        case kLiteRtElementTypeInt32: return ANIRA_DTYPE_I32;
        case kLiteRtElementTypeInt64: return ANIRA_DTYPE_I64;
        case kLiteRtElementTypeBool: return ANIRA_DTYPE_BOOL8;
        default: return 0;
    }
}

// The LiteRT element type of an anira dtype: every dtype anira names has one; None for any
// other, which the validator refuses before a record reaches the adapter.
LiteRtElementType litert_type_of(anira_dtype dtype) noexcept {
    switch (dtype) {
        case ANIRA_DTYPE_F32: return kLiteRtElementTypeFloat32;
        case ANIRA_DTYPE_F64: return kLiteRtElementTypeFloat64;
        case ANIRA_DTYPE_F16: return kLiteRtElementTypeFloat16;
        case ANIRA_DTYPE_BF16: return kLiteRtElementTypeBFloat16;
        case ANIRA_DTYPE_I8: return kLiteRtElementTypeInt8;
        case ANIRA_DTYPE_U8: return kLiteRtElementTypeUInt8;
        case ANIRA_DTYPE_I16: return kLiteRtElementTypeInt16;
        case ANIRA_DTYPE_I32: return kLiteRtElementTypeInt32;
        case ANIRA_DTYPE_I64: return kLiteRtElementTypeInt64;
        case ANIRA_DTYPE_BOOL8: return kLiteRtElementTypeBool;
        default: return kLiteRtElementTypeNone;
    }
}

bool carries(anira_dtype dtype) noexcept {
    return litert_type_of(dtype) != kLiteRtElementTypeNone;
}

// A ranked tensor type of the record's engine dims and dtype: what a buffer over a slot's
// memory, or a managed one, is created with (the signature's dynamic extents resolved to the
// pinned window's).
LiteRtRankedTensorType ranked_type_of(std::span<const int64_t> dims, anira_dtype dtype) {
    LiteRtRankedTensorType type{};
    type.element_type = litert_type_of(dtype);
    const size_t rank = dims.size() < LITERT_TENSOR_MAX_RANK ? dims.size() : LITERT_TENSOR_MAX_RANK;
    type.layout.rank = static_cast<unsigned int>(rank);
    type.layout.has_strides = false;
    for (size_t d = 0; d < rank; ++d) { type.layout.dimensions[d] = static_cast<int32_t>(dims[d]); }
    return type;
}

// The element count of a layout: the product of its extents; 0 for a dynamic (negative) one.
size_t elements_of(const LiteRtLayout& layout) noexcept {
    size_t elements = 1;
    for (unsigned int d = 0; d < layout.rank; ++d) {
        if (layout.dimensions[d] < 0) { return 0; }
        elements *= static_cast<size_t>(layout.dimensions[d]);
    }
    return elements;
}

// One tensor of the signature as LiteRT describes it: the key it is reached by, the ranked
// type's extents (a negative one dynamic) and its element type.
EngineTensor engine_tensor_of(LiteRtSignature signature, const char* name, bool is_input) {
    EngineTensor tensor;
    tensor.m_name = name;
    LiteRtTensor handle = nullptr;
    litert_check(is_input ? LiteRtGetSignatureInputTensor(signature, name, &handle)
                          : LiteRtGetSignatureOutputTensor(signature, name, &handle),
                 is_input ? "LiteRtGetSignatureInputTensor" : "LiteRtGetSignatureOutputTensor",
                 ANIRA_ERROR_MODEL_LOAD);
    LiteRtTensorTypeId type_id = kLiteRtRankedTensorType;
    litert_check(LiteRtGetTensorTypeId(handle, &type_id),
                 "LiteRtGetTensorTypeId",
                 ANIRA_ERROR_MODEL_LOAD);
    if (type_id != kLiteRtRankedTensorType) {
        tensor.m_type_word = "an unranked tensor";
        return tensor;
    }
    LiteRtRankedTensorType type{};
    litert_check(LiteRtGetRankedTensorType(handle, &type),
                 "LiteRtGetRankedTensorType",
                 ANIRA_ERROR_MODEL_LOAD);
    for (unsigned int d = 0; d < type.layout.rank && d < LITERT_TENSOR_MAX_RANK; ++d) {
        tensor.m_dims.push_back(type.layout.dimensions[d]);
    }
    tensor.m_dtype = dtype_of(type.element_type);
    tensor.m_type_word =
        "LiteRT element type " + std::to_string(static_cast<int>(type.element_type));
    LiteRtQuantizationTypeId quantisation = kLiteRtQuantizationNone;
    litert_check(LiteRtGetQuantizationTypeId(handle, &quantisation),
                 "LiteRtGetQuantizationTypeId",
                 ANIRA_ERROR_MODEL_LOAD);
    tensor.m_quantised = quantisation != kLiteRtQuantizationNone;
    return tensor;
}

/// The engine object: the environment every model and compiled model of every loaded model
/// is created over, made at the engine's init with anira's log level as its logger's minimum
/// severity (the logger C API is not exported from the prebuilt runtime, so the env option is
/// the only route, else LiteRT spams INFO logs on every environment creation and model
/// compilation; severity values follow litert/c/internal/litert_logging.h: verbose=0, info=1,
/// warning=2, error=3, numerically identical to anira_log_level, with ANIRA_LOG_DEBUG mapping
/// to LiteRT's verbose severity), and the accelerators its automatic registration loaded, which a
/// load's record is checked against. Every loaded model holds the object, so the environment
/// outlives every compiled model and is destroyed with the object; the core keeps one object
/// per engine (Core::builtin_engine).
class LiteRtEngine final : public BuiltinEngine {
public:
    LiteRtEngine() : BuiltinEngine(ANIRA_ENGINE_LITERT) {}
    ~LiteRtEngine() override {
        if (m_env != nullptr) { LiteRtDestroyEnvironment(m_env); }
    }
    LiteRtEngine(const LiteRtEngine&) = delete;
    LiteRtEngine& operator=(const LiteRtEngine&) = delete;
    LiteRtEngine(LiteRtEngine&&) = delete;
    LiteRtEngine& operator=(LiteRtEngine&&) = delete;

    /// The environment init created. Throws ANIRA_ERROR_INVALID_STATE before init.
    LiteRtEnvironment env() const {
        if (!initialised()) {
            throw StatusError(ANIRA_ERROR_INVALID_STATE,
                              "litert: the engine was never initialised (init runs before load)");
        }
        return m_env;
    }

protected:
    void do_init(const anira_init_info& info) override {
        const std::vector<LiteRtEnvOption> env_options =
            environment_options(static_cast<int64_t>(info.log_level));
        LiteRtEnvironment env = nullptr;
        litert_check(
            LiteRtCreateEnvironment(static_cast<int>(env_options.size()), env_options.data(), &env),
            "LiteRtCreateEnvironment");
        m_env = env;
    }

    std::vector<ProviderInfo> runtime_providers() const override { return litert_providers(); }

private:
    LiteRtEnvironment m_env = nullptr;  ///< null until init
};

/// What one load shares between its executors: the engine object (whose environment the model
/// and every compiled model are created over), the model (a file or the bytes of the record,
/// which its owner keeps alive for the loaded model's life, as LiteRT asks) and the
/// compilation options (the CPU, one thread), which the C API leaves to the caller once a
/// compiled model was created over them. Immutable after load, held by the loaded model and by
/// every executor, freed with the last of them; the object outlives them all.
struct SharedModel {
    SharedModel(std::shared_ptr<const LiteRtEngine> engine, const Model& model);
    ~SharedModel() { release(); }
    SharedModel(const SharedModel&) = delete;
    SharedModel& operator=(const SharedModel&) = delete;
    SharedModel(SharedModel&&) = delete;
    SharedModel& operator=(SharedModel&&) = delete;

    std::shared_ptr<const LiteRtEngine> m_engine;
    LiteRtEnvironment m_env = nullptr;  ///< the engine object's; not owned here
    LiteRtModel m_model = nullptr;
    LiteRtOptions m_options = nullptr;

private:
    /// Destroys the handles created so far (no-op on nulls): the destructor and a throw
    /// during construction.
    void release() noexcept;
};

SharedModel::SharedModel(std::shared_ptr<const LiteRtEngine> engine, const Model& model)
    : m_engine(std::move(engine)), m_env(m_engine->env()) {
    // Any litert_check below can throw; if it does mid-construction the destructor never
    // runs, so release the handles created so far before propagating.
    try {
        // The accelerator of the record: the CPU for ANIRA_PROVIDER_CPU, the hardware a
        // custom name spells else, and the environment must have registered one that supports
        // it (its automatic registration loads the accelerator libraries it finds), or the
        // load is refused here rather than at the compiled model.
        const int wanted = model.m_provider_id.empty() ? kLiteRtHwAcceleratorCpu
                                                       : hardware_of(model.m_provider_id);
        if (wanted != kLiteRtHwAcceleratorCpu) {
            const LiteRtHwAcceleratorSet registered = registered_hardware(m_env);
            if ((registered & wanted) == 0) {
                std::string message = "litert: no registered accelerator supports '";
                message += model.m_provider_id;
                message += "' here (the accelerators registered support: ";
                message += hardware_names(registered);
                if (!k_accelerator_query) { message += k_no_query_note; }
                message += ")";
                throw StatusError(ANIRA_ERROR_NOT_SUPPORTED, message);
            }
        }

        if (model.m_bytes != nullptr) {
            litert_check(
                LiteRtCreateModelFromBuffer(m_env, model.m_bytes, model.m_num_bytes, &m_model),
                "LiteRtCreateModelFromBuffer",
                ANIRA_ERROR_MODEL_LOAD,
                model_file::k_memory);
        } else {
            const std::string modelpath = model_file::require_readable(model.m_path, k_engine);
            litert_check(LiteRtCreateModelFromFile(m_env, modelpath.c_str(), &m_model),
                         "LiteRtCreateModelFromFile",
                         ANIRA_ERROR_MODEL_LOAD,
                         modelpath);
        }

        // CPU compilation, pinned to a single thread to match the other engines (anira gets
        // its parallelism from running several executors). The prebuilt LiteRT runtime does
        // not export the LrtCpuOptions helper symbols, so the payload it would emit is built
        // directly: an "xnnpack"-identified opaque-options blob carrying num_threads. This
        // depends only on the core exported API (LiteRtCreateOpaqueOptions /
        // AddOpaqueOptions).
        litert_check(LiteRtCreateOptions(&m_options), "LiteRtCreateOptions");
        litert_check(LiteRtSetOptionsHardwareAccelerators(m_options, wanted),
                     "LiteRtSetOptionsHardwareAccelerators");

        LiteRtOpaqueOptions cpu_opaque = nullptr;
        const char* const cpu_opts_toml = "num_threads = 1\n";  // freed by the deleter below
        const size_t cpu_opts_len = std::strlen(cpu_opts_toml) + 1;
        char* cpu_payload = static_cast<char*>(std::malloc(cpu_opts_len));
        if (cpu_payload == nullptr) {
            throw std::runtime_error(
                "[anira][LiteRT] out of memory allocating CPU options payload");
        }
        std::memcpy(cpu_payload, cpu_opts_toml, cpu_opts_len);
        // The opaque-options handle and its payload are locals until LiteRtAddOpaqueOptions
        // transfers ownership to m_options, so free them by hand on the failure branches
        // (release() only knows about the member handles).
        if (LiteRtCreateOpaqueOptions(
                "xnnpack",
                cpu_payload,
                [](void* p) { std::free(p); },
                &cpu_opaque) != kLiteRtStatusOk) {
            std::free(cpu_payload);  // the deleter never took ownership
            throw std::runtime_error("[anira][LiteRT] LiteRtCreateOpaqueOptions failed");
        }
        if (LiteRtAddOpaqueOptions(m_options, cpu_opaque) != kLiteRtStatusOk) {
            LiteRtDestroyOpaqueOptions(cpu_opaque);  // frees cpu_opaque + its payload
            throw std::runtime_error("[anira][LiteRT] LiteRtAddOpaqueOptions failed");
        }
    } catch (...) {
        release();
        throw;
    }
}

void SharedModel::release() noexcept {
    if (m_options) {
        LiteRtDestroyOptions(m_options);
        m_options = nullptr;
    }
    if (m_model) {
        LiteRtDestroyModel(m_model);
        m_model = nullptr;
    }
}

/// One compiled model over the shared environment, model and options: what one executor of
/// the adapter runs on. Compiles at construction; creates its managed buffers at bind; runs
/// every inference over the context's descriptors through them.
class Instance final : public Executor {
public:
    explicit Instance(std::shared_ptr<const SharedModel> shared);
    ~Instance() override;
    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;
    Instance(Instance&&) = delete;
    Instance& operator=(Instance&&) = delete;

    /// The first signature's tensors of either side, in the signature's index order.
    std::vector<EngineTensor> inputs() { return side_of(true); }
    std::vector<EngineTensor> outputs() { return side_of(false); }
    /// Per output slot after bind: whether the runtime sizes it only in the run (its plan at bind
    /// below the record's template).
    const std::vector<bool>& run_sized_outputs() const noexcept { return m_output_run_sized; }

    /// Creates one managed host buffer per signature tensor, in the signature's index order,
    /// typed with the record's engine dims and dtype of the slot bound to it: the warm-up's
    /// buffers and the fallback of a call whose descriptor cannot be bound in place. Keeps per
    /// slot the buffer it fills or reads and the ranked type a call's buffer over the slot's
    /// memory is created with.
    void bind(const Model& model,
              const std::vector<SlotBinding>& inputs,
              const std::vector<SlotBinding>& outputs);

    /// The FIXED warm-up of the record over the managed buffers (zeros in) at the template,
    /// then, for a record whose calls vary in length (Model::time_varies), as many calls at the
    /// smallest extents through the process path (warm_up_over_scratch): the load's check that
    /// the model runs a shorter call (a static export refuses the resize), and one call at the
    /// template again through it, so that a first call there plans nothing anew. A failing run is
    /// StatusError(ANIRA_ERROR_ENGINE) with the status named.
    void warm_up(uint32_t iterations) override;

    /// One inference over the context's descriptors, each at the extents it carries:
    /// ANIRA_ERROR_INVALID_ARGUMENT for a descriptor this adapter cannot hand the engine,
    /// ANIRA_ERROR_ENGINE for a failing call.
    anira_status process(const anira_engine_ctx& ctx) noexcept override;

private:
    std::vector<EngineTensor> side_of(bool inputs);
    /// Takes every slot's memory, plans the compiled model at the call's extents (plan_input),
    /// refuses an output descriptor shorter than what the plan makes there (a run-sized output
    /// aside), binds every descriptor in place (a tensor buffer over its memory) or, where it
    /// cannot, copies through a managed buffer (buffer_for); runs; refuses an output the run made
    /// otherwise than its descriptor. Throws StatusError.
    void run(const anira_engine_ctx& ctx);
    /// Resizes input slot `slot` of the compiled model to `memory`'s extents where its element
    /// count is not the one the model is planned at (LiteRtCompiledModelResizeInputTensor: the
    /// runtime plans the shape again); returns whether it did.
    bool plan_input(size_t slot, const CallSlot::Memory& memory);
    /// Reads the element count every output of the plan holds
    /// (LiteRtGetCompiledModelOutputTensorLayouts, the allocation updated where
    /// `update_allocation`): the most an output descriptor must hold, since the runtime writes
    /// the plan's output into the buffer it is handed whatever the buffer's size. An output the
    /// runtime sizes only in the run (a dynamic one) reads its placeholder at bind, the last
    /// run's count after a plan made again, and what the run made after the run.
    void read_output_plan(bool update_allocation);
    /// The buffer of one slot for this call, typed at the call's extents: one over the
    /// descriptor's memory where it is a packed host block of the record's dtype on LiteRT's
    /// boundary (LITERT_HOST_MEMORY_BUFFER_ALIGNMENT), kept for that memory's next call at the
    /// same extents; else a managed one (the template's at the template's count, the slot's
    /// buffer at the call's extent otherwise; an input copied into it here). A run-sized output is
    /// bound in place only where its memory holds the template's count, else to the template's
    /// managed buffer whatever the call's extent. On the CPU path and on
    /// an accelerator alike: every buffer this executor hands the compiled model, the warm-up's
    /// managed ones included, is of LiteRT's host-memory type, so the warm-up, the in-place runs
    /// and the off-boundary fallback follow one another in any order (a compiled model refuses a
    /// run over another buffer type than its first run's, probe P2g). Throws StatusError for a
    /// descriptor neither can take.
    LiteRtTensorBuffer buffer_for(const CallSlot::Memory& memory, size_t slot, bool is_input);
    /// Destroys every buffer made for calls: the kept ones over a slot's memory and the
    /// slots' extent buffers (no-op on empty entries).
    void drop_call_buffers() noexcept;
    /// Destroys every LiteRT handle this executor owns (no-op on nulls).
    void release() noexcept;

    /// A tensor buffer over one slot's memory, kept for the memory's next call: a chunk's buffer
    /// comes back every few calls, and LiteRT runs over a buffer it has seen faster than over a
    /// new one (P2, LiteRT 2.1.5 on CPU at 512 samples: 384 ns per run over kept buffers, 474 ns
    /// over the managed ones with a copy each way, 621 ns over buffers made per call). A buffer
    /// over host memory owns none, so one over memory no later call passes is never touched
    /// again; it is destroyed when its entry is reused.
    struct KeptBuffer {
        const void* m_data = nullptr;
        size_t m_elements = 0;  ///< the call's element count the buffer's type was made at
        LiteRtTensorBuffer m_buffer = nullptr;
    };
    /// Per slot: the kept buffers, the oldest replaced on a miss. More memories than entries
    /// (more chunks, shared executors over many sessions) make one buffer per call, the cost of
    /// the per-call path and still no copy.
    static constexpr size_t k_kept_buffers = 16;
    struct KeptTable {
        std::array<KeptBuffer, k_kept_buffers> m_entries{};
        size_t m_next = 0;
    };

    std::shared_ptr<const SharedModel> m_shared;  ///< the environment, the model, the options
    /// The record bind was given (the loaded model's, which outlives this executor): what the
    /// warm-up at the smallest extents runs over.
    const Model* m_record = nullptr;
    LiteRtCompiledModel m_compiled_model = nullptr;

    std::vector<LiteRtTensorBuffer> m_input_buffers;   ///< in the signature's index order
    std::vector<LiteRtTensorBuffer> m_output_buffers;  ///< likewise
    std::vector<size_t> m_buffer_of_input_slot;        ///< per input slot: its buffer's index
    std::vector<size_t> m_buffer_of_output_slot;       ///< per output slot
    std::vector<CallSlot> m_input_slots;               ///< per input slot: the call's memory
    std::vector<CallSlot> m_output_slots;              ///< per output slot
    /// Per input slot: the element count the compiled model's input is planned at (0 for an
    /// extent it has not been given); per output, in the signature's index order: the element
    /// count the plan makes there (0 for one it cannot name).
    std::vector<size_t> m_planned_input_elements;
    std::vector<size_t> m_planned_output_elements;
    std::vector<LiteRtLayout> m_output_layouts;  ///< the plan's, in the signature's index order
    /// Per output slot: whether the runtime sizes it only in the run (a dynamic output: its plan
    /// at bind said less than the record's template, a placeholder, and a plan made again keeps
    /// the last run's dims), so no plan bounds it before a run; and whether this call's output
    /// is compared with the run's own count after it (its descriptor carries other than the
    /// plan said, or it is run-sized and its count stale).
    std::vector<bool> m_output_run_sized;
    std::vector<bool> m_output_checked_after_run;
    /// Whether an input was planned again since the outputs' counts were last read (a read that
    /// threw, or a later slot's refusal, leaves it set for the next call); and since a run's own
    /// counts were last read after it (a run-sized output's count before a run is the last
    /// run's until then: a call refused before its run leaves it set too; the warm-up's runs at
    /// the template clear it).
    bool m_output_plan_stale = false;
    bool m_run_sized_stale = false;
    std::array<int, LITERT_TENSOR_MAX_RANK> m_resize_dims{};  ///< a resize's extents
    std::vector<CallSlot::Memory> m_input_memory;             ///< per input slot: this call's
    std::vector<KeptTable> m_kept_inputs;                     ///< per input slot
    std::vector<KeptTable> m_kept_outputs;                    ///< per output slot
    /// Per slot: a managed buffer at the extent of the slot's last off-boundary call at another
    /// extent than the template's, kept until a call at another one replaces it.
    struct ExtentBuffer {
        size_t m_elements = 0;
        LiteRtTensorBuffer m_buffer = nullptr;
    };
    std::vector<ExtentBuffer> m_input_extent_buffers;
    std::vector<ExtentBuffer> m_output_extent_buffers;
    /// Per output slot: this call's memory, and the managed buffer it is copied out of after
    /// the run (null where the result lands in the memory itself).
    std::vector<CallSlot::Memory> m_output_memory;
    std::vector<LiteRtTensorBuffer> m_output_copied_from;
    /// The buffers of one call, in the signature's index order (a kept one over the slot's
    /// memory, or a managed one).
    std::vector<LiteRtTensorBuffer> m_call_inputs;
    std::vector<LiteRtTensorBuffer> m_call_outputs;
};

Instance::Instance(std::shared_ptr<const SharedModel> shared) : m_shared(std::move(shared)) {
    litert_check(LiteRtCreateCompiledModel(m_shared->m_env,
                                           m_shared->m_model,
                                           m_shared->m_options,
                                           &m_compiled_model),
                 "LiteRtCreateCompiledModel");
}

Instance::~Instance() {
    release();
}

void Instance::drop_call_buffers() noexcept {
    for (std::vector<KeptTable>* tables : {&m_kept_inputs, &m_kept_outputs}) {
        for (KeptTable& table : *tables) {
            for (KeptBuffer& kept : table.m_entries) {
                if (kept.m_buffer) { LiteRtDestroyTensorBuffer(kept.m_buffer); }
                kept = KeptBuffer{};
            }
            table.m_next = 0;
        }
    }
    for (std::vector<ExtentBuffer>* buffers : {&m_input_extent_buffers, &m_output_extent_buffers}) {
        for (ExtentBuffer& buffer : *buffers) {
            if (buffer.m_buffer) { LiteRtDestroyTensorBuffer(buffer.m_buffer); }
            buffer = ExtentBuffer{};
        }
    }
}

void Instance::release() noexcept {
    drop_call_buffers();
    for (auto& buffer : m_input_buffers) {
        if (buffer) { LiteRtDestroyTensorBuffer(buffer); }
    }
    m_input_buffers.clear();
    for (auto& buffer : m_output_buffers) {
        if (buffer) { LiteRtDestroyTensorBuffer(buffer); }
    }
    m_output_buffers.clear();
    if (m_compiled_model) {
        LiteRtDestroyCompiledModel(m_compiled_model);
        m_compiled_model = nullptr;
    }
}

std::vector<EngineTensor> Instance::side_of(bool inputs) {
    LiteRtSignature signature = nullptr;
    litert_check(LiteRtGetModelSignature(m_shared->m_model, 0, &signature),
                 "LiteRtGetModelSignature",
                 ANIRA_ERROR_MODEL_LOAD);
    LiteRtParamIndex count = 0;
    litert_check(inputs ? LiteRtGetNumSignatureInputs(signature, &count)
                        : LiteRtGetNumSignatureOutputs(signature, &count),
                 inputs ? "LiteRtGetNumSignatureInputs" : "LiteRtGetNumSignatureOutputs",
                 ANIRA_ERROR_MODEL_LOAD);
    std::vector<EngineTensor> tensors;
    tensors.reserve(count);
    for (LiteRtParamIndex i = 0; i < count; ++i) {
        const char* name = nullptr;
        litert_check(inputs ? LiteRtGetSignatureInputName(signature, i, &name)
                            : LiteRtGetSignatureOutputName(signature, i, &name),
                     inputs ? "LiteRtGetSignatureInputName" : "LiteRtGetSignatureOutputName",
                     ANIRA_ERROR_MODEL_LOAD);
        tensors.push_back(engine_tensor_of(signature, name, inputs));
    }
    return tensors;
}

void Instance::bind(const Model& model,
                    const std::vector<SlotBinding>& inputs,
                    const std::vector<SlotBinding>& outputs) {
    for (auto& buffer : m_input_buffers) {
        if (buffer) { LiteRtDestroyTensorBuffer(buffer); }
    }
    for (auto& buffer : m_output_buffers) {
        if (buffer) { LiteRtDestroyTensorBuffer(buffer); }
    }
    // One buffer per signature tensor, at the tensor's index: the exactly-once rule of the
    // binding made every index some slot's.
    m_input_buffers.assign(inputs.size(), nullptr);
    m_output_buffers.assign(outputs.size(), nullptr);
    m_record = &model;
    m_buffer_of_input_slot.clear();
    m_buffer_of_output_slot.clear();
    m_input_slots.clear();
    m_output_slots.clear();
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
        const TensorInfo& tensor = model.m_inputs[slot];
        const LiteRtRankedTensorType type = ranked_type_of(tensor.m_dims, tensor.m_dtype);
        litert_check(LiteRtCreateManagedTensorBuffer(
                         m_shared->m_env,
                         kLiteRtTensorBufferTypeHostMemory,
                         &type,
                         tensor.template_elements() * tensor_run::dtype_size(tensor.m_dtype),
                         &m_input_buffers[inputs[slot].m_index]),
                     "LiteRtCreateManagedTensorBuffer (input)");
        m_buffer_of_input_slot.push_back(inputs[slot].m_index);
        m_input_slots.emplace_back(tensor, k_engine, "input", slot);
    }
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
        const TensorInfo& tensor = model.m_outputs[slot];
        const LiteRtRankedTensorType type = ranked_type_of(tensor.m_dims, tensor.m_dtype);
        litert_check(LiteRtCreateManagedTensorBuffer(
                         m_shared->m_env,
                         kLiteRtTensorBufferTypeHostMemory,
                         &type,
                         tensor.template_elements() * tensor_run::dtype_size(tensor.m_dtype),
                         &m_output_buffers[outputs[slot].m_index]),
                     "LiteRtCreateManagedTensorBuffer (output)");
        m_buffer_of_output_slot.push_back(outputs[slot].m_index);
        m_output_slots.emplace_back(tensor, k_engine, "output", slot);
    }
    m_call_inputs.assign(m_input_buffers.size(), nullptr);
    m_call_outputs.assign(m_output_buffers.size(), nullptr);
    drop_call_buffers();
    m_kept_inputs.assign(inputs.size(), KeptTable{});
    m_kept_outputs.assign(outputs.size(), KeptTable{});
    m_input_extent_buffers.assign(inputs.size(), ExtentBuffer{});
    m_output_extent_buffers.assign(outputs.size(), ExtentBuffer{});
    m_output_memory.assign(outputs.size(), CallSlot::Memory{});
    m_output_copied_from.assign(outputs.size(), nullptr);
    m_input_memory.assign(inputs.size(), CallSlot::Memory{});
    // The plan at the template: every input at the template's extents (resized where the
    // compiled model is at others, a dynamic export's at none), then what the outputs hold,
    // which must be the record's (else the runtime would write past the template's buffers).
    m_planned_input_elements.assign(inputs.size(), 0);
    for (size_t slot = 0; slot < inputs.size(); ++slot) {
        LiteRtLayout layout{};
        litert_check(LiteRtGetCompiledModelInputTensorLayout(m_compiled_model,
                                                             /*signature_index=*/0,
                                                             inputs[slot].m_index,
                                                             &layout),
                     "LiteRtGetCompiledModelInputTensorLayout",
                     ANIRA_ERROR_MODEL_LOAD);
        m_planned_input_elements[slot] = elements_of(layout);
        const TensorInfo& tensor = model.m_inputs[slot];
        plan_input(slot,
                   CallSlot::Memory{.m_data = nullptr,
                                    .m_elements = tensor.template_elements(),
                                    .m_dims = tensor.m_dims});
    }
    m_output_layouts.assign(outputs.size(), LiteRtLayout{});
    m_planned_output_elements.assign(outputs.size(), 0);
    m_output_run_sized.assign(outputs.size(), false);
    m_output_checked_after_run.assign(outputs.size(), false);
    read_output_plan(/*update_allocation=*/true);
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
        const size_t planned = m_planned_output_elements[outputs[slot].m_index];
        const size_t expected = model.m_outputs[slot].template_elements();
        m_output_run_sized[slot] = planned < expected;
        if (planned <= expected) { continue; }
        throw StatusError(ANIRA_ERROR_CONFIG,
                          std::string(k_engine) + ": output slot " + std::to_string(slot) + " '" +
                              model.m_outputs[slot].m_name + "': the model makes " +
                              std::to_string(planned) +
                              " elements there at the template's inputs, more than the record's " +
                              std::to_string(expected));
    }
}

bool Instance::plan_input(size_t slot, const CallSlot::Memory& memory) {
    if (memory.m_elements == m_planned_input_elements[slot]) { return false; }
    const size_t rank = std::min(memory.m_dims.size(), m_resize_dims.size());
    for (size_t d = 0; d < rank; ++d) { m_resize_dims[d] = static_cast<int>(memory.m_dims[d]); }
    m_planned_input_elements[slot] = 0;
    m_output_plan_stale = true;
    m_run_sized_stale = true;
    litert_check(LiteRtCompiledModelResizeInputTensor(m_compiled_model,
                                                      /*signature_index=*/0,
                                                      m_buffer_of_input_slot[slot],
                                                      m_resize_dims.data(),
                                                      rank),
                 "LiteRtCompiledModelResizeInputTensor");
    m_planned_input_elements[slot] = memory.m_elements;
    return true;
}

void Instance::read_output_plan(bool update_allocation) {
    litert_check(LiteRtGetCompiledModelOutputTensorLayouts(m_compiled_model,
                                                           /*signature_index=*/0,
                                                           m_output_layouts.size(),
                                                           m_output_layouts.data(),
                                                           update_allocation),
                 "LiteRtGetCompiledModelOutputTensorLayouts");
    for (size_t index = 0; index < m_output_layouts.size(); ++index) {
        m_planned_output_elements[index] = elements_of(m_output_layouts[index]);
    }
    m_output_plan_stale = false;
}

LiteRtTensorBuffer Instance::buffer_for(const CallSlot::Memory& memory,
                                        size_t slot,
                                        bool is_input) {
    const CallSlot& call_slot = is_input ? m_input_slots[slot] : m_output_slots[slot];
    const anira_dtype dtype = call_slot.record().m_dtype;
    const size_t bytes = memory.m_elements * tensor_run::dtype_size(dtype);
    // A run-sized output may come out at any count up to the template's, so it is bound only to
    // memory that holds the template's, else to the template's managed buffer.
    const bool run_sized = !is_input && m_output_run_sized[slot];
    const bool holds_template = memory.m_elements >= call_slot.record().template_elements();
    if (!is_input) { m_output_copied_from[slot] = nullptr; }
    // In place: a tensor buffer over the descriptor's memory, the caller's (no deallocator),
    // typed at the call's extents, where it starts on LiteRT's boundary, as a chunk's buffer
    // always does; the one kept for the memory at those extents, or a new one in the table's
    // oldest entry.
    if (aligned_to(memory.m_data, LITERT_HOST_MEMORY_BUFFER_ALIGNMENT) &&
        (!run_sized || holds_template)) {
        KeptTable& table = is_input ? m_kept_inputs[slot] : m_kept_outputs[slot];
        for (const KeptBuffer& kept : table.m_entries) {
            if (kept.m_data == memory.m_data && kept.m_elements == memory.m_elements) {
                return kept.m_buffer;
            }
        }
        LiteRtTensorBuffer made = nullptr;
        const LiteRtRankedTensorType type = ranked_type_of(memory.m_dims, dtype);
        litert_check(
            LiteRtCreateTensorBufferFromHostMemory(&type, memory.m_data, bytes, nullptr, &made),
            "LiteRtCreateTensorBufferFromHostMemory");
        KeptBuffer& entry = table.m_entries[table.m_next];
        table.m_next = (table.m_next + 1) % k_kept_buffers;
        if (entry.m_buffer) { LiteRtDestroyTensorBuffer(entry.m_buffer); }
        entry =
            KeptBuffer{.m_data = memory.m_data, .m_elements = memory.m_elements, .m_buffer = made};
        return made;
    }
    // Else through a managed buffer of the call's extents: the template's at the template's
    // count (and for a run-sized output at every count), the slot's own at another (made at the
    // first call at that extent); an input copied in now, an output after the run.
    LiteRtTensorBuffer managed = is_input ? m_input_buffers[m_buffer_of_input_slot[slot]]
                                          : m_output_buffers[m_buffer_of_output_slot[slot]];
    if (!run_sized && memory.m_elements != call_slot.record().template_elements()) {
        ExtentBuffer& own = is_input ? m_input_extent_buffers[slot] : m_output_extent_buffers[slot];
        if (own.m_elements != memory.m_elements) {
            if (own.m_buffer) { LiteRtDestroyTensorBuffer(own.m_buffer); }
            own = ExtentBuffer{};
            const LiteRtRankedTensorType type = ranked_type_of(memory.m_dims, dtype);
            litert_check(LiteRtCreateManagedTensorBuffer(m_shared->m_env,
                                                         kLiteRtTensorBufferTypeHostMemory,
                                                         &type,
                                                         bytes,
                                                         &own.m_buffer),
                         "LiteRtCreateManagedTensorBuffer (the call's extent)");
            own.m_elements = memory.m_elements;
        }
        managed = own.m_buffer;
    }
    if (is_input) {
        void* host = nullptr;
        litert_check(LiteRtLockTensorBuffer(managed, &host, kLiteRtTensorBufferLockModeWrite),
                     "LiteRtLockTensorBuffer (input)");
        std::memcpy(host, memory.m_data, bytes);
        litert_check(LiteRtUnlockTensorBuffer(managed), "LiteRtUnlockTensorBuffer (input)");
        count_copy_in();
    } else {
        m_output_copied_from[slot] = managed;
    }
    return managed;
}

void Instance::warm_up(uint32_t iterations) {
    if (iterations == 0) { return; }
    for (size_t slot = 0; slot < m_buffer_of_input_slot.size(); ++slot) {
        void* host = nullptr;
        LiteRtTensorBuffer buffer = m_input_buffers[m_buffer_of_input_slot[slot]];
        litert_check(LiteRtLockTensorBuffer(buffer, &host, kLiteRtTensorBufferLockModeWrite),
                     "LiteRtLockTensorBuffer (warm-up)");
        const TensorInfo& record = m_input_slots[slot].record();
        std::memset(host, 0, record.template_elements() * tensor_run::dtype_size(record.m_dtype));
        litert_check(LiteRtUnlockTensorBuffer(buffer), "LiteRtUnlockTensorBuffer (warm-up)");
    }
    for (uint32_t i = 0; i < iterations; ++i) {
        litert_check(LiteRtRunCompiledModel(m_compiled_model,
                                            /*signature_index=*/0,
                                            m_input_buffers.size(),
                                            m_input_buffers.data(),
                                            m_output_buffers.size(),
                                            m_output_buffers.data()),
                     "LiteRtRunCompiledModel (warm-up)");
    }
    // The counts the template's runs made, the current plan's: nothing stale for a first call.
    read_output_plan(/*update_allocation=*/false);
    m_run_sized_stale = false;
    // A record whose calls vary in length: the smallest extents too, through the process path,
    // so that a model that cannot run them fails at load and not at its first short call;
    // nothing kept over the warm-up's scratch outlives it.
    if (m_record == nullptr || !m_record->time_varies()) { return; }
    const auto call = [this](const anira_engine_ctx& ctx, bool /*first*/) { run(ctx); };
    warm_up_over_scratch(*m_record, 0, iterations, call);
    // Then one call at the template again, so that a first call there plans nothing anew.
    warm_up_over_scratch(*m_record, 1, 0, call);
    drop_call_buffers();
}

void Instance::run(const anira_engine_ctx& ctx) {
    if (ctx.inputs == nullptr || ctx.outputs == nullptr ||
        ctx.num_inputs != m_buffer_of_input_slot.size() ||
        ctx.num_outputs != m_buffer_of_output_slot.size()) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          std::string(k_engine) + ": the context carries " +
                              std::to_string(ctx.num_inputs) + " inputs and " +
                              std::to_string(ctx.num_outputs) + " outputs for a model of " +
                              std::to_string(m_buffer_of_input_slot.size()) + " and " +
                              std::to_string(m_buffer_of_output_slot.size()));
    }
    // Every slot's memory first (a refusal leaves the plan as it was), then the plan at the
    // call's input extents, made again where one changed; every output descriptor must hold what
    // the plan makes there (the runtime writes it into the buffer it is handed, past the end of
    // a shorter one), unless the runtime sizes the output only in the run.
    for (size_t slot = 0; slot < m_buffer_of_input_slot.size(); ++slot) {
        m_input_memory[slot] = m_input_slots[slot].memory_of(ctx.inputs[slot]);
    }
    for (size_t slot = 0; slot < m_buffer_of_output_slot.size(); ++slot) {
        m_output_memory[slot] = m_output_slots[slot].memory_of(ctx.outputs[slot]);
    }
    // A run-sized output's count before the run is the last run's: after a plan made again (in
    // this call or in one refused before its run) it says nothing of this call, so the run's own
    // count is compared after it.
    for (size_t slot = 0; slot < m_buffer_of_input_slot.size(); ++slot) {
        plan_input(slot, m_input_memory[slot]);
    }
    if (m_output_plan_stale) { read_output_plan(/*update_allocation=*/true); }
    bool check_after_run = false;
    for (size_t slot = 0; slot < m_buffer_of_output_slot.size(); ++slot) {
        const size_t made = m_planned_output_elements[m_buffer_of_output_slot[slot]];
        m_output_checked_after_run[slot] = m_output_memory[slot].m_elements != made ||
                                           (m_output_run_sized[slot] && m_run_sized_stale);
        check_after_run = check_after_run || m_output_checked_after_run[slot];
        if (m_output_run_sized[slot] || m_output_memory[slot].m_elements >= made) { continue; }
        throw StatusError(ANIRA_ERROR_ENGINE,
                          std::string(k_engine) + ": output slot " + std::to_string(slot) +
                              ": the model makes " + std::to_string(made) +
                              " elements there at this call's input extents, more than its "
                              "descriptor's " +
                              std::to_string(m_output_memory[slot].m_elements));
    }
    for (size_t slot = 0; slot < m_buffer_of_input_slot.size(); ++slot) {
        m_call_inputs[m_buffer_of_input_slot[slot]] = buffer_for(m_input_memory[slot], slot, true);
    }
    for (size_t slot = 0; slot < m_buffer_of_output_slot.size(); ++slot) {
        m_call_outputs[m_buffer_of_output_slot[slot]] =
            buffer_for(m_output_memory[slot], slot, false);
    }

    litert_check(LiteRtRunCompiledModel(m_compiled_model,
                                        /*signature_index=*/0,
                                        m_call_inputs.size(),
                                        m_call_inputs.data(),
                                        m_call_outputs.size(),
                                        m_call_outputs.data()),
                 "LiteRtRunCompiledModel");

    // An output whose descriptor carries other than the plan said before the run: a shorter
    // output (its descriptor's tail never written) or one the run sized only now.
    if (check_after_run) {
        read_output_plan(/*update_allocation=*/false);
        m_run_sized_stale = false;
        for (size_t slot = 0; slot < m_buffer_of_output_slot.size(); ++slot) {
            if (!m_output_checked_after_run[slot]) { continue; }
            const size_t made = m_planned_output_elements[m_buffer_of_output_slot[slot]];
            if (m_output_memory[slot].m_elements == made) { continue; }
            throw StatusError(ANIRA_ERROR_ENGINE,
                              std::string(k_engine) + ": output slot " + std::to_string(slot) +
                                  ": the model made " + std::to_string(made) +
                                  " elements there in this call, its descriptor carries " +
                                  std::to_string(m_output_memory[slot].m_elements));
        }
    }

    // Out of a managed buffer, where the slot's memory could not be bound.
    for (size_t slot = 0; slot < m_buffer_of_output_slot.size(); ++slot) {
        LiteRtTensorBuffer buffer = m_output_copied_from[slot];
        if (buffer == nullptr) { continue; }
        const CallSlot::Memory& memory = m_output_memory[slot];
        void* host = nullptr;
        litert_check(LiteRtLockTensorBuffer(buffer, &host, kLiteRtTensorBufferLockModeRead),
                     "LiteRtLockTensorBuffer (output)");
        std::memcpy(
            memory.m_data,
            host,
            memory.m_elements * tensor_run::dtype_size(m_output_slots[slot].record().m_dtype));
        litert_check(LiteRtUnlockTensorBuffer(buffer), "LiteRtUnlockTensorBuffer (output)");
        count_copy_out();
    }
}

anira_status Instance::process(const anira_engine_ctx& ctx) noexcept {
    try {
        run(ctx);
        m_failures.succeeded();
        return ANIRA_OK;
    } catch (const StatusError& e) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_litert, "%s", e.what());
        }
        return e.status();
    } catch (const std::exception& e) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_litert, "%s", e.what());
        }
        return ANIRA_ERROR_ENGINE;
    } catch (...) {
        if (m_failures.first_failure()) {
            ANIRA_LOG_RT_ERROR(log_group::k_engine_litert,
                               "litert threw a non-std exception out of LiteRtRunCompiledModel");
        }
        return ANIRA_ERROR_ENGINE;
    }
}

/// The binding of one side over the probe's signature tensors, in the KEY order of the
/// signature for the positional rule: a slot without a name match takes the tensor at its
/// position among the names sorted, as TensorFlow Lite's signature runner lists them, so that
/// one file binds the same on both engines; the indices come back in the signature's index
/// order, what the buffers and LiteRtRunCompiledModel take.
std::vector<SlotBinding> bind_side_in_key_order(const std::vector<TensorInfo>& slots,
                                                const std::vector<EngineTensor>& tensors,
                                                const char* side) {
    std::vector<size_t> order(tensors.size());
    for (size_t i = 0; i < order.size(); ++i) { order[i] = i; }
    std::ranges::sort(order, [&tensors](size_t a, size_t b) {
        return tensors[a].m_name < tensors[b].m_name;
    });
    std::vector<EngineTensor> keyed;
    keyed.reserve(tensors.size());
    for (const size_t index : order) { keyed.push_back(tensors[index]); }
    std::vector<SlotBinding> bindings =
        bind_side(slots, keyed, keyed.size(), ExtentRule::Exact, k_engine, side);
    for (SlotBinding& binding : bindings) { binding.m_index = order[binding.m_index]; }
    return bindings;
}

/// The loaded model: the engine object's environment, the model and the options every
/// executor shares
/// (SharedModel, loaded once), the binding rule over a probe's signature, checked against the
/// signature tensors' ranked types (a dynamic extent of the file matches anything, a static
/// one must be the record's); the probe is the executor of shared slot 0 or, for a record
/// without a shared slot, the spare of the first session with an executor of its own.
class LiteRtLoaded final : public ExecutorLoaded {
public:
    explicit LiteRtLoaded(std::shared_ptr<LiteRtEngine> engine)
        : ExecutorLoaded(engine), m_engine(std::move(engine)) {}

    /// Every slot is bound in place, on the CPU path and on an accelerator alike (a tensor
    /// buffer over the slot's memory, kept per memory: Instance::buffer_for): zero-copy on the
    /// CPU, on a GPU or an NPU the accelerator's own upload of an input and readback of an output
    /// (the provider rule of the slot's direction, provider_edge). The exception: an output the
    /// runtime sizes only in the run whose Time axis varies is copied by the adapter too (a call
    /// below the template's count lands in the template's managed buffer): COPY with the
    /// adapter's bit, beside the provider's move under the worse class off the host path.
    SlotEdge slot_edge(bool is_input, uint32_t slot) const noexcept override {
        SlotEdge edge = provider_edge(is_input);
        if (is_input || slot >= m_output_in_place.size() || m_output_in_place[slot]) {
            return edge;
        }
        edge.m_class = std::max(edge.m_class, ANIRA_EDGE_COPY);
        edge.m_moved_by |= ANIRA_MOVER_ANIRA;
        edge.m_reason = m_run_sized_reason.c_str();
        return edge;
    }

    /// LiteRT's boundary for a buffer over host memory, which every chunk's buffer meets.
    size_t buffer_alignment() const noexcept override {
        return LITERT_HOST_MEMORY_BUFFER_ALIGNMENT;
    }

    /// The CPU path (the CPU accelerator), or an accelerator by its hardware's name
    /// (ANIRA_PROVIDER_CUSTOM with the name); whether the environment registers one is load's
    /// question. No other provider of the enum names a LiteRT accelerator.
    bool serves(anira_provider provider, std::string_view provider_id) const noexcept override {
        if (provider == ANIRA_PROVIDER_CPU) { return provider_id.empty(); }
        return provider == ANIRA_PROVIDER_CUSTOM && hardware_of(provider_id) != 0;
    }

    std::string provider_reason() const override {
        std::string names;
        for (const auto& [hardware, name] : k_hardware) {
            if (!names.empty()) { names += ", "; }
            names += "'";
            names += name;
            names += "'";
        }
        std::string reason =
            "LiteRT takes an accelerator by the hardware's name as a custom provider (";
        reason += names;
        reason += "); no provider of the enum names one";
        if (!k_accelerator_query) { reason += k_no_query_note; }
        return reason;
    }

protected:
    void do_load(const Model& model) override {
        require_dtypes(model, k_engine, carries);
        require_no_data_dependent(model, k_engine);
        require_bounded(model, k_engine);
        m_shared = std::make_shared<const SharedModel>(m_engine, model);
        auto probe = std::make_unique<Instance>(m_shared);
        const std::vector<EngineTensor> inputs = probe->inputs();
        const std::vector<EngineTensor> outputs = probe->outputs();
        m_input_bindings = bind_side_in_key_order(model.m_inputs, inputs, "input");
        m_output_bindings = bind_side_in_key_order(model.m_outputs, outputs, "output");
        probe->bind(model, m_input_bindings, m_output_bindings);
        m_output_in_place.assign(model.m_outputs.size(), true);
        for (size_t slot = 0; slot < model.m_outputs.size(); ++slot) {
            m_output_in_place[slot] =
                !(probe->run_sized_outputs()[slot] && model.m_outputs[slot].time_varies());
        }
        // The copy's reason, and off the host path the provider's beside it (its readback).
        m_run_sized_reason =
            "litert: the runtime sizes the output in the run, so a call below the template's "
            "count lands in the template's managed buffer";
        const SlotEdge device = provider_edge(false);
        if (device.m_reason != nullptr) {
            m_run_sized_reason += "; ";
            m_run_sized_reason += device.m_reason;
        }
        set_bindings(bindings_of(m_input_bindings, m_output_bindings));
        adopt(std::move(probe));
    }

    std::unique_ptr<Executor> make_executor() override {
        auto executor = std::make_unique<Instance>(m_shared);
        executor->bind(model(), m_input_bindings, m_output_bindings);
        return executor;
    }

private:
    std::shared_ptr<LiteRtEngine> m_engine;       ///< the core's, held for the model's life
    std::shared_ptr<const SharedModel> m_shared;  ///< freed with the last executor over it
    std::vector<SlotBinding> m_input_bindings;
    std::vector<SlotBinding> m_output_bindings;
    std::vector<bool> m_output_in_place;  ///< per output slot: bound in place at every call
    std::string m_run_sized_reason;       ///< the COPY row's reason of a run-sized output
};

}  // namespace

std::shared_ptr<BuiltinEngine> make_litert_engine() {
    return std::make_shared<LiteRtEngine>();
}

std::shared_ptr<Loaded> make_litert_loaded(const std::shared_ptr<BuiltinEngine>& engine) {
    std::shared_ptr<LiteRtEngine> own = std::dynamic_pointer_cast<LiteRtEngine>(engine);
    if (own == nullptr) {
        throw StatusError(ANIRA_ERROR_INVALID_ARGUMENT,
                          "litert: the engine object is not this adapter's");
    }
    return std::make_shared<LiteRtLoaded>(std::move(own));
}

std::vector<ProviderInfo> litert_providers() {
    std::vector<ProviderInfo> providers;
    // A library that cannot be asked lists no accelerator: an environment is not worth creating.
    if (!k_accelerator_query) { return providers; }
    // A fresh environment registers the accelerators it can load (its automatic registration).
    // An accelerator it cannot load is this query's answer, not a warning: the environment's
    // logger keeps errors alone, whatever anira's level. The engine object's environment, made
    // at init with anira's level, is not touched, so the query runs beside an init on another
    // thread, and a load that asks for an accelerator says why it failed.
    const std::vector<LiteRtEnvOption> env_options =
        environment_options(static_cast<int64_t>(ANIRA_LOG_ERROR));
    LiteRtEnvironment env = nullptr;
    if (LiteRtCreateEnvironment(static_cast<int>(env_options.size()), env_options.data(), &env) !=
            kLiteRtStatusOk ||
        env == nullptr) {
        ANIRA_LOG_WARNING(anira::log_group::k_engine_litert,
                          "litert: no environment could be created to ask for the accelerators; "
                          "the capabilities list the CPU path alone");
        return providers;
    }
    const LiteRtHwAcceleratorSet registered = registered_hardware(env);
    LiteRtDestroyEnvironment(env);
    for (const auto& [hardware, name] : k_hardware) {
        if ((registered & hardware) == 0) { continue; }
        ProviderInfo info;
        info.m_provider = ANIRA_PROVIDER_CUSTOM;
        info.m_provider_id = name;
        providers.push_back(std::move(info));
    }
    return providers;
}

}  // namespace anira::engine

#endif  // USE_LITERT
