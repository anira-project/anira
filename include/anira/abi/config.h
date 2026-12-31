/*
 * anira/abi/config.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_CONFIG_H
#define ANIRA_ABI_CONFIG_H

/**
 * @file config.h
 * @brief The configuration handles: tensor specs, model, context, contract and job options, their scalar setters, the device descriptors and the extension slots.
 *
 * Every entry is [main-thread] and may allocate; a rejected value is ANIRA_FAILED(status), with
 * anira_error::message filled where the entry takes one, and the handle is left as it was. The
 * handle layouts never enter the ABI. Extensions (section 1b) arrive through a set_ext /
 * set_ext_json pair on every handle, one slot per kind, a second set of the same kind replacing
 * the first: a known kind at a registered version is deep-copied during the call, a known kind
 * at an unregistered version is ANIRA_ERROR_EXTENSION_VERSION, an unknown kind is stored and
 * fails prepare by name (ANIRA_ERROR_EXTENSION_UNKNOWN). Strings in are UTF-8, NUL-terminated
 * and copied; strings, spec pointers and extension records out are owned by the handle and
 * valid until it is destroyed or mutated (a config's next add_input or add_output moves its
 * specs). The read-back entries at the end answer what the setters and the loaders stored.
 */

#include <stddef.h>
#include <stdint.h>
#include <anira/abi/export.h>
#include <anira/abi/status.h>
#include <anira/abi/enums.h>
#include <anira/abi/log.h>
#include <anira/abi/tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief The first member of every extension payload: the payload's size, the revision of the
 * kind's layout and the kind, a stable string id that doubles as the JSON key (anira's
 * bare kinds such as "entry"; third-party kinds carry a reverse-URI prefix).
 */
typedef struct anira_ext_header {
    uint32_t struct_size;  /**< sizeof the payload struct of the caller's header. */
    uint32_t version;  /**< Revision of this kind's layout; 1 for every kind anira ships at 3.0. */
    const char* kind;  /**< The kind, NUL-terminated; e.g. "entry". */
} anira_ext_header;

/**
 * @brief Extension "entry", version 1, on a model entry: the entry point a program is run
 * through (v2's model_function; absent means "forward"). Consumed by the LibTorch and
 * ExecuTorch adapters.
 */
typedef struct anira_ext_entry {
    anira_ext_header header;  /**< {sizeof(anira_ext_entry), 1, "entry"}. */
    const char* name;  /**< The entry point's name; copied by the set call. */
} anira_ext_entry;
/**
 * @brief An anira_ext_entry with its header filled and no name yet.
 */
#define ANIRA_EXT_ENTRY_INIT ANIRA_INIT(anira_ext_entry, {sizeof(anira_ext_entry), 1, "entry"}, NULL)

/**
 * @brief One set of anira_ext_provider_options: a backend (an engine on a provider, the
 * two-axis id as anira_backend_id spells it) and the options its runtime takes for the
 * provider, as string pairs in the runtime's own vocabulary (ONNX Runtime's execution
 * provider option keys: device_id for CUDA, backend_path for QNN, ...), kept in key
 * order (two sets with the same pairs are one set, whatever their order). Tier 2,
 * struct_size first, read within it; copied by the set call, which refuses a malformed
 * set with ANIRA_ERROR_INVALID_ARGUMENT naming it: a struct_size below the fixed head or
 * unlike the first record's (an array has one stride), an engine or a provider value
 * this header does not name, a pair against the pair rule of anira_engine and
 * anira_provider (an id beside a value other than CUSTOM, CUSTOM without an id, an empty
 * id), no provider (ANIRA_PROVIDER_NONE) or the CPU path (ANIRA_PROVIDER_CPU, which
 * takes no options), or a count of options without both arrays or with a NULL entry.
 * Nothing is dropped or ignored on the quiet.
 */
typedef struct anira_provider_option_set {
    uint32_t struct_size;  /**< sizeof(anira_provider_option_set) of the caller's header. */
    /**
     * anira_engine of the backend; ANIRA_ENGINE_CUSTOM with an engine_id for a custom engine,
     * which receives the set in its load record (anira_engine_load_info.option_keys) when its
     * descriptor lists "context:provider_options".
     */
    uint32_t engine;
    /**
     * anira_provider of the backend; ANIRA_PROVIDER_CUSTOM with a provider_id for a custom one;
     * never ANIRA_PROVIDER_NONE, which names no provider, nor ANIRA_PROVIDER_CPU, the CPU path,
     * which takes no options: a set for either is refused.
     */
    uint32_t provider;
    uint32_t num_options;  /**< The number of key/value pairs. */
    /**
     * The id of a custom engine (engine ANIRA_ENGINE_CUSTOM), copied; NULL for a built-in
     * engine.
     */
    const char* engine_id;
    /**
     * A custom provider's name in the engine's vocabulary (provider ANIRA_PROVIDER_CUSTOM),
     * copied; NULL for a provider the enum names.
     */
    const char* provider_id;
    const char* const* keys;  /**< num_options option names, NUL-terminated, copied. */
    const char* const* values;  /**< num_options option values, NUL-terminated, copied. */
} anira_provider_option_set;
/**
 * @brief No backend and no options.
 */
#define ANIRA_PROVIDER_OPTION_SET_INIT ANIRA_INIT(anira_provider_option_set, sizeof(anira_provider_option_set), ANIRA_ENGINE_NONE, ANIRA_PROVIDER_NONE, 0u, NULL, NULL, NULL, NULL)

/**
 * @brief Extension "provider_options", version 1, on the context config: the options an
 * engine's runtime takes for a provider, one set per backend
 * (anira_provider_option_set). Each set is checked against the backend it names. Its
 * engine must consume the kind: the ONNX Runtime adapter, which reads the set of the
 * plan's backend at load into the execution provider's options (CUDA's own entry and the
 * generic one alike), or a custom engine whose descriptor lists
 * "context:provider_options", which receives the set in its load record; a set for
 * another engine is ANIRA_ERROR_EXTENSION_UNCONSUMED naming the backend, at
 * anira_context_create for a built-in engine (no adapter of the build reads the kind for
 * it) and at anira_handler_create for a custom engine of the pipeline. Its provider must
 * be one the engine serves here, the context's capabilities for a built-in engine and
 * the descriptor's list for a custom one, else ANIRA_ERROR_NOT_SUPPORTED at
 * anira_handler_create, so a misspelled provider word is refused and never silently
 * ignored. A set for a custom engine no pipeline of the handler adds, or for a backend
 * no plan runs on, is not an error. The options are part of the loaded model where its
 * engine reads them: two contexts with different options for one backend load twice. A
 * device block of the context (anira_cuda_desc.device and its siblings) and a provider
 * option that selects a device ("device_id" for CUDA) name the same device: anira does
 * not reconcile the two in this pre-release. JSON: {"version": 1, "sets": [{"engine":
 * "onnxruntime", "provider": "cuda", "options": {"device_id": "0"}}]}: the pair as its
 * two keys, as a model entry spells them (a built-in engine's word or a custom engine's
 * id; the enum's spelling or a custom provider's name, never "cpu", the CPU path, which
 * takes no options), every option value a string.
 */
typedef struct anira_ext_provider_options {
    anira_ext_header header;  /**< {sizeof(anira_ext_provider_options), 1, "provider_options"}. */
    /**
     * num_sets records at the stride of the first record's struct_size (an array has one), each
     * read within it; copied. NULL with a count of 0 for none.
     */
    const anira_provider_option_set* sets;
    uint32_t num_sets;  /**< The number of sets. */
    uint32_t reserved;  /**< 0. */
} anira_ext_provider_options;
/**
 * @brief An anira_ext_provider_options with its header filled and no set yet.
 */
#define ANIRA_EXT_PROVIDER_OPTIONS_INIT ANIRA_INIT(anira_ext_provider_options, {sizeof(anira_ext_provider_options), 1, "provider_options"}, NULL, 0u, 0u)

/**
 * @brief Scalar enumeration of the extension kinds this build understands, without a context:
 * NULL out returns the count, a short buffer is filled as far as it goes and returns
 * ANIRA_INCOMPLETE.
 * @param count In: the capacity of out; out: the number of registered kinds.
 * @param out Receives the kind names (static storage), or NULL to ask for the count only.
 * @return ANIRA_OK, ANIRA_INCOMPLETE, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL count.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_registered_ext_kinds(uint32_t* count,
                                                             const char** out) ANIRA_NOEXCEPT;

/**
 * @brief The CUDA device block of a context config. Nothing to hand over: the primary context
 * is process-wide, so a pointer, stream or event on it is anira's as much as the user's.
 */
typedef struct anira_cuda_desc {
    uint32_t struct_size;  /**< sizeof(anira_cuda_desc) of the caller's header. */
    uint32_t ownership;  /**< anira_ownership. */
    int32_t device;  /**< CUDA device ordinal. */
    uint32_t reserved;  /**< Zero. */
    uint64_t pinned_pool_limit;  /**< Cap on cudaHostAlloc staging in bytes; 0 = planner-sized. */
} anira_cuda_desc;
/**
 * @brief OWNED, device 0, planner-sized staging.
 */
#define ANIRA_CUDA_DESC_INIT ANIRA_INIT(anira_cuda_desc, sizeof(anira_cuda_desc), ANIRA_OWNERSHIP_OWNED, 0, 0u, 0u)

/**
 * @brief The OpenGL block of a context config; GL is always borrowed. CALLER_THREAD: anira
 * touches GL only inside allocate_* and submit, on the calling thread where the user's
 * context is current. SHARED_CONTEXT (additive): a second context of the same share
 * group that anira's worker makes current.
 */
typedef struct anira_gl_desc {
    uint32_t struct_size;  /**< sizeof(anira_gl_desc) of the caller's header. */
    uint32_t threads;  /**< anira_gl_threads. */
    void* display;  /**< EGLDisplay (or the GLX equivalent). */
    void* context;  /**< EGLContext (or the GLX equivalent). */
    void* gbm;  /**< gbm_device*: lets allocate_* back GL storage with a dma-buf; NULL otherwise. */
} anira_gl_desc;
/**
 * @brief CALLER_THREAD, no handles.
 */
#define ANIRA_GL_DESC_INIT ANIRA_INIT(anira_gl_desc, sizeof(anira_gl_desc), ANIRA_GL_CALLER_THREAD, NULL, NULL, NULL)

/**
 * @brief The Vulkan block of a context config; thread-agnostic, anira serializes its own
 * submissions on the queue.
 */
typedef struct anira_vulkan_desc {
    uint32_t struct_size;  /**< sizeof(anira_vulkan_desc) of the caller's header. */
    uint32_t ownership;  /**< anira_ownership. */
    uint32_t queue_family;  /**< Queue family index. */
    uint32_t queue_index;  /**< Queue index within the family. */
    void* instance;  /**< VkInstance. */
    void* physical;  /**< VkPhysicalDevice. */
    void* device;  /**< VkDevice. */
    /**
     * Index of the physical device anira picks when it owns the device (ANIRA_OWNERSHIP_OWNED);
     * the JSON key vulkan.device. A tail slot appended at ABI 0.2: a shorter record of an older
     * caller reads as 0.
     */
    int32_t device_index;
    /**
     * Zero. Keeps the record free of tail padding on 64-bit targets: a setter copies within
     * struct_size, so padding a caller never wrote could not become a slot later.
     */
    uint32_t reserved;
} anira_vulkan_desc;
/**
 * @brief OWNED, queue family 0, queue index 0, no handles, device index 0.
 */
#define ANIRA_VULKAN_DESC_INIT ANIRA_INIT(anira_vulkan_desc, sizeof(anira_vulkan_desc), ANIRA_OWNERSHIP_OWNED, 0u, 0u, NULL, NULL, NULL, 0, 0u)

/**
 * @brief The Metal block of a context config.
 */
typedef struct anira_metal_desc {
    uint32_t struct_size;  /**< sizeof(anira_metal_desc) of the caller's header. */
    uint32_t reserved;  /**< Zero. */
    void* device;  /**< id<MTLDevice>; NULL = the default device. */
} anira_metal_desc;
/**
 * @brief The default device.
 */
#define ANIRA_METAL_DESC_INIT ANIRA_INIT(anira_metal_desc, sizeof(anira_metal_desc), 0u, NULL)

/**
 * @brief The Direct3D 12 block of a context config.
 */
typedef struct anira_d3d12_desc {
    uint32_t struct_size;  /**< sizeof(anira_d3d12_desc) of the caller's header. */
    uint32_t ownership;  /**< anira_ownership. */
    void* device;  /**< ID3D12Device*. */
} anira_d3d12_desc;
/**
 * @brief OWNED, no device handle.
 */
#define ANIRA_D3D12_DESC_INIT ANIRA_INIT(anira_d3d12_desc, sizeof(anira_d3d12_desc), ANIRA_OWNERSHIP_OWNED, NULL)

/**
 * @brief The WebGPU block of a context config (native Dawn); someone must pump ProcessEvents /
 * WaitAny, which exec selects.
 */
typedef struct anira_webgpu_desc {
    uint32_t struct_size;  /**< sizeof(anira_webgpu_desc) of the caller's header. */
    uint32_t ownership;  /**< anira_ownership. */
    uint32_t exec;  /**< anira_exec_policy. */
    uint32_t reserved;  /**< Zero. */
    void* instance;  /**< WGPUInstance. */
    void* device;  /**< WGPUDevice. */
    void* queue;  /**< WGPUQueue. */
} anira_webgpu_desc;
/**
 * @brief OWNED, WORKER, no handles.
 */
#define ANIRA_WEBGPU_DESC_INIT ANIRA_INIT(anira_webgpu_desc, sizeof(anira_webgpu_desc), ANIRA_OWNERSHIP_OWNED, ANIRA_EXEC_WORKER, 0u, NULL, NULL, NULL)

/**
 * @brief Creates a tensor spec: no axes yet, window 0/0/0, time ratio (0, 0) = derive, latency
 * 0.
 * @param name The canonical name: your name for this tensor, UTF-8, copied. Every other part of
 *        the configuration refers to the tensor by it (the per-entry name and layout
 *        records, the anchor, error messages). It reaches the engine too, for a slot the
 *        entry's tensors record does not name: a built-in engine whose side has names
 *        binds the slot by it (anira_plan_slot.binding), and a custom engine's load record
 *        carries it (anira_engine_load_info.input_names, output_names). Unique across the
 *        inputs and outputs of one model config.
 * @param dtype The model's true dtype (section 1).
 * @param role STREAMED, BUFFER, STATIC or STATE (both halves of a declared state pair carry
 *        STATE).
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL or empty name, an unknown role,
 *         a dtype of 0, or a NULL out. A dtype anira does not name is refused where the spec is
 *         used (ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_create(const char* name,
                                                           anira_dtype dtype,
                                                           anira_role role,
                                                           anira_tensor_spec** out,
                                                           anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Sets one axis; axis index order is model memory order (NCHW vs NHWC is just axis
 * order). Which axis and role a marker may stand on is checked when the model is
 * validated (anira_handler_create, anira_handler_prepare), ANIRA_ERROR_CONFIG naming the
 * tensor.
 * @param spec The spec.
 * @param i Axis index in model memory order; i < ANIRA_MAX_RANK; ndim becomes max(i + 1).
 * @param tag The axis' meaning.
 * @param extent Extent > 0; ANIRA_DYNAMIC (set by the job) on the Time axis of a Streamed or
 *        Buffer spec; ANIRA_DATA_DEPENDENT (decided by the model) on one axis of a
 *        Buffer output.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for i >= ANIRA_MAX_RANK, an unknown tag, or
 *         an extent that is neither positive nor ANIRA_DYNAMIC nor ANIRA_DATA_DEPENDENT.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_axis(anira_tensor_spec* spec,
                                                             uint32_t i,
                                                             anira_axis_tag tag,
                                                             int64_t extent) ANIRA_NOEXCEPT;

/**
 * @brief The window of a Streamed or Buffer spec: the Time extents one inference accepts, in
 * elements along the Time axis; the fixed case is window_min == window_max, and a window
 * quantum (anira_tensor_spec_set_window_quantum) narrows it to its multiples. Beyond
 * window_max the role decides: a Streamed job is cut into windows advancing by the hop,
 * a Buffer job (one inference, never cut) is refused at submit. A Buffer's overlap is 0
 * (one object has no previous window): any other is ANIRA_ERROR_CONFIG, naming the
 * tensor. Optional: a Streamed spec, or a Buffer spec with a Time axis, without a window
 * (this setter never called, or called with (0, 0)) has one derived at validation, the
 * fixed window of its Time extent, or, on a dynamic Time axis, the flexible window [1,
 * ANIRA_UNBOUNDED], which for a Streamed spec follows the anchor hops like any flexible
 * window; the overlap is 0 then. A flexible window on the dynamic Time axis of a
 * Streamed spec (a flexible window on a fixed Time extent is ANIRA_ERROR_CONFIG, naming
 * the tensor) is a promise that the model runs any legal length per call (no host block
 * pins one): every plan's engine sets ANIRA_ENGINE_FLAG_DYNAMIC_TIME, else
 * anira_handler_prepare drops or refuses the plan; a model of one length declares a
 * fixed window. Every inference of the tensor runs a legal window: the anchor hops a
 * Hard session's calls run are the joint grid of the time ratios and the window quanta
 * within every window, and each call runs the largest legal windows its elements allow
 * (they accumulate until the window at the smallest anchor hop, a small host block
 * waiting for the next, and every window is then the largest legal one at or below what
 * has accumulated, up to the largest a call can hold, so a large block runs as several
 * inferences, each at its own Time extent, the overlap retained). A declared window
 * always wins. A Static or State spec, a Buffer spec without a Time axis and a
 * data-dependent Time axis (ANIRA_DATA_DEPENDENT) have no window: a declared one is
 * ANIRA_ERROR_CONFIG, naming the tensor. The derivation never writes into the spec:
 * anira_tensor_spec_window reads (0, 0, 0), anira_model_config_to_json writes no window
 * back, and the window in use is the plan report's (anira_plan_slot.window,
 * window_derived). An overlap without a window is not derived: ANIRA_ERROR_CONFIG,
 * naming the tensor. Defaults 0, 0, 0. Cross-field legality (overlap < window_min,
 * window_max >= window_min) is checked at prepare.
 * @param spec The spec.
 * @param window_min The model's smallest legal Time extent, in elements; 0 with a window_max of
 *        0: no window.
 * @param window_max The largest, or ANIRA_UNBOUNDED.
 * @param overlap Overlap of consecutive windows: the elements kept from the previous window.
 *        The advance per inference, the hop, is window_used - overlap. An output's
 *        window is aligned like an input's: the model writes the whole window, its
 *        newest hop at the tail, and the default post_process pushes that hop; the head
 *        answers older positions and is not pushed (an overlap-add is the model's or a
 *        processor's own).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative value other than
 *         ANIRA_UNBOUNDED as window_max.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_window(anira_tensor_spec* spec,
                                                               int64_t window_min,
                                                               int64_t window_max,
                                                               int64_t overlap) ANIRA_NOEXCEPT;

/**
 * @brief The window quantum of a Streamed or Buffer spec (the model file's "window_quantum"):
 * the legal windows, the Time extents one inference accepts, are the multiples of the
 * quantum inside [window_min, window_max], the window declared or derived
 * (anira_tensor_spec_set_window); the two ends need not be multiples (a quantum of 128
 * over [100, 1000] admits 128, 256, ..., 896). What a model needs of its length is
 * divisibility (a U-Net's multiples of 128), so the grid starts at 0, not at window_min.
 * Checked when the model is validated (anira_handler_create, anira_handler_prepare),
 * ANIRA_ERROR_CONFIG naming the tensor: a window with no multiple of the quantum inside
 * it, and a quantum above 1 on a spec without a window (Static, State, a Buffer without
 * a Time axis, a data-dependent Time axis). Under an Async contract a job whose extent
 * is off the grid is refused or padded by the job's pad option
 * (anira_job_options_set_pad). Under a Hard contract the quantum is part of the anchor
 * hops of a Streamed tensor (the hops its window, the hop plus the overlap, is a
 * multiple at), so every inference runs a legal window; quanta and time ratios that
 * leave no anchor hop are ANIRA_ERROR_CONFIG naming the tensor. A second call replaces
 * the quantum.
 * @param spec The spec.
 * @param quantum The quantum in elements along the Time axis, >= 0; 0 (the default) declares
 *        none, and 1 means the same.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a negative quantum.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_window_quantum(anira_tensor_spec* spec,
                                                                       int64_t quantum) ANIRA_NOEXCEPT;

/**
 * @brief The tensor's Time advance relative to the anchor tensor
 * (anira_model_config_set_anchor), on a Streamed spec or a Buffer spec with a Time axis:
 * a Buffer output's Time extent follows the anchor's by it. A flexible window follows
 * the anchor hop, the anchor elements one inference consumes, one for every tensor of an
 * inference: the tensor's hop is the anchor hop times this ratio, so every legal anchor
 * hop is a multiple of den (the ratio reduced), and no host block pins one; a ratio of 0
 * is ANIRA_ERROR_CONFIG at prepare. A Static or State spec, a Buffer spec without a Time
 * axis and an output with an ANIRA_DATA_DEPENDENT axis have no time ratio, and neither
 * has any tensor of a model without an anchor: ANIRA_ERROR_CONFIG, naming the tensor.
 * @param spec The spec.
 * @param num This tensor advances num elements ...
 * @param den ... per den anchor elements; (0, 0) = derive (default): a fixed window's ratio
 *        from its hop, a flexible window's 1/1.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative value or den == 0 with num
 *         != 0.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_time_ratio(anira_tensor_spec* spec,
                                                                   int64_t num,
                                                                   int64_t den) ANIRA_NOEXCEPT;

/**
 * @brief Outputs only: the model's internal delay along the Time axis, which the reported
 * latency adds.
 * @param spec The spec.
 * @param latency Model-internal delay along Time, in elements; default 0.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a negative latency.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_latency(anira_tensor_spec* spec,
                                                                int64_t latency) ANIRA_NOEXCEPT;

/**
 * @brief Declared state passing: pairs a state input with the state output it is fed from on
 * the next inference. Both halves carry ANIRA_ROLE_STATE; the pairing is stated once, on
 * the input (JSON: "state_source" on the input spec). anira holds the pair in the
 * handler, two buffers on the port of the state input in the spec's shape and dtype
 * (zeroed at create and at prepare), and copies nothing: as the first step of every
 * inference, ahead of the processor's before_inference, the model's state input is bound
 * to the read buffer (the last state) and the state output to the write buffer, and as
 * the last step, behind the processor's after_inference, the two flip; under a plan
 * whose engine sets ANIRA_ENGINE_FLAG_STATE_ALIAS both halves are bound to the read
 * buffer and nothing flips. A failed inference (an engine failure, a non-OK processor)
 * does not flip, so the state keeps its last good value. anira_handler_reset
 * re-initialises the state at the first inference of the new stream; the state survives
 * a plan switch inside one variant, and a switch to another variant re-initialises it
 * unless the contract keeps it (anira_contract_hard_set_variant_state;
 * ANIRA_VARIANT_STATE_FRESH is the default). A model with a pair runs as
 * ANIRA_MODEL_STATEFUL whatever its state says. Validation (ANIRA_ERROR_CONFIG naming
 * the tensor, at create and at prepare): every state input names exactly one state
 * output and every state output is named by exactly one state input; the two halves have
 * equal dtype and shape; a state spec has no Time axis, window, time ratio or latency,
 * and neither a ring dtype nor the anchor may name it. Its buffers take the spec's
 * dtype, as every model tensor does: a custom engine binds what its load accepts, and a
 * built-in engine refuses at load (ANIRA_ERROR_NOT_SUPPORTED) what its runtime cannot
 * carry. ANIRA_ERROR_NOT_SUPPORTED: a state tensor with a transposed layout. A second
 * call replaces the name.
 * @param spec The spec of a state INPUT (role ANIRA_ROLE_STATE).
 * @param output_canonical The canonical name of the state output this input is fed from, UTF-8,
 *        copied; resolved when the model is validated (anira_handler_create,
 *        anira_handler_prepare), like the anchor's name.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec, a NULL or empty name, or a
 *         spec whose role is not ANIRA_ROLE_STATE.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_state_source(anira_tensor_spec* spec,
                                                                     const char* output_canonical) ANIRA_NOEXCEPT;

/**
 * @brief Sets an extension on the spec (section 1b); one slot per kind, a second set replaces
 * the first.
 * @param spec The spec.
 * @param ext The payload; deep-copied through the registry row.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header;
 *         ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered version.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_ext(anira_tensor_spec* spec,
                                                            const anira_ext_header* ext,
                                                            anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin of set_ext: a known kind is parsed through its registry row, an unknown
 * kind keeps the text.
 * @param spec The spec.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text, optionally with a "version" member (default
 *        1).
 * @param len Length of utf8 in bytes.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL kind or text; ANIRA_ERROR_JSON for
 *         malformed text; ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered
 *         version.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_set_ext_json(anira_tensor_spec* spec,
                                                                 const char* kind,
                                                                 const char* utf8,
                                                                 size_t len,
                                                                 anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Destroys a spec; NULL-safe. A spec added to a model config was copied and may be
 * destroyed right after.
 * @param spec The spec, or NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API void ANIRA_CALL anira_tensor_spec_destroy(anira_tensor_spec* spec) ANIRA_NOEXCEPT;

/**
 * @brief Creates a Hard (real-time) contract with the host blocks; the fixed-block host earns
 * the tight latency. The defaults: MEASURED budget, UNTIL_STABLE warmup, BYPASS on miss,
 * driver_ratio ANIRA_DRIVER_RATIO_AUTO, driver_wait ANIRA_WAIT_BLOCKING
 * (ANIRA_WAIT_SPIN_BACKOFF on WebAssembly), auto execution (ANIRA_EXECUTION_AUTO), no
 * edge-cost limit (ANIRA_EDGE_UNKNOWN). The blocks are both 0 (the host blocks left
 * unset, completed by hard_set_host_blocks or refused at prepare: 0, 0, 0 is legal here)
 * or both finite and > 0 with host_block_min <= host_block_max (anira_handler_prepare
 * refuses a host_block_max above 2^48 anchor elements, ANIRA_ERROR_CONFIG);
 * host_block_min < host_block_max allows the blocks between them on the range's quantum
 * (anira_contract_hard_set_host_block_quantum: its multiples; without one, every whole
 * anchor element, or every multiple of host_block_min where that is below one anchor
 * element, so a host that may pass blocks below its announced minimum announces a
 * smaller one). A block need not be whole: a fractional block (for a model with no
 * stream at the host rate, e.g. a control-rate decoder at samplesPerBlock / 2048.0) is
 * taken as the rational the latency calculation recovers from it (1e-6 relative,
 * denominator at most 2^20), and the host moves an element of a stream only once a whole
 * one has accumulated: after its k-th call it has pushed and popped floor(k * b)
 * elements of a stream whose block is b, so one call carries floor(b) or ceil(b) of them
 * (0 or 1 for 0.25, the 1 on every fourth call); under a range of fractional blocks,
 * floor(b_1 + ... + b_k) of the blocks so far, the same rule for a varying block, and
 * such a range declares its quantum (anira_contract_hard_set_host_block_quantum: audio
 * blocks of 1 to 512 samples over 2048 are the range 1/2048 to 512/2048 with the quantum
 * 1/2048).
 * @param host_block_min Smallest block the host callback delivers, in Time-axis elements of the
 *        anchor tensor; may be fractional (0.25: one element every fourth
 *        callback).
 * @param host_block_max Largest; host_block_min == host_block_max is the fixed-block host. May
 *        be fractional like host_block_min.
 * @param host_rate Anchor elements per second the host runs at (48000 for audio).
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a block that is NaN, infinite or
 *         negative, one block 0 and the other not, host_block_min > host_block_max, a negative
 *         host_rate, or a NULL out; the message names the value.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_create_hard(double host_block_min,
                                                             double host_block_max,
                                                             double host_rate,
                                                             anira_contract** out,
                                                             anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Creates an Async contract: no deadline (the offline posture), FINISH on late, parallel
 * and max_tickets auto (0), no window_max (ANIRA_UNBOUNDED), no host_block_max (0), no
 * edge-cost limit (ANIRA_EDGE_UNKNOWN).
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_create_async(anira_contract** out,
                                                              anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Patches the host blocks, e.g. of a contract loaded from a file (section 8), under the
 * rules of anira_contract_create_hard; a refusal leaves the host blocks as they were. A
 * stored host_block_quantum stays: its multiples between the new ends are the new
 * range's blocks (anira_contract_hard_set_host_block_quantum).
 * @param contract A Hard contract.
 * @param host_block_min See anira_contract_create_hard; may be fractional.
 * @param host_block_max See anira_contract_create_hard; may be fractional.
 * @param host_rate See anira_contract_create_hard.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a block that is NaN, infinite or
 *         negative, one block 0 and the other not, host_block_min > host_block_max, or a
 *         negative host_rate.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_host_blocks(anira_contract* contract,
                                                                      double host_block_min,
                                                                      double host_block_max,
                                                                      double host_rate) ANIRA_NOEXCEPT;

/**
 * @brief The quantum of the host block range: a range's blocks are its two ends as they are and
 * every multiple of host_block_quantum between them (the rule of a tensor's window
 * quantum), and the worker latency and inference-slot count, the inline load and its
 * verdict (anira_rt_verdict), hybrid execution's delay and verdict and
 * ANIRA_EXECUTION_AUTO's time rule count exactly those blocks. The ends need not be
 * multiples: a quantum of 64 over the range 32 to 64 gives the blocks 32 and 64 (40
 * gives 32, 40 and 64), and a quantum at or above host_block_max, of any finite size,
 * its two ends alone. For a range of fractional blocks, whose blocks no grid of whole
 * samples finds: audio blocks of 1 to 512 samples on a control-rate anchor at 1/2048 of
 * the audio rate are the range 1/2048 to 512/2048 with the quantum 1/2048 (a range from
 * 64 samples has the smallest block 1/32, and 65/2048 occurs). The host moves a stream's
 * elements by the accumulation rule, floor(b_1 + ... + b_k) by its k-th call, whatever
 * block each call carries (anira_contract_create_hard). With a quantum or without, the
 * latency covers every sequence of the range's blocks, those of a burst host included,
 * which calls the blocks of one device period back to back (issue #228; under inline
 * execution the adaptation alone). 0, the default, declares none: the quantum is then
 * one anchor element, or host_block_min where that is smaller (the blocks of a range
 * from 1/2048 are its multiples), counted from host_block_min on every figure; a range
 * whose host_block_min is below one anchor element logs one Warning at
 * anira_handler_prepare naming that step and this field. Known limit: a host whose
 * blocks are finer than such a minimum (a 64-sample host's range from 1/32 of a
 * control-rate frame, where 65/2048 occurs) is under-counted, which anira cannot detect:
 * it declares its quantum. A fixed contract (host_block_min == host_block_max), and two
 * ends a relative 1e-6 apart, have one block whatever the quantum. Read at prepare,
 * which refuses blocks and a quantum, declared or the default, that share no common
 * denominator of at most 2^31 per hop with the anchor's hop, a block or quantum too
 * small to represent (below about 1e-6 of a hop), and a range whose largest block is too
 * large to count on that grid (ANIRA_ERROR_CONFIG). The contract file's
 * "host_block_quantum".
 * @param contract A Hard contract.
 * @param host_block_quantum The quantum of the host block range, in Time-axis elements of the
 *        anchor tensor, finite and > 0; 0 (the default) declares none.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a quantum that is NaN, infinite
 *         or negative; a refusal leaves the quantum as it was.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_host_block_quantum(anira_contract* contract,
                                                                             double host_block_quantum) ANIRA_NOEXCEPT;

/**
 * @brief The per-inference budget of a Hard contract (v2's max_inference_time when EXPLICIT):
 * the inference time the session's latency and entries are sized for (beside an idle
 * inference thread's worst pickup, once per call, where the inference threads run the
 * inferences). The warm-up pass also measures the inference time; a measured budget is
 * the maximum of its last four inferences; under an explicit budget the timings are only
 * reported. A MEASURED budget makes the latency depend on the machine; an explicit one
 * gives a reproducible latency.
 * @param contract A Hard contract.
 * @param kind MEASURED (default) is what the warm-up pass measures at prepare; EXPLICIT reads
 *        explicit_ms.
 * @param explicit_ms Per-inference budget in milliseconds, read for EXPLICIT only.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for an unknown kind or, with EXPLICIT, explicit_ms <= 0.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_budget(anira_contract* contract,
                                                                 anira_budget_kind kind,
                                                                 double explicit_ms) ANIRA_NOEXCEPT;

/**
 * @brief The warm-up pass of a Hard contract at prepare (anira_warmup_mode; v2's warm_up when
 * FIXED, which ran per instance at load, now per plan through the session). The warm-up
 * pass also measures the inference time; a measured budget is the maximum of its last
 * four inferences; under an explicit budget the timings are only reported.
 * @param contract A Hard contract.
 * @param mode UNTIL_STABLE (default), FIXED, or NONE. A MEASURED budget needs a pass of at
 *        least one inference: NONE and FIXED 0 are ANIRA_ERROR_CONFIG at prepare.
 * @param iterations Iterations for FIXED only.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for an unknown mode.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_warmup(anira_contract* contract,
                                                                 anira_warmup_mode mode,
                                                                 uint32_t iterations) ANIRA_NOEXCEPT;

/**
 * @brief What the handler delivers when an inference misses its deadline.
 * @param contract A Hard contract.
 * @param policy BYPASS (default; requires shape-compatible I/O along the anchored Time axis),
 *        HOLD_LAST, ZEROS or CALLBACK (needs anira_contract_hard_set_miss_fn, in either
 *        order; checked at prepare).
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for an unknown policy.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_on_miss(anira_contract* contract,
                                                                  anira_miss_policy policy) ANIRA_NOEXCEPT;

/**
 * @brief The backup function of ANIRA_MISS_CALLBACK: fills a whole missed block, every slot at
 * once and whatever the slots' dtypes. Called once per missed block on the thread that
 * called the Hard entry: the driver thread, or the thread inside a _wait twin. From in
 * here a control entry of the handler is refused (anira_handler_prepare,
 * anira_handler_add_variant, anira_handler_remove_variant: ANIRA_ERROR_INVALID_STATE;
 * anira_handler_destroy does nothing). Under a tensor entry the tensors are the caller's
 * own (a single-tensor form on a side with several slots passes the handler's array, the
 * caller's descriptor in its slot and empty tensors beside it, which name no memory: no
 * pointer of an earlier call stays in a slot). Return ANIRA_OK when the outputs are
 * filled; any other status makes anira zero-fill every requested Streamed output. Either
 * way the block counts as missed: the entry returns ANIRA_MISSED with a delivered count
 * of 0 for every Streamed slot, and the stream stays time-aligned. It also fills every
 * hop the scheduler drops because no inference slot was free (anira_handler_rt_error
 * then reports ANIRA_ERROR_CAPACITY): once per dropped hop, at the drop, on the driver
 * thread inside the Hard entry whose call dropped it. For a hop, inputs carry the
 * dropped hop of every Streamed input slot ([channels, hop] of the slot's ring dtype,
 * packed, without ANIRA_TENSOR_PLANAR, the handler's memory, valid for the call) and an
 * empty tensor for every other slot; outputs carry a [channels, hop] tensor of the ring
 * dtype for every Streamed output slot, the handler's memory, which anira places at the
 * hop's stream position behind the inferences submitted before it, and an empty tensor
 * for every other slot (a hop carries no Static slot). A status other than ANIRA_OK
 * places zeros. The entry's own return and counts are not touched by a hop. The function
 * has the last word on every output of the block, the Static ones of a _multi form
 * included: anira fills them with the stored value before the call and does not touch
 * them afterwards. What the function writes there reaches the caller's memory only,
 * never the handler's store: anira_handler_get_static_output keeps returning what the
 * model produced. The function must not call a Hard entry, anira_handler_reset or
 * anira_handler_prepare of the same handler, and it is real-time code: no allocation, no
 * lock, no system call. Under clang a function converted to this type must itself be
 * declared ANIRA_NONBLOCKING.
 * @param handler The handler whose block was missed.
 * @param inputs One tensor per input slot, in slot order and covering every slot (a slot is the
 *        tensor's position in the model config's input list): the arrays of the running
 *        call, the caller's own under a _multi form. A slot the call did not carry, and
 *        the position of a State tensor always, is an empty tensor (shape[1] == 0, its
 *        memory arm not to be read); a pop passes empty inputs. The block of a process
 *        form is already pushed and still intact in host memory, in place too.
 * @param num_inputs The number of tensors of the model config's input list.
 * @param outputs One tensor per output slot (the tensor's position in the model config's output
 *        list); shape[1] of a Streamed slot is the request, and the memory is the
 *        function's to fill. A slot whose tensor is empty (an extent of 0) was not
 *        requested. A non-empty Static element of a _multi form is the whole tensor in
 *        the spec's shape and already holds the stored value (the latest the model
 *        produced): leave it, or overwrite it. The descriptors are const: write through
 *        anira_tensor_data, anira_tensor_plane or the handle, by the tensor's strides.
 * @param num_outputs The number of tensors of the model config's output list.
 * @param user_data The user_data of anira_contract_hard_set_miss_fn.
 * @par Thread contract
 * [driver-thread] ANIRA_NONBLOCKING
 */
typedef anira_status (ANIRA_CALL* anira_miss_fn)(anira_handler* handler,
                                                 const anira_tensor* inputs,
                                                 uint32_t num_inputs,
                                                 const anira_tensor* outputs,
                                                 uint32_t num_outputs,
                                                 void* user_data) ANIRA_NONBLOCKING;

/**
 * @brief The backup function of ANIRA_MISS_CALLBACK. The pair is copied with the contract at
 * anira_handler_prepare and must outlive the prepared handler; it is read only under the
 * CALLBACK policy, in whichever order the two setters ran. A contract file can say
 * "on_miss": "callback" but cannot carry a function: set the pair on the parsed contract
 * before prepare.
 * @param contract A Hard contract.
 * @param fn The backup function, or NULL to clear the pair.
 * @param user_data Handed to fn as it is; never read by anira.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_miss_fn(anira_contract* contract,
                                                                  anira_miss_fn fn,
                                                                  void* user_data) ANIRA_NOEXCEPT;

/**
 * @brief The share of each host block's period the driver thread may spend on inference,
 * running it or waiting for it: under worker execution the ordinary Hard entries that
 * request a Streamed output (anira_handler_process, anira_handler_pop_data and their
 * multi forms) wait for their block (over a range whose calls collect what they submit,
 * for the inferences in flight too) up to that share of the call's own block (one that
 * does not carry the anchored slot, a pop of an input-driven model among them: the block
 * the last call that carried it moved, at most host_block_max), and the latency is sized
 * for that wait; a call that requests no Streamed output never waits in an ordinary
 * entry. Under inline execution (anira_contract_hard_set_execution) nothing waits: a
 * plan's verdict is ANIRA_RT_COMFORTABLE while the share of a block's period its
 * inferences take stays below the ratio (anira_rt_verdict), and ANIRA_EXECUTION_AUTO
 * chooses inline only while every plan's share does. Under hybrid execution a call whose
 * block is not deliverable after its own share waits for the chunks the inference
 * threads took (over a range whose calls collect what they submit, also once its block
 * is) up to that share of its own block, and the latency is sized with it as a worker's
 * wait (at 0 it never waits, and a batch is collected a call later or more).
 * ANIRA_DRIVER_RATIO_AUTO (the default) resolves when the handler is prepared: 0, no
 * wait, under worker execution, 0.5 under inline and hybrid execution; an explicit value
 * from 0 to 1 applies to either as it is; anira_handler_get_driver_ratio answers the
 * resolved value. Replaces 3.0.0-alpha's wait_ratio; the 2.x blocking_ratio.
 * @param contract A Hard contract.
 * @param ratio ANIRA_DRIVER_RATIO_AUTO (the default), or a share from 0 to 1; the 2.x
 *        blocking_ratio one-to-one.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, or a ratio that is neither
 *         ANIRA_DRIVER_RATIO_AUTO nor from 0 to 1 (NaN included).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_driver_ratio(anira_contract* contract,
                                                                       double ratio) ANIRA_NOEXCEPT;

/**
 * @brief How the driver thread waits for a result: the ordinary Hard entries under a
 * driver_ratio above 0, the _wait twins, the non-real-time mode of the 2.x class, the
 * warm-up pass of a prepare and of anira_handler_add_variant (on the thread that calls
 * them). ANIRA_WAIT_BLOCKING: the backoff schedule's immediate and paused looks at the
 * chunk's completion word (no sleep), then asleep on the chunk's semaphore, which a
 * completion releases only for a registered waiter; ANIRA_WAIT_SPIN_BACKOFF: polling the
 * chunk's completion word with the backoff the inference threads use, no sleep past the
 * deadline. A call that does not wait reads the completion words alone under either. A
 * completion ends a BLOCKING wait at once; a timed one ends as late as the kernel's
 * timer allows on Linux, Android and Apple platforms (the operating system's own wait: a
 * futex, a Mach semaphore), and on Windows on a high-resolution timer of the
 * semaphore's, about half a millisecond past its deadline, where a SPIN_BACKOFF wait
 * sleeps on its session's (the usage guide lists the measured limits). Default BLOCKING;
 * SPIN_BACKOFF on WebAssembly, where the driver thread (the audio worklet, the page's
 * main thread) may not block: there a BLOCKING that is set resolves to SPIN_BACKOFF when
 * the handler is prepared, with an Info record, and a wait spins without a sleep. Read
 * at prepare only; every plan slot's wait_strategy reports what the prepare resolved.
 * The inference threads' wait for work is the idle wait of the thread group that runs
 * the handler's work (anira_context_config_set_realtime_idle_wait;
 * anira_context_config_set_normal_idle_wait under a realtime ANIRA_THREADS_SHARED).
 * @param contract A Hard contract.
 * @param wait ANIRA_WAIT_BLOCKING (the default natively) or ANIRA_WAIT_SPIN_BACKOFF (the
 *        default on WebAssembly).
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value that is no
 *         anira_wait_strategy.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_driver_wait(anira_contract* contract,
                                                                      anira_wait_strategy wait) ANIRA_NOEXCEPT;

/**
 * @brief The ring dtype of one tensor under a Hard contract: the element type the tensor forms
 * of the Hard entries carry across the ABI and anira_ring_dtype reports, held by the
 * ring as is. Nothing in anira converts: the Hard entries copy between the host and the
 * ring, a ring dtype that differs from the spec's dtype (the model's) is
 * ANIRA_ERROR_CONFIG at prepare, unless a processor of the pipeline fills the phase that
 * moves that ring (pre_process for an input, post_process for an output) and so takes
 * the difference on itself; the default bodies of anira/abi/processor.h refuse such a
 * slot at run time. Set per tensor by canonical name, so an input and an output may
 * differ; a tensor never set streams its spec's dtype, so a host whose samples are the
 * model's sets nothing, and one of another sample type sets its type here and adds the
 * converting processor. A name that matches no Streamed tensor is checked at prepare,
 * not here.
 * @param contract A Hard contract.
 * @param canonical The tensor's canonical name (the one its spec was created with).
 * @param dtype The element type of the host's samples for that tensor; the spec's dtype for
 *        every tensor that was never set.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty name, or a dtype of
 *         0.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_ring_dtype(anira_contract* contract,
                                                                     const char* canonical,
                                                                     anira_dtype dtype) ANIRA_NOEXCEPT;

/**
 * @brief The declared stream latency of one output under a Hard contract, in samples of that
 * output: what anira_handler_get_latency reports for the slot and what its receive ring
 * is primed with, REPLACING the figure anira computes (the buffer-adaptation delay, the
 * queue term, the wait credit and the model's internal latency;
 * docs/sphinx/latency.rst). A host that needs one figure across block sizes, or one that
 * aligns this stream with another, sets it; every output never named keeps the computed
 * figure. Never below the model's internal latency (anira_tensor_spec_set_latency: a
 * stream cannot deliver before the model does). Checked at anira_handler_prepare, not
 * here: a figure below that floor, and a name that matches no Streamed output (an input
 * has no stream latency), are ANIRA_ERROR_CONFIG there. Set per output by canonical
 * name, a second set of a name replacing the first. In a contract file the key is
 * "latencies": {"<name>": samples} in the hard object.
 * @param contract A Hard contract.
 * @param canonical The canonical name of a Streamed output (the one its spec was created with).
 * @param samples The stream latency in samples of that output, at most INT32_MAX.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty name, or samples
 *         above INT32_MAX (the scheduler's per-output figure is a long: one bound on every
 *         platform).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_latency(anira_contract* contract,
                                                                  const char* canonical,
                                                                  uint32_t samples) ANIRA_NOEXCEPT;

/**
 * @brief The state of a variant switch (anira_variant_state; the JSON key "variant_state":
 * "fresh" or "keep" of the hard object): what the model's state is when
 * anira_handler_set_plan moves the stream to a plan of another variant of the inference
 * stage. FRESH, the default: the new variant starts from its initial state. The driver
 * thread notes the switch when it forms the first chunk on the other variant, and ahead
 * of that chunk's inference, on the inference thread, every declared State pair
 * (ANIRA_ROLE_STATE) is re-initialised to zeros and the engine of the chunk's plan is
 * reset (anira_engine_desc.reset, an exclusive handler's), each plan at its own first
 * inference behind the switch; chunks formed before it finish on the state they ran with
 * and are delivered, the processor's reset is not called (the stream continues) and the
 * latency does not change. A switch back is a switch: A, B, A starts A fresh again.
 * KEEP: nothing happens at the switch, and the declared state carries over from one
 * variant to the next. Under either value a plan switch inside one variant
 * re-initialises nothing, and state an engine keeps inside itself is never carried from
 * one plan's engine to another's: under KEEP each engine continues from where it
 * stopped, under FRESH it starts over. Read at anira_handler_prepare with the rest of
 * the contract; a handler over one variant never switches.
 * @param contract A Hard contract.
 * @param state ANIRA_VARIANT_STATE_FRESH (default) or ANIRA_VARIANT_STATE_KEEP.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value anira_variant_state does
 *         not name.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_variant_state(anira_contract* contract,
                                                                        anira_variant_state state) ANIRA_NOEXCEPT;

/**
 * @brief Where the handler's inferences run (anira_execution; the JSON key "execution":
 * "worker", "inline", "hybrid" or "auto" of the hard object). WORKER: on the inference
 * threads. INLINE: on the driver thread, inside the Hard entry that completes the hop,
 * on an executor of the handler's own, with the latency's queue term dropped
 * (anira_handler_get_latency). An inline handler needs no inference thread: its prepare
 * runs the warm-up pass on the calling thread, and a context without inference threads
 * of its own streams it. On WebAssembly no plan of an inline handler runs on a
 * JavaScript engine (anira_em_pipeline_add_js_engine), which runs on the inference
 * threads alone: a forced INLINE over one is ANIRA_ERROR_NOT_SUPPORTED at prepare,
 * naming the plan and the engine, and so is anira_handler_add_variant of such a variant
 * beside an inline stream, forced or chosen by AUTO. HYBRID: as INLINE, a call that runs
 * several inferences (several hops, or where the calls vary in length several windows)
 * sharing them with the inference threads, its latency sized as a worker's with the
 * driver thread as one more parallel inference (natively only: a WebAssembly build
 * refuses it at prepare with ANIRA_ERROR_NOT_SUPPORTED; a stateful handler, a host block
 * range in which no call runs two inferences and a context without inference threads of
 * its own resolve it to INLINE with an Info record). A processor that fills
 * before_inference or after_inference must promise them in realtime_phases under INLINE
 * and HYBRID, since they run on the driver thread then (ANIRA_ERROR_CONFIG at prepare
 * otherwise; under HYBRID they run on an inference thread too, at once with the driver
 * thread's); an engine that does not set ANIRA_ENGINE_FLAG_REALTIME_SAFE runs with a
 * Warning, outside RealtimeSanitizer's scope. AUTO, the default: the prepare chooses
 * inline where every plan's engine and every filled inference hook promise real-time
 * safety and every plan's inline load is below the driver_ratio, worker otherwise, with
 * an Info record (ANIRA_EXECUTION_AUTO); it never chooses HYBRID. Read at
 * anira_handler_prepare with the rest of the contract; the handler's, for every plan of
 * its table (anira_handler_get_execution, anira_plan_info.execution).
 * @param contract A Hard contract.
 * @param execution ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE, ANIRA_EXECUTION_HYBRID or
 *        ANIRA_EXECUTION_AUTO (default).
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value anira_execution does not
 *         name.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_set_execution(anira_contract* contract,
                                                                    anira_execution execution) ANIRA_NOEXCEPT;

/**
 * @brief The per-job deadline of an Async contract (the contract file's "deadline_ms" of the
 * async object); an absolute per-job override is the deadline_ms argument of
 * anira_handler_submit. A contract deadline also warms the handler's plans up at
 * anira_handler_prepare: each fixed-shape plan (no Time axis the job sets runs more than
 * one window, no output is data-dependent) runs ordinary inferences on the thread group
 * that runs the handler's class under ANIRA_WARMUP_UNTIL_STABLE (or takes the model's
 * figure an earlier prepare measured), and its plan row reports the figure and its
 * verdict against this deadline (anira_plan_info.rt_factor, rt_verdict); the prepare
 * never fails for slowness, and a figure lets ANIRA_LATE_DROP cancel a job at admission.
 * A refusal leaves the deadline as it was.
 * @param contract An Async contract.
 * @param deadline_ms The relative deadline in milliseconds, the clock starting at submit, at
 *        most 9223372036854 (about 292 years, the range of a signed 64-bit count of
 *        nanoseconds); < 0 (the default) = none, the offline posture.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract; ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL contract, or a deadline that is NaN, infinite or above 9223372036854 ms
 *         (no read-back could hold it).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_set_deadline(anira_contract* contract,
                                                                    double deadline_ms) ANIRA_NOEXCEPT;

/**
 * @brief The scheduling policy of an Async contract: what a job past its deadline does, how
 * many of the handler's inferences run at once, and how many tickets it holds open (the
 * contract file's "on_late", "parallel" and "max_tickets" of the async object). Read at
 * anira_handler_prepare, which resolves the two autos and refuses a parallel above 1 for
 * a stateful model (ANIRA_ERROR_NOT_SUPPORTED) and a max_tickets above 65536, the slots
 * a ticket's 16 bits number (ANIRA_ERROR_CONFIG). A job's deadline is its submit's
 * (anira_handler_submit's deadline_ms), else the submit time plus the contract's
 * relative one (anira_contract_async_set_deadline); a job without one is never late.
 * ANIRA_LATE_DROP cancels a job at its first chunk boundary past its deadline, and at
 * admission where its plan has a figure (a contract deadline's warm-up,
 * anira_contract_async_set_deadline). A refusal leaves the policy as it was.
 * @param contract An Async contract.
 * @param on_late FINISH (default: every window runs, a job ends DONE or LATE by its end) or
 *        DROP (cancels a job at its first chunk boundary past its deadline, or at
 *        admission when its plan's figure says it cannot end in time:
 *        ANIRA_ERROR_DEADLINE). Under either class, REALTIME or NORMAL.
 * @param parallel The most inferences of the handler that run at once, the plan row's
 *        rt_parallel; 0 (the default) = auto, the resolved instance count of the load
 *        the handler runs on (max_instances), so a stateless job's chunks fill every
 *        instance. A stateful handler runs one at a time on its own executor, and
 *        above 1 it is ANIRA_ERROR_NOT_SUPPORTED at prepare. A value below auto leaves
 *        threads to everything else (an offline render beside a stream). On the
 *        threads that serve REALTIME work the Hard reserve bounds every Async
 *        handler's jobs together as well: at most those threads minus the parallel
 *        inferences of the prepared Hard handlers that use them (worker: their
 *        instances; hybrid: their shared slots), and one when that leaves none, which
 *        the change that makes it so (a prepare, a group's start, a host thread made
 *        or destroyed) logs as a Warning naming the handlers. The reserve holds back
 *        the jobs that would start; one already running when the limit falls (a Hard
 *        prepare that adds places: a handler's first, a re-prepare to more parallel
 *        inferences, anira_handler_add_variant's warm-up pass while it runs; a thread
 *        that serves REALTIME work destroyed) runs to its end (no job is interrupted).
 *        A re-prepare keeps its previous session's places counted until the new
 *        session takes them over, or, for an inline or an Async session, gives them
 *        back by its end.
 * @param max_tickets The most tickets the handler holds open: a ticket is open from its submit
 *        to its close (anira_handler_ticket_close), and one closed while its job is
 *        pending counts until the job ends; a submit with none free is
 *        ANIRA_ERROR_CAPACITY. 0 (the default) = auto: parallel + 1 under a
 *        contract deadline (one job per parallel inference and the next one), 64
 *        without.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract; ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL contract or an on_late that anira_late_policy does not name.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_set_policy(anira_contract* contract,
                                                                  anira_late_policy on_late,
                                                                  uint32_t parallel,
                                                                  uint32_t max_tickets) ANIRA_NOEXCEPT;

/**
 * @brief The host's limit on one inference of an Async job (the contract file's "window_max" of
 * the async object), what it can hold in memory: a maximum only (the smallest window is
 * the model's window_min; a job below it is the job's pad option's,
 * anira_job_options_set_pad). Three limits meet in one inference: the model's in the
 * spec's window (anira_tensor_spec_set_window), the engine's as a refusal of an
 * unbounded load, and the host's here; the effective window of one inference is the
 * job's extent clamped to [window_min, min(the spec's window_max, this window_max)] on
 * the window quantum's grid (anira_tensor_spec_set_window_quantum), the tensors other
 * than the anchor following by their time ratios. A Streamed job longer than the
 * effective maximum is cut into windows of at most that size; a Buffer job above it is
 * refused at submit. An unbounded effective maximum stages nothing of the job's size:
 * prepare refuses a slot that could need staging, naming this field. Read at
 * anira_handler_prepare, which refuses a window_max below the anchor's window_min, one
 * that holds no legal window of it, one at which a tensor's extents at the largest
 * window or the chunk's storage would not fit the address space, one that leaves a
 * follower none of its own windows, one at which no count of the anchor's range is a
 * multiple of a follower's time ratio's denominator, and one that a follower's time
 * ratio carries past int64 where the follower has no window of its own
 * (ANIRA_ERROR_CONFIG, naming the slot). A refusal leaves the limit as it was.
 * @param contract An Async contract.
 * @param window_max The largest window one inference of a job takes, in Time-axis elements of
 *        the model's anchor tensor (anira_model_config_set_anchor), from 1 to
 *        9007199254740991 (2^53 - 1, which every read-back holds exactly,
 *        TypeScript's number included); ANIRA_UNBOUNDED (the default) sets no limit.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract; ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL contract, or a window_max of 0, negative other than ANIRA_UNBOUNDED, or
 *         above 9007199254740991.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_set_window_max(anira_contract* contract,
                                                                      int64_t window_max) ANIRA_NOEXCEPT;

/**
 * @brief The host's block maximum under an Async contract (the contract file's "host_block_max"
 * of the async object): the longest continued job (ANIRA_JOB_STREAM_CONTINUE) the host
 * feeds its stream with, which the stream's ring holds beside what the windows in flight
 * read. A handler whose model has a Streamed input anchor and a bounded effective window
 * allocates the ring at prepare: 2 * parallel + 2 of the anchor's largest legal hops
 * plus this maximum, the overlap, and one window more behind them (a mirror), by each
 * Streamed input's time ratio, times its frame (the slot's other extents) and its
 * element size. A continued job holds up to 2 * parallel + 1 of those hops plus this
 * maximum; a longer one is refused at submit (ANIRA_ERROR_CONFIG). Without one (0) the
 * ring holds the 2 * parallel + 2 hops alone, so a stateful model (parallel 1) takes
 * continued jobs of up to 3 hops: declare the host's block when it is longer, an
 * analyser fed audio callbacks of 1024 frames at a hop of 256 for one. Read at
 * anira_handler_prepare, which refuses a block maximum where the handler has no ring to
 * size (a model without a Streamed input anchor, an unbounded effective window, the edge
 * cost ANIRA_EDGE_ZERO_COPY, under which no continued job runs) and one at which the
 * ring would not fit the address space (ANIRA_ERROR_CONFIG, naming host_block_max). A
 * refusal leaves the maximum as it was.
 * @param contract An Async contract.
 * @param host_block_max The longest continued job the host submits, in Time-axis elements of
 *        the model's anchor tensor, from 1 to 9007199254740991 (2^53 - 1); 0
 *        (the default) declares none.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract; ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL contract, or a host_block_max that is negative or above 9007199254740991.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_set_host_block_max(anira_contract* contract,
                                                                          int64_t host_block_max) ANIRA_NOEXCEPT;

/**
 * @brief The edge cost of the plans (section 7), plan validation, not scheduling: at
 * anira_handler_prepare a plan with a slot whose edge_class is above worst_allowed is
 * not eligible (an ANIRA_EDGE_UNKNOWN edge is above every class of the scale, so any
 * limit refuses it; with no limit nothing is checked): it is dropped from the plans,
 * under the default candidate set and named candidates alike, with an Info record of the
 * group anira.capi naming each such slot, its class, who moves its bytes and why; the
 * report and the plan indices hold the eligible plans alone. The session is then made
 * again over the remaining plans while the first still holds their loaded models, so no
 * model loads twice; an exclusive session's own executor is made, and warmed up, a
 * second time. The edge is the plan engine's (anira_plan_slot.edge_class), known once
 * its model has loaded.
 * @param contract Either contract kind.
 * @param worst_allowed The worst class a plan may take for any of its slots, a limit of the
 *        cost scale or none: ANIRA_EDGE_DEDICATED_TRANSFER admits every known
 *        edge, ANIRA_EDGE_UNIFIED_TRANSFER crossings between the CPU and a device
 *        within unified memory only (no bus), ANIRA_EDGE_COPY no crossing between
 *        domains, ANIRA_EDGE_ZERO_COPY no copy at all; under each of them an
 *        ANIRA_EDGE_UNKNOWN edge is refused. ANIRA_EDGE_UNKNOWN, the default, is
 *        no limit: every edge allowed, even unknown ones.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a value
 *         anira_edge_class does not name.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_set_edge_cost(anira_contract* contract,
                                                               anira_edge_class worst_allowed) ANIRA_NOEXCEPT;

/**
 * @brief The handler's scheduling class and its value (anira_scheduling), common to both
 * contract kinds like anira_contract_set_edge_cost: the order in which the inference
 * threads take the chunks of the handlers of the process. Within one REALTIME priority a
 * chunk's deadline orders it; a Hard chunk's is when the driver thread will collect it
 * (docs/sphinx/latency.rst, "A chunk's deadline"). Two Hard handlers may differ: a main
 * effect at 80, a meter at 60. The numbers order anira's own run list and never reach
 * the kernel; the threads' OS priority is the context's thread policy
 * (anira_context_config_set_realtime_thread_policy). AUTO resolves once, at
 * anira_handler_prepare, from the contract alone (Hard: REALTIME 80), and the prepare's
 * Info record and anira_handler_get_scheduling name the pair it runs with. In a contract
 * file the key is a top-level "scheduling": {"policy": "realtime", "priority": 80},
 * {"policy": "normal", "nice": 0} or {"policy": "auto"}; without the key, AUTO. A
 * refusal leaves the pair as it was. The run list orders by them: of the handlers whose
 * next chunk may start now, an inference thread takes the highest priority's first,
 * within one priority the chunk due first, and handlers equal in both in turn, so under
 * overload a higher-priority handler goes first and a hop-64 handler's chunks that are
 * due first are taken before a hop-4096 handler's pushed earlier; a running chunk is
 * never interrupted.
 * @param contract Either contract kind.
 * @param policy ANIRA_SCHEDULING_AUTO (the default), ANIRA_SCHEDULING_REALTIME or
 *        ANIRA_SCHEDULING_NORMAL (an Async contract's only).
 * @param value Under REALTIME the priority, 1 to 99; under NORMAL the nice value, -20 to 19;
 *        under AUTO 0.
 * @return ANIRA_OK; ANIRA_ERROR_CONFIG for ANIRA_SCHEDULING_NORMAL on a Hard contract (a Hard
 *         handler is always REALTIME); ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a
 *         policy anira_scheduling does not name, or a value outside the policy's range (a
 *         priority outside 1 to 99, a nice value outside -20 to 19, anything but 0 under AUTO).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_set_scheduling(anira_contract* contract,
                                                                anira_scheduling policy,
                                                                int32_t value) ANIRA_NOEXCEPT;

/**
 * @brief The host-end domain of one tensor, common to both contract kinds like
 * anira_contract_set_edge_cost: the domain anira allocates the ring, the model tensor
 * and the Static store of the slot in, and the domain all four phases of a processor,
 * the feed and the capture work in; for a State input it overrides the domain of the
 * pair's two buffers, which is the backend's domain of the plans that run the pair
 * otherwise (host memory for every backend of this pre-release), the domain the bound
 * State descriptors report; the planner joins it to the backend's domain per slot with
 * the edge of the registry's rows (anira_plan_slot.from_domain / to_domain / edge_class
 * / recipe). A tensor declared in the backend's own domain has no edge to cross. The
 * ring, the model tensor and the tensors the context accessors fill share the declared
 * domain, readable from the domain field of any tensor an accessor fills or from the
 * plan row. Set per tensor by canonical name, resolved at anira_handler_prepare: a name
 * that matches no tensor is ANIRA_ERROR_CONFIG there, and in this pre-release any domain
 * but ANIRA_DOMAIN_HOST is ANIRA_ERROR_NOT_SUPPORTED there, naming the tensor (the
 * declaration is data; anira's runtime allocates in host memory only). In a contract
 * file the key is a top-level "host_domains": {"<name>": "<domain word>"}, the words the
 * lower-case suffixes of anira_domain ("host", "host_pinned", "cuda", ...).
 * @param contract Either contract kind.
 * @param canonical The tensor's canonical name (the one its spec was created with): any tensor
 *        of either side, Streamed, Buffer, Static and State alike.
 * @param domain The domain of the tensor's host end; ANIRA_DOMAIN_HOST for every tensor that
 *        was never set.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL or empty name, or
 *         a domain that is no anira_domain value.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_set_host_domain(anira_contract* contract,
                                                                 const char* canonical,
                                                                 anira_domain domain) ANIRA_NOEXCEPT;

/**
 * @brief Sets an extension on the contract (section 1b); v3.0.0 registers none for this host.
 * @param contract Either contract kind.
 * @param ext The payload; deep-copied through the registry row.
 * @param err Nullable.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header;
 *         ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered version.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_set_ext(anira_contract* contract,
                                                         const anira_ext_header* ext,
                                                         anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin of anira_contract_set_ext.
 * @param contract Either contract kind.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text.
 * @param len Length of utf8 in bytes.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext_json.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_set_ext_json(anira_contract* contract,
                                                              const char* kind,
                                                              const char* utf8,
                                                              size_t len,
                                                              anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Whether the contract is Hard or Async.
 * @param contract The contract.
 * @return ANIRA_CONTRACT_HARD or ANIRA_CONTRACT_ASYNC.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_contract_kind ANIRA_CALL anira_contract_get_kind(const anira_contract* contract)
                                                                 ANIRA_NOEXCEPT;

/**
 * @brief Destroys a contract; NULL-safe.
 * @param contract The contract, or NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API void ANIRA_CALL anira_contract_destroy(anira_contract* contract) ANIRA_NOEXCEPT;

/**
 * @brief A thread group's OS policy (anira_context_config_set_realtime_thread_policy,
 * anira_context_config_set_normal_thread_policy; the context file's
 * "realtime_thread_policy" and "normal_thread_policy"): a portable level and the Linux
 * and Apple fields that refine it, every field AUTO by default. AUTO gives the realtime
 * threads REALTIME (SCHED_FIFO 4 on Linux, VERY_HIGH at nice -10 where refused; on Apple
 * platforms 7.5 ms of computation within 15 ms, until anira derives them from the
 * prepared sessions) and the normal threads NORMAL. anira_context_create and the context
 * file refuse with ANIRA_ERROR_CONFIG, naming the field, the same on every platform: a
 * value out of its range, a field the level does not read (the REALTIME fields on
 * another level, apple_relative_priority on REALTIME), a realtime level not strictly
 * above the normal level (unless the config sets a group ANIRA_THREADS_SHARED; the level
 * alone: a linux_nice is outside the rule), and a policy set on a group set to
 * ANIRA_THREADS_SHARED, every field AUTO included, as an idle wait set there. Applied by
 * each thread of the group, anira's and a host thread anira_inference_thread_start
 * starts; a loop on the host's own thread keeps the host's scheduling. A level the
 * system refuses is tanh-lib's Warning, and the prepare's Info record names what the
 * threads got. Without effect on WebAssembly (a Wasm Worker has no OS priority). Tier 2,
 * struct_size first, read within it.
 */
typedef struct anira_thread_policy {
    uint32_t struct_size;  /**< sizeof(anira_thread_policy) of the caller's header. */
    /**
     * anira_thread_priority; ANIRA_THREAD_PRIORITY_AUTO for the group's default.
     */
    uint32_t priority;
    /**
     * Linux and Android, REALTIME only: the SCHED_FIFO priority, 1 to 99; 0 for the default, 4.
     * Another level refuses a value other than 0.
     */
    int32_t linux_fifo_priority;
    /**
     * Linux and Android: the nice of the level, -20 to 19, read by every level (REALTIME's and
     * BACKGROUND's as their fallback's); ANIRA_NICE_AUTO for the level's own (VERY_HIGH -10,
     * HIGH -5, NORMAL 0, LOW 10, BACKGROUND 19).
     */
    int32_t linux_nice;
    /**
     * Apple platforms, REALTIME only: the time-constraint policy's computation, 0.05 to 50 ms;
     * 0 for anira's, 7.5 ms (until #255 derives it from the prepared sessions). An expert
     * setting: it holds for every session the group runs, so a computation shorter than one job
     * brings back the waits it exists to avoid.
     */
    double apple_computation_ms;
    /**
     * Apple platforms, REALTIME only: the constraint, at least the computation and at most 4294
     * ms (the longest every Mac's timebase fits in the kernel's 32-bit fields); 0 for anira's,
     * 15 ms.
     */
    double apple_constraint_ms;
    /**
     * Apple platforms, REALTIME only: the period, 0 to 4294 ms; 0, the default, is aperiodic
     * (the threads serve every session, whatever its hop).
     */
    double apple_period_ms;
    /**
     * Apple platforms, the levels below REALTIME: the QoS relative priority, -15 to 0; REALTIME
     * refuses a value other than 0.
     */
    int32_t apple_relative_priority;
    /**
     * Zero. Keeps the record free of tail padding: a setter copies within struct_size.
     */
    uint32_t reserved;
} anira_thread_policy;
/**
 * @brief Every field AUTO: the group's default.
 */
#define ANIRA_THREAD_POLICY_INIT ANIRA_INIT(anira_thread_policy, sizeof(anira_thread_policy), ANIRA_THREAD_PRIORITY_AUTO, 0, ANIRA_NICE_AUTO, 0.0, 0.0, 0.0, 0, 0u)

/**
 * @brief Creates a context config with the defaults: ANIRA_THREADS_AUTO realtime and normal
 * threads, each group waiting for work by the platform's default (BLOCKING natively,
 * SPIN_BACKOFF on WebAssembly), log level WARNING, the drain thread every 10 ms, a
 * 512-record queue, no sink, no device blocks.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_create(anira_context_config** out,
                                                              anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The realtime threads (named "anira-realtime"): the thread group that runs REALTIME
 * work, every Hard handler's, at the real-time OS class (SCHED_FIFO where the system
 * grants it, Apple's time-constraint policy, Windows' TIME_CRITICAL). The group starts
 * at the first prepare of a handler whose work it runs and stops with the last session
 * (on WebAssembly a group with threads of its own starts with the first context that
 * asks for them and lives while a context does); each group's size is the largest count
 * among the live contexts: a prepare grows the group to its context's count, and no
 * running group shrinks. anira_context_create refuses both groups ANIRA_THREADS_SHARED
 * (ANIRA_ERROR_CONFIG).
 * @param config The config.
 * @param count The realtime threads anira starts: a count, ANIRA_THREADS_AUTO (the default:
 *        half the hardware threads, at least one), 0 (none: the host's threads that serve
 *        REALTIME work are the ones there are) or ANIRA_THREADS_SHARED (none of its own:
 *        REALTIME work runs on the normal threads).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_realtime_threads(anira_context_config* config,
                                                                            uint32_t count) ANIRA_NOEXCEPT;

/**
 * @brief How an idle realtime thread waits for work, anira's and a host thread's that serves
 * REALTIME work (anira_inference_thread_create), and a NORMAL host thread's under a
 * normal ANIRA_THREADS_SHARED. The strategy is the inference threads' alone: how the
 * driver thread waits for a result is the Hard contract's driver_wait
 * (anira_contract_hard_set_driver_wait). A Hard latency counts its worst pickup once per
 * call (anira_plan_info.pickup_margin_ms). On WebAssembly BLOCKING becomes SPIN_BACKOFF,
 * with a Warning (an idle Wasm Worker parks on the core's wake word all the same).
 * anira_context_create refuses it on a realtime group set to ANIRA_THREADS_SHARED
 * (ANIRA_ERROR_CONFIG): no thread of its own waits.
 * @param config The config.
 * @param wait BLOCKING (the default natively; a call that pushes chunks to the run list wakes
 *        the threads asleep on the group's semaphore once, a system call on the driver
 *        thread while a thread sleeps there) or SPIN_BACKOFF (the default on WebAssembly;
 *        a push signals nothing).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or an unknown wait
 *         strategy.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_realtime_idle_wait(anira_context_config* config,
                                                                              anira_wait_strategy wait) ANIRA_NOEXCEPT;

/**
 * @brief The normal threads (named "anira-normal"): the thread group that runs NORMAL work (the
 * Async contract's background jobs) at the normal OS class, so that the kernel sets them
 * aside whenever a realtime thread needs the core. The group starts at the first prepare
 * of a handler whose work it runs, so a host of Hard handlers never has normal threads,
 * unless the realtime group is ANIRA_THREADS_SHARED (its work then runs here); on
 * WebAssembly a count above 0 starts it with the context, as the realtime group starts
 * there; it grows as the realtime group does and never shrinks while it runs.
 * anira_context_create refuses both groups ANIRA_THREADS_SHARED (ANIRA_ERROR_CONFIG).
 * @param config The config.
 * @param count The normal threads anira starts: a count, ANIRA_THREADS_AUTO (the default: half
 *        the hardware threads natively, at least one; ANIRA_THREADS_SHARED on
 *        WebAssembly), 0 (none: the host's threads that serve NORMAL work are the ones
 *        there are) or ANIRA_THREADS_SHARED (none of its own: NORMAL work runs on the
 *        realtime threads).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_normal_threads(anira_context_config* config,
                                                                          uint32_t count) ANIRA_NOEXCEPT;

/**
 * @brief How an idle normal thread waits for work, anira's and a host thread's that serves
 * NORMAL work alone (anira_inference_thread_create), and under a realtime
 * ANIRA_THREADS_SHARED every host thread's, since the normal threads then run the
 * REALTIME work. Its own setting beside the realtime threads', since a submit may run on
 * an audio thread: a host that keeps that thread out of the kernel chooses SPIN_BACKOFF
 * for both groups. On WebAssembly BLOCKING becomes SPIN_BACKOFF, with a Warning.
 * anira_context_create refuses it on a normal group set to ANIRA_THREADS_SHARED
 * (ANIRA_ERROR_CONFIG): no thread of its own waits. Under the normal threads'
 * ANIRA_THREADS_AUTO on WebAssembly, SHARED there, it is accepted and without effect, so
 * one context file serves both targets.
 * @param config The config.
 * @param wait BLOCKING (the default natively; a submit that finds a normal thread asleep wakes
 *        it with a system call on the submitting thread) or SPIN_BACKOFF (the default on
 *        WebAssembly; a submit signals nothing).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or an unknown wait
 *         strategy.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_normal_idle_wait(anira_context_config* config,
                                                                            anira_wait_strategy wait) ANIRA_NOEXCEPT;

/**
 * @brief The realtime threads' OS policy (anira_thread_policy), by default REALTIME: SCHED_FIFO
 * 4 on Linux and Android (below JACK2's clients at 5, above every thread that is not
 * real-time; where the user has no rtprio rights, VERY_HIGH at nice -10 with a Warning),
 * Apple's time-constraint policy at 7.5 ms within 15 ms, Windows' TIME_CRITICAL. No
 * SCHED_FIFO priority serves a host whose audio thread is SCHED_OTHER (a JUCE standalone
 * on ALSA): a level below REALTIME, or the realtime threads ANIRA_THREADS_SHARED, suits
 * it (the troubleshooting page's ordering rule). The setter checks nothing but the
 * record's size: anira_context_create refuses what anira_thread_policy says.
 * @param config The config.
 * @param policy The policy, read within its struct_size and copied; NULL unsets it (every field
 *        AUTO, and nothing set for a SHARED group to refuse).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a struct_size below
 *         the record's fields.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_realtime_thread_policy(anira_context_config* config,
                                                                                  const anira_thread_policy* policy) ANIRA_NOEXCEPT;

/**
 * @brief The normal threads' OS policy (anira_thread_policy), by default NORMAL: SCHED_OTHER at
 * nice 0, the default QoS class, Windows' NORMAL. Its level stays below the realtime
 * threads' (anira_context_create refuses it otherwise). Accepted and without effect
 * where the normal threads are SHARED by their ANIRA_THREADS_AUTO (WebAssembly); refused
 * for a normal group set to ANIRA_THREADS_SHARED, as its idle wait is.
 * @param config The config.
 * @param policy The policy, read within its struct_size and copied; NULL unsets it (every field
 *        AUTO, and nothing set for a SHARED group to refuse).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a struct_size below
 *         the record's fields.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_normal_thread_policy(anira_context_config* config,
                                                                                const anira_thread_policy* policy) ANIRA_NOEXCEPT;

/**
 * @brief The runtime log level.
 * @param config The config.
 * @param level Default WARNING; the most verbose request across contexts wins.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown level.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log_level(anira_context_config* config,
                                                                     anira_log_level level) ANIRA_NOEXCEPT;

/**
 * @brief Who drains the real-time log queue and how often.
 * @param config The config.
 * @param drain THREAD (default) or MANUAL (anira_drain_log).
 * @param interval_ms Drain-thread period in milliseconds; 0 keeps the default of 10.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown drain.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log_drain(anira_context_config* config,
                                                                     anira_log_drain drain,
                                                                     uint32_t interval_ms) ANIRA_NOEXCEPT;

/**
 * @brief The real-time log queue's capacity.
 * @param config The config.
 * @param capacity Records; clamped to [64, 65536]; fixed for the life of the core.
 * @return ANIRA_OK.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log_queue_capacity(anira_context_config* config,
                                                                              uint32_t capacity) ANIRA_NOEXCEPT;

/**
 * @brief Log flags, e.g. ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK.
 * @param config The config.
 * @param flags ANIRA_LOG_FLAG_* bits.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown bit.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log_flags(anira_context_config* config,
                                                                     uint32_t flags) ANIRA_NOEXCEPT;

/**
 * @brief The context's log sink, on every target: on WebAssembly a C sink compiled into the
 * module receives the records like any other, and anira_em_set_log_hook
 * (anira/anira_em.h) adds the JavaScript hook beside it.
 * @param config The config.
 * @param callback The sink, or NULL for none.
 * @param user_data Passed to callback.
 * @return ANIRA_OK.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log_sink(anira_context_config* config,
                                                                    anira_log_fn callback,
                                                                    void* user_data) ANIRA_NOEXCEPT;

/**
 * @brief The C one-shot convenience equal to the five scalar log setters.
 * @param config The config.
 * @param desc The log block; read within min(struct_size, sizeof(anira_log_desc)).
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short descriptor;
 *         ANIRA_ERROR_ABI_VERSION when desc->abi_version fails anira_check_abi.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_log(anira_context_config* config,
                                                               const anira_log_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the CUDA device block; presence is the user's declaration, no implicit
 * probing.
 * @param config The config.
 * @param desc The block, or NULL = domain unavailable, edges pruned.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_cuda(anira_context_config* config,
                                                                const anira_cuda_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the OpenGL device block.
 * @param config The config.
 * @param desc The block, or NULL.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_gl(anira_context_config* config,
                                                              const anira_gl_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the Vulkan device block.
 * @param config The config.
 * @param desc The block, or NULL.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_vulkan(anira_context_config* config,
                                                                  const anira_vulkan_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the Metal device block.
 * @param config The config.
 * @param desc The block, or NULL.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_metal(anira_context_config* config,
                                                                 const anira_metal_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the Direct3D 12 device block.
 * @param config The config.
 * @param desc The block, or NULL.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a short descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_d3d12(anira_context_config* config,
                                                                 const anira_d3d12_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Declares the WebGPU device block (native Dawn); ANIRA_ERROR_NOT_SUPPORTED under
 * Emscripten in 3.0.
 * @param config The config.
 * @param desc The block, or NULL.
 * @return ANIRA_OK, ANIRA_ERROR_NOT_SUPPORTED, or ANIRA_ERROR_INVALID_ARGUMENT for a short
 *         descriptor.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_webgpu(anira_context_config* config,
                                                                  const anira_webgpu_desc* desc) ANIRA_NOEXCEPT;

/**
 * @brief Sets an extension on the context config (section 1b).
 * @param config The config.
 * @param ext The payload; deep-copied through the registry row.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_ext(anira_context_config* config,
                                                               const anira_ext_header* ext,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin of anira_context_config_set_ext.
 * @param config The config.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text.
 * @param len Length of utf8 in bytes.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext_json.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_set_ext_json(anira_context_config* config,
                                                                    const char* kind,
                                                                    const char* utf8,
                                                                    size_t len,
                                                                    anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Destroys a context config; NULL-safe.
 * @param config The config, or NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API void ANIRA_CALL anira_context_config_destroy(anira_context_config* config) ANIRA_NOEXCEPT;

/**
 * @brief Release callback of borrowed model bytes: fires exactly once, when the last carrier of
 * the bytes dies, on the thread that destroys it.
 * @param bytes The bytes handed to add_model_bytes / set_model_bytes.
 * @param ctx The ctx handed with them.
 * @par Thread contract
 * [main-thread]
 */
typedef void (ANIRA_CALL* anira_bytes_release_fn)(const void* bytes, void* ctx);

/**
 * @brief Creates an empty model config: no models, no tensors, default engine NONE (= plan 0,
 * the first plan of the table), STATELESS, max_instances ANIRA_INSTANCES_AUTO, anchor =
 * the first Streamed input.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_create(anira_model_config** out,
                                                            anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Appends a model entry that loads from a file, for the engine the pair names (the pair
 * rule of anira_engine). Whether a built-in engine is in this build is decided at
 * anira_handler_create (an entry of an engine the build lacks is skipped when the
 * candidates leave it out, refused when they name it), so a config can name every engine
 * a deployment might have. A custom engine is named by the id anira_custom_engine_create
 * gave it; the entry and the engine's addition to the pipeline
 * (anira_pipeline_add_engine) may come in either order, and an id no engine of the
 * pipeline has is ANIRA_ERROR_NOT_SUPPORTED at anira_handler_create, naming the id.
 * @param config The config.
 * @param engine A built-in engine, or ANIRA_ENGINE_CUSTOM for a custom engine (not NONE).
 * @param engine_id The custom engine's reverse-URI id (must contain a '.'), copied, beside
 *        ANIRA_ENGINE_CUSTOM; NULL beside a built-in engine.
 * @param utf8_path Model file path, UTF-8, copied; NULL for an entry without a source, which
 *        anira_handler_create admits for a custom engine that declares
 *        ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL alone (the JSON form: an entry without
 *        "path").
 * @param out_index Receives the model index, or NULL.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for ANIRA_ENGINE_NONE, an unknown engine, a
 *         pair against the pair rule (an id beside a built-in engine, ANIRA_ENGINE_CUSTOM
 *         without an id or with an id without a '.'), or an empty path.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_add_model_path(anira_model_config* config,
                                                                    anira_engine engine,
                                                                    const char* engine_id,
                                                                    const char* utf8_path,
                                                                    uint32_t* out_index,
                                                                    anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Appends a model entry that loads from memory, for the engine the pair names (as
 * anira_model_config_add_model_path).
 * @param config The config.
 * @param engine A built-in engine, or ANIRA_ENGINE_CUSTOM for a custom engine (not NONE).
 * @param engine_id The custom engine's reverse-URI id, copied, beside ANIRA_ENGINE_CUSTOM; NULL
 *        beside a built-in engine.
 * @param bytes The model bytes.
 * @param size Their size; > 0.
 * @param ownership COPY, or BORROW (the plugin default for embedded blobs).
 * @param release Optional release callback for BORROW; fires once when the last carrier dies.
 * @param ctx Passed to release.
 * @param out_index Receives the model index, or NULL.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for ANIRA_ENGINE_NONE, an unknown engine, a
 *         pair against the pair rule, an unknown ownership, NULL bytes or a zero size.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_add_model_bytes(anira_model_config* config,
                                                                     anira_engine engine,
                                                                     const char* engine_id,
                                                                     const void* bytes,
                                                                     size_t size,
                                                                     anira_bytes_ownership ownership,
                                                                     anira_bytes_release_fn release,
                                                                     void* ctx,
                                                                     uint32_t* out_index,
                                                                     anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Replaces an entry's source with bytes, e.g. to patch a path entry a JSON file
 * produced; the path is kept for anira_model_config_to_json, model_path() then returns
 * NULL.
 * @param config The config.
 * @param model_index An existing entry.
 * @param bytes The model bytes.
 * @param size Their size; > 0.
 * @param ownership COPY or BORROW.
 * @param release Optional release callback for BORROW.
 * @param ctx Passed to release.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range, NULL bytes, a
 *         zero size or an unknown ownership.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_model_bytes(anira_model_config* config,
                                                                     uint32_t model_index,
                                                                     const void* bytes,
                                                                     size_t size,
                                                                     anira_bytes_ownership ownership,
                                                                     anira_bytes_release_fn release,
                                                                     void* ctx,
                                                                     anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The number of model entries.
 * @param config The config.
 * @return The count; 0 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API uint32_t ANIRA_CALL anira_model_config_model_count(const anira_model_config* config)
                                                             ANIRA_NOEXCEPT;

/**
 * @brief The entry's engine as the pair (anira_engine's pair rule). A status getter of the
 * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
 * be NULL when the caller wants the value alone, and the id comes back NULL unless the
 * value is CUSTOM (the pair rule).
 * @param config The config.
 * @param model_index An entry.
 * @param engine Receives the entry's engine; ANIRA_ENGINE_CUSTOM for a custom one.
 * @param engine_id Receives the custom engine's id (object-owned, valid until the config is
 *        mutated or destroyed), NULL for a built-in engine; or NULL.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, a NULL engine or an index
 *         out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_model_engine(const anira_model_config* config,
                                                                  uint32_t model_index,
                                                                  anira_engine* engine,
                                                                  const char** engine_id) ANIRA_NOEXCEPT;

/**
 * @brief Pins the entry to a provider: its file is built for one (an ExecuTorch export lowered
 * for a provider (an ExecuTorch delegate), an ONNX Runtime .ort compiled for an
 * execution provider), so only a candidate naming that provider runs it, and a candidate
 * naming it picks this entry. An entry without a pin is neutral: it runs on any provider
 * of its engine, the candidate deciding. Two entries of one engine may coexist when
 * their pins differ. JSON: the entry's "provider" key beside its "engine", "coreml" or
 * "cpu" (the enum's spellings) or "com.example.npu" (a custom name); no key is a neutral
 * entry, and the words "default" and "none" are refused.
 * @param config The config.
 * @param model_index An entry.
 * @param provider A provider of the enum, or ANIRA_PROVIDER_CUSTOM with a provider_id for a
 *        custom one; ANIRA_PROVIDER_NONE (with a NULL provider_id) unpins the entry;
 *        ANIRA_PROVIDER_CPU pins it to the CPU path.
 * @param provider_id A custom provider's name in the engine's vocabulary (the runtime's own
 *        name for a built-in engine, an entry of a custom engine's providers list),
 *        copied, beside ANIRA_PROVIDER_CUSTOM; NULL beside a provider of the enum.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, an index out of range,
 *         an unknown provider value, or a pair against the pair rule of anira_provider (a
 *         provider_id beside a provider other than ANIRA_PROVIDER_CUSTOM, CUSTOM without a
 *         provider_id or with an empty one).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_model_provider(anira_model_config* config,
                                                                        uint32_t model_index,
                                                                        anira_provider provider,
                                                                        const char* provider_id,
                                                                        anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The provider the entry is pinned to, as the pair (anira_provider's pair rule). A
 * status getter of the read-back: its out-parameters are written on ANIRA_OK only; the
 * id out-parameter may be NULL when the caller wants the value alone, and the id comes
 * back NULL unless the value is CUSTOM (the pair rule).
 * @param config The config.
 * @param model_index An entry.
 * @param provider Receives the provider the entry is pinned to; ANIRA_PROVIDER_NONE for a
 *        neutral entry, ANIRA_PROVIDER_CUSTOM for a custom pin.
 * @param provider_id Receives the custom provider's name (object-owned, valid until the config
 *        is mutated or destroyed), NULL for a provider of the enum and for none; or
 *        NULL.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, a NULL provider or an index
 *         out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_model_provider(const anira_model_config* config,
                                                                    uint32_t model_index,
                                                                    anira_provider* provider,
                                                                    const char** provider_id) ANIRA_NOEXCEPT;

/**
 * @brief The entry's model path.
 * @param config The config.
 * @param model_index An entry.
 * @return Object-owned; NULL for a NULL config, an index out of range, a bytes entry and an
 *         entry without a source (anira_model_config_add_model_path with a NULL path: a custom
 *         engine's entry that names no model file).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API const char* ANIRA_CALL anira_model_config_model_path(const anira_model_config* config,
                                                               uint32_t model_index) ANIRA_NOEXCEPT;

/**
 * @brief The entry's model bytes.
 * @param config The config.
 * @param model_index An entry.
 * @param bytes Receives the bytes (object-owned).
 * @param size Receives their size.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_STATE for a path entry; ANIRA_ERROR_INVALID_ARGUMENT
 *         for an index out of range or NULL out-parameters.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_model_bytes(const anira_model_config* config,
                                                                 uint32_t model_index,
                                                                 const void** bytes,
                                                                 size_t* size) ANIRA_NOEXCEPT;

/**
 * @brief Records what this entry's file calls the tensor you named canonical, and switches that
 * tensor of this entry from positional binding (input slot i to the file's input i, the
 * slot order being the add_input/add_output order; ONNX Runtime's session order, on
 * TFLite and LiteRT the key order of the model's first signature, its names sorted, and
 * on TFLite the interpreter's order for a file without signatures) to binding by that
 * name. An entry without a record for a tensor binds it positionally. A name the engine
 * cannot resolve fails prepare with ANIRA_ERROR_CONFIG naming what the file has; a name
 * on a side the engine binds only by position is ANIRA_ERROR_NOT_SUPPORTED at
 * anira_handler_create and at prepare (drop the name, keep the layout). Together with
 * anira_model_config_set_tensor_layout this is the per-entry tensor record, the JSON
 * file's models[].tensors.
 * @param config The config.
 * @param model_index An entry.
 * @param canonical Your canonical name of the tensor (the spec's name); the spec may be added
 *        later, the name is resolved at prepare.
 * @param export_name The export's name for that tensor, copied: ONNX Runtime the graph's input
 *        or output name; TFLite and LiteRT the signature key ("args_0",
 *        "output_0"), or the tensor name for a file without signatures; LibTorch
 *        the method's argument name (inputs only); ExecuTorch the tensor name when
 *        the export carries one.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range or a NULL or
 *         empty name.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_tensor_name(anira_model_config* config,
                                                                     uint32_t model_index,
                                                                     const char* canonical,
                                                                     const char* export_name) ANIRA_NOEXCEPT;

/**
 * @brief The axis order in which this entry's file holds the tensor you named canonical, when
 * it differs from the spec's (a TensorFlow export holding batch, time, channel where the
 * spec says batch, channel, time is {0, 2, 1}). A spec axis left out must have extent 1.
 * A layout that moves only axes of extent 1 is a view: the same bytes with other dims,
 * at no cost. One that moves an axis of another extent is a transpose, refused at
 * prepare in this pre-release with ANIRA_ERROR_NOT_SUPPORTED. Agreement with the spec's
 * rank and extents is checked at prepare, and against the file where the engine reports
 * its dims.
 * @param config The config.
 * @param model_index An entry.
 * @param canonical Your canonical name of the tensor (the spec's name); resolved at prepare.
 * @param axes ndim entries, copied: axes[k] is the spec axis (an index into
 *        anira_tensor_spec_set_axis's order, each at most once) that this entry's file
 *        holds at position k, or ANIRA_AXIS_INSERT for an axis of extent 1 the file has
 *        and the spec does not. NULL with ndim 0 clears.
 * @param ndim 1..ANIRA_MAX_RANK, or 0 to clear.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an index out of range, a NULL or empty
 *         canonical, ndim > ANIRA_MAX_RANK, NULL axes with ndim > 0, a spec axis index >=
 *         ANIRA_MAX_RANK that is not ANIRA_AXIS_INSERT, or a spec axis listed twice.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_tensor_layout(anira_model_config* config,
                                                                       uint32_t model_index,
                                                                       const char* canonical,
                                                                       const uint32_t* axes,
                                                                       uint32_t ndim) ANIRA_NOEXCEPT;

/**
 * @brief Sets an extension on one model entry (host "model"), e.g. anira_ext_entry.
 * @param config The config.
 * @param model_index An entry.
 * @param ext The payload; deep-copied through the registry row.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext, plus ANIRA_ERROR_INVALID_ARGUMENT for an index out of
 *         range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_model_ext(anira_model_config* config,
                                                                   uint32_t model_index,
                                                                   const anira_ext_header* ext,
                                                                   anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin of anira_model_config_set_model_ext.
 * @param config The config.
 * @param model_index An entry.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text.
 * @param len Length of utf8 in bytes.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext_json, plus ANIRA_ERROR_INVALID_ARGUMENT for an index out
 *         of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_model_ext_json(anira_model_config* config,
                                                                        uint32_t model_index,
                                                                        const char* kind,
                                                                        const char* utf8,
                                                                        size_t len,
                                                                        anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Appends an input tensor spec (copied; the caller keeps ownership of spec). The order
 * of the add_input calls is the slot order an entry without a name record binds
 * positionally.
 * @param config The config.
 * @param spec The spec; copied.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a spec whose canonical
 *         name an input or output of this config already has.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_add_input(anira_model_config* config,
                                                               const anira_tensor_spec* spec) ANIRA_NOEXCEPT;

/**
 * @brief Appends an output tensor spec (copied). The order of the add_output calls is the slot
 * order an entry without a name record binds positionally.
 * @param config The config.
 * @param spec The spec; copied.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a spec whose canonical
 *         name an input or output of this config already has.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_add_output(anira_model_config* config,
                                                                const anira_tensor_spec* spec) ANIRA_NOEXCEPT;

/**
 * @brief The engine the handler starts on, the pair of anira_engine's pair rule: its first plan
 * in plan-table order, on the default provider when one is set
 * (anira_model_config_set_default_provider), so an engine with several plans (one entry
 * under several providers, or several entries) starts on the pinned provider. One rule
 * for both defaults (this one and anira_model_config_set_default_provider): what the
 * configuration alone decides is checked at anira_handler_create and at prepare,
 * ANIRA_ERROR_CONFIG for a default engine that names no model entry ("default_engine 'x'
 * names no model entry") and for a default provider no entry of the default engine could
 * run (every one pinned to another provider); whether a plan runs the default here is
 * the candidates' and the context's, and when none does the handler starts on the
 * default engine's first plan, else on plan 0, with one Warning at anira_handler_prepare
 * naming what was asked and the plan it starts on; never a refusal.
 * anira_handler_get_plan says which plan runs.
 * @param config The config.
 * @param engine A built-in engine, ANIRA_ENGINE_CUSTOM for a custom engine, or
 *        ANIRA_ENGINE_NONE = plan 0, the first plan of the table (default).
 * @param engine_id The custom engine's reverse-URI id, copied, beside ANIRA_ENGINE_CUSTOM; NULL
 *        beside a built-in engine and NONE.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, an unknown engine or a
 *         pair against the pair rule (an id beside a built-in engine or NONE,
 *         ANIRA_ENGINE_CUSTOM without an id or with an id without a '.').
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_default_engine(anira_model_config* config,
                                                                        anira_engine engine,
                                                                        const char* engine_id,
                                                                        anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The provider the handler starts on, beside the default engine: the handler starts on
 * the first plan in plan-table order whose engine is the default engine (any engine
 * without one) and whose provider is this one, so a default engine with several plans
 * (one entry under several providers, or several entries) starts on the pinned provider
 * rather than on the first of its plans. The rule of
 * anira_model_config_set_default_engine holds for both defaults: ANIRA_ERROR_CONFIG at
 * anira_handler_create when every entry of the default engine (every entry without one)
 * is pinned to another provider ("default_provider 'x' runs no model entry ..."; a
 * neutral entry may run on it); when no plan runs on it here (not a candidate, not
 * usable here) the handler starts as without it, with the one Warning at
 * anira_handler_prepare.
 * @param config The config.
 * @param provider A provider of the enum, or ANIRA_PROVIDER_CUSTOM beside a provider_id;
 *        ANIRA_PROVIDER_NONE (with a NULL provider_id) sets none (default).
 * @param provider_id A custom provider's name in the engine's own vocabulary (anira_provider),
 *        copied, beside ANIRA_PROVIDER_CUSTOM; NULL beside a provider of the enum.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config, a provider this header
 *         does not name, or a pair against the pair rule of anira_provider (a provider_id
 *         beside a provider other than ANIRA_PROVIDER_CUSTOM, CUSTOM without a provider_id or
 *         with an empty one).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_default_provider(anira_model_config* config,
                                                                          anira_provider provider,
                                                                          const char* provider_id) ANIRA_NOEXCEPT;

/**
 * @brief Whether the model carries state across inferences (v2's session_exclusive_processor).
 * @param config The config.
 * @param state STATELESS (default) or STATEFUL (session-exclusive, one inference at a time).
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown state.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_state(anira_model_config* config,
                                                               anira_model_state state) ANIRA_NOEXCEPT;

/**
 * @brief The ceiling within which the planner allocates pool instances (v2's
 * num_parallel_processors), and so the most inferences an Async handler of the model
 * runs at once (anira_contract_async_set_policy's parallel). Each instance is a full
 * copy of the model in memory; set 1 to keep one. A stateful model (or one with a
 * declared State pair) has no shared instance whatever it says: each of its handlers
 * runs on its own. The variants of one inference stage declare the same value, unless
 * their handler is exclusive (the form rule of anira_pipeline_add_inference).
 * @param config The config.
 * @param max_instances Memory ceiling of loaded model instances; >= 1, or ANIRA_INSTANCES_AUTO
 *        (the default): the thread count of the group that runs the handler's
 *        work.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for 0.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_max_instances(anira_model_config* config,
                                                                       uint32_t max_instances) ANIRA_NOEXCEPT;

/**
 * @brief The anchor: the tensor whose Time axis is the model's clock. A Hard contract's host
 * blocks and host rate (host_block_min, host_block_max, host_rate) and an Async
 * contract's window_max (anira_contract_async_set_window_max) are counted in its
 * elements, and every other tensor's time ratio is stated against it (v2's HostConfig
 * reference stream). A Streamed tensor, or under an Async contract a Buffer tensor with
 * a Time axis (an encoder-decoder anchors its target; a Buffer output's Time extent
 * follows the anchor's by its ratio). Default: the first Streamed input, else, for a
 * model without one (a generator), the first Streamed output, else, for a model without
 * a Streamed tensor, the first Buffer input with a Time axis; a model with none of them
 * (an image model) has no anchor and runs under an Async contract alone. Resolved when
 * the model is validated (anira_handler_create, anira_handler_prepare): a name that is
 * no tensor of this config, a Static or State tensor, a Buffer tensor without a Time
 * axis or with a data-dependent one (ANIRA_DATA_DEPENDENT) fails with
 * ANIRA_ERROR_CONFIG. Under a Hard contract a Buffer anchor, like every Buffer spec, is
 * refused first with ANIRA_ERROR_NOT_SUPPORTED (ANIRA_ROLE_BUFFER), and a model without
 * a Streamed tensor is ANIRA_ERROR_CONFIG.
 * @param config The config.
 * @param canonical Your canonical name of a Streamed tensor, or of a Buffer tensor with a Time
 *        axis, copied; NULL or empty restores the default.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_anchor(anira_model_config* config,
                                                                const char* canonical) ANIRA_NOEXCEPT;

/**
 * @brief Sets an extension on the whole config (host "model_config").
 * @param config The config.
 * @param ext The payload; deep-copied through the registry row.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_ext(anira_model_config* config,
                                                             const anira_ext_header* ext,
                                                             anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin of anira_model_config_set_ext.
 * @param config The config.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text.
 * @param len Length of utf8 in bytes.
 * @param err Nullable.
 * @return As anira_tensor_spec_set_ext_json.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_set_ext_json(anira_model_config* config,
                                                                  const char* kind,
                                                                  const char* utf8,
                                                                  size_t len,
                                                                  anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Destroys a model config; NULL-safe. Borrowed model bytes are released (their callback
 * fires) when the last carrier dies.
 * @param config The config, or NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API void ANIRA_CALL anira_model_config_destroy(anira_model_config* config) ANIRA_NOEXCEPT;

/**
 * @brief Creates job options with the defaults: no head trim, the tail flush unset (a NEW job
 * flushes, a CONTINUE job does not), ANIRA_PAD_REJECT for a job whose extent is no legal
 * window, ANIRA_JOB_STREAM_NEW, no wake (anira_job_options_set_on_end), no choice of the
 * job's own plan (the handler's selection). Build once, reuse across submits; never
 * mutate concurrently with a submit that reads it. A job's own variant or backend is an
 * extension on them that anira_handler_submit consumes itself (anira_ext_job_variant,
 * anira_ext_job_backend). An extension set on them (anira_job_options_set_ext,
 * _set_ext_json) that nothing consumes is no refusal of the submit: the submit hands out
 * the ticket, and the job ends ANIRA_TICKET_FAILED at its start, without an inference,
 * on the inference thread that would have run it (anira_handler_ticket_error:
 * ANIRA_ERROR_EXTENSION_UNCONSUMED); until then its ticket is pending, as every job's
 * is.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_create(anira_job_options** out,
                                                           anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Per-output head trim of an Async job's outputs: a Streamed output's destination holds
 * its stream from the trim on (the job's stream position of the trim is the
 * destination's first element), for each output in its own elements; a trim on an output
 * of another role changes nothing. Without a tail flush
 * (anira_job_options_set_tail_flush) the destination's tail past what the job's windows
 * wrote is zeros, and anira_handler_submit refuses a trim past the job's stream
 * (ANIRA_ERROR_CONFIG: it would drop every element the job makes). A continued stream
 * (ANIRA_JOB_STREAM_CONTINUE) takes the trims of its first job alone; its later jobs'
 * trims change nothing. Default: no trim, the raw stream (the model's own latency as
 * leading elements).
 * @param options The options.
 * @param count Number of trims: 0 for none, else one per output of the handler's model
 *        (anira_handler_submit refuses another count for a job with a Streamed tensor).
 * @param trims Elements to drop at the head of each output; -1 = that output's own latency (its
 *        spec's, anira_tensor_spec_set_latency: the output input-aligned). Copied.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL trims with count > 0, or a value
 *         below -1.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_head_trim(anira_job_options* options,
                                                                  uint32_t count,
                                                                  const int64_t* trims) ANIRA_NOEXCEPT;

/**
 * @brief ViewChunker reassembly semantics: whether the tail of a job is flushed through the
 * model. On, a job's stream runs past its end on zeros for as many elements of the
 * anchor as the largest head trim of a Streamed output with a destination takes
 * (anira_job_options_set_head_trim; by that output's time ratio, rounded up), so that
 * every trimmed destination is complete: with a trim of -1 the output input-aligned, the
 * model's latency flushed out. Off, the stream runs the job's own extent, and a trimmed
 * destination's tail past it is zeros. A trim of 0 (the default) flushes nothing either
 * way. Unset (the options' default), a NEW job flushes and a CONTINUE job does not: a
 * continued stream's last job asks for the flush, which runs the stream's rest and the
 * flush to their end, as a NEW job's windows run its stretch, and ends the stream
 * (anira_handler_submit).
 * @param options The options.
 * @param tail_flush Unset by default: a NEW job flushes, a CONTINUE job does not.
 * @return ANIRA_OK.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_tail_flush(anira_job_options* options,
                                                                   anira_bool tail_flush) ANIRA_NOEXCEPT;

/**
 * @brief What happens to a job whose extent is no legal window, a submitted buffer shorter than
 * the window minimum or off the window quantum's grid
 * (anira_tensor_spec_set_window_quantum): ANIRA_PAD_REJECT (the default) refuses it at
 * submit, ANIRA_PAD_ZEROS pads it with zeros up to the next legal window (staged), its
 * outputs trimmed back by their ratios (anira_handler_submit refuses it,
 * ANIRA_ERROR_CONFIG, over a data-dependent output with a Time axis the job sets, which
 * the engine writes at the padded window). For a job of a model with a Streamed tensor
 * this option decides on the job's extent alone: a job whose extent fits the largest
 * legal anchor hop and is no legal hop itself is refused under ANIRA_PAD_REJECT and runs
 * under ANIRA_PAD_ZEROS; the tail flush's zeros never make a job of a legal extent
 * illegal (a stream that fits the largest window runs in one shot at the next legal hop
 * at or above it), and a fixed window, and the last window of a longer job, always run
 * the stream's zeros past its end.
 * @param options The options.
 * @param policy REJECT (default) or ZEROS.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for an unknown policy.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_pad(anira_job_options* options,
                                                            anira_pad_policy policy) ANIRA_NOEXCEPT;

/**
 * @brief Whether a job starts its handler's stream or continues it. A NEW job's declared state
 * starts from zeros (a stateful model's State pairs, its engine's own state, the
 * processor's reset before its inference); a CONTINUE job runs with the state the
 * stream's previous job left, the stream being the handler's jobs from its latest NEW
 * one on, in the order they start. A stateful model's jobs start one at a time in submit
 * order (the order of the handler's queue, which concurrent submits enter one at a
 * time), so a stream's state passes from job to job in that order; the choice is taken
 * when the job starts, so a job cancelled before it ran, or one that failed before its
 * inference (an extension nothing consumes), leaves the stream as it was. Without
 * declared state (a stateless model) the choice changes nothing. A prepare starts the
 * stream over. A CONTINUE job whose plan differs from its stream's previous job's (a
 * selection changed between their submits) carries the declared state; the new plan's
 * engine starts its own state over. A CONTINUE job of a model whose Streamed anchor is
 * an input carries the Streamed history as well, its windows spanning jobs
 * (anira_handler_submit: continued jobs); a NEW job, and a continued one that flushes
 * its tail, ends that history, so the next continued job's windows start with zeros
 * while its declared state carries on. anira_ticket_info.sequence counts a continued
 * stream's windows; a continued job that ends cancelled or failed loses its windows'
 * output while the stream goes on (its input the history of the windows behind it, the
 * declared state as the windows that ran left it), and the job of the stream behind it
 * reports anira_ticket_info.discontinuity.
 * @param options The options.
 * @param stream ANIRA_JOB_STREAM_NEW (default) or ANIRA_JOB_STREAM_CONTINUE.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL options or an unknown value.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_stream(anira_job_options* options,
                                                               anira_job_stream stream) ANIRA_NOEXCEPT;

/**
 * @brief Sets a per-job extension (host "job"): borrowed, not copied, because submit is
 * ANIRA_NONBLOCKING and copies what it needs into the job record; one slot per kind, a
 * second set of a kind replacing the first and the kind's JSON form
 * (anira_job_options_set_ext_json). The submit consumes two kinds itself, the job's own
 * variant and backend (anira_ext_job_variant, anira_ext_job_backend, version 1), and
 * resolves the job's plan from them; a pair without a plan is the one refusal of the
 * submit an extension causes (ANIRA_ERROR_NOT_FOUND, no ticket: no job could run it),
 * and a record of the two that cannot be read is ANIRA_ERROR_INVALID_ARGUMENT. For every
 * other kind, and the two at another version, the consumed-or-fail check runs at submit
 * and fails the job, not the handler: the submit succeeds, and the job ends FAILED at
 * its start, without an inference, on the thread that ends it
 * (anira_handler_ticket_error: ANIRA_ERROR_EXTENSION_UNCONSUMED).
 * @param options The options.
 * @param ext The payload; BORROWED until every submit that reads the options has returned.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL or short header.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_ext(anira_job_options* options,
                                                            const anira_ext_header* ext) ANIRA_NOEXCEPT;

/**
 * @brief The JSON twin every config handle carries; the parsed payload is owned by the options.
 * One slot per kind across both forms: a set replaces the kind's record set by
 * anira_job_options_set_ext. The JSON forms of the job's own variant and backend are
 * their records' (anira_ext_job_variant, anira_ext_job_backend).
 * @param options The options.
 * @param kind The extension kind.
 * @param utf8 The extension object as JSON text.
 * @param len Length of utf8 in bytes.
 * @return ANIRA_OK, ANIRA_ERROR_INVALID_ARGUMENT for a NULL kind or text, ANIRA_ERROR_JSON for
 *         malformed text, ANIRA_ERROR_EXTENSION_VERSION for a known kind at an unregistered
 *         version.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_job_options_set_ext_json(anira_job_options* options,
                                                                 const char* kind,
                                                                 const char* utf8,
                                                                 size_t len) ANIRA_NOEXCEPT;

/**
 * @brief Destroys job options; NULL-safe.
 * @param options The options, or NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API void ANIRA_CALL anira_job_options_destroy(anira_job_options* options) ANIRA_NOEXCEPT;

/**
 * @brief Loads a model config from JSON text (section 8.1): an axis extent is a positive
 * integer, "dynamic" (ANIRA_DYNAMIC) or "data_dependent" (ANIRA_DATA_DEPENDENT), a
 * tensor's "window" is {"min": n, "max": n or "unbounded"} beside its "overlap", and its
 * "window_quantum" an integer >= 0 (anira_tensor_spec_set_window_quantum). A version 2
 * document is upgraded (section 8.4): the result carries the models, tensors and
 * scalars, holds back max_inference_time / warm_up / blocking_ratio as a legacy Hard
 * contract for anira_model_config_take_legacy_contract (blocking_ratio as its
 * driver_ratio, one-to-one up to 1, a larger one clamped to 1 with a Warning), logs one
 * warning per process, and returns ANIRA_SUCCESS_UPGRADED. Unknown keys are stored as
 * extensions and fail prepare by name.
 * @param utf8 The document text (a v3 model file, or a v2 document with an inference_config
 *        root).
 * @param len Length of utf8 in bytes.
 * @param base_dir Directory relative model paths resolve against (the joined path uses forward
 *        slashes on every platform; a rooted path stays as written), or NULL to keep
 *        every path as written.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK or ANIRA_SUCCESS_UPGRADED; ANIRA_ERROR_JSON with the key path and the
 *         offending value in err for malformed text, a wrong type, or a string outside a key's
 *         vocabulary; ANIRA_ERROR_EXTENSION_VERSION for a known extension at an unregistered
 *         version.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_from_json(const char* utf8,
                                                               size_t len,
                                                               const char* base_dir,
                                                               anira_model_config** out,
                                                               anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Reads a file and loads it as anira_model_config_from_json with base_dir = the file's
 * directory.
 * @param utf8_path Path of the file; its directory is the base_dir of the model paths.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return As anira_model_config_from_json, plus ANIRA_ERROR_NO_SUCH_FILE.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_from_json_file(const char* utf8_path,
                                                                    anira_model_config** out,
                                                                    anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Writes the config in v3 spelling (section 8.1), fixed key order; reading a v2 file and
 * writing it out is the migration tool. Bytes entries keep the path they were loaded
 * with.
 * @param config The config.
 * @param buf Receives the text, NUL-terminated; may be NULL with cap 0 to size.
 * @param cap Capacity of buf in bytes.
 * @param out_len Receives the text length without the NUL; always written.
 * @return ANIRA_OK, or ANIRA_ERROR_BUFFER_TOO_SMALL (out_len holds the required length) or
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or out_len; ANIRA_ERROR_NOT_SUPPORTED
 *         for a tensor of a dtype that has no word in a model file (one anira does not name).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_to_json(const anira_model_config* config,
                                                             char* buf,
                                                             size_t cap,
                                                             size_t* out_len) ANIRA_NOEXCEPT;

/**
 * @brief Hands out the Hard contract a version 2 upgrade held back (budget, warmup and driver
 * ratio, from blocking_ratio; no host blocks). Non-NULL only once after an upgrade: a
 * second call, or a v3 document, yields NULL.
 * @param config The config.
 * @param out Receives the contract (caller destroys it), or NULL when there is none.
 * @return ANIRA_OK, or ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or out.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_take_legacy_contract(anira_model_config* config,
                                                                          anira_contract** out) ANIRA_NOEXCEPT;

/**
 * @brief Loads a context config from JSON text (section 8.2). Device blocks in JSON imply
 * ANIRA_OWNERSHIP_OWNED; borrowed handles are code-only and patched afterwards with the
 * device setters. A version 2 document is upgraded (context_config; the bare log_level
 * key becomes log.level; one that names no wait_strategy keeps 2.x's default,
 * spin_backoff, where a version 3 file reads the platform's) and returns
 * ANIRA_SUCCESS_UPGRADED.
 * @param utf8 The document text (a v3 context file, or a v2 document with a context_config
 *        root).
 * @param len Length of utf8 in bytes.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK or ANIRA_SUCCESS_UPGRADED; ANIRA_ERROR_JSON with the key path for malformed
 *         text, a wrong type, an unknown vocabulary value or a 3.0 alpha key ("num_threads",
 *         "wait_strategy": the message names the new ones); ANIRA_ERROR_CONFIG for both thread
 *         groups "shared" or an idle wait beside a "shared" group.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_from_json(const char* utf8,
                                                                 size_t len,
                                                                 anira_context_config** out,
                                                                 anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief Writes the config in v3 spelling (section 8.2), fixed key order; the sink is code-only
 * and not written, device blocks are written without their borrowed handles.
 * @param config The config.
 * @param buf Receives the text, NUL-terminated; may be NULL with cap 0 to size.
 * @param cap Capacity of buf in bytes.
 * @param out_len Receives the text length without the NUL; always written.
 * @return ANIRA_OK, or ANIRA_ERROR_BUFFER_TOO_SMALL (out_len holds the required length) or
 *         ANIRA_ERROR_INVALID_ARGUMENT.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_to_json(const anira_context_config* config,
                                                               char* buf,
                                                               size_t cap,
                                                               size_t* out_len) ANIRA_NOEXCEPT;

/**
 * @brief Loads a contract from JSON text (section 8.3): budget is "measured" or {"ms": x},
 * warmup is "until_stable", "none" or {"fixed": n}, variant_state is "fresh" or "keep"
 * (anira_contract_hard_set_variant_state), host_block_quantum is a number, under the
 * setter's rule (anira_contract_hard_set_host_block_quantum; absent: none), driver_wait
 * is "blocking" or "spin_backoff" (anira_contract_hard_set_driver_wait; absent: the
 * platform's default, blocking natively and spin_backoff on WebAssembly), the async
 * object's window_max is an integer from 1 to 9007199254740991 or "unbounded"
 * (anira_contract_async_set_window_max; absent: unbounded); a file with both roots or
 * neither is ANIRA_ERROR_JSON. A version 2 document yields its legacy Hard contract
 * directly (ANIRA_SUCCESS_UPGRADED).
 * @param utf8 The document text: {"hard": {...}} or {"async": {...}} with an optional top-level
 *        edge_cost (the worst edge class allowed, by its word: "zero_copy", "copy",
 *        "unified_transfer" or "dedicated_transfer"; anira_contract_set_edge_cost; without
 *        the key no limit) and an optional top-level host_domains ({"<name>": "<domain
 *        word>"}, anira_contract_set_host_domain), or a v2 document.
 * @param len Length of utf8 in bytes.
 * @param out Receives the handle on success.
 * @param err Nullable.
 * @return ANIRA_OK or ANIRA_SUCCESS_UPGRADED, or ANIRA_ERROR_JSON with the key path.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.1
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_from_json(const char* utf8,
                                                           size_t len,
                                                           anira_contract** out,
                                                           anira_error* err) ANIRA_NOEXCEPT;

/**
 * @brief The canonical name the spec was created with.
 * @param spec The spec.
 * @return Object-owned; NULL for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const char* ANIRA_CALL anira_tensor_spec_name(const anira_tensor_spec* spec)
                                                        ANIRA_NOEXCEPT;

/**
 * @brief The element type the spec was created with: the model's.
 * @param spec The spec.
 * @return The dtype; 0, which is no dtype, for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_dtype ANIRA_CALL anira_tensor_spec_dtype(const anira_tensor_spec* spec)
                                                         ANIRA_NOEXCEPT;

/**
 * @brief The role the spec was created with.
 * @param spec The spec.
 * @return The role; ANIRA_ROLE_FORCE32, which is no role, for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_role ANIRA_CALL anira_tensor_spec_role(const anira_tensor_spec* spec)
                                                       ANIRA_NOEXCEPT;

/**
 * @brief The rank: one more than the highest axis anira_tensor_spec_set_axis set. An axis below
 * it that was never set is a hole, which anira_tensor_spec_axis reads as
 * {ANIRA_AXIS_ANY, 0}.
 * @param spec The spec.
 * @return The rank; 0 for a spec without axes and for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_tensor_spec_ndim(const anira_tensor_spec* spec) ANIRA_NOEXCEPT;

/**
 * @brief One axis as anira_tensor_spec_set_axis stored it. A hole below the rank reads
 * {ANIRA_AXIS_ANY, 0}, the value of an axis never set.
 * @param spec The spec.
 * @param i The axis, below anira_tensor_spec_ndim.
 * @param tag Receives the axis tag.
 * @param extent Receives the extent, ANIRA_DYNAMIC where it was set so.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec, a NULL out-parameter or an
 *         axis at or beyond the rank.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_axis(const anira_tensor_spec* spec,
                                                         uint32_t i,
                                                         anira_axis_tag* tag,
                                                         int64_t* extent) ANIRA_NOEXCEPT;

/**
 * @brief The window as anira_tensor_spec_set_window stored it; 0, 0, 0 until it ran, on every
 * role. Never the window a validation derives for a spec without one: that one is the
 * plan report's (anira_plan_slot.window).
 * @param spec The spec.
 * @param window_min Receives the smallest legal Time extent.
 * @param window_max Receives the largest, or ANIRA_UNBOUNDED.
 * @param overlap Receives the overlap of consecutive windows.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a NULL out-parameter.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_window(const anira_tensor_spec* spec,
                                                           int64_t* window_min,
                                                           int64_t* window_max,
                                                           int64_t* overlap) ANIRA_NOEXCEPT;

/**
 * @brief The window quantum as anira_tensor_spec_set_window_quantum or the model file's
 * "window_quantum" stored it; 0 (none) when never set.
 * @param spec The spec.
 * @return The quantum; 0 for a spec without one and for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API int64_t ANIRA_CALL anira_tensor_spec_window_quantum(const anira_tensor_spec* spec)
                                                              ANIRA_NOEXCEPT;

/**
 * @brief The time ratio as anira_tensor_spec_set_time_ratio stored it.
 * @param spec The spec.
 * @param num Receives the numerator.
 * @param den Receives the denominator; (0, 0) = derive.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL spec or a NULL out-parameter.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_tensor_spec_time_ratio(const anira_tensor_spec* spec,
                                                               int64_t* num,
                                                               int64_t* den) ANIRA_NOEXCEPT;

/**
 * @brief The model-internal latency anira_tensor_spec_set_latency stored.
 * @param spec The spec.
 * @return The latency in elements; 0 for a spec without one and for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API int64_t ANIRA_CALL anira_tensor_spec_latency(const anira_tensor_spec* spec)
                                                       ANIRA_NOEXCEPT;

/**
 * @brief The canonical name of the State output a State input is fed from
 * (anira_tensor_spec_set_state_source).
 * @param spec The spec.
 * @return Object-owned; NULL for a spec without one and for a NULL spec.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const char* ANIRA_CALL anira_tensor_spec_state_source(const anira_tensor_spec* spec)
                                                                ANIRA_NOEXCEPT;

/**
 * @brief The number of input specs, State specs included.
 * @param config The config.
 * @return The count; 0 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_model_config_num_inputs(const anira_model_config* config)
                                                            ANIRA_NOEXCEPT;

/**
 * @brief The number of output specs, State specs included.
 * @param config The config.
 * @return The count; 0 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_model_config_num_outputs(const anira_model_config* config)
                                                             ANIRA_NOEXCEPT;

/**
 * @brief The config's own copy of an input spec (anira_model_config_add_input copied it), for
 * the anira_tensor_spec getters only: never a spec to set or to destroy. Valid until the
 * config's next anira_model_config_add_input or anira_model_config_add_output, which
 * moves its specs, or its destruction.
 * @param config The config.
 * @param index The slot: the spec's position in the input list.
 * @return Object-owned; NULL for a NULL config or an index out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const anira_tensor_spec* ANIRA_CALL anira_model_config_input(const anira_model_config* config,
                                                                       uint32_t index) ANIRA_NOEXCEPT;

/**
 * @brief The output twin of anira_model_config_input, with the same lifetime.
 * @param config The config.
 * @param index The slot: the spec's position in the output list.
 * @return Object-owned; NULL for a NULL config or an index out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const anira_tensor_spec* ANIRA_CALL anira_model_config_output(const anira_model_config* config,
                                                                        uint32_t index) ANIRA_NOEXCEPT;

/**
 * @brief The pair anira_model_config_set_default_engine stored. A status getter of the
 * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
 * be NULL when the caller wants the value alone, and the id comes back NULL unless the
 * value is CUSTOM (the pair rule).
 * @param config The config.
 * @param engine Receives the default engine; ANIRA_ENGINE_NONE for none (plan 0),
 *        ANIRA_ENGINE_CUSTOM for a custom one.
 * @param engine_id Receives the custom default's id (object-owned, valid until the config is
 *        mutated or destroyed), NULL else; or NULL.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a NULL engine.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_default_engine(const anira_model_config* config,
                                                                    anira_engine* engine,
                                                                    const char** engine_id) ANIRA_NOEXCEPT;

/**
 * @brief The pair anira_model_config_set_default_provider stored. A status getter of the
 * read-back: its out-parameters are written on ANIRA_OK only; the id out-parameter may
 * be NULL when the caller wants the value alone, and the id comes back NULL unless the
 * value is CUSTOM (the pair rule).
 * @param config The config.
 * @param provider Receives the default provider; ANIRA_PROVIDER_NONE for none,
 *        ANIRA_PROVIDER_CUSTOM for a custom one.
 * @param provider_id Receives the custom default provider's name (object-owned, valid until the
 *        config is mutated or destroyed), NULL else; or NULL.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or a NULL provider.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_default_provider(const anira_model_config* config,
                                                                      anira_provider* provider,
                                                                      const char** provider_id) ANIRA_NOEXCEPT;

/**
 * @brief The state as anira_model_config_set_state stored it; a config with a declared State
 * pair runs as ANIRA_MODEL_STATEFUL whatever it reads.
 * @param config The config.
 * @return The state; ANIRA_MODEL_STATE_FORCE32, which is no state, for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_model_state ANIRA_CALL anira_model_config_state(const anira_model_config* config)
                                                                ANIRA_NOEXCEPT;

/**
 * @brief The instance limit anira_model_config_set_max_instances stored, unresolved:
 * ANIRA_INSTANCES_AUTO when never set (the handler resolves it to the thread count of
 * the group that runs its work when it is prepared; anira_engine_load_info.instances
 * reports the resolved count).
 * @param config The config.
 * @return The limit, at least 1, or ANIRA_INSTANCES_AUTO; 0 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_model_config_max_instances(const anira_model_config* config)
                                                               ANIRA_NOEXCEPT;

/**
 * @brief The anchor's canonical name as anira_model_config_set_anchor wrote it, unresolved:
 * whether it names a tensor that may be the anchor is validation's question
 * (anira_handler_create, anira_handler_prepare).
 * @param config The config.
 * @return Object-owned; NULL for the default anchor and for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const char* ANIRA_CALL anira_model_config_anchor(const anira_model_config* config)
                                                           ANIRA_NOEXCEPT;

/**
 * @brief The export's name of the tensor in the entry's tensor record
 * (anira_model_config_set_tensor_name, the JSON file's models[].tensors).
 * @param config The config.
 * @param model_index An entry.
 * @param canonical The tensor's canonical name.
 * @return Object-owned; NULL when the entry binds the tensor positionally, and for a NULL
 *         config or canonical or an index out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const char* ANIRA_CALL anira_model_config_tensor_name(const anira_model_config* config,
                                                                uint32_t model_index,
                                                                const char* canonical) ANIRA_NOEXCEPT;

/**
 * @brief The axis order of the tensor in the entry's tensor record, with the count protocol of
 * anira_handler_get_latencies.
 * @param config The config.
 * @param model_index An entry.
 * @param canonical The tensor's canonical name.
 * @param count In: the capacity of axes; out: the length of the layout, 0 when the entry holds
 *        the tensor in the spec's order.
 * @param axes Receives the layout as anira_model_config_set_tensor_layout stored it (per
 *        position of the file, a spec axis or ANIRA_AXIS_INSERT); or NULL to ask for the
 *        length.
 * @return ANIRA_OK, count 0 for a tensor without a layout; ANIRA_INCOMPLETE when axes is too
 *         short (count holds the length, the first capacity entries are written);
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL config or count, an index out of range, or a
 *         NULL or empty canonical.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_model_config_tensor_layout(const anira_model_config* config,
                                                                   uint32_t model_index,
                                                                   const char* canonical,
                                                                   uint32_t* count,
                                                                   uint32_t* axes) ANIRA_NOEXCEPT;

/**
 * @brief The typed record of a known extension kind on one entry (host "model"), set as a
 * struct or as JSON alike: the header of the kind's payload, read within
 * header->struct_size (for "entry", ((const anira_ext_entry*)header)->name). The record
 * and its strings are object-owned, valid until the entry's next set of that kind or the
 * config's destruction.
 * @param config The config.
 * @param model_index An entry.
 * @param kind The extension kind, e.g. "entry".
 * @return Object-owned; NULL for a kind the entry does not carry, for a kind this build does
 *         not register (stored for prepare to name), and for a NULL config or kind or an index
 *         out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API const anira_ext_header* ANIRA_CALL anira_model_config_model_ext(const anira_model_config* config,
                                                                          uint32_t model_index,
                                                                          const char* kind) ANIRA_NOEXCEPT;

/**
 * @brief The host blocks as anira_contract_create_hard or anira_contract_hard_set_host_blocks
 * stored them; 0, 0, 0 on the legacy contract of a version 2 upgrade until set.
 * @param contract A Hard contract.
 * @param host_block_min Receives the smallest block as stored, a fractional one included.
 * @param host_block_max Receives the largest block as stored.
 * @param host_rate Receives the host rate.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a NULL out-parameter.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_host_blocks(const anira_contract* contract,
                                                                  double* host_block_min,
                                                                  double* host_block_max,
                                                                  double* host_rate) ANIRA_NOEXCEPT;

/**
 * @brief The quantum of the host block range as anira_contract_hard_set_host_block_quantum or
 * the contract file's "host_block_quantum" stored it: 0, the default, when none is
 * declared.
 * @param contract A Hard contract.
 * @param host_block_quantum Receives the quantum as stored; 0 when none is declared.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_host_block_quantum(const anira_contract* contract,
                                                                         double* host_block_quantum) ANIRA_NOEXCEPT;

/**
 * @brief The budget as anira_contract_hard_set_budget stored it.
 * @param contract A Hard contract.
 * @param kind Receives the budget kind.
 * @param explicit_ms Receives the explicit budget in milliseconds; 0 unless the kind is
 *        ANIRA_BUDGET_EXPLICIT.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_budget(const anira_contract* contract,
                                                             anira_budget_kind* kind,
                                                             double* explicit_ms) ANIRA_NOEXCEPT;

/**
 * @brief The warmup as anira_contract_hard_set_warmup stored it.
 * @param contract A Hard contract.
 * @param mode Receives the warmup mode.
 * @param iterations Receives the iterations; 0 unless the mode is ANIRA_WARMUP_FIXED.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_warmup(const anira_contract* contract,
                                                             anira_warmup_mode* mode,
                                                             uint32_t* iterations) ANIRA_NOEXCEPT;

/**
 * @brief The miss policy as anira_contract_hard_set_on_miss stored it.
 * @param contract A Hard contract.
 * @param policy Receives the miss policy.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_on_miss(const anira_contract* contract,
                                                              anira_miss_policy* policy) ANIRA_NOEXCEPT;

/**
 * @brief The pair anira_contract_hard_set_miss_fn stored, whatever the policy; a contract file
 * carries none.
 * @param contract A Hard contract.
 * @param fn Receives the backup function; NULL when none is set.
 * @param user_data Receives its user_data; NULL when no function is set.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_miss_fn(const anira_contract* contract,
                                                              anira_miss_fn* fn,
                                                              void** user_data) ANIRA_NOEXCEPT;

/**
 * @brief The driver ratio as anira_contract_hard_set_driver_ratio stored it:
 * ANIRA_DRIVER_RATIO_AUTO when never set (a prepare resolves it;
 * anira_handler_get_driver_ratio answers what it resolved to).
 * @param contract A Hard contract.
 * @param ratio Receives the driver ratio.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_driver_ratio(const anira_contract* contract,
                                                                   double* ratio) ANIRA_NOEXCEPT;

/**
 * @brief The driver thread's wait strategy as anira_contract_hard_set_driver_wait stored it:
 * the platform's default when never set, ANIRA_WAIT_BLOCKING natively and
 * ANIRA_WAIT_SPIN_BACKOFF on WebAssembly (a BLOCKING set there is resolved by the
 * prepare; the plan slots' wait_strategy reports what it resolved to).
 * @param contract A Hard contract.
 * @param wait Receives the strategy.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_driver_wait(const anira_contract* contract,
                                                                  anira_wait_strategy* wait) ANIRA_NOEXCEPT;

/**
 * @brief The number of tensors anira_contract_hard_set_ring_dtype (or a contract file's
 * ring_dtypes) named; every other tensor's ring dtype is its spec's dtype.
 * @param contract A Hard contract.
 * @return The count; 0 on an Async contract and for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_contract_hard_num_ring_dtypes(const anira_contract* contract)
                                                                  ANIRA_NOEXCEPT;

/**
 * @brief One ring dtype the contract names, enumerated by index in bytewise order of the
 * canonical names: what lists what was set. A name it does not list streams its spec's
 * dtype, which the contract does not know (a contract has no model), so a lookup by name
 * could not answer it.
 * @param contract A Hard contract.
 * @param index Below anira_contract_hard_num_ring_dtypes.
 * @param canonical Receives the tensor's canonical name (object-owned).
 * @param dtype Receives its ring dtype.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL out-parameter or an index
 *         out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_ring_dtype(const anira_contract* contract,
                                                                 uint32_t index,
                                                                 const char** canonical,
                                                                 anira_dtype* dtype) ANIRA_NOEXCEPT;

/**
 * @brief The number of outputs anira_contract_hard_set_latency (or a contract file's latencies)
 * named; every other output keeps the computed figure.
 * @param contract A Hard contract.
 * @return The count; 0 on an Async contract and for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API uint32_t ANIRA_CALL anira_contract_hard_num_latencies(const anira_contract* contract)
                                                                ANIRA_NOEXCEPT;

/**
 * @brief One declared stream latency the contract names, enumerated by index in bytewise order
 * of the canonical names, the shape of anira_contract_hard_ring_dtype.
 * @param contract A Hard contract.
 * @param index Below anira_contract_hard_num_latencies.
 * @param canonical Receives the output's canonical name (object-owned).
 * @param samples Receives its declared stream latency in samples.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on an Async contract;
 *         ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract, a NULL out-parameter or an index
 *         out of range.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_latency(const anira_contract* contract,
                                                              uint32_t index,
                                                              const char** canonical,
                                                              uint32_t* samples) ANIRA_NOEXCEPT;

/**
 * @brief The state of a variant switch as anira_contract_hard_set_variant_state or the JSON key
 * "variant_state" stored it; ANIRA_VARIANT_STATE_FRESH when never set.
 * @param contract A Hard contract.
 * @param state Receives the state of a variant switch.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_variant_state(const anira_contract* contract,
                                                                    anira_variant_state* state) ANIRA_NOEXCEPT;

/**
 * @brief The execution as anira_contract_hard_set_execution or the JSON key "execution" stored
 * it; ANIRA_EXECUTION_AUTO when never set. What a prepared handler runs is
 * anira_handler_get_execution's to say.
 * @param contract A Hard contract.
 * @param execution Receives the execution.
 * @return As anira_contract_hard_host_blocks.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.4
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_hard_execution(const anira_contract* contract,
                                                                anira_execution* execution) ANIRA_NOEXCEPT;

/**
 * @brief The per-job deadline as anira_contract_async_set_deadline or the contract file's
 * "deadline_ms" stored it: -1 (none, the offline posture) when never set.
 * @param contract An Async contract.
 * @param deadline_ms Receives the relative deadline in milliseconds as stored; a negative value
 *        is none.
 * @return ANIRA_OK; ANIRA_ERROR_WRONG_CONTRACT on a Hard contract; ANIRA_ERROR_INVALID_ARGUMENT
 *         for a NULL contract or a NULL out-parameter.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_deadline(const anira_contract* contract,
                                                                double* deadline_ms) ANIRA_NOEXCEPT;

/**
 * @brief The scheduling policy as anira_contract_async_set_policy or the contract file's
 * "on_late", "parallel" and "max_tickets" stored it: ANIRA_LATE_FINISH, 0 and 0 when
 * never set. An auto value stays 0 here: a prepare resolves it.
 * @param contract An Async contract.
 * @param on_late Receives the late policy.
 * @param parallel Receives parallel as stored; 0 (auto) when never set.
 * @param max_tickets Receives max_tickets as stored; 0 (auto) when never set.
 * @return As anira_contract_async_deadline.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_policy(const anira_contract* contract,
                                                              anira_late_policy* on_late,
                                                              uint32_t* parallel,
                                                              uint32_t* max_tickets) ANIRA_NOEXCEPT;

/**
 * @brief The limit on one inference of a job as anira_contract_async_set_window_max or the
 * contract file's "window_max" stored it: ANIRA_UNBOUNDED (no limit) when never set.
 * @param contract An Async contract.
 * @param window_max Receives the limit in anchor elements as stored; ANIRA_UNBOUNDED for none.
 * @return As anira_contract_async_deadline.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_window_max(const anira_contract* contract,
                                                                  int64_t* window_max) ANIRA_NOEXCEPT;

/**
 * @brief The host's block maximum as anira_contract_async_set_host_block_max or the contract
 * file's "host_block_max" stored it: 0 (none) when never set.
 * @param contract An Async contract.
 * @param host_block_max Receives the block maximum in anchor elements as stored; 0 for none.
 * @return As anira_contract_async_deadline.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_async_host_block_max(const anira_contract* contract,
                                                                      int64_t* host_block_max) ANIRA_NOEXCEPT;

/**
 * @brief The edge cost anira_contract_set_edge_cost stored: the worst edge class a plan may
 * take, ANIRA_EDGE_UNKNOWN for no limit (even unknown edges allowed).
 * @param contract Either contract kind.
 * @return The class; ANIRA_EDGE_UNKNOWN, the default (no limit), for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_edge_class ANIRA_CALL anira_contract_edge_cost(const anira_contract* contract)
                                                               ANIRA_NOEXCEPT;

/**
 * @brief The scheduling class and value as anira_contract_set_scheduling or the contract file's
 * "scheduling" stored them: ANIRA_SCHEDULING_AUTO and 0 when never set. AUTO stays AUTO
 * here; what a prepared handler runs with is anira_handler_get_scheduling's to say.
 * @param contract Either contract kind.
 * @param policy Receives the scheduling class as stored.
 * @param value Receives its value as stored: the priority, the nice value, or 0 under AUTO.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL contract or a NULL out-parameter.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_contract_scheduling(const anira_contract* contract,
                                                            anira_scheduling* policy,
                                                            int32_t* value) ANIRA_NOEXCEPT;

/**
 * @brief The realtime threads' count as anira_context_config_set_realtime_threads (or a context
 * file's "realtime_threads") stored it, unresolved.
 * @param config The config.
 * @return The count: a number, 0, ANIRA_THREADS_SHARED, or ANIRA_THREADS_AUTO when never set; 0
 *         for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_context_config_realtime_threads(const anira_context_config* config)
                                                                    ANIRA_NOEXCEPT;

/**
 * @brief How the realtime threads wait for work, as anira_context_config_set_realtime_idle_wait
 * (or a context file's "realtime_idle_wait") stored it.
 * @param config The config.
 * @return The idle wait as stored, the platform's default (BLOCKING natively, SPIN_BACKOFF on
 *         WebAssembly) when never set; ANIRA_WAIT_STRATEGY_FORCE32 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_wait_strategy ANIRA_CALL anira_context_config_realtime_idle_wait(const anira_context_config* config)
                                                                                 ANIRA_NOEXCEPT;

/**
 * @brief The normal threads' count as anira_context_config_set_normal_threads (or a context
 * file's "normal_threads") stored it, unresolved.
 * @param config The config.
 * @return The count: a number, 0, ANIRA_THREADS_SHARED, or ANIRA_THREADS_AUTO when never set; 0
 *         for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API uint32_t ANIRA_CALL anira_context_config_normal_threads(const anira_context_config* config)
                                                                  ANIRA_NOEXCEPT;

/**
 * @brief How the normal threads wait for work, as anira_context_config_set_normal_idle_wait (or
 * a context file's "normal_idle_wait") stored it.
 * @param config The config.
 * @return The idle wait as stored, the platform's default (BLOCKING natively, SPIN_BACKOFF on
 *         WebAssembly) when never set; ANIRA_WAIT_STRATEGY_FORCE32 for NULL.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_wait_strategy ANIRA_CALL anira_context_config_normal_idle_wait(const anira_context_config* config)
                                                                               ANIRA_NOEXCEPT;

/**
 * @brief The realtime threads' policy as anira_context_config_set_realtime_thread_policy (or a
 * context file's "realtime_thread_policy") stored it, unresolved: an AUTO field reads
 * back as AUTO.
 * @param config The config.
 * @param out Receives the policy as stored, every field AUTO when never set, written within its
 *        struct_size (set it before the call), which it keeps.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size below the
 *         record's fields.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_realtime_thread_policy(const anira_context_config* config,
                                                                              anira_thread_policy* out) ANIRA_NOEXCEPT;

/**
 * @brief The normal threads' policy as anira_context_config_set_normal_thread_policy (or a
 * context file's "normal_thread_policy") stored it, unresolved.
 * @param config The config.
 * @param out Receives the policy as stored, every field AUTO when never set, written within its
 *        struct_size (set it before the call), which it keeps.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size below the
 *         record's fields.
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.6
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_normal_thread_policy(const anira_context_config* config,
                                                                            anira_thread_policy* out) ANIRA_NOEXCEPT;

/**
 * @brief Every log field the config stores, in the record anira_context_config_set_log takes:
 * the sink and its user_data, the level, the drain mode and interval, the queue capacity
 * (clamped as the setters clamp it) and the flags.
 * @param config The config.
 * @param out Receives the log settings, written within its struct_size (set it before the
 *        call), which it keeps; abi_version receives this build's ANIRA_ABI_VERSION.
 * @return ANIRA_OK; ANIRA_ERROR_INVALID_ARGUMENT for a NULL argument or a struct_size below the
 *         three leading slots (struct_size, abi_version, user_data).
 * @par Thread contract
 * [main-thread]
 * @since ABI 0.2
 */
ANIRA_API anira_status ANIRA_CALL anira_context_config_log(const anira_context_config* config,
                                                           anira_log_desc* out) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_CONFIG_H */
