/*
 * anira/abi/enums.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_ENUMS_H
#define ANIRA_ABI_ENUMS_H

/**
 * @file enums.h
 * @brief Every enum and pinned sentinel of the C ABI.
 *
 * Every value is pinned independently of build options; every enum is a C enum with explicit
 * values and a _FORCE32 = 0x7fffffff terminator, appears as the enum type in parameters and as
 * uint32_t in struct fields, and is exactly four bytes. In C++ every enum, anira_status
 * (status.h) included, has the fixed underlying type int32_t (C keeps the plain enum, the same
 * four bytes): every int32_t is a value of it, and an entry point refuses one it does not know
 * as its documentation says. Engine and execution provider are two independent axes. Reserved
 * ranges are stated per enum.
 */

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief Boolean at the boundary: 0 is false, any other value true.
 */
typedef uint32_t anira_bool;

/**
 * @brief Packed element type: code | bits << 8 | lanes << 16, whose little-endian bytes are
 * exactly DLPack's DLDataType {uint8 code; uint8 bits; uint16 lanes}.
 */
typedef uint32_t anira_dtype;

/**
 * @brief A job ticket: slot in the low 16 bits, generation in the high 16; a value type, never
 * a heap object.
 */
typedef uint32_t anira_ticket;

/**
 * @brief The DLPack type codes carried in the low byte of an anira_dtype.
 */
#ifdef __cplusplus
typedef enum anira_dtype_code : int32_t {
#else
typedef enum anira_dtype_code {
#endif
    ANIRA_DTYPE_INT = 0,  /**< Signed integer. */
    ANIRA_DTYPE_UINT = 1,  /**< Unsigned integer. */
    ANIRA_DTYPE_FLOAT = 2,  /**< IEEE floating point. */
    ANIRA_DTYPE_OPAQUE = 3,  /**< Opaque handle. */
    ANIRA_DTYPE_BFLOAT = 4,  /**< bfloat. */
    ANIRA_DTYPE_COMPLEX = 5,  /**< Complex. */
    ANIRA_DTYPE_BOOL = 6,  /**< Boolean. */
    ANIRA_DTYPE_CODE_FORCE32 = 0x7fffffff
} anira_dtype_code;

/**
 * @brief Packs an anira_dtype from a DLPack code, a bit width and a lane count.
 */
#define ANIRA_MAKE_DTYPE(code, bits, lanes) ((uint32_t)(code) | ((uint32_t)(bits) << 8) | ((uint32_t)(lanes) << 16))

/**
 * @brief The anira_dtype_code of a packed dtype.
 */
#define ANIRA_DTYPE_CODE(d) ((d) & 0xffu)

/**
 * @brief The bit width of a packed dtype.
 */
#define ANIRA_DTYPE_BITS(d) (((d) >> 8) & 0xffu)

/**
 * @brief The lane count of a packed dtype.
 */
#define ANIRA_DTYPE_LANES(d) ((d) >> 16)

/**
 * @brief 32-bit float, one lane: the type of every 2.x stream and the only one
 * anira_tensor_data_f32 returns.
 */
#define ANIRA_DTYPE_F32 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 32, 1)

/**
 * @brief 64-bit float, one lane.
 */
#define ANIRA_DTYPE_F64 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 64, 1)

/**
 * @brief 16-bit float.
 */
#define ANIRA_DTYPE_F16 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 16, 1)

/**
 * @brief bfloat16.
 */
#define ANIRA_DTYPE_BF16 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_BFLOAT, 16, 1)

/**
 * @brief Signed 8-bit integer.
 */
#define ANIRA_DTYPE_I8 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_INT, 8, 1)

/**
 * @brief Unsigned 8-bit integer.
 */
#define ANIRA_DTYPE_U8 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_UINT, 8, 1)

/**
 * @brief Signed 16-bit integer.
 */
#define ANIRA_DTYPE_I16 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_INT, 16, 1)

/**
 * @brief Signed 32-bit integer.
 */
#define ANIRA_DTYPE_I32 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_INT, 32, 1)

/**
 * @brief Signed 64-bit integer.
 */
#define ANIRA_DTYPE_I64 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_INT, 64, 1)

/**
 * @brief 8-bit boolean.
 */
#define ANIRA_DTYPE_BOOL8 ANIRA_MAKE_DTYPE(ANIRA_DTYPE_BOOL, 8, 1)

/**
 * @brief Maximum tensor rank: the axis arrays of anira_tensor and anira_tensor_spec hold this
 * many entries.
 */
#define ANIRA_MAX_RANK 8

/**
 * @brief A spec extent set by the job: the Time extent of each call or job, within the tensor's
 * window (anira_tensor_spec_set_window), which the anchor hops of a Hard session give
 * each call (a flexible window needs an engine with ANIRA_ENGINE_FLAG_DYNAMIC_TIME) and
 * an Async job carries. Legal on the Time axis of a Streamed or Buffer spec only;
 * ANIRA_DATA_DEPENDENT is an output's extent the model decides.
 */
#define ANIRA_DYNAMIC ((int64_t)-1)

/**
 * @brief A spec extent the model decides while it runs (a detector's box count, a sequence
 * generated inside one call): legal on one axis of a Buffer output, of any tag, through
 * anira_tensor_spec_set_axis, and the model file's "data_dependent". Such an output has
 * no time ratio (its extent follows no anchor), and a data-dependent Time axis has no
 * window and no window quantum (the job sets none of it). Validation refuses,
 * ANIRA_ERROR_CONFIG naming the tensor, the marker on an input, on another role and on a
 * second axis of one output, a time ratio on such an output, and a window or a window
 * quantum above 1 on a data-dependent Time axis. Under an Async contract the
 * destination's extent on that axis is the job's capacity, every other axis checked at
 * submit: the runtime allocates the output, anira copies the produced elements into the
 * destination pitched (element [i, j] of the result is the destination's element [i, j],
 * each row's produced elements at its front, the rest untouched) and records the
 * produced extent, and a result past the capacity fails the job with
 * ANIRA_ERROR_CAPACITY, the needed extent in the message, nothing truncated. ONNX
 * Runtime and LibTorch return such an output (the plan row's slot: ANIRA_EDGE_COPY,
 * ANIRA_MOVER_ANIRA); TensorFlow Lite, LiteRT, ExecuTorch and a registered engine refuse
 * the marker at prepare, ANIRA_ERROR_NOT_SUPPORTED naming the engine. A Hard contract
 * refuses every Buffer spec at prepare.
 */
#define ANIRA_DATA_DEPENDENT ((int64_t)-2)

/**
 * @brief window_max without an upper limit: a tensor spec's (anira_tensor_spec_set_window), or
 * an Async contract's (anira_contract_async_set_window_max).
 */
#define ANIRA_UNBOUNDED ((int64_t)-1)

/**
 * @brief Where a tensor's bytes live. Values 13..63 are reserved for later domains; every arm
 * named here is pinned now even where no engine reads it before M4.
 */
#ifdef __cplusplus
typedef enum anira_domain : int32_t {
#else
typedef enum anira_domain {
#endif
    ANIRA_DOMAIN_HOST = 0,  /**< Pageable host memory. */
    ANIRA_DOMAIN_HOST_PINNED = 1,  /**< Page-locked host memory. */
    ANIRA_DOMAIN_CUDA = 2,  /**< CUDA device memory. */
    ANIRA_DOMAIN_GL_BUFFER = 3,  /**< An OpenGL buffer object. */
    ANIRA_DOMAIN_VULKAN_BUFFER = 4,  /**< A VkBuffer with its VkDeviceMemory. */
    ANIRA_DOMAIN_OPAQUE_FD = 5,  /**< Exported opaque memory (fd, or the NT handle on Windows). */
    ANIRA_DOMAIN_METAL_BUFFER = 6,  /**< An id<MTLBuffer>. */
    ANIRA_DOMAIN_WGPU_BUFFER = 7,  /**< A WGPUBuffer of the context's Dawn device. */
    ANIRA_DOMAIN_DMABUF = 8,  /**< Exported buffer memory as a dma-buf. */
    ANIRA_DOMAIN_IOSURFACE = 9,  /**< An IOSurfaceRef, plane 0, byte-image encoded. */
    ANIRA_DOMAIN_AHARDWAREBUFFER = 10,  /**< An AHardwareBuffer* (BLOB). */
    ANIRA_DOMAIN_D3D12 = 11,  /**< An ID3D12Resource*. */
    /**
     * Reserved: the Frame side of a FrameToTensor edge (section 1a); nothing consumes it at
     * v3.0.0.
     */
    ANIRA_DOMAIN_FRAME = 12,
    ANIRA_DOMAIN_FORCE32 = 0x7fffffff
} anira_domain;

/**
 * @brief The kind of fence an anira_sync_token carries; NONE means the data is already visible.
 */
#ifdef __cplusplus
typedef enum anira_sync_kind : int32_t {
#else
typedef enum anira_sync_kind {
#endif
    ANIRA_SYNC_NONE = 0,  /**< No fence: the data is visible. */
    /**
     * Complete when the producing queue reaches it; a same-queue consumer waits for nothing.
     */
    ANIRA_SYNC_QUEUE_ORDERED = 1,
    ANIRA_SYNC_CUDA_EVENT = 2,  /**< A cudaEvent_t. */
    ANIRA_SYNC_VK_TIMELINE = 3,  /**< A Vulkan timeline semaphore plus value. */
    ANIRA_SYNC_GL_SYNC = 4,  /**< A GLsync. */
    /**
     * A sync_file fd (dma-buf / AHardwareBuffer world); owned by the token.
     */
    ANIRA_SYNC_SYNC_FILE_FD = 5,
    /**
     * A Vulkan semaphore exported OPAQUE_FD, the only fence CUDA imports; owned by the token.
     */
    ANIRA_SYNC_OPAQUE_FD_SEMAPHORE = 6,
    ANIRA_SYNC_MTL_SHARED_EVENT = 7,  /**< An id<MTLSharedEvent> plus value. */
    ANIRA_SYNC_D3D12_FENCE = 8,  /**< An ID3D12Fence* plus value. */
    ANIRA_SYNC_KIND_FORCE32 = 0x7fffffff
} anira_sync_kind;

/**
 * @brief Bit flags of anira_tensor::flags.
 */
#ifdef __cplusplus
typedef enum anira_tensor_flags : int32_t {
#else
typedef enum anira_tensor_flags {
#endif
    ANIRA_TENSOR_READ_ONLY = 1,  /**< The producer will not write; anira must not either. */
    ANIRA_TENSOR_DISCARD_CONTENTS = 2,  /**< The previous contents need not be preserved. */
    ANIRA_TENSOR_HOST_COHERENT = 4,  /**< Host writes are visible without an explicit flush. */
    /**
     * The memory is handle.planes: one pointer per plane of axis 0 (shape[0] planes) instead of
     * one block. strides[0] is ignored; the strides from axis 1 on and byte_offset apply inside
     * each plane. A boundary representation of host memory (ANIRA_DOMAIN_HOST,
     * ANIRA_DOMAIN_HOST_PINNED): only an entry whose own documentation says so accepts it,
     * every other consumer and every other domain refuses it with ANIRA_ERROR_NOT_SUPPORTED.
     */
    ANIRA_TENSOR_PLANAR = 8,
    ANIRA_TENSOR_FLAGS_FORCE32 = 0x7fffffff
} anira_tensor_flags;

/**
 * @brief Identifies a record for anira_sizeof (M2): the seven Tier-1 PODs and the enumerated
 * Tier-2 records. Ids 0x0001xxxx are reserved for extension payloads, 0x0004xxxx for
 * Emscripten-only structs. The document pins 1..3 and 7..11; 4..6 follow its Tier-1
 * table order, and 12 is the engine context that arrived with anira/abi/engine.h.
 */
#ifdef __cplusplus
typedef enum anira_struct_id : int32_t {
#else
typedef enum anira_struct_id {
#endif
    ANIRA_STRUCT_TENSOR = 1,  /**< anira_tensor (216 bytes). */
    ANIRA_STRUCT_SYNC_TOKEN = 2,  /**< anira_sync_token (24 bytes). */
    ANIRA_STRUCT_MEMORY_HANDLE = 3,  /**< anira_memory_handle (24 bytes). */
    ANIRA_STRUCT_PROCESSOR_CTX = 4,  /**< anira_processor_ctx (64 bytes). */
    ANIRA_STRUCT_LOG_RECORD = 5,  /**< anira_log_record (56 bytes). */
    ANIRA_STRUCT_ERROR = 6,  /**< anira_error (520 bytes). */
    ANIRA_STRUCT_EDGE_INFO = 7,  /**< anira_edge_info (Tier 2). */
    ANIRA_STRUCT_PLAN_SLOT = 8,  /**< anira_plan_slot (Tier 2). */
    ANIRA_STRUCT_PLAN_EXT = 9,  /**< anira_plan_ext (Tier 2). */
    ANIRA_STRUCT_PLAN_INFO = 10,  /**< anira_plan_info (Tier 2). */
    ANIRA_STRUCT_BACKEND_ID = 11,  /**< anira_backend_id (Tier 2). */
    ANIRA_STRUCT_ENGINE_CTX = 12,  /**< anira_engine_ctx (64 bytes). */
    ANIRA_STRUCT_PLAN_QUERY = 13,  /**< anira_plan_query (Tier 2). */
    ANIRA_STRUCT_ID_FORCE32 = 0x7fffffff
} anira_struct_id;

/**
 * @brief The container of a Frame (section 1a; values reserved at v3.0.0, consumed by
 * abi/draft/frame.h).
 */
#ifdef __cplusplus
typedef enum anira_container : int32_t {
#else
typedef enum anira_container {
#endif
    ANIRA_CONTAINER_DMABUF = 0,  /**< dma-buf planes. */
    ANIRA_CONTAINER_AHARDWAREBUFFER = 1,  /**< AHardwareBuffer. */
    ANIRA_CONTAINER_IOSURFACE = 2,  /**< IOSurface / CVPixelBuffer. */
    ANIRA_CONTAINER_DXGI = 3,  /**< DXGI shared resource. */
    ANIRA_CONTAINER_VK_IMAGE = 4,  /**< VkImage. */
    ANIRA_CONTAINER_GL_TEXTURE = 5,  /**< GL texture. */
    ANIRA_CONTAINER_WGPU_TEXTURE = 6,  /**< WGPUTexture. */
    ANIRA_CONTAINER_MTL_TEXTURE = 7,  /**< id<MTLTexture>. */
    ANIRA_CONTAINER_HOST = 8,  /**< Host planes. */
    ANIRA_CONTAINER_FORCE32 = 0x7fffffff
} anira_container;

/**
 * @brief A DRM-style fourcc code from four characters.
 */
#define ANIRA_FOURCC(a, b, c, d) ((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | ((uint32_t)(d) << 24))

/**
 * @brief Pixel formats of a Frame; every value is the literal DRM fourcc constant of the format
 * the name abbreviates.
 */
#ifdef __cplusplus
typedef enum anira_pixel_format : int32_t {
#else
typedef enum anira_pixel_format {
#endif
    ANIRA_PIXEL_NV12 = 0x3231564e,  /**< ANIRA_FOURCC('N','V','1','2'). */
    ANIRA_PIXEL_YUYV = 0x56595559,  /**< ANIRA_FOURCC('Y','U','Y','V'). */
    ANIRA_PIXEL_UYVY = 0x59565955,  /**< ANIRA_FOURCC('U','Y','V','Y'). */
    ANIRA_PIXEL_R8 = 0x20203852,  /**< ANIRA_FOURCC('R','8',' ',' '). */
    ANIRA_PIXEL_RGBA8 = 0x34324152,  /**< ANIRA_FOURCC('R','A','2','4'). */
    ANIRA_PIXEL_BGRA8 = 0x34324142,  /**< ANIRA_FOURCC('B','A','2','4'). */
    ANIRA_PIXEL_XRGB8 = 0x34325258,  /**< ANIRA_FOURCC('X','R','2','4'). */
    ANIRA_PIXEL_FORMAT_FORCE32 = 0x7fffffff
} anira_pixel_format;

/**
 * @brief YCbCr matrix of a Frame.
 */
#ifdef __cplusplus
typedef enum anira_color_matrix : int32_t {
#else
typedef enum anira_color_matrix {
#endif
    ANIRA_COLOR_BT601 = 0,  /**< BT.601. */
    ANIRA_COLOR_BT709 = 1,  /**< BT.709. */
    ANIRA_COLOR_BT2020 = 2,  /**< BT.2020. */
    ANIRA_COLOR_MATRIX_FORCE32 = 0x7fffffff
} anira_color_matrix;

/**
 * @brief Sample range of a Frame.
 */
#ifdef __cplusplus
typedef enum anira_color_range : int32_t {
#else
typedef enum anira_color_range {
#endif
    ANIRA_RANGE_LIMITED = 0,  /**< Limited (video) range. */
    ANIRA_RANGE_FULL = 1,  /**< Full range. */
    ANIRA_COLOR_RANGE_FORCE32 = 0x7fffffff
} anira_color_range;

/**
 * @brief The meaning of one axis of a tensor spec. Axis index order is model memory order (NCHW
 * vs NHWC is just axis order); chunkers find the Time axis by tag.
 */
#ifdef __cplusplus
typedef enum anira_axis_tag : int32_t {
#else
typedef enum anira_axis_tag {
#endif
    ANIRA_AXIS_BATCH = 0,  /**< Batch. */
    ANIRA_AXIS_CHANNEL = 1,  /**< Channel. */
    /**
     * Time: the axis a Streamed spec is consumed along, and the axis a Buffer spec's window
     * counts (anira_tensor_spec_set_window); the anchor's is the model's clock.
     */
    ANIRA_AXIS_TIME = 2,
    ANIRA_AXIS_HEIGHT = 3,  /**< Image height. */
    ANIRA_AXIS_WIDTH = 4,  /**< Image width. */
    ANIRA_AXIS_FEATURE = 5,  /**< Feature. */
    ANIRA_AXIS_ANY = 6,  /**< No semantics. */
    ANIRA_AXIS_TAG_FORCE32 = 0x7fffffff
} anira_axis_tag;

/**
 * @brief How a tensor spec is fed and drained.
 */
#ifdef __cplusplus
typedef enum anira_role : int32_t {
#else
typedef enum anira_role {
#endif
    /**
     * Has a Time axis consumed window-wise (inputs and outputs): a Hard handler's stream of
     * host blocks, through its ring; an Async job's whole stretch, cut into windows, each a
     * view of the job's tensor (anira_handler_submit).
     */
    ANIRA_ROLE_STREAMED = 0,
    /**
     * One inference per job: the job's whole tensor is the model tensor, never cut (a frame, an
     * image, a token sequence, a whole clip), a per-job payload of the Async contract. With a
     * Time axis its Time extent lies within the tensor's window (anira_tensor_spec_set_window,
     * overlap 0; without one declared, the window is derived as a Streamed tensor's: a fixed
     * Time extent T gives [T, T], ANIRA_DYNAMIC gives [1, ANIRA_UNBOUNDED]) and on its
     * quantum's grid (anira_tensor_spec_set_window_quantum), a job above the window refused at
     * submit; such a tensor may carry a time ratio, stated against the anchor, and may be the
     * anchor itself (anira_model_config_set_anchor). Without a Time axis, or with an
     * ANIRA_DATA_DEPENDENT one, it has no window, quantum or time ratio. A Buffer output may
     * declare one axis ANIRA_DATA_DEPENDENT. The spec is valid in a model config and a model
     * file; anira_handler_prepare refuses it under a Hard contract with
     * ANIRA_ERROR_NOT_SUPPORTED (a persistent side input under a Hard contract is
     * ANIRA_ROLE_STATIC).
     */
    ANIRA_ROLE_BUFFER = 1,
    /**
     * No time semantics: conditioning in, scalar or embedding out; one value per job.
     */
    ANIRA_ROLE_STATIC = 2,
    /**
     * Declared state: one half of a pair of a state input and a state output with equal dtype
     * and shape, paired by anira_tensor_spec_set_state_source on the input. anira keeps the
     * state in the handler, on the port of the state input, in the spec's shape and dtype (the
     * store of a Static tensor with another life), feeds it into the model input ahead of the
     * processor's before_inference and captures the model output into it behind the processor's
     * after_inference, on the inference thread; the value is zeroed at create and at prepare
     * and re-initialised by anira_handler_reset. A State spec may stand anywhere in its list
     * and has a slot like every other tensor, its position in the model config's list, but no
     * Hard entry carries it: a single form that names its slot is ANIRA_ERROR_INVALID_ARGUMENT,
     * and its position in an array of a _multi form must be the empty tensor (a rank of 1 or
     * more with an extent of 0). A processor sees it at the same slot. No Time axis, window,
     * time ratio or latency; the value takes the spec's dtype, like every model tensor.
     */
    ANIRA_ROLE_STATE = 3,
    ANIRA_ROLE_FORCE32 = 0x7fffffff
} anira_role;

/**
 * @brief The scheduling regime of a contract.
 */
#ifdef __cplusplus
typedef enum anira_contract_kind : int32_t {
#else
typedef enum anira_contract_kind {
#endif
    /**
     * Real-time: the host callback drives fixed or ranged blocks; the v2 regime.
     */
    ANIRA_CONTRACT_HARD = 1,
    ANIRA_CONTRACT_ASYNC = 2,  /**< Asynchronous: jobs with tickets, an optional deadline. */
    ANIRA_CONTRACT_KIND_FORCE32 = 0x7fffffff
} anira_contract_kind;

/**
 * @brief How a Hard contract's per-inference budget is set.
 */
#ifdef __cplusplus
typedef enum anira_budget_kind : int32_t {
#else
typedef enum anira_budget_kind {
#endif
    /**
     * What the warm-up pass measures at prepare (default): the slowest plan's figure, each
     * plan's the maximum of its last four inferences, without a margin; where the calls vary in
     * length (a flexible window), an estimate at or above every plan's at each window. Needs a
     * pass of at least one inference: ANIRA_WARMUP_NONE and FIXED 0 are ANIRA_ERROR_CONFIG at
     * prepare.
     */
    ANIRA_BUDGET_MEASURED = 0,
    /**
     * The explicit_ms of anira_contract_hard_set_budget; the v2 max_inference_time.
     */
    ANIRA_BUDGET_EXPLICIT = 1,
    ANIRA_BUDGET_KIND_FORCE32 = 0x7fffffff
} anira_budget_kind;

/**
 * @brief The warm-up pass of a Hard contract, at anira_handler_prepare: ordinary inferences of
 * every plan, in table order, through the handler's session on the inference threads,
 * each timed on the thread that runs it (the declared state's feed and capture, the
 * processor's before_inference and after_inference, the engine call; never pre_process
 * or post_process, never the wait for a thread or an instance). The warm-up pass also
 * measures the inference time; a measured budget is the maximum of its last four
 * inferences; under an explicit budget the timings are only reported. The session is
 * sized again after the pass, which starts the stream over: nothing of the pass reaches
 * the stream or a declared state. Apart from the pass, every executor of a built-in
 * engine runs one inference over its own scratch when it is made (at load, or at an
 * exclusive handler's prepare).
 */
#ifdef __cplusplus
typedef enum anira_warmup_mode : int32_t {
#else
typedef enum anira_warmup_mode {
#endif
    ANIRA_WARMUP_NONE = 0,  /**< No pass; legal only with an explicit budget. */
    /**
     * n inferences per plan at prepare (the v2 warm_up, which ran per instance at load). With
     * fewer than four the figure is the maximum of all n, the cold start included; UNTIL_STABLE
     * or n >= 5 leaves it out. FIXED 0 is NONE.
     */
    ANIRA_WARMUP_FIXED = 1,
    /**
     * Until the last four inference times all lie within 20 % of their median, or within one
     * step of the clock that took them when that is more, at most 32 inferences (default).
     */
    ANIRA_WARMUP_UNTIL_STABLE = 2,
    ANIRA_WARMUP_MODE_FORCE32 = 0x7fffffff
} anira_warmup_mode;

/**
 * @brief How a plan's warm-up pass ended at the prepare (anira_plan_info.warmup_outcome).
 */
#ifdef __cplusplus
typedef enum anira_warmup_outcome : int32_t {
#else
typedef enum anira_warmup_outcome {
#endif
    /**
     * No pass: ANIRA_WARMUP_NONE or FIXED 0 under an explicit budget. warmup_iterations,
     * measured_ms and median_ms are 0.
     */
    ANIRA_WARMUP_OUTCOME_NONE = 0,
    ANIRA_WARMUP_OUTCOME_FIXED = 1,  /**< ANIRA_WARMUP_FIXED ran its n inferences. */
    /**
     * ANIRA_WARMUP_UNTIL_STABLE stopped when the last four times agreed.
     */
    ANIRA_WARMUP_OUTCOME_STABLE = 2,
    /**
     * ANIRA_WARMUP_UNTIL_STABLE stopped at its 32nd inference without that; the figure is the
     * last four's maximum all the same, and the prepare logs a Warning.
     */
    ANIRA_WARMUP_OUTCOME_CAPPED = 3,
    /**
     * No pass at this prepare: the plan took the model's figure from an earlier prepare;
     * warmup_iterations, measured_ms and median_ms are that measurement's.
     */
    ANIRA_WARMUP_OUTCOME_REUSED = 4,
    ANIRA_WARMUP_OUTCOME_FORCE32 = 0x7fffffff
} anira_warmup_outcome;

/**
 * @brief Where a plan row's times of the processor's two inference hooks come from
 * (anira_plan_info.hook_source, beside before_inference_ms and after_inference_ms). It
 * also tells a hook the processor does not fill from a filled one that is faster than
 * one step of the clock: both read 0 ms.
 */
#ifdef __cplusplus
typedef enum anira_hook_source : int32_t {
#else
typedef enum anira_hook_source {
#endif
    /**
     * No hook times; before_inference_ms and after_inference_ms are 0. The pipeline has no
     * processor, or its processor fills neither before_inference nor after_inference; or the
     * plan has no measurement (ANIRA_WARMUP_OUTCOME_NONE).
     */
    ANIRA_HOOK_SOURCE_NONE = 0,
    /**
     * The warm-up pass of this prepare timed them, inside the inferences measured_ms is taken
     * from.
     */
    ANIRA_HOOK_SOURCE_MEASURED = 1,
    /**
     * No pass: they are part of the model's figure, which an earlier prepare measured with the
     * same inference hooks (ANIRA_WARMUP_OUTCOME_REUSED).
     */
    ANIRA_HOOK_SOURCE_REUSED = 2,
    /**
     * An estimate, for a plan anira_handler_add_variant brought: its pass runs beside the
     * playing stream and does not call the processor, so it measures the engine alone. Each
     * hook's time is the largest the handler's ready plans report for that hook (measured or
     * reused at the last prepare, or estimated from it by an earlier add), and measured_ms and
     * median_ms are the engine's pass plus both. Exact where the hooks take the same time for
     * every variant and backend; the next anira_handler_prepare measures the whole.
     */
    ANIRA_HOOK_SOURCE_ESTIMATED = 3,
    ANIRA_HOOK_SOURCE_FORCE32 = 0x7fffffff
} anira_hook_source;

/**
 * @brief Whether a plan keeps up with the stream on this machine (anira_plan_info.rt_verdict),
 * from its real-time factor over the inferences that run at once: under worker execution
 * the load, rt_factor / rt_parallel, the share of the session's parallel capacity one
 * hop's inference takes, and so under hybrid execution with rt_parallel k, the driver
 * thread beside the shared slots, where the verdict is the worse of that and the driver
 * thread's share (the largest share of a host block's period its ceil(c / k) inferences
 * of a call of c hops, or where the calls vary in length of c windows, each at most the
 * largest the estimate gives a length from the smallest window to the largest the call
 * can hold, and an idle inference thread's worst pickup, once per call, take, over the
 * blocks the inline load counts) against the resolved driver_ratio, as the inline load
 * is; under inline execution the inline load, the largest share of a host block's period
 * the inferences that block completes take on the driver thread, over every block of the
 * contract's range (rt_factor * max over the blocks b of P * ceil(b / P) / b, P the
 * anchor's hop, b in samples of the anchor: a range's two ends as they are and every
 * multiple of its quantum between them, the blocks the worker latency counts, the
 * quantum host_block_quantum or, without one, one anchor element, or host_block_min
 * where that is smaller; rt_factor * ceil(rho) / rho for a fixed block of rho hops, and
 * for a range from 1 sample the inference time over one sample's period; where the calls
 * vary in length, a flexible window, a block's inferences are its call's windows, each
 * at its own length's estimate (the line or the curve through the row's measured points,
 * anira_plan_info.measured_low_window and the five beside it): the largest sum of the
 * estimates over the windows a call forms from at most R - 1 + ceil(b) anchor elements,
 * R the smallest anchor hop, over the block's period, which a call of short windows
 * keeps below the largest window's time), against the resolved driver_ratio. An estimate
 * at prepare, measured under that moment's load: below the limit a likelihood, above it
 * a certainty. anira owns the thresholds, so every host applies the same rule; an
 * offline render, which does not run against the clock, is never gated by it.
 */
#ifdef __cplusplus
typedef enum anira_rt_verdict : int32_t {
#else
typedef enum anira_rt_verdict {
#endif
    /**
     * No pass and no measured figure (an explicit budget with ANIRA_WARMUP_NONE or FIXED 0):
     * rt_factor is the declared budget's, a statement about the contract, not the machine. An
     * Async plan without a figure: its contract has no deadline, or the plan is dynamic (its
     * jobs set their extents, or an output is data-dependent), which no warm-up measures and
     * admission never cancels; rt_factor is 0.
     */
    ANIRA_RT_UNMEASURED = 0,
    /**
     * Load below 0.75 (inline: below the driver_ratio): misses are unlikely while the machine
     * stays as it was at the prepare.
     */
    ANIRA_RT_COMFORTABLE = 1,
    /**
     * Load from 0.75 (inline: from the driver_ratio) to below 1: the stream keeps up on
     * average, but load the measurement could not see (other handlers, other applications, the
     * clock speed) can push it over: misses are likely under load; inline, the host's callback
     * may overrun.
     */
    ANIRA_RT_MARGINAL = 2,
    /**
     * Load 1 or more: the inference threads cannot finish the inferences the stream submits, so
     * misses are certain; the miss policy fills them. The session is sized for one host block's
     * burst; the prepare does not fail. Inline: a block's inferences take longer than its
     * period, so the host's callback will overrun (an xrun of its whole graph, which no miss
     * policy fills).
     */
    ANIRA_RT_NOT_REALTIME = 3,
    ANIRA_RT_VERDICT_FORCE32 = 0x7fffffff
} anira_rt_verdict;

/**
 * @brief Whether a plan of a handler's table runs (anira_plan_info.state). A plan's dense index
 * is its position in the table for as long as the handler stays prepared: a plan that
 * leaves the table keeps its row and its index, marked, so that no index a host holds
 * ever names another plan.
 */
#ifdef __cplusplus
typedef enum anira_plan_state : int32_t {
#else
typedef enum anira_plan_state {
#endif
    /**
     * The plan is loaded and prepared: anira_handler_set_plan, anira_handler_set_variant and
     * anira_handler_set_backend select it.
     */
    ANIRA_PLAN_READY = 0,
    /**
     * A plan of a variant anira_handler_remove_variant took out: its prepared handle is given
     * back and its model released. The row says what the plan was; anira_plan_report_find,
     * anira_handler_set_variant and anira_handler_set_backend skip it, and
     * anira_handler_set_plan on its index is ANIRA_ERROR_NOT_FOUND. The next
     * anira_handler_prepare builds a table without it.
     */
    ANIRA_PLAN_REMOVED = 1,
    ANIRA_PLAN_STATE_FORCE32 = 0x7fffffff
} anira_plan_state;

/**
 * @brief What a Hard contract delivers when an inference misses its deadline.
 */
#ifdef __cplusplus
typedef enum anira_miss_policy : int32_t {
#else
typedef enum anira_miss_policy {
#endif
    /**
     * Pass the input through (default); requires shape-compatible I/O along the anchored Time
     * axis.
     */
    ANIRA_MISS_BYPASS = 0,
    ANIRA_MISS_HOLD_LAST = 1,  /**< Repeat the last output. */
    ANIRA_MISS_ZEROS = 2,  /**< Deliver zeros. */
    /**
     * Call the contract's anira_miss_fn (anira_contract_hard_set_miss_fn), once per missed
     * block, to fill the outputs; zeros when it returns another status than ANIRA_OK. The
     * policy without a function is ANIRA_ERROR_CONFIG at prepare.
     */
    ANIRA_MISS_CALLBACK = 3,
    ANIRA_MISS_POLICY_FORCE32 = 0x7fffffff
} anira_miss_policy;

/**
 * @brief What a Hard handler's state is when the stream moves to another variant of its
 * inference stage (anira_contract_hard_set_variant_state): whether the new variant
 * starts from its initial state or continues from the state the stream holds. It applies
 * to the first chunk formed on a plan of another variant than the chunk before it; a
 * plan switch inside one variant (another backend of the same model) always keeps the
 * state.
 */
#ifdef __cplusplus
typedef enum anira_variant_state : int32_t {
#else
typedef enum anira_variant_state {
#endif
    /**
     * The new variant starts from its initial state (default): ahead of the inference of the
     * first chunk formed on it, every declared State pair is re-initialised to zeros and the
     * engine of that chunk's plan is reset (anira_engine_desc.reset, for an exclusive handler),
     * as at the first inference after anira_handler_reset. Chunks in flight are delivered: the
     * stream does not restart.
     */
    ANIRA_VARIANT_STATE_FRESH = 0,
    /**
     * Nothing is re-initialised: the new variant's first inference reads the declared State
     * pairs as the previous variant's last one left them, which the variants' one form makes
     * the same tensors.
     */
    ANIRA_VARIANT_STATE_KEEP = 1,
    ANIRA_VARIANT_STATE_FORCE32 = 0x7fffffff
} anira_variant_state;

/**
 * @brief Where a Hard handler's inferences run (anira_contract_hard_set_execution; the JSON key
 * "execution" of the hard object). The handler's, decided by anira_handler_prepare and
 * fixed until the next prepare: every plan of its table, the plans of every variant
 * included, runs in one execution, since the execution decides the latency and a handler
 * has one (anira_handler_get_execution, anira_plan_info.execution).
 */
#ifdef __cplusplus
typedef enum anira_execution : int32_t {
#else
typedef enum anira_execution {
#endif
    /**
     * The default: anira chooses at anira_handler_prepare, for the handler as a whole: inline
     * where every promise and every plan's figure allow it, worker otherwise; never refused.
     * The promises, checked before anything loads: every plan's engine sets
     * ANIRA_ENGINE_FLAG_REALTIME_SAFE (no built-in engine does; on WebAssembly a JavaScript
     * engine never counts, whatever flags it declared), and every filled inference hook
     * (before_inference, after_inference) has its bit in the processor's realtime_phases;
     * without one the handler runs worker, and nothing is built inline. The time rule: every
     * plan's inline load (anira_rt_verdict: the largest share of a host block's period the
     * inferences that block completes take, over every block from host_block_min to
     * host_block_max) is below the driver_ratio as inline resolves it (ANIRA_DRIVER_RATIO_AUTO:
     * 0.5). A range from 1 sample makes the inline load the inference time times the host rate:
     * at 48 kHz inline takes a model below 10.4 microseconds at the default ratio. The blocks
     * of a range are those the worker latency counts: its two ends and every multiple of its
     * quantum between them, host_block_quantum (anira_contract_hard_set_host_block_quantum) or,
     * without one, one anchor element, or host_block_min where that is smaller. The figure is
     * the plan's warm-up figure, the hooks included; without a warm-up the explicit budget.
     * Before anything is built every figure already known decides: the explicit budget, or a
     * plan's inline figure in the model's figure index (an earlier inline prepare of the model
     * and hooks); one that does not fit is worker, with nothing built inline, whatever the
     * other plans' figures. Where every known figure fits and the index lacks some, an inline
     * build's pass measures them on the preparing thread, and where a plan does not fit prepare
     * gives that build back and builds the handler once more as worker within the same call.
     * One Info record per prepare names the resolution and, for worker, the first reason (a
     * replaced inline build's included). A prepared handler's anira_handler_get_execution and
     * every plan row's execution say what it resolved, never AUTO; an unprepared or NULL
     * handler, which has no plan rows, reads AUTO from anira_handler_get_execution, as
     * anira_handler_get_driver_ratio answers ANIRA_DRIVER_RATIO_AUTO.
     */
    ANIRA_EXECUTION_AUTO = 0,
    /**
     * On the inference threads: the driver thread forms a call's chunks and hands them to the
     * inference threads, and the call that needs a chunk's samples collects it. The latency
     * carries the queue term (docs/sphinx/latency.rst), sized for the budget and, once per
     * call, an idle inference thread's worst pickup (the backoff schedule's longest sleep under
     * ANIRA_WAIT_SPIN_BACKOFF, one semaphore wake under ANIRA_WAIT_BLOCKING), a stateful
     * handler's too.
     */
    ANIRA_EXECUTION_WORKER = 1,
    /**
     * On the driver thread, inside the Hard entry that completes the hop: the call forms its
     * chunks (every pre_process first), runs each chunk's inference in order on an executor of
     * the handler's own (ANIRA_PREPARE_OWN_EXECUTOR at its prepare), then collects them, so the
     * block it pops is the one its own inferences produced. No inference thread runs, nothing
     * waits and the call's success path reads no clock; the latency drops the queue term. The
     * call takes its inferences' time on the host's thread, which the plan's verdict measures
     * against the driver_ratio (anira_rt_verdict). Forced on an engine that does not promise
     * ANIRA_ENGINE_FLAG_REALTIME_SAFE it runs all the same, with a Warning at prepare and at an
     * anira_handler_add_variant that adds such plans (a flexible window's plans excepted: an
     * inline or hybrid execution needs ANIRA_ENGINE_FLAG_DYNAMIC_TIME and
     * ANIRA_ENGINE_FLAG_REALTIME_SAFE for them, and refuses or drops a plan that lacks either,
     * ANIRA_ERROR_NOT_SUPPORTED).
     */
    ANIRA_EXECUTION_INLINE = 2,
    /**
     * As inline, a call's inferences shared with the inference threads: a call that runs
     * several inferences (several hops, or where the calls vary in length several windows)
     * offers every chunk but its first to the inference threads (on the session's ring of the
     * run list, in the order of priority and deadline anira_contract_set_scheduling describes),
     * and the driver thread claims and runs the chunks no inference thread has taken, on the
     * handler's own executor (ANIRA_PREPARE_OWN_EXECUTOR at its prepare, beside the shared
     * slots of the model's ordinary pooled load: an inference thread that claims a free slot
     * takes an offer, one that finds none leaves the chunk to the driver thread, and at the end
     * of the call the driver thread takes back the offers no inference thread claimed, so none
     * outlives its call). A call that runs one inference, or finds every inference thread busy,
     * runs exactly inline's work (the busy one reads the clock once, when it offers its first
     * chunk; one that runs one inference offers nothing and reads none): with every inference
     * thread busy a model that fits the host's callback only with their help overruns it, as a
     * forced inline handler of that model would. The latency is sized as a worker's from the
     * plan's figure and, once per call, an idle inference thread's worst pickup (the backoff
     * schedule's longest sleep under ANIRA_WAIT_SPIN_BACKOFF, one semaphore wake under
     * ANIRA_WAIT_BLOCKING), with the driver thread as one more parallel inference (k = 1 + the
     * model's shared slots, at most the inference threads) and the driver_ratio as its wait
     * share: inline's latency where a call's batch fits that share of the call, more by the
     * whole calls it needs otherwise, so a slow model costs latency, not misses. A call whose
     * block is not deliverable after its own share (over a range whose calls collect what they
     * submit, also one whose block is, while a chunk is in flight) waits for the oldest chunk
     * in flight by the contract's driver_wait, until its start plus driver_ratio times its
     * block's period (outside RealtimeSanitizer's scope, and it may read the clock); a chunk
     * not done by then is a miss (on_miss, ANIRA_MISSED), which only contention makes. The
     * verdict is the worse of a worker's of k parallel inferences and the driver thread's share
     * of a block against the driver_ratio (anira_rt_verdict). A stateful handler, a host block
     * range in which no call runs two inferences, and a context without inference threads of
     * its own resolve to ANIRA_EXECUTION_INLINE with an Info record; a WebAssembly build
     * refuses it at prepare (ANIRA_ERROR_NOT_SUPPORTED). Never chosen by anira on its own
     * (ANIRA_EXECUTION_AUTO never resolves to it).
     */
    ANIRA_EXECUTION_HYBRID = 3,
    ANIRA_EXECUTION_FORCE32 = 0x7fffffff
} anira_execution;

/**
 * @brief What an Async contract does with a job past its deadline.
 */
#ifdef __cplusplus
typedef enum anira_late_policy : int32_t {
#else
typedef enum anira_late_policy {
#endif
    /**
     * Run every window of the job to its end (default): a job that ends past its deadline ends
     * ANIRA_TICKET_LATE, one that ends within it ANIRA_TICKET_DONE.
     */
    ANIRA_LATE_FINISH = 0,
    /**
     * Cancel the job at its first chunk boundary past its deadline (the start of one of its
     * windows, its first included): ANIRA_TICKET_CANCELLED with ANIRA_ERROR_DEADLINE, the
     * windows before the boundary written and a running one finished; a job whose last window
     * ends past the deadline has no boundary left and ends ANIRA_TICKET_LATE. And at admission:
     * when a thread is about to start a job's first window, a job whose plan has a figure (one
     * window's inference, measured by the warm-up of a prepare under a contract deadline:
     * anira_plan_info.measured_ms) is cancelled if its projected end, now + figure *
     * ceil(windows / parallel), lies past its deadline, ANIRA_TICKET_CANCELLED with
     * ANIRA_ERROR_DEADLINE, no window run. A plan without a figure (a dynamic one, whose jobs
     * set their extents, or a contract without a deadline) is cancelled at boundaries only.
     */
    ANIRA_LATE_DROP = 1,
    ANIRA_LATE_POLICY_FORCE32 = 0x7fffffff
} anira_late_policy;

/**
 * @brief A handler's scheduling class (anira_contract_set_scheduling; the contract file's
 * "scheduling"), with its value: the order in which the inference threads take the
 * chunks of the handlers of a process, never an OS priority. The numbers order anira's
 * own run list only: neither reaches the kernel, and anira never interrupts a running
 * chunk. The threads' OS priority is the context's thread policy per group
 * (anira_context_config_set_realtime_thread_policy). Every chunk of a handler runs in
 * its one class, on the thread group of that class.
 */
#ifdef __cplusplus
typedef enum anira_scheduling : int32_t {
#else
typedef enum anira_scheduling {
#endif
    /**
     * The default, its value 0: resolved once, at anira_handler_prepare, from the contract
     * alone: a Hard contract to ANIRA_SCHEDULING_REALTIME at priority 80; an Async contract
     * with a deadline (anira_contract_async_set_deadline) to ANIRA_SCHEDULING_REALTIME at
     * priority 50, one without to ANIRA_SCHEDULING_NORMAL at nice 0. anira_contract_scheduling
     * reads AUTO back as stored; anira_handler_get_scheduling answers the resolved pair once
     * the handler is prepared.
     */
    ANIRA_SCHEDULING_AUTO = 0,
    /**
     * On the realtime threads, its value a priority from 1 to 99 (the range of sched(7), the
     * higher first): the handler with the highest priority goes first; within one priority the
     * chunk whose deadline comes first (a Hard chunk's is when the driver thread will collect
     * it: docs/sphinx/latency.rst, "A chunk's deadline"), then the handlers in turn. Two
     * differences from SCHED_FIFO: anira never interrupts a running chunk, and within one
     * priority the earliest deadline goes first where the kernel serves arrival order. A Hard
     * contract is always REALTIME.
     */
    ANIRA_SCHEDULING_REALTIME = 1,
    /**
     * On the normal threads, its value a nice value from -20 to 19: a weighted fair share of
     * the threads' time as the kernel's fair class weighs nice (nice 0 weighs 1024, each step
     * about 1.25 times less: nice 0 against nice 5 is about three to one). The handler that ran
     * least for its weight goes next; one back from idle starts level with the others, never
     * ahead for the time it was away. Where no thread serves NORMAL work alone (the normal
     * threads ANIRA_THREADS_SHARED; the realtime threads ANIRA_THREADS_SHARED, under which
     * every thread that serves NORMAL work serves REALTIME work too; or the normal threads 0
     * with a host's threads of both classes and none of ANIRA_THREAD_NORMAL alone), NORMAL work
     * runs on the threads that serve REALTIME work, behind it and within the Hard reserve, at
     * their OS class. An Async contract's only; a Hard contract refuses it
     * (ANIRA_ERROR_CONFIG).
     */
    ANIRA_SCHEDULING_NORMAL = 2,
    ANIRA_SCHEDULING_FORCE32 = 0x7fffffff
} anira_scheduling;

/**
 * @brief timeout_ms sentinel of the _wait twins: wait without limit, and for every inference in
 * flight, the call's own included (the v2 set_non_realtime behaviour).
 */
#define ANIRA_WAIT_FOREVER (-1.0)

/**
 * @brief driver_ratio sentinel and default (anira_contract_hard_set_driver_ratio): the share
 * left to the handler's execution, resolved when the handler is prepared: 0, no wait,
 * under worker execution; 0.5 under inline execution, the share ANIRA_EXECUTION_AUTO
 * judges inline by, and under hybrid execution, its wait.
 */
#define ANIRA_DRIVER_RATIO_AUTO (-1.0)

/**
 * @brief Who owns the device a descriptor names.
 */
#ifdef __cplusplus
typedef enum anira_ownership : int32_t {
#else
typedef enum anira_ownership {
#endif
    ANIRA_OWNERSHIP_BORROWED = 0,  /**< The user's handles; anira never destroys them. */
    ANIRA_OWNERSHIP_OWNED = 1,  /**< anira creates and destroys the device. */
    ANIRA_OWNERSHIP_FORCE32 = 0x7fffffff
} anira_ownership;

/**
 * @brief Who pumps a WebGPU device (ProcessEvents / WaitAny).
 */
#ifdef __cplusplus
typedef enum anira_exec_policy : int32_t {
#else
typedef enum anira_exec_policy {
#endif
    ANIRA_EXEC_WORKER = 0,  /**< anira's worker (default). */
    ANIRA_EXEC_USER_DRIVEN = 1,  /**< The user pumps. */
    ANIRA_EXEC_POLICY_FORCE32 = 0x7fffffff
} anira_exec_policy;

/**
 * @brief How anira reaches a GL context.
 */
#ifdef __cplusplus
typedef enum anira_gl_threads : int32_t {
#else
typedef enum anira_gl_threads {
#endif
    /**
     * Only inside allocate_* and submit, on the calling thread where the user's context is
     * current (default).
     */
    ANIRA_GL_CALLER_THREAD = 0,
    /**
     * A second context of the same share group that anira's worker makes current (additive).
     */
    ANIRA_GL_SHARED_CONTEXT = 1,
    ANIRA_GL_THREADS_FORCE32 = 0x7fffffff
} anira_gl_threads;

/**
 * @brief How a thread waits, the v2 WaitStrategy, under two kinds of setting: a thread group's
 * idle wait (anira_context_config_set_realtime_idle_wait,
 * anira_context_config_set_normal_idle_wait) is how an idle inference thread of the
 * group waits for work, and nothing else; the Hard contract's driver_wait
 * (anira_contract_hard_set_driver_wait) is how the driver thread waits for a result.
 */
#ifdef __cplusplus
typedef enum anira_wait_strategy : int32_t {
#else
typedef enum anira_wait_strategy {
#endif
    /**
     * Polling with a backoff: a few retries at once, then retries behind a CPU pause hint, then
     * a sleep before every retry (the measured schedule of the usage guide); a driver thread's
     * wait never sleeps past its deadline, and on WebAssembly it spins without a sleep. A
     * submit signals nothing: the idle wait for a host that keeps its driver thread free of
     * system calls. The default of every wait on WebAssembly.
     */
    ANIRA_WAIT_SPIN_BACKOFF = 0,
    /**
     * The backoff schedule's immediate and paused looks (a few microseconds, no sleep), then
     * asleep on a semaphore: an idle inference thread on a run list's (the REALTIME list's for
     * a thread that serves REALTIME work, NORMAL work riding there while such a thread serves
     * both; the NORMAL list's for a thread that serves NORMAL work alone), which counts the
     * chunks that may start now, so that a call that pushes such chunks wakes the threads
     * asleep there once, a system call on the pushing thread made only while a thread sleeps
     * there (on Apple platforms one semaphore_signal per thread woken; the driver thread,
     * outside RealtimeSanitizer's scope); the driver thread on the chunk's, which a completion
     * releases only for a registered waiter. The default of every wait natively (both thread
     * groups' idle waits and driver_wait); on WebAssembly neither the driver thread nor an
     * inference thread blocks.
     */
    ANIRA_WAIT_BLOCKING = 1,
    ANIRA_WAIT_STRATEGY_FORCE32 = 0x7fffffff
} anira_wait_strategy;

/**
 * @brief A thread group's portable OS level (anira_thread_policy.priority), tanh-lib's ladder:
 * what each level sets on Linux and Android, on Apple platforms and on Windows is the
 * table of the context guide's "How the inference threads are scheduled". The levels are
 * ordered from BACKGROUND up to REALTIME; the realtime group's level stays strictly
 * above the normal group's.
 */
#ifdef __cplusplus
typedef enum anira_thread_priority : int32_t {
#else
typedef enum anira_thread_priority {
#endif
    /**
     * The group's default: REALTIME for the realtime threads, NORMAL for the normal threads.
     */
    ANIRA_THREAD_PRIORITY_AUTO = 0,
    /**
     * SCHED_IDLE (where refused: SCHED_OTHER at nice 19), the background QoS class, Windows'
     * background mode.
     */
    ANIRA_THREAD_PRIORITY_BACKGROUND = 1,
    /**
     * SCHED_OTHER at nice 10, the utility QoS class, BELOW_NORMAL.
     */
    ANIRA_THREAD_PRIORITY_LOW = 2,
    /**
     * SCHED_OTHER at nice 0, set explicitly (a thread created from a SCHED_FIFO thread would
     * inherit it otherwise), the default QoS class, NORMAL. The normal threads' AUTO.
     */
    ANIRA_THREAD_PRIORITY_NORMAL = 3,
    /**
     * SCHED_OTHER at nice -5, the user-initiated QoS class, ABOVE_NORMAL.
     */
    ANIRA_THREAD_PRIORITY_HIGH = 4,
    /**
     * SCHED_OTHER at nice -10, the user-interactive QoS class, HIGHEST: also where a refused
     * REALTIME runs.
     */
    ANIRA_THREAD_PRIORITY_VERY_HIGH = 5,
    /**
     * SCHED_FIFO at linux_fifo_priority (4 by default: below JACK2's clients at 5, above every
     * thread that is not real-time), Apple's time-constraint policy, TIME_CRITICAL. The
     * realtime threads' AUTO. A system that refuses it (Linux without rtprio rights) runs the
     * thread at VERY_HIGH, with a Warning.
     */
    ANIRA_THREAD_PRIORITY_REALTIME = 6,
    ANIRA_THREAD_PRIORITY_FORCE32 = 0x7fffffff
} anira_thread_priority;

/**
 * @brief Log severity; the four v2 levels, numerically as the engines count them.
 */
#ifdef __cplusplus
typedef enum anira_log_level : int32_t {
#else
typedef enum anira_log_level {
#endif
    ANIRA_LOG_DEBUG = 0,  /**< Debug. */
    ANIRA_LOG_INFO = 1,  /**< Info. */
    ANIRA_LOG_WARNING = 2,  /**< Warning (the default level). */
    ANIRA_LOG_ERROR = 3,  /**< Error. */
    ANIRA_LOG_LEVEL_FORCE32 = 0x7fffffff
} anira_log_level;

/**
 * @brief Who drains the real-time log queue.
 */
#ifdef __cplusplus
typedef enum anira_log_drain : int32_t {
#else
typedef enum anira_log_drain {
#endif
    /**
     * anira's low-priority drain thread, every drain_interval_ms (default).
     */
    ANIRA_LOG_DRAIN_THREAD = 0,
    ANIRA_LOG_DRAIN_MANUAL = 1,  /**< The host, through anira_drain_log; forced on Wasm. */
    ANIRA_LOG_DRAIN_FORCE32 = 0x7fffffff
} anira_log_drain;

/**
 * @brief Where an edge takes a tensor's bytes (section 7). ANIRA_EDGE_ZERO_COPY to
 * ANIRA_EDGE_DEDICATED_TRANSFER are the cost scale, ordered by cost, so the worst edge
 * of a chain is the largest value and an edge of several moves has the class of its
 * worst. ANIRA_EDGE_UNKNOWN stands outside the scale and above it (the values between
 * are room for classes to come), so a chain or a plan with an unknown edge is unknown
 * and the worst-of-chain maximum still holds. The class covers the bytes from the slot's
 * memory until the engine computes on them, and back for outputs; layout transforms
 * inside a runtime's graph are not edges. Who executes the moves is the row's
 * anira_mover_flags bits, whether the edge exists its available flag (anira_edge_info).
 */
#ifdef __cplusplus
typedef enum anira_edge_class : int32_t {
#else
typedef enum anira_edge_class {
#endif
    /**
     * Nothing moves: the engine computes on the slot's own memory, a device on unified memory
     * included where its runtime wraps the slot's buffer.
     */
    ANIRA_EDGE_ZERO_COPY = 0,
    /**
     * A copy or pass within one domain, the CPU's or one device's, with no hand-over between
     * processors: a memcpy in host memory, a relayout or copy inside a device's memory.
     */
    ANIRA_EDGE_COPY = 1,
    /**
     * The bytes cross between the CPU's domain and a device's within one unified physical
     * memory (an Apple silicon GPU, an integrated GPU, a CPU device: ANIRA_MEMORY_UNIFIED): a
     * copy plus a hand-over between the processors (a submission, a fence, possibly cache
     * maintenance or a relayout), and no bus.
     */
    ANIRA_EDGE_UNIFIED_TRANSFER = 2,
    /**
     * The bytes cross a bus to or from dedicated memory: a DMA to or from a device's own memory
     * (a discrete GPU's VRAM, ANIRA_MEMORY_DEDICATED), a discrete device reading mapped host
     * memory, a copy between two devices.
     */
    ANIRA_EDGE_DEDICATED_TRANSFER = 3,
    /**
     * A crossing whose memory kind no probe could establish (ANIRA_MEMORY_UNKNOWN: the device's
     * API is missing or failed, the provider maps to no API anira can ask, the adapters a
     * self-choosing runtime picks among disagree), the reason saying "memory kind not probed"
     * and why. Outside the cost scale: every limit of the contract's edge cost refuses it, and
     * as the limit itself (anira_contract_set_edge_cost) it means no limit, even unknown edges
     * allowed.
     */
    ANIRA_EDGE_UNKNOWN = 255,
    ANIRA_EDGE_CLASS_FORCE32 = 0x7fffffff
} anira_edge_class;

/**
 * @brief Bit flags of anira_plan_slot::moved_by and anira_edge_info::moved_by: who executes an
 * edge's moves (section 7). The field holds an OR of them, ANIRA_MOVER_NONE when nothing
 * moves, both bits when anira and the runtime each move the bytes (the edge's class is
 * then the worse of the two moves).
 */
#ifdef __cplusplus
typedef enum anira_mover_flags : int32_t {
#else
typedef enum anira_mover_flags {
#endif
    ANIRA_MOVER_NONE = 0,  /**< No bit: nothing moves (ANIRA_EDGE_ZERO_COPY). */
    /**
     * anira's own code moves the bytes: an engine adapter's copy. The slots with this bit are
     * exactly the copies anira makes, the ones it counts and could remove.
     */
    ANIRA_MOVER_ANIRA = 1,
    /**
     * The engine's runtime moves the bytes: a copy its own API makes (a memory-planned
     * ExecuTorch input), the upload and readback of a device provider over host memory, or a
     * registered engine's code.
     */
    ANIRA_MOVER_ENGINE = 2,
    ANIRA_MOVER_FLAGS_FORCE32 = 0x7fffffff
} anira_mover_flags;

/**
 * @brief The rung a context probe reached for an edge (section 4).
 */
#ifdef __cplusplus
typedef enum anira_probe_rung : int32_t {
#else
typedef enum anira_probe_rung {
#endif
    ANIRA_RUNG_STATIC = 0,  /**< Compiled-in knowledge only. */
    ANIRA_RUNG_IDENTITY = 1,  /**< The device identified itself. */
    ANIRA_RUNG_FUNCTIONAL = 2,  /**< A round trip succeeded. */
    ANIRA_RUNG_FORCE32 = 0x7fffffff
} anira_probe_rung;

/**
 * @brief The physical memory a provider's device computes in, against the host's (section 7):
 * the fact a device provider's edge over host memory takes its class from. Asked of the
 * device's own API at run time, never inferred from a platform's name: Metal's
 * hasUnifiedMemory, the Vulkan device type cross-checked with its memory heaps, the CUDA
 * driver's CU_DEVICE_ATTRIBUTE_INTEGRATED, HIP's hipDeviceAttributeIntegrated, OpenCL's
 * CL_DEVICE_HOST_UNIFIED_MEMORY, D3D12's ARCHITECTURE.UMA; a browser exposes none.
 */
#ifdef __cplusplus
typedef enum anira_memory_kind : int32_t {
#else
typedef enum anira_memory_kind {
#endif
    /**
     * No probe established it: the device's API is missing or failed, the provider maps to no
     * API anira can ask (an NPU, a custom provider, the web), or the adapters a self-choosing
     * runtime picks among disagree. The edge is ANIRA_EDGE_UNKNOWN, which every limit of the
     * edge cost refuses.
     */
    ANIRA_MEMORY_UNKNOWN = 0,
    /**
     * The host's own physical memory: the CPU path, an integrated GPU, a CPU device. A crossing
     * between the CPU's domain and the device's is a unified transfer: a copy plus a hand-over
     * between the processors, no bus.
     */
    ANIRA_MEMORY_UNIFIED = 1,
    /**
     * Memory of the device's own across a bus (a discrete GPU's VRAM): a crossing to or from it
     * is a dedicated transfer over the bus.
     */
    ANIRA_MEMORY_DEDICATED = 2,
    ANIRA_MEMORY_FORCE32 = 0x7fffffff
} anira_memory_kind;

/**
 * @brief A thread group's count (anira_context_config_set_realtime_threads,
 * anira_context_config_set_normal_threads) and its default: the library's, resolved when
 * the core takes the config: the realtime threads half the hardware threads, at least
 * one; the normal threads the same count natively and ANIRA_THREADS_SHARED on
 * WebAssembly. A count of 0 starts none of the group: the host's threads that serve its
 * class (anira_inference_thread_create) are the ones there are.
 */
#define ANIRA_THREADS_AUTO 0xffffffffu

/**
 * @brief A thread group's count: the group has no threads of its own, and its work runs on the
 * other group's threads at that group's OS class, REALTIME work first. At most one group
 * is SHARED, and a SHARED group takes no idle wait (anira_context_create and the context
 * file refuse both with ANIRA_ERROR_CONFIG). A realtime SHARED suits a host that may not
 * hold real-time threads (a container without the right to them, an offline tool): every
 * Hard handler's work then runs on the normal threads, which the kernel schedules as any
 * other thread, so a Hard prepare logs a Warning (the latency is sized with the pickup
 * margin of the normal threads' idle wait, which counts an idle thread that wakes at
 * once). A normal SHARED saves threads (the normal group's default on WebAssembly) and
 * runs NORMAL work on the realtime threads, at the real-time OS class, within the
 * threads the Hard reserve leaves (anira_contract_async_set_policy).
 */
#define ANIRA_THREADS_SHARED 0xfffffffeu

/**
 * @brief anira_thread_policy.linux_nice left to the level: outside -20 to 19, since nice 0 is a
 * value of its own. ANIRA_THREAD_POLICY_INIT holds it.
 */
#define ANIRA_NICE_AUTO 0x7fffffff

/**
 * @brief max_instances sentinel and default: as many shared instances of a stateless model as
 * the thread group that runs the handler's work has threads (for REALTIME work, every
 * Hard handler's and a REALTIME Async handler's, the realtime threads, or the normal
 * threads under a realtime ANIRA_THREADS_SHARED; for NORMAL work, a NORMAL Async
 * handler's, the normal threads, or the realtime threads under a normal
 * ANIRA_THREADS_SHARED; at least 1; 1 when the host brings that group's threads),
 * resolved at the prepare that loads the model. A group that grows later leaves the
 * count as it was: fewer instances than threads, never more. Every instance is a full
 * copy of the model in memory.
 */
#define ANIRA_INSTANCES_AUTO 0xffffffffu

/**
 * @brief Log flag: switch the platform sink (stderr, logcat, os_log) off while this context
 * lives.
 */
#define ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK 1u

/**
 * @brief Log flag: every failed status of every C entry also emits one Error record whose text
 * is the anira_error message prefixed by the entry and the status (the boundary trace,
 * for an application that swallowed the status and a developer who only has the device
 * log). Off by default on every platform. Held while a context that set it lives,
 * counted across contexts; in this pre-release the process-wide switch is
 * anira::capi::set_trace_failures.
 */
#define ANIRA_LOG_FLAG_TRACE_FAILURES 2u

/**
 * @brief Whether a model carries state across inferences.
 */
#ifdef __cplusplus
typedef enum anira_model_state : int32_t {
#else
typedef enum anira_model_state {
#endif
    ANIRA_MODEL_STATELESS = 0,  /**< Stateless (default). */
    /**
     * Stateful: session-exclusive, one inference at a time (an Async contract's parallel is 1);
     * the v2 session_exclusive_processor. A model with a declared state pair (ANIRA_ROLE_STATE)
     * runs this way whatever it says here.
     */
    ANIRA_MODEL_STATEFUL = 1,
    ANIRA_MODEL_STATE_FORCE32 = 0x7fffffff
} anira_model_state;

/**
 * @brief Whether model bytes handed to a config are copied or borrowed.
 */
#ifdef __cplusplus
typedef enum anira_bytes_ownership : int32_t {
#else
typedef enum anira_bytes_ownership {
#endif
    ANIRA_BYTES_COPY = 0,  /**< Copied into the config. */
    /**
     * Borrowed until the last carrier dies (the plugin default for embedded blobs); the release
     * callback fires once.
     */
    ANIRA_BYTES_BORROW = 1,
    ANIRA_BYTES_OWNERSHIP_FORCE32 = 0x7fffffff
} anira_bytes_ownership;

/**
 * @brief In the axes of anira_model_config_set_tensor_layout: an axis of extent 1 that the
 * entry's file has and the spec does not (a TensorFlow export's rank-3 scalar against a
 * rank-1 spec).
 */
#define ANIRA_AXIS_INSERT 0xffffffffu

/**
 * @brief The state of an Async job: PENDING from its submit until anira ends it, then one of
 * the four end states, which is final (the job has ended: its outputs are written and
 * anira no longer touches the host's memory).
 */
#ifdef __cplusplus
typedef enum anira_ticket_status : int32_t {
#else
typedef enum anira_ticket_status {
#endif
    ANIRA_TICKET_PENDING = 0,  /**< Submitted, not ended. */
    ANIRA_TICKET_DONE = 1,  /**< Completed, within its deadline or without one. */
    /**
     * Completed past its deadline, its outputs written: judged by its end
     * (anira_ticket_info.end_ms past deadline_ms), under ANIRA_LATE_FINISH, and under
     * ANIRA_LATE_DROP for a job whose last window ended past it (no chunk boundary was left to
     * cancel it at).
     */
    ANIRA_TICKET_LATE = 2,
    /**
     * Cancelled before it completed: by ANIRA_LATE_DROP at a chunk boundary or at admission
     * (ANIRA_ERROR_DEADLINE), by the host's anira_handler_ticket_cancel, by the removal of its
     * variant (ANIRA_ERROR_NOT_FOUND), or by a prepare or destroy of the handler with the job
     * outstanding (ANIRA_ERROR_INVALID_STATE); anira_handler_ticket_error has the reason.
     */
    ANIRA_TICKET_CANCELLED = 3,
    /**
     * Failed: a processor phase, the engine or a refusal at run time;
     * anira_handler_ticket_error has the reason.
     */
    ANIRA_TICKET_FAILED = 4,
    ANIRA_TICKET_STATUS_FORCE32 = 0x7fffffff
} anira_ticket_status;

/**
 * @brief What happens to a job whose extent is no legal window: below the window minimum, or
 * off the window quantum's grid (anira_tensor_spec_set_window_quantum).
 */
#ifdef __cplusplus
typedef enum anira_pad_policy : int32_t {
#else
typedef enum anira_pad_policy {
#endif
    ANIRA_PAD_REJECT = 0,  /**< Refuse the job (default). */
    ANIRA_PAD_ZEROS = 1,  /**< Pad with zeros up to the next legal window. */
    ANIRA_PAD_POLICY_FORCE32 = 0x7fffffff
} anira_pad_policy;

/**
 * @brief Where an Async job's declared state starts (anira_job_options_set_stream): a stateful
 * model's State pairs, an engine's own state and the processor's reset.
 */
#ifdef __cplusplus
typedef enum anira_job_stream : int32_t {
#else
typedef enum anira_job_stream {
#endif
    /**
     * The job starts a stream (default): the declared state starts from zeros at its inference.
     */
    ANIRA_JOB_STREAM_NEW = 0,
    /**
     * The job continues the handler's stream: it runs with the declared state the stream's
     * previous job left, a stateful model's jobs starting one at a time in submit order. The
     * first job of a prepare continues nothing and starts from zeros. A job of a model whose
     * Streamed anchor is an input carries the Streamed history too: its Streamed inputs go into
     * the stream's ring at submit and its windows span jobs (anira_handler_submit).
     */
    ANIRA_JOB_STREAM_CONTINUE = 1,
    ANIRA_JOB_STREAM_FORCE32 = 0x7fffffff
} anira_job_stream;

/**
 * @brief The ticket value that names no job; every failed submit writes it.
 */
#define ANIRA_TICKET_INVALID 0u

/**
 * @brief Inference engine, one of the two independent backend axes. Values after
 * ANIRA_ENGINE_TFLITE and below ANIRA_ENGINE_CUSTOM are reserved for later built-in
 * engines, which are appended after TFLITE and never renumber CUSTOM. The pair rule,
 * wherever an engine is named (a model entry, the default engine, anira_backend_id,
 * anira_plan_info, anira_edge_info, anira_provider_option_set, anira_processor_ctx): the
 * engine_id is non-NULL if and only if the engine is ANIRA_ENGINE_CUSTOM. A built-in
 * engine is its value with a NULL id; a custom engine (anira_custom_engine_create, added
 * to a pipeline with anira_pipeline_add_engine) is ANIRA_ENGINE_CUSTOM with its
 * reverse-URI id (a processor reads it with anira_processor_engine); ANIRA_ENGINE_NONE
 * names no engine and takes no id. A setter refuses any other combination with
 * ANIRA_ERROR_INVALID_ARGUMENT.
 */
#ifdef __cplusplus
typedef enum anira_engine : int32_t {
#else
typedef enum anira_engine {
#endif
    /**
     * No engine; as a default engine it means plan 0 (the first plan of the table).
     */
    ANIRA_ENGINE_NONE = 0,
    ANIRA_ENGINE_ONNXRUNTIME = 1,  /**< ONNX Runtime (v2 ONNX, JSON "onnxruntime"). */
    ANIRA_ENGINE_EXECUTORCH = 2,  /**< ExecuTorch (JSON "executorch"). */
    ANIRA_ENGINE_LITERT = 3,  /**< LiteRT (JSON "litert"). */
    ANIRA_ENGINE_LIBTORCH = 4,  /**< LibTorch (JSON "libtorch"). */
    ANIRA_ENGINE_TFLITE = 5,  /**< TensorFlow Lite, legacy C API (JSON "tflite"). */
    /**
     * A custom engine, named by the engine_id beside it (JSON: the id itself,
     * "com.example.engine").
     */
    ANIRA_ENGINE_CUSTOM = 0x7ffffffe,
    ANIRA_ENGINE_FORCE32 = 0x7fffffff
} anira_engine;

/**
 * @brief Execution provider, the other backend axis; a provider name means the same thing
 * across engines. Values after ANIRA_PROVIDER_XNNPACK and below ANIRA_PROVIDER_CUSTOM
 * are reserved for later providers, which are appended after XNNPACK and never renumber
 * CUSTOM. The pair rule, wherever a provider is named (the pin of a model entry, the
 * default provider, anira_backend_id, anira_plan_info, anira_edge_info,
 * anira_provider_option_set, anira_engine_load_info, anira_processor_ctx): the
 * provider_id is non-NULL if and only if the provider is ANIRA_PROVIDER_CUSTOM. A
 * provider of the enum is its value with a NULL id; a provider the enum does not name is
 * ANIRA_PROVIDER_CUSTOM with its non-empty name in the engine's own vocabulary: the
 * runtime's name for a built-in engine (what the context's capabilities report), an
 * entry of the descriptor's providers list for a custom engine. A setter refuses any
 * other combination, ANIRA_PROVIDER_NONE beside a name included, with
 * ANIRA_ERROR_INVALID_ARGUMENT. ANIRA_PROVIDER_NONE names no provider and takes no id:
 * it unpins a model entry and clears the default provider, and is refused wherever a
 * provider must be real (a candidate, a provider option set) with
 * ANIRA_ERROR_INVALID_ARGUMENT, as ANIRA_ENGINE_NONE is refused as an entry's engine.
 * ANIRA_PROVIDER_CPU is the engine's plain CPU path. A provider is part of the loaded
 * model: two providers of one model load twice (anira/abi/engine.h).
 */
#ifdef __cplusplus
typedef enum anira_provider : int32_t {
#else
typedef enum anira_provider {
#endif
    /**
     * No provider, nothing chosen: the zero value, what an _INIT record and a zeroed record
     * hold. A neutral model entry (JSON: no "provider" key) and a model config without a
     * default provider (JSON: no "default_provider" key); refused as the provider of a
     * candidate and of a provider option set.
     */
    ANIRA_PROVIDER_NONE = 0,
    /**
     * The engine's plain CPU path, no delegate or execution provider (JSON "cpu"): ONNX
     * Runtime's CPUExecutionProvider, LibTorch, ExecuTorch without a delegate, TFLite, LiteRT's
     * "cpu" accelerator. Every built-in engine serves it (its first capability row). XNNPACK is
     * a provider of its own, a delegate that also computes on the CPU.
     */
    ANIRA_PROVIDER_CPU = 1,
    /**
     * CUDA (JSON "cuda", the value of a model entry's "provider" key).
     */
    ANIRA_PROVIDER_CUDA = 2,
    ANIRA_PROVIDER_WEBGPU = 3,  /**< WebGPU (JSON "webgpu"). */
    ANIRA_PROVIDER_VULKAN = 4,  /**< Vulkan (JSON "vulkan"). */
    ANIRA_PROVIDER_DIRECTML = 5,  /**< DirectML (JSON "directml"). */
    ANIRA_PROVIDER_COREML = 6,  /**< Core ML (JSON "coreml"). */
    ANIRA_PROVIDER_XNNPACK = 7,  /**< XNNPACK (JSON "xnnpack"). */
    /**
     * A provider the enum does not name, named by the provider_id beside it in the engine's own
     * vocabulary (JSON: the name itself, "com.example.npu").
     */
    ANIRA_PROVIDER_CUSTOM = 0x7ffffffe,
    ANIRA_PROVIDER_FORCE32 = 0x7fffffff
} anira_provider;

/**
 * @brief The phase a callback of either descriptor runs in: the phases and slots of a
 * processor, the engine call between two of them and the slots of an engine
 * (abi/processor.h, abi/engine.h). The two lifecycles share it, so like their shared
 * records (anira/abi/lifecycle.h) it names no side. The value travels in one field,
 * anira_processor_ctx.phase, since a processor's accessors depend on it; an engine
 * receives none, each of its slots being a callback of its own. Every message anira
 * writes about a slot names the phase by the lower-case name of its value (pre_process,
 * post_process, before_inference, inference, after_inference, prepare, release, reset,
 * unprepare, init, load, unload, query): a processor phase that fails or that an
 * accessor refuses, a refused init, load or prepare of a processor or an engine ("the
 * engine 'x' refused load: it returned N"), a failed engine call. Pinned now. The three
 * inference-thread phases are numbered in the order they run; the phases of the shared
 * lifecycle (anira/abi/lifecycle.h) are appended behind the lifecycle pair: reset and
 * unprepare, then init, then the engine's two model-level phases, load and unload, then
 * the engine's query.
 */
#ifdef __cplusplus
typedef enum anira_phase : int32_t {
#else
typedef enum anira_phase {
#endif
    ANIRA_PHASE_PRE_PROCESS = 0,  /**< Before the model inputs are formed. */
    ANIRA_PHASE_POST_PROCESS = 1,  /**< After the model outputs arrive. */
    ANIRA_PHASE_BEFORE_INFERENCE = 2,  /**< On the inference thread, before the engine call. */
    /**
     * On the inference thread, the engine call itself: the built-in engine of the running plan,
     * or a registered custom engine's process. No processor callback runs in this phase; a
     * failed engine call is logged under its word ("inference failed in session N: the engine
     * of plan P returned S").
     */
    ANIRA_PHASE_INFERENCE = 3,
    ANIRA_PHASE_AFTER_INFERENCE = 4,  /**< On the inference thread, after the engine call. */
    ANIRA_PHASE_PREPARE = 5,  /**< At anira_handler_prepare. */
    ANIRA_PHASE_RELEASE = 6,  /**< When the last carrier dies. */
    /**
     * The first chunk of a new stream (after prepare, after anira_handler_reset), before its
     * pre_process, on the thread that runs pre_process: the processor's reset slot
     * (anira_processor_reset_fn), with that chunk's context, where the accessors answer the
     * role only.
     */
    ANIRA_PHASE_RESET = 7,
    /**
     * At the next anira_handler_prepare and at anira_handler_destroy, after the last phase call
     * of the handler: the processor's unprepare slot (anira_processor_unprepare_fn), and the
     * engine's (anira_engine_unprepare_fn) for that handler.
     */
    ANIRA_PHASE_UNPREPARE = 8,
    /**
     * At the first anira_handler_prepare that reaches a processor's or an engine's carrier,
     * once per carrier: the init slot (anira_processor_init_fn, anira_engine_init_fn) with an
     * anira_init_info.
     */
    ANIRA_PHASE_INIT = 9,
    /**
     * At anira_handler_prepare, under the core's lifecycle lock, once per loaded model anira
     * pools: an engine's load slot (anira_engine_load_fn) with an anira_engine_load_info.
     */
    ANIRA_PHASE_LOAD = 10,
    /**
     * When the last handler holding a loaded model is re-prepared or destroyed, after every
     * unprepare of it: an engine's unload slot (anira_engine_unload_fn).
     */
    ANIRA_PHASE_UNLOAD = 11,
    /**
     * An engine's query slot (anira_engine_query_fn): which of its declared providers are
     * usable here, now; at anira_handler_create and at anira_pipeline_capabilities_backends /
     * _edge, before the engine's init and any number of times.
     */
    ANIRA_PHASE_QUERY = 12,
    ANIRA_PHASE_FORCE32 = 0x7fffffff
} anira_phase;

/**
 * @brief The bit of one anira_phase in a set of phases, 1u << phase:
 * anira_processor_desc.realtime_phases is an OR of them, the processor's real-time
 * promise per phase (ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) |
 * ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_RESET) for a
 * processor whose three driver-thread phases are real-time). The index space of
 * anira.hpp's Processor::phase_bit and its k_* phase bits.
 */
#define ANIRA_PHASE_BIT(phase) (1u << (phase))

/**
 * @brief anira_engine_desc.flags bit: a model entry of this engine may have no source, neither
 * a path nor bytes (anira_model_config_add_model_path with a NULL path; a JSON entry
 * without "path"). anira_handler_create refuses a source-less entry of any other engine
 * with ANIRA_ERROR_CONFIG. Reported in anira_plan_info.engine_flags.
 */
#define ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL 1u

/**
 * @brief anira_engine_desc.flags bit: the engine promises that every call of its process, and
 * of its reset for a stateful handler, that returns ANIRA_OK after prepare allocates
 * nothing, takes no lock and makes no system call; a failing call is outside the
 * promise, and the promise says nothing about how long a call takes. Reported in
 * anira_plan_info.engine_flags. An inline handler (ANIRA_EXECUTION_INLINE) runs its
 * engine's calls on the driver thread: one without the flag runs there all the same when
 * the contract forces it, with a Warning at prepare and at an anira_handler_add_variant
 * that adds such plans, and its calls outside RealtimeSanitizer's scope (a flexible
 * window's plans excepted: an inline or hybrid execution needs
 * ANIRA_ENGINE_FLAG_DYNAMIC_TIME and ANIRA_ENGINE_FLAG_REALTIME_SAFE for them, and
 * refuses or drops a plan that lacks either, ANIRA_ERROR_NOT_SUPPORTED).
 * ANIRA_EXECUTION_AUTO chooses inline only for a handler whose every plan's engine sets
 * it. No built-in engine sets it.
 */
#define ANIRA_ENGINE_FLAG_REALTIME_SAFE 2u

/**
 * @brief anira_engine_desc.flags bit: the engine's process accepts a Time extent that varies
 * per call, at or below the template's of its load record; a Time extent below the
 * template is legal only under this bit. Reported in anira_plan_info.engine_flags. A
 * flexible window (window_min below window_max on the dynamic Time axis of a Streamed
 * spec, declared or derived) promises that the model runs any legal length per call:
 * under a Hard contract every plan of such a model runs on an engine with this bit, else
 * the plan is dropped under the default candidate set and refused as a named candidate,
 * and with no plan left anira_handler_prepare fails with ANIRA_ERROR_NOT_SUPPORTED
 * naming the engine and the tensor (declare a fixed window, window_min = window_max, for
 * an engine without it). What the bit promises in real time: alone, nothing; a call at a
 * length the engine has not run yet may allocate (TensorFlow Lite and LiteRT do, below),
 * which worker execution, on the inference threads, allows. With
 * ANIRA_ENGINE_FLAG_REALTIME_SAFE beside it the engine promises that a call at any legal
 * length allocates nothing, takes no lock and makes no system call after prepare. Where
 * an engine needs a first call at a length to make room for it, prepare's warm-up pass
 * makes those calls: it runs the largest window a call runs first, priming the engine
 * for it, then the smallest legal window and the legal window nearest their middle
 * (anira_plan_info.measured_low_window and the five fields beside it). Where no pass
 * runs (a plan whose model's figure the core already holds, a contract without a
 * warm-up) the engine makes that room itself at load or prepare, whose templates carry
 * the largest window a call runs; a built-in engine's executor runs its own inferences
 * at the template and the smallest extents when it is made, whatever the warm-up. An
 * inline or hybrid execution (ANIRA_EXECUTION_INLINE, ANIRA_EXECUTION_HYBRID: forced at
 * prepare, or any at anira_handler_add_variant), which runs the lengths on the driver
 * thread, needs both bits for a flexible window, and worker execution this bit alone.
 * Every built-in engine sets it on the CPU path of a native build (not on another
 * provider, nor under WebAssembly, where no probe ran them): each call runs at the
 * extents its tensors carry, bound in place where the engine binds the slot in place.
 * TensorFlow Lite and LiteRT plan the call's shape again at every change of length (it
 * allocates), and ExecuTorch runs at or below the bound its export planned. A built-in
 * engine refuses a template without a bound at load (ANIRA_ERROR_NOT_SUPPORTED), and
 * TensorFlow Lite a record whose calls vary in length over a model with variable
 * tensors, which it zeroes whenever it plans.
 */
#define ANIRA_ENGINE_FLAG_DYNAMIC_TIME 4u

/**
 * @brief anira_engine_desc.flags bit: the engine keeps its own aliasing of a declared State
 * pair. anira then binds one stable buffer per pair as both the State input and the
 * State output of every call of a plan of the engine and never flips the two: the engine
 * reads the state before it writes it (in place) or copies for itself, and every address
 * stays put across calls, which a captured graph (CUDA graphs, WebGPU replay) needs.
 * Without the bit the two buffers alternate behind every successful inference
 * (anira/abi/handler.h). The pair is the stream's, shared by every plan of the handler
 * (the variants of a stage have one form): a plan switch between an aliasing engine and
 * one without the bit keeps the state where the switch keeps it at all (inside one
 * variant, and across variants under ANIRA_VARIANT_STATE_KEEP; the one buffer an
 * aliasing plan updates is the buffer a flipping plan reads next); the flipping plan's
 * chunk moves the pair, so the addresses stay put only across the chunks of aliasing
 * plans, and a captured graph is re-captured after such a switch. A failed call of an
 * aliasing engine leaves the buffer as the engine left it, since it writes in place: the
 * last-good rule of a flipping pair (a failed inference does not flip) is the engine's
 * to keep there. The generation rule is the same under both: the first inference of a
 * new stream, and the first one behind a variant switch under ANIRA_VARIANT_STATE_FRESH,
 * reads zeros. Reported in anira_plan_info.engine_flags; no built-in engine sets it.
 */
#define ANIRA_ENGINE_FLAG_STATE_ALIAS 8u

/**
 * @brief anira_prepare_info.flags bit (anira/abi/lifecycle.h): the handler's inferences run one
 * at a time and in order, those of a model declared ANIRA_MODEL_STATEFUL or with a
 * declared State pair (on the inference threads the run list holds the session while one
 * of its chunks runs), with a reset at every stream start (anira_engine_reset_fn). An
 * engine builds what it keeps per stream at this prepare. Where the calls run is
 * ANIRA_PREPARE_OWN_EXECUTOR's to say, not this bit's: such a handler's load has no
 * shared slot, and its prepare carries ANIRA_PREPARE_OWN_EXECUTOR beside this bit. For a
 * processor the bit is informational.
 */
#define ANIRA_PREPARE_EXCLUSIVE 1u

/**
 * @brief anira_prepare_info.flags bit (anira/abi/lifecycle.h): the prepare is a live build's.
 * anira_handler_add_variant prepares the engines of a new variant's plans while the
 * handler's stream keeps playing, so this prepare, and the load ahead of it, run on a
 * control thread beside the driver thread and the inference threads, which run the
 * handler's other plans meanwhile (the engine's own process for another prepared handle
 * of the same handler included). The record names the playing handler: its entry count
 * is the playing stream's, its report the one the call publishes when it succeeds
 * (anira_handler_plan_report answers the previous one until then). From inside such a
 * prepare the handler's getters and the two Static entries are legal (the Static entries
 * are [thread-safe], beside the playing stream too); every control entry of the handler
 * (anira_handler_prepare, anira_handler_add_variant, anira_handler_remove_variant,
 * anira_handler_destroy) is refused with ANIRA_ERROR_INVALID_STATE. Never set for a
 * processor: a live build does not prepare it again.
 */
#define ANIRA_PREPARE_LIVE 2u

/**
 * @brief anira_prepare_info.flags bit (anira/abi/lifecycle.h): the engine builds one executor
 * of its own for the handler at this prepare, beside the shared slots of its load
 * (anira_engine_load_info.instances). A process or reset call carrying
 * ANIRA_ENGINE_CALL_OWN_EXECUTOR, the call bit of the same name, runs on it; every other
 * call on the shared slot its instance names, and the calls on the own executor and on
 * the shared slots of one handler may run at once. Set for a stateful handler (beside
 * ANIRA_PREPARE_EXCLUSIVE, over a load without shared slots), for an inline one
 * (ANIRA_EXECUTION_INLINE: its driver thread runs every call there, over a load without
 * shared slots too) and for a hybrid one (ANIRA_EXECUTION_HYBRID: its driver thread runs
 * its calls there while the inference threads run the same calls' other chunks on the
 * shared slots of the model's ordinary load), at an anira_handler_add_variant beside
 * such a stream too; clear for a stateless worker handler, whose calls run on the shared
 * slots. For a processor the bit is informational.
 */
#define ANIRA_PREPARE_OWN_EXECUTOR 4u

/**
 * @brief anira_engine_ctx.flags bit (D32): a break comes ahead of the chunk in its stream,
 * chunks between the one before it and this one having not run, which an engine that
 * keeps state across calls may want to know of, to start it over. Under a Hard contract:
 * hops a Hard session dropped under overload (no free chunk), or a chunk of it that
 * found no room on the run list, failed its pre_process or found no room in its call's
 * batch (those complete as zeros); a chunk that skips its inference after it was formed
 * (a failed before_inference, a stop) is no break the next chunk carries, and one that
 * carried the bit takes it along: no engine call sees that break, only the processor
 * phases of the chunk that ran. Under an Async one: the first window of the continued
 * job that reports a loss of its stream (anira_ticket_info.discontinuity: the first
 * window behind a continued job of the stream that ended cancelled or failed); the
 * stream goes on, the lost job's input its history, the declared state as the windows
 * that ran left it. The sequence counts on across a break under Hard
 * (anira_engine_ctx.sequence: dropped hops are no chunks) and skips the lost job's
 * windows under Async. The processor's twin: anira_processor_continuity.
 */
#define ANIRA_ENGINE_CALL_DISCONTINUITY 2u

/**
 * @brief anira_engine_ctx.flags bit: the call runs on the executor of the handler's own that
 * its prepare built (ANIRA_PREPARE_OWN_EXECUTOR at that prepare): no shared slot of the
 * loaded model was claimed, and instance is 0. An engine that keeps per-slot state
 * indexed by instance checks this bit first. Every call without it runs on the shared
 * slot its instance names. Named ANIRA_ENGINE_CALL_EXCLUSIVE in 3.0.0-alpha.3, when only
 * an exclusive handler's calls carried it.
 */
#define ANIRA_ENGINE_CALL_OWN_EXECUTOR 1u

/**
 * @brief How a plan bound a slot to the engine's tensor (anira_plan_slot.binding): by name
 * where the engine's side has names, by position otherwise, checked against the spec's
 * shape and dtype at prepare either way; a custom engine received the names in its load
 * record and bound itself.
 */
#ifdef __cplusplus
typedef enum anira_binding : int32_t {
#else
typedef enum anira_binding {
#endif
    /**
     * The slot's position: in the signature's order where the engine runs one, in the graph or
     * method order elsewhere.
     */
    ANIRA_BINDING_POSITION = 0,
    /**
     * The engine tensor of that name: the entry's tensors record, else the canonical name.
     */
    ANIRA_BINDING_NAME = 1,
    /**
     * A custom engine: it received the names in its anira_engine_load_info and bound itself.
     */
    ANIRA_BINDING_ENGINE = 2,
    ANIRA_BINDING_FORCE32 = 0x7fffffff
} anira_binding;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_ENUMS_H */
