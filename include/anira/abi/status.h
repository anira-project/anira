/*
 * anira/abi/status.h -- generated from abi/anira.yml by tools/abi/gen.py.
 * Do not edit: change the registry and run `python3 tools/abi/gen.py --repo . --write`.
 */
#ifndef ANIRA_ABI_STATUS_H
#define ANIRA_ABI_STATUS_H

/**
 * @file status.h
 * @brief Status codes, the anira_error record and the opaque handle types.
 *
 * Every fallible function returns anira_status; positive values are informational successes and
 * the set a function may return is not frozen, so the stable failure test is ANIRA_FAILED(s),
 * never s != ANIRA_OK. Functions that can produce a message take a nullable anira_error* as
 * their last parameter and fill it on failure, with every out-parameter left untouched.
 */

#include <stdint.h>
#include <anira/abi/export.h>

#ifdef __cplusplus
extern "C" {
#endif

// NOLINTBEGIN(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

/**
 * @brief Return status of every fallible entry point: 0 is success, positive values are
 * informational successes, negative values are failures.
 */
#ifdef __cplusplus
typedef enum anira_status : int32_t {
#else
typedef enum anira_status {
#endif
    ANIRA_OK = 0,  /**< Success. */
    /**
     * Success; a version 2 JSON document was auto-upgraded (section 8.4).
     */
    ANIRA_SUCCESS_UPGRADED = 1,
    ANIRA_INCOMPLETE = 2,  /**< Success; the enumeration buffer was too short and holds what fit. */
    /**
     * A wait ran out of time. Not what a Hard _wait entry returns at its timeout: a block not
     * completed by then is a missed block, ANIRA_MISSED.
     */
    ANIRA_TIMEOUT = 3,
    ANIRA_PENDING = 4,  /**< Not yet complete. */
    /**
     * Success; a Hard entry found the block's inference incomplete and delivered what the
     * contract's miss policy says (section 3): the output buffers are valid and the stream
     * stays time-aligned. Also what a _wait entry returns when its timeout ran out (not
     * ANIRA_TIMEOUT). Not recorded in anira_handler_rt_error.
     */
    ANIRA_MISSED = 5,
    ANIRA_ERROR_UNKNOWN = -1,  /**< Unclassified failure. */
    /**
     * A single argument is out of range or NULL where a value is required.
     */
    ANIRA_ERROR_INVALID_ARGUMENT = -2,
    ANIRA_ERROR_INVALID_STATE = -3,  /**< The object is not in a state that allows the call. */
    ANIRA_ERROR_OUT_OF_MEMORY = -4,  /**< An allocation failed. */
    /**
     * Engine, provider, domain or extension kind not available here (not in this build, or not
     * served by the engine on this machine); also an engine that lacks what a flexible window
     * promises (per-call lengths, ANIRA_ENGINE_FLAG_DYNAMIC_TIME, and under an inline or hybrid
     * execution ANIRA_ENGINE_FLAG_REALTIME_SAFE beside them: forced at prepare, any at
     * anira_handler_add_variant), and an inline execution of a flexible window whose calls
     * cannot fit their period (at prepare a forced inline or a forced hybrid that resolves to
     * inline; at anira_handler_add_variant any).
     */
    ANIRA_ERROR_NOT_SUPPORTED = -5,
    ANIRA_ERROR_NO_SUCH_FILE = -6,  /**< A path does not resolve to a readable file. */
    ANIRA_ERROR_MODEL_LOAD = -7,  /**< The engine refused the model. */
    ANIRA_ERROR_ENGINE = -8,  /**< The engine failed at run time. */
    /**
     * Prepare-time legality (section 2), and the real-time refusals recorded in
     * anira_handler_rt_error, among them a Hard entry's host tensor whose dtype differs from
     * its slot's, a Static tensor whose dtype differs from its spec's, anira_handler_set_plan
     * with a plan out of range, a processor phase that moved other than its hop on a ring, and
     * a ring or tensor accessor's, or a default body's, dtype or size.
     */
    ANIRA_ERROR_CONFIG = -9,
    /**
     * An extension was set that nothing in the pipeline consumes (section 1b).
     */
    ANIRA_ERROR_EXTENSION_UNCONSUMED = -10,
    /**
     * The extension kind is not registered in this build.
     */
    ANIRA_ERROR_EXTENSION_UNKNOWN = -11,
    /**
     * No edge connects the tensor's domain with the selected backend (section 7).
     */
    ANIRA_ERROR_EDGE_UNREACHABLE = -12,
    /**
     * An Async job's deadline cannot be met: the error of a ticket that ANIRA_LATE_DROP
     * cancelled, at the first chunk boundary past the job's deadline or at admission, when the
     * plan's measured figure says the job cannot end in time (the message carries the numbers).
     * anira never answers it from a prepare or a Hard entry: a prepare does not refuse a model
     * for slowness, under either contract, except an inline execution of a flexible window
     * whose calls cannot fit their period (ANIRA_ERROR_NOT_SUPPORTED naming the block) (a model
     * too slow for a Hard stream prepares, sized as an infeasible explicit budget is, for one
     * host block's burst, and its plan rows carry what the warm-up pass measured); a
     * processor's or an engine's own prepare that returns it fails the prepare with it, as with
     * any status.
     */
    ANIRA_ERROR_DEADLINE = -13,
    /**
     * Real-time: no free ticket slot, or a ring is full. Also a data-dependent output
     * (ANIRA_DATA_DEPENDENT) the model made past its destination's capacity: the message names
     * the extent it needs, and nothing is copied into that output.
     */
    ANIRA_ERROR_CAPACITY = -14,
    ANIRA_ERROR_TICKET_STALE = -15,  /**< The ticket names a recycled slot. */
    ANIRA_ERROR_WRONG_CONTRACT = -16,  /**< A Hard entry under an Async contract or vice versa. */
    ANIRA_ERROR_NOT_PREPARED = -17,  /**< The handler has not been prepared. */
    /**
     * A JSON document is malformed or names an unknown value; the message carries the key path.
     */
    ANIRA_ERROR_JSON = -18,
    ANIRA_ERROR_ABI_VERSION = -19,  /**< anira_check_abi: the header and the library disagree. */
    /**
     * A (buf, cap, out_len) text buffer is too small; out_len holds the required size.
     */
    ANIRA_ERROR_BUFFER_TOO_SMALL = -20,
    ANIRA_ERROR_DEVICE = -21,  /**< A device descriptor was refused or a device call failed. */
    /**
     * The extension kind is known but not at that version.
     */
    ANIRA_ERROR_EXTENSION_VERSION = -22,
    /**
     * The lookup found nothing that matches (anira_plan_report_find: no plan has every property
     * the query names; anira_handler_set_variant and anira_handler_set_backend: the variant has
     * no plan on the backend, the selection unchanged, recorded in anira_handler_rt_error).
     */
    ANIRA_ERROR_NOT_FOUND = -23,
    /**
     * Another call of the same group is inside the handler, and this one did nothing. From
     * anira_handler_set_plan, anira_handler_set_variant and anira_handler_set_backend, which
     * read the handler's plan rows through one reader slot: a legal overlap, the selection
     * unchanged and nothing recorded; call again. From a driver-thread entry (the Hard entries,
     * their _wait twins, anira_handler_get_available_samples), which read the plan table
     * through one reader slot of their own: two threads drive one handler, which the thread
     * contract forbids; nothing moved, recorded in anira_handler_rt_error. From
     * anira_handler_set_static_input, which any thread may call: another thread is inside its
     * store of the same Static input slot; a legal overlap, nothing stored and nothing
     * recorded; call again.
     */
    ANIRA_ERROR_CONCURRENT_CALL = -24,
    /**
     * An exception the firewall could not classify; a bug in anira.
     */
    ANIRA_ERROR_INTERNAL = -100,
    ANIRA_STATUS_FORCE32 = 0x7fffffff
} anira_status;

/**
 * @brief The only stable failure test: true for every negative status. A minor may add positive
 * (informational) statuses, so never compare against ANIRA_OK.
 */
#define ANIRA_FAILED(s) ((int32_t)(s) < 0)

/**
 * @brief The complement of ANIRA_FAILED.
 */
#define ANIRA_SUCCEEDED(s) ((int32_t)(s) >= 0)

/**
 * @brief Capacity of anira_error::message including the terminating NUL.
 */
#define ANIRA_ERROR_MESSAGE_CAPACITY 512

/**
 * @brief The opaque handle types. Config handles are value-like (copied at the create that
 * takes them, anira_context_create, anira_handler_create and anira_handler_prepare,
 * destroyable right after); the runtime handles are refcounted internally. Every
 * anira_<x>_destroy is NULL-safe.
 */
typedef struct anira_tensor_spec anira_tensor_spec;
typedef struct anira_model_config anira_model_config;
typedef struct anira_context_config anira_context_config;
typedef struct anira_contract anira_contract;
typedef struct anira_job_options anira_job_options;
typedef struct anira_pipeline anira_pipeline;
typedef struct anira_custom_engine anira_custom_engine;
typedef struct anira_context anira_context;
typedef struct anira_capabilities anira_capabilities;
typedef struct anira_inference_thread anira_inference_thread;
typedef struct anira_handler anira_handler;
typedef struct anira_plan_report anira_plan_report;
typedef struct anira_ring anira_ring;

/**
 * @brief Caller-owned error record, filled by the callee on failure: the status and a
 * NUL-terminated message. Tier 1: 520 bytes, frozen; identical on every target, so
 * anira::Result<T> value-initialises it and TypeScript allocates it with
 * anira_sizeof(ANIRA_STRUCT_ERROR).
 */
typedef struct anira_error {
    int32_t status;  /**< The anira_status of the failure; ANIRA_OK after ANIRA_ERROR_INIT. */
    uint32_t reserved;  /**< Padding; zero. */
    /**
     * UTF-8, NUL-terminated; empty when no message was produced.
     */
    char message[ANIRA_ERROR_MESSAGE_CAPACITY];
} anira_error;
/**
 * @brief An anira_error with ANIRA_OK and an empty message.
 */
#define ANIRA_ERROR_INIT ANIRA_INIT(anira_error, ANIRA_OK, 0u, {0})

/**
 * @brief Static text for a status code, for diagnostics; never NULL. An unknown value yields
 * "unknown status".
 * @param status Any status, known or not.
 * @return A NUL-terminated string in static storage.
 * @par Thread contract
 * [thread-safe]
 * @since ABI 0.1
 */
ANIRA_API const char* ANIRA_CALL anira_status_string(anira_status status) ANIRA_NOEXCEPT;

// NOLINTEND(readability-identifier-naming, modernize-use-using, bugprone-macro-parentheses)

#ifdef __cplusplus
}
#endif

#endif /* ANIRA_ABI_STATUS_H */
