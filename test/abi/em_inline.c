/*
 * The node test of inline execution on WebAssembly (#271): a C engine compiled into the module,
 * which promises ANIRA_ENGINE_FLAG_REALTIME_SAFE, runs inline on a context without a pool. One
 * thread, no Worker:
 * - forced inline: the prepare's warm-up pass runs on the calling thread (no inference thread
 *   exists), the handler and every plan row say ANIRA_EXECUTION_INLINE with one inference at a
 *   time, and the stream comes out of the process calls alone, every call ANIRA_OK, every engine
 *   call made inside a process call, one per hop the calls complete;
 * - the same engine under worker execution, its queue driven by anira_inference_thread_execute:
 *   the same samples, at the worker latency, which is longer by the queue term;
 * - the default, ANIRA_EXECUTION_AUTO, takes inline for the promising engine and worker for the
 *   same engine without the flag.
 * The refusals of the web (a forced hybrid, a forced inline over a JavaScript engine, the add of a
 * JavaScript engine's variant beside an inline stream) are em_smoke.c's, the driver's spin
 * em_driver_wait.cpp's. The build also pins the wasm32 layout of the plan row that the TypeScript
 * PlanReport reads, its execution included. Exit code 0 on success; every failed check prints one
 * line.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The wasm32 layout of the plan row that web/src/PlanReport.ts reads by offset (PLAN_INFO,
   PLAN_INFO_TAIL), the execution, the pickup margin and the measured points among them: a Tier-2
   row has no layout that holds on every target (its pointers are 4 bytes here, 8 on a 64-bit
   target), so abi/layout-0.txt does not list it, and a field that moves fails this build instead
   of the package's rows. */
#define INLINE_PLAN_FIELD(field, offset) \
    _Static_assert(offsetof(anira_plan_info, field) == (offset), "PlanReport.ts reads " #field)
_Static_assert(sizeof(anira_plan_info) == 184u, "PlanReport.ts strides 184 bytes");
INLINE_PLAN_FIELD(variant, 4u);
INLINE_PLAN_FIELD(engine, 8u);
INLINE_PLAN_FIELD(provider, 12u);
INLINE_PLAN_FIELD(engine_id, 16u);
INLINE_PLAN_FIELD(budget_ms, 24u);
INLINE_PLAN_FIELD(engine_flags, 32u);
INLINE_PLAN_FIELD(provider_id, 40u);
INLINE_PLAN_FIELD(memory_kind, 44u);
INLINE_PLAN_FIELD(warmup_iterations, 48u);
INLINE_PLAN_FIELD(measured_ms, 56u);
INLINE_PLAN_FIELD(median_ms, 64u);
INLINE_PLAN_FIELD(warmup_outcome, 72u);
INLINE_PLAN_FIELD(rt_parallel, 76u);
INLINE_PLAN_FIELD(rt_factor, 80u);
INLINE_PLAN_FIELD(rt_verdict, 88u);
INLINE_PLAN_FIELD(state, 96u);
INLINE_PLAN_FIELD(before_inference_ms, 104u);
INLINE_PLAN_FIELD(after_inference_ms, 112u);
INLINE_PLAN_FIELD(hook_source, 120u);
INLINE_PLAN_FIELD(execution, 124u);
INLINE_PLAN_FIELD(pickup_margin_ms, 128u);
INLINE_PLAN_FIELD(measured_low_window, 136u);
INLINE_PLAN_FIELD(measured_mid_window, 144u);
INLINE_PLAN_FIELD(measured_high_window, 152u);
INLINE_PLAN_FIELD(measured_low_ms, 160u);
INLINE_PLAN_FIELD(measured_mid_ms, 168u);
INLINE_PLAN_FIELD(measured_high_ms, 176u);

#define INLINE_BLOCK 128u
#define INLINE_HOP 512u
#define INLINE_BLOCKS 64u
#define INLINE_RATE 48000.0
#define INLINE_GAIN 2.0f
#define INLINE_FLAGGED_ID "org.anira-test.c-gain-realtime"
#define INLINE_PLAIN_ID "org.anira-test.c-gain"

static int s_failures = 0;
/* Set around each process call of this file: an engine call outside one ran elsewhere. */
static int s_in_process_call = 0;
static uint32_t s_engine_calls = 0;
static uint32_t s_engine_calls_outside = 0;

static void check(int ok, const char* what) {
    if (!ok) {
        printf("FAILED: %s\n", what);
        ++s_failures;
    }
}

static void check_status(anira_status status, const anira_error* err, const char* what) {
    if (status != ANIRA_OK) {
        printf("FAILED: %s: %s (%s)\n", what, anira_status_string(status), err ? err->message : "");
        ++s_failures;
    }
}

/* out = INLINE_GAIN * in, counting the calls and those outside a process call of this file. */
static anira_status ANIRA_CALL gain(const anira_engine_ctx* ctx, void* prepared, void* user_data) {
    (void)prepared;
    (void)user_data;
    ++s_engine_calls;
    if (!s_in_process_call) { ++s_engine_calls_outside; }
    if (ctx->num_inputs == 0 || ctx->num_outputs == 0) { return ANIRA_OK; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == NULL || out == NULL) { return ANIRA_ERROR_ENGINE; }
    const size_t count = anira_tensor_num_elements(&ctx->outputs[0]);
    for (size_t i = 0; i < count; ++i) { out[i] = INLINE_GAIN * in[i]; }
    return ANIRA_OK;
}

/* Sample n of the stream: distinct, small, never 0. */
static float sample(uint32_t n) {
    return (float)((n % 97u) + 1u);
}

/* A handler over a mono stream of hop INLINE_HOP on the C engine `id`, its flags `flags`. */
static anira_handler* handler_on(anira_context* context, const char* id, uint32_t flags) {
    char json[1024];
    const int length =
        snprintf(json,
                 sizeof json,
                 "{\"models\": [{\"engine\": \"%s\", \"path\": \"never-opened.bin\"}],"
                 " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\","
                 " \"role\": \"streamed\","
                 " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", %u]],"
                 " \"window\": {\"min\": %u, \"max\": %u}}],"
                 " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\","
                 " \"role\": \"streamed\","
                 " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", %u]],"
                 " \"window\": {\"min\": %u, \"max\": %u}}]}",
                 id,
                 INLINE_HOP,
                 INLINE_HOP,
                 INLINE_HOP,
                 INLINE_HOP,
                 INLINE_HOP,
                 INLINE_HOP);
    anira_error err = ANIRA_ERROR_INIT;
    anira_model_config* model = NULL;
    check_status(anira_model_config_from_json(json, (size_t)length, NULL, &model, &err),
                 &err,
                 "anira_model_config_from_json");
    anira_pipeline* pipeline = NULL;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    anira_backend_id candidate;
    memset(&candidate, 0, sizeof candidate);
    candidate.struct_size = sizeof candidate;
    candidate.engine = ANIRA_ENGINE_CUSTOM;
    candidate.provider = ANIRA_PROVIDER_CPU;
    candidate.engine_id = id;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    anira_engine_desc engine = ANIRA_ENGINE_DESC_INIT;
    engine.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | flags;
    engine.process = gain;
    anira_custom_engine* custom = NULL;
    check_status(anira_custom_engine_create(id, &engine, &custom, &err),
                 &err,
                 "anira_custom_engine_create");
    check_status(anira_pipeline_add_engine(pipeline, custom, &err),
                 &err,
                 "anira_pipeline_add_engine");
    anira_custom_engine_destroy(custom);
    anira_handler* handler = NULL;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    anira_pipeline_destroy(pipeline);
    anira_model_config_destroy(model);
    return handler;
}

/* A Hard contract of INLINE_BLOCK-sample blocks: `execution`, unless AUTO (left to the default);
   an explicit budget of 0.1 ms and, when `warmup_runs` is 0, no warm-up, else a fixed one. */
static anira_contract* hard_contract(anira_execution execution, uint32_t warmup_runs) {
    anira_contract* contract = NULL;
    anira_error err = ANIRA_ERROR_INIT;
    check_status(
        anira_contract_create_hard(INLINE_BLOCK, INLINE_BLOCK, INLINE_RATE, &contract, &err),
        &err,
        "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(contract, ANIRA_BUDGET_EXPLICIT, 0.1),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(
        anira_contract_hard_set_warmup(contract,
                                       warmup_runs == 0 ? ANIRA_WARMUP_NONE : ANIRA_WARMUP_FIXED,
                                       warmup_runs),
        NULL,
        "anira_contract_hard_set_warmup");
    if (execution != ANIRA_EXECUTION_AUTO) {
        check_status(anira_contract_hard_set_execution(contract, execution),
                     NULL,
                     "anira_contract_hard_set_execution");
    }
    return contract;
}

/* The first plan row of the handler's report. */
static anira_plan_info first_row(const anira_handler* handler) {
    anira_plan_info row = ANIRA_PLAN_INFO_INIT;
    uint32_t count = 1;
    const anira_status status =
        anira_plan_report_plans(anira_handler_plan_report(handler), sizeof row, &count, &row);
    check((status == ANIRA_OK || status == ANIRA_INCOMPLETE) && count == 1,
          "the report has a plan row");
    return row;
}

/* INLINE_BLOCKS blocks through `handler`; with `thread`, the queue driven after each call. The
   number of blocks that come out as INLINE_GAIN times the input of `latency` samples before
   (zeros before the latency), and of calls that returned anything but ANIRA_OK. */
static uint32_t stream(anira_handler* handler,
                       anira_inference_thread* thread,
                       uint32_t latency,
                       uint32_t* not_ok) {
    float in[INLINE_BLOCK];
    float out[INLINE_BLOCK];
    int64_t shape[2] = {1, INLINE_BLOCK};
    anira_tensor in_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&in_tensor, in, ANIRA_DTYPE_F32, 2, shape);
    anira_tensor_init_host(&out_tensor, out, ANIRA_DTYPE_F32, 2, shape);
    uint32_t exact = 0;
    *not_ok = 0;
    for (uint32_t block = 0; block < INLINE_BLOCKS; ++block) {
        for (uint32_t i = 0; i < INLINE_BLOCK; ++i) { in[i] = sample(block * INLINE_BLOCK + i); }
        size_t delivered = 0;
        s_in_process_call = 1;
        const anira_status status =
            anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered);
        s_in_process_call = 0;
        if (status != ANIRA_OK) { ++*not_ok; }
        int matches = delivered == INLINE_BLOCK;
        for (uint32_t i = 0; i < INLINE_BLOCK && matches; ++i) {
            const uint32_t n = block * INLINE_BLOCK + i;
            const float want = n < latency ? 0.0f : INLINE_GAIN * sample(n - latency);
            matches = out[i] == want;
        }
        if (matches) { ++exact; }
        if (thread != NULL) {
            while (anira_inference_thread_execute(thread) != 0u) {}
        }
    }
    return exact;
}

/* Forced inline on the promising engine against worker on the same engine. */
static void check_inline_against_worker(anira_context* context) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_handler* inline_handler =
        handler_on(context, INLINE_FLAGGED_ID, ANIRA_ENGINE_FLAG_REALTIME_SAFE);
    anira_contract* inline_contract = hard_contract(ANIRA_EXECUTION_INLINE, 4);
    s_engine_calls = 0;
    s_engine_calls_outside = 0;
    check_status(anira_handler_prepare(inline_handler, inline_contract, &err),
                 &err,
                 "anira_handler_prepare (inline)");
    check(anira_handler_get_execution(inline_handler) == ANIRA_EXECUTION_INLINE,
          "the handler runs inline");
    const anira_plan_info row = first_row(inline_handler);
    check(row.execution == (uint32_t)ANIRA_EXECUTION_INLINE, "its plan row says inline");
    check(row.rt_parallel == 1u, "one inference at a time");
    check(row.warmup_iterations == 4u && row.warmup_outcome != (uint32_t)ANIRA_WARMUP_OUTCOME_NONE,
          "the warm-up pass ran its four inferences on the calling thread, without a pool");
    check(s_engine_calls == 4u, "the pass's inferences are the engine calls of the prepare");
    const uint32_t inline_latency = anira_handler_get_latency(inline_handler, 0);
    /* Block 128 over hop 512: the inline latency is P * (q - 1) / q with q = 4 calls per hop. */
    check(inline_latency == INLINE_HOP - INLINE_BLOCK, "the inline latency has no queue term");

    s_engine_calls = 0;
    s_engine_calls_outside = 0;
    uint32_t not_ok = 0;
    const uint32_t inline_exact = stream(inline_handler, NULL, inline_latency, &not_ok);
    printf("inline: latency %u samples, %u of %u blocks exact, %u engine calls\n",
           inline_latency,
           inline_exact,
           INLINE_BLOCKS,
           s_engine_calls);
    check(inline_exact == INLINE_BLOCKS, "every inline block is the input times the gain");
    check(not_ok == 0u, "every inline call returned ANIRA_OK: no miss, without any thread");
    check(s_engine_calls == INLINE_BLOCKS * INLINE_BLOCK / INLINE_HOP,
          "one engine call per hop the calls completed");
    check(s_engine_calls_outside == 0u, "every engine call ran inside a process call");
    anira_handler_destroy(inline_handler);
    anira_contract_destroy(inline_contract);

    anira_handler* worker_handler =
        handler_on(context, INLINE_FLAGGED_ID, ANIRA_ENGINE_FLAG_REALTIME_SAFE);
    anira_contract* worker_contract = hard_contract(ANIRA_EXECUTION_WORKER, 0);
    check_status(anira_handler_prepare(worker_handler, worker_contract, &err),
                 &err,
                 "anira_handler_prepare (worker)");
    check(anira_handler_get_execution(worker_handler) == ANIRA_EXECUTION_WORKER,
          "the second handler runs worker");
    anira_inference_thread* thread = NULL;
    check_status(anira_inference_thread_create(context, ANIRA_THREAD_REALTIME, &thread, &err),
                 &err,
                 "anira_inference_thread_create");
    const uint32_t worker_latency = anira_handler_get_latency(worker_handler, 0);
    s_engine_calls = 0;
    s_engine_calls_outside = 0;
    const uint32_t worker_exact = stream(worker_handler, thread, worker_latency, &not_ok);
    printf(
        "worker: latency %u samples, %u of %u blocks exact, %u engine calls (%u outside a "
        "process call)\n",
        worker_latency,
        worker_exact,
        INLINE_BLOCKS,
        s_engine_calls,
        s_engine_calls_outside);
    check(worker_exact == INLINE_BLOCKS, "the worker stream has the same samples, at its latency");
    check(worker_latency > inline_latency, "the worker latency carries the queue term");
    check(s_engine_calls_outside == s_engine_calls && s_engine_calls > 0u,
          "under worker every engine call ran on the inference thread, outside a process call");
    anira_inference_thread_destroy(thread);
    anira_handler_destroy(worker_handler);
    anira_contract_destroy(worker_contract);
}

/* The default: auto takes inline for the promising engine, worker for the same engine without
   the flag. */
static void check_auto(anira_context* context) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_contract* contract = hard_contract(ANIRA_EXECUTION_AUTO, 0);
    anira_execution stored = ANIRA_EXECUTION_FORCE32;
    check_status(anira_contract_hard_execution(contract, &stored),
                 NULL,
                 "anira_contract_hard_execution");
    check(stored == ANIRA_EXECUTION_AUTO, "a new contract's execution is AUTO");
    anira_handler* flagged =
        handler_on(context, INLINE_FLAGGED_ID, ANIRA_ENGINE_FLAG_REALTIME_SAFE);
    check_status(anira_handler_prepare(flagged, contract, &err),
                 &err,
                 "anira_handler_prepare (auto)");
    check(anira_handler_get_execution(flagged) == ANIRA_EXECUTION_INLINE,
          "auto takes inline for an engine of the module that promises real-time safety");
    anira_handler* plain = handler_on(context, INLINE_PLAIN_ID, 0u);
    check_status(anira_handler_prepare(plain, contract, &err),
                 &err,
                 "anira_handler_prepare (auto)");
    check(anira_handler_get_execution(plain) == ANIRA_EXECUTION_WORKER,
          "auto keeps worker for an engine without the promise");
    anira_handler_destroy(plain);
    anira_handler_destroy(flagged);
    anira_contract_destroy(contract);
}

int main(void) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    /* No pool: inline needs none, and worker's queue is driven by this test. */
    check_status(anira_context_config_set_realtime_threads(config, 0),
                 NULL,
                 "anira_context_config_set_realtime_threads");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");
    check_inline_against_worker(context);
    check_auto(context);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
