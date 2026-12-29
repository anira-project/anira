/*
 * The node smoke test of anira/anira_em.h (WebAssembly only): one thread, no Worker.
 * em_smoke.pre.js installs the scope's registry before main runs; this file runs a JavaScript
 * processor (pre_process, post_process, reset, init, prepare, unprepare, release) and a JavaScript
 * engine (process, query, and the crossing behind a model's unload) on one Hard handler, driving
 * the inference queue itself with anira_inference_thread_execute, catches a throwing hook in the
 * trampoline, and receives a log record through the JavaScript log hook; a forced hybrid
 * execution is refused at prepare (#260), and so is a forced inline over the JavaScript engine
 * (#259), which auto runs on the inference threads. Beside a stream whose inline execution
 * ANIRA_EXECUTION_AUTO chose (a C engine of the module with the real-time promise), an added
 * variant on the JavaScript engine is refused too, whatever flags that engine declared: it could
 * only run inline, on the driver thread. Exit code 0 on success; every failed check
 * prints one line.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/processor.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/anira_em.h>
#include <emscripten/em_js.h>
#include <emscripten/em_macros.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define SMOKE_BLOCK 128u
#define SMOKE_BLOCKS 16u
#define SMOKE_PROCESSOR_KEY 3u
#define SMOKE_THROWING_KEY 99u
#define SMOKE_ENGINE_KEY 7u
#define SMOKE_ENGINE_ID "org.anira-test.js-double"
#define SMOKE_QUERY_KEY 8u
#define SMOKE_QUERY_ID "org.anira-test.js-query"
#define SMOKE_C_ENGINE_ID "org.anira-test.c-copy-promised"

/* The EM_JS macros end their own declarations: no semicolon follows them (-pedantic). */
EM_JS_DEPS(anira_em_smoke, "$UTF8ToString")

/* The pre-js reads the records through the offsets the compiler gives, never by hand. */
EM_JS(void,
      smoke_set_layout,
      (uint32_t ctx_inputs, uint32_t ctx_outputs, uint32_t record_level, uint32_t record_message),
      {
          Module.smoke.layout = {
              ctxInputs: ctx_inputs,
              ctxOutputs: ctx_outputs,
              recordLevel: record_level,
              recordMessage: record_message
          };
      })
EM_JS(uint32_t, smoke_count, (const char* name), {
    return Module.smoke.counts[UTF8ToString(name)] >>> 0;
})

static int s_failures = 0;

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

/* A throwing hook is caught in the trampoline and fails the call; nothing unwinds into C. */
static void check_throwing_hook(void) {
    anira_processor_desc desc = ANIRA_PROCESSOR_DESC_INIT;
    check(anira_em_processor_desc_init(NULL, 0, ANIRA_EM_PROCESSOR_HOOK_PRE, 0) ==
              ANIRA_ERROR_INVALID_ARGUMENT,
          "anira_em_processor_desc_init refuses a NULL desc");
    /* The bits are 1u << ANIRA_PHASE_*: the inference phase (bit 3) is no processor phase, and
       nothing lies above init (bit 9). */
    check(anira_em_processor_desc_init(&desc, 0, 1u << ANIRA_PHASE_INFERENCE, 0) ==
              ANIRA_ERROR_INVALID_ARGUMENT,
          "anira_em_processor_desc_init refuses the inference phase's bit");
    check(anira_em_processor_desc_init(&desc, 0, 1024u, 0) == ANIRA_ERROR_INVALID_ARGUMENT,
          "anira_em_processor_desc_init refuses an undefined bit");
    check_status(
        anira_em_processor_desc_init(&desc, SMOKE_THROWING_KEY, ANIRA_EM_PROCESSOR_HOOK_PRE, 0),
        NULL,
        "anira_em_processor_desc_init");
    check(desc.pre_process != NULL && desc.post_process == NULL && desc.release != NULL,
          "one slot per bit, the release slot always");
    check(desc.realtime_phases == 0u, "no promise unless one is stated");
    desc.release(desc.user_data);
    check_status(anira_em_processor_desc_init(&desc,
                                              SMOKE_THROWING_KEY,
                                              ANIRA_EM_PROCESSOR_HOOK_PRE,
                                              ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS)),
                 NULL,
                 "anira_em_processor_desc_init with a promise");
    check(desc.realtime_phases == ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS),
          "the stated promise, as given");
    anira_processor_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    /* Three throws within a second: three failed calls, one console line (the report is
       rate-limited; the log of this test shows it). */
    for (int i = 0; i < 3; ++i) {
        check(desc.pre_process(&ctx, NULL, desc.user_data) == ANIRA_ERROR_UNKNOWN,
              "a throwing processor hook fails its call with ANIRA_ERROR_UNKNOWN");
    }
    desc.release(desc.user_data);
    check(smoke_count("thrown") == 3u, "the throwing hook ran three times");
    check(smoke_count("reported") == 1u, "one console report for the three throws");
}

#define SMOKE_MODEL_JSON_ON(engine, path)                                                \
    "{\"models\": [{\"engine\": \"" engine "\", \"path\": \"" path                       \
    "\"}],"                                                                              \
    " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\", \"role\": \"streamed\","   \
    " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"                    \
    " \"window\": {\"min\": 128, \"max\": 128}}],"                                       \
    " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\", \"role\": \"streamed\"," \
    " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"                    \
    " \"window\": {\"min\": 128, \"max\": 128}}]}"
#define SMOKE_MODEL_JSON(path) SMOKE_MODEL_JSON_ON(SMOKE_ENGINE_ID, path)

static anira_model_config* model_of(const char* json, size_t size, anira_error* err) {
    anira_model_config* model = NULL;
    check_status(anira_model_config_from_json(json, size, NULL, &model, err),
                 err,
                 "anira_model_config_from_json");
    return model;
}

static anira_model_config* smoke_model(anira_error* err) {
    static const char k_json[] = SMOKE_MODEL_JSON("never-opened.bin");
    return model_of(k_json, sizeof k_json - 1, err);
}

/* The same form over another file: another loaded model of the engine. */
static anira_model_config* other_smoke_model(anira_error* err) {
    static const char k_json[] = SMOKE_MODEL_JSON("never-opened-either.bin");
    return model_of(k_json, sizeof k_json - 1, err);
}

/* A prepared handler over `model` on the JavaScript engine, without a processor. */
static anira_handler* engine_handler(anira_context* context,
                                     const anira_model_config* model,
                                     const anira_contract* contract) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_pipeline* pipeline = NULL;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    anira_backend_id candidate;
    memset(&candidate, 0, sizeof candidate);
    candidate.struct_size = sizeof candidate;
    candidate.engine = ANIRA_ENGINE_CUSTOM;
    candidate.provider = ANIRA_PROVIDER_CPU;
    candidate.engine_id = SMOKE_ENGINE_ID;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    check_status(anira_em_pipeline_add_js_engine(pipeline,
                                                 SMOKE_ENGINE_ID,
                                                 SMOKE_ENGINE_KEY,
                                                 0,
                                                 ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
                                                 NULL,
                                                 NULL,
                                                 &err),
                 &err,
                 "anira_em_pipeline_add_js_engine");
    anira_handler* handler = NULL;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    anira_pipeline_destroy(pipeline);
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    return handler;
}

/* A JavaScript engine's objects of a loaded model live in the scope that ran its calls, which
   the control thread of an unload cannot reach: the unload takes the model off the list of the
   loaded ones, and the thread that runs engine calls hands that list to its registry at its
   next look at the queue (ANIRA_PHASE_UNLOAD), once per unload. `handler` ran the stream on the
   pipeline's model; a second handler of the pipeline shares that loaded model (one engine
   object, an equal model), and a third, on a pipeline of its own, holds another one. */
static void check_unload_crossing(anira_context* context,
                                  const anira_pipeline* pipeline,
                                  const anira_contract* contract,
                                  anira_handler* handler,
                                  anira_inference_thread* thread) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_handler* sharing = NULL;
    check_status(anira_handler_create(context, pipeline, &sharing, &err),
                 &err,
                 "anira_handler_create");
    check_status(anira_handler_prepare(sharing, contract, &err), &err, "anira_handler_prepare");
    anira_model_config* other_model = other_smoke_model(&err);
    anira_handler* other = engine_handler(context, other_model, contract);
    anira_model_config_destroy(other_model);
    (void)anira_inference_thread_execute(thread);
    check(smoke_count("unload") == 0u, "no model was unloaded yet: nothing crosses");

    anira_handler_destroy(handler);
    (void)anira_inference_thread_execute(thread);
    check(smoke_count("unload") == 0u,
          "a model another handler still holds stays loaded: its release crosses nothing");

    anira_handler_destroy(sharing);
    check(smoke_count("unload") == 0u,
          "the unload itself crosses nothing: the thread that runs the engine does");
    (void)anira_inference_thread_execute(thread);
    check(smoke_count("unload") == 1u,
          "the first look at the queue behind the unload crosses once");
    check(smoke_count("stillLoaded") == 1u && smoke_count("lastRunListed") == 0u,
          "with the loaded models of now: the other handler's, not the one the engine ran");
    (void)anira_inference_thread_execute(thread);
    check(smoke_count("unload") == 1u, "one crossing per unload");

    anira_handler_destroy(other);
    (void)anira_inference_thread_execute(thread);
    check(smoke_count("unload") == 2u && smoke_count("stillLoaded") == 0u,
          "the last model's unload crosses with no model loaded");
}

/* A JavaScript engine with a providers list, built with anira_em_engine_desc_init: the
   capabilities ask its query, whose mask keeps the CPU path and drops the other provider. */
static void check_query_engine(anira_pipeline* pipeline, const anira_context* context) {
    static const char* const k_providers[2] = {"cpu", "org.anira-test.never-usable"};
    anira_error err = ANIRA_ERROR_INIT;
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    check(anira_em_engine_desc_init(&desc, SMOKE_QUERY_KEY, 4u, 0, NULL, NULL) ==
              ANIRA_ERROR_INVALID_ARGUMENT,
          "anira_em_engine_desc_init refuses an undefined bit");
    check_status(anira_em_engine_desc_init(&desc,
                                           SMOKE_QUERY_KEY,
                                           ANIRA_EM_ENGINE_HOOK_QUERY,
                                           ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
                                           NULL,
                                           NULL),
                 NULL,
                 "anira_em_engine_desc_init");
    check(desc.flags == ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL, "the engine's flags, as given");
    check(desc.process != NULL && desc.query != NULL && desc.reset == NULL && desc.init == NULL &&
              desc.release != NULL && desc.edge == NULL,
          "process always, query per bit, the release slot always, init never, no edge "
          "statement without one");
    /* Edge statements per direction: refused where one names no class; else kept, the reasons
       copied, and answered by the descriptor's edge for the slots of their direction without
       crossing into JavaScript; a direction without one keeps the provider rule's record. */
    {
        anira_engine_desc stated = ANIRA_ENGINE_DESC_INIT;
        anira_engine_edge edge = ANIRA_ENGINE_EDGE_INIT;
        edge.edge_class = 9u;
        check(anira_em_engine_desc_init(&stated, SMOKE_QUERY_KEY, 0u, 0u, &edge, NULL) ==
                  ANIRA_ERROR_INVALID_ARGUMENT,
              "anira_em_engine_desc_init refuses an input class anira_edge_class does not name");
        check(anira_em_engine_desc_init(&stated, SMOKE_QUERY_KEY, 0u, 0u, NULL, &edge) ==
                  ANIRA_ERROR_INVALID_ARGUMENT,
              "anira_em_engine_desc_init refuses an output class anira_edge_class does not name");
        char reason[] = "two wasm memories";
        edge.edge_class = ANIRA_EDGE_COPY;
        edge.reason = reason;
        check_status(anira_em_engine_desc_init(&stated, SMOKE_QUERY_KEY, 0u, 0u, NULL, &edge),
                     NULL,
                     "anira_em_engine_desc_init with an output statement");
        reason[0] = 'X';
        anira_engine_edge output = ANIRA_ENGINE_EDGE_INIT;
        check(stated.edge != NULL &&
                  stated.edge(NULL, 0u, 1u, &output, stated.user_data) == ANIRA_OK &&
                  output.edge_class == ANIRA_EDGE_COPY && output.reason != NULL &&
                  strcmp(output.reason, "two wasm memories") == 0,
              "the descriptor's edge answers an output with its statement, the record's copy");
        anira_engine_edge input = ANIRA_ENGINE_EDGE_INIT;
        input.edge_class = ANIRA_EDGE_UNIFIED_TRANSFER;
        input.reason = "the rule";
        check(stated.edge(NULL, 1u, 0u, &input, stated.user_data) == ANIRA_OK &&
                  input.edge_class == ANIRA_EDGE_UNIFIED_TRANSFER && input.reason != NULL &&
                  strcmp(input.reason, "the rule") == 0,
              "an input, without a statement, keeps the provider rule it arrived with");
        stated.release(stated.user_data); /* never created: the record is the caller's to free */
    }
    desc.providers = k_providers;
    desc.num_providers = 2;
    anira_custom_engine* engine = NULL;
    check_status(anira_custom_engine_create(SMOKE_QUERY_ID, &desc, &engine, &err),
                 &err,
                 "anira_custom_engine_create");
    check_status(anira_pipeline_add_engine(pipeline, engine, &err),
                 &err,
                 "anira_pipeline_add_engine");
    anira_custom_engine_destroy(engine);
    uint32_t count = 0;
    check_status(anira_pipeline_capabilities_backends(pipeline,
                                                      context,
                                                      sizeof(anira_backend_id),
                                                      &count,
                                                      NULL),
                 NULL,
                 "anira_pipeline_capabilities_backends");
    anira_backend_id rows[32];
    count = count < 32u ? count : 32u;
    check_status(anira_pipeline_capabilities_backends(pipeline,
                                                      context,
                                                      sizeof(anira_backend_id),
                                                      &count,
                                                      rows),
                 NULL,
                 "anira_pipeline_capabilities_backends");
    uint32_t query_rows = 0;
    for (uint32_t i = 0; i < count; ++i) {
        if (rows[i].engine_id != NULL && strcmp(rows[i].engine_id, SMOKE_QUERY_ID) == 0) {
            ++query_rows;
            check(rows[i].provider == ANIRA_PROVIDER_CPU, "the query's mask keeps the CPU path");
        }
    }
    check(query_rows == 1u, "one row of the query engine: the provider whose bit is set");
    check(smoke_count("query") >= 1u, "the engine's query crossed at the capabilities call");
}

/* A pre_process hook without its bit in realtime_phases: under a Hard contract it runs on the
   driving thread, so prepare refuses the processor instead of trusting a promise nobody made. */
static void check_unpromised_processor(anira_context* context, const anira_contract* contract) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_model_config* model = smoke_model(&err);
    anira_pipeline* pipeline = NULL;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    anira_backend_id candidate;
    memset(&candidate, 0, sizeof candidate);
    candidate.struct_size = sizeof candidate;
    candidate.engine = ANIRA_ENGINE_CUSTOM;
    candidate.provider = ANIRA_PROVIDER_CPU;
    candidate.engine_id = SMOKE_ENGINE_ID;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    check_status(anira_em_pipeline_add_js_engine(pipeline,
                                                 SMOKE_ENGINE_ID,
                                                 SMOKE_ENGINE_KEY,
                                                 0,
                                                 ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
                                                 NULL,
                                                 NULL,
                                                 &err),
                 &err,
                 "anira_em_pipeline_add_js_engine");
    check_status(anira_em_pipeline_add_js_processor(pipeline,
                                                    SMOKE_PROCESSOR_KEY,
                                                    ANIRA_EM_PROCESSOR_HOOK_PRE,
                                                    0,
                                                    &err),
                 &err,
                 "anira_em_pipeline_add_js_processor without a promise");
    anira_handler* handler = NULL;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    err = ANIRA_ERROR_INIT;
    check(anira_handler_prepare(handler, contract, &err) == ANIRA_ERROR_CONFIG,
          "a Hard prepare refuses a pre_process hook without its bit in realtime_phases");
    anira_handler_destroy(handler);
    anira_pipeline_destroy(pipeline);
    anira_model_config_destroy(model);
}

/* A JavaScript processor and a JavaScript engine (output = 2 x input) on one Hard handler. */
static void check_pipeline(void) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    /* No pool: this test drives the queue itself (anira_inference_thread_execute). */
    check_status(anira_context_config_set_realtime_threads(config, 0),
                 NULL,
                 "anira_context_config_set_realtime_threads");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");

    anira_model_config* model = smoke_model(&err);
    anira_pipeline* pipeline = NULL;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    anira_backend_id candidate;
    memset(&candidate, 0, sizeof candidate);
    candidate.struct_size = sizeof candidate;
    candidate.engine = ANIRA_ENGINE_CUSTOM;
    candidate.provider = ANIRA_PROVIDER_CPU;
    candidate.engine_id = SMOKE_ENGINE_ID;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    check(anira_em_pipeline_add_js_engine(pipeline,
                                          "no-dot",
                                          SMOKE_ENGINE_KEY,
                                          0,
                                          0,
                                          NULL,
                                          NULL,
                                          &err) == ANIRA_ERROR_INVALID_ARGUMENT,
          "anira_em_pipeline_add_js_engine refuses an id without a '.'");
    check_status(anira_em_pipeline_add_js_engine(
                     pipeline,
                     SMOKE_ENGINE_ID,
                     SMOKE_ENGINE_KEY,
                     ANIRA_EM_ENGINE_HOOK_QUERY,
                     ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE,
                     NULL,
                     NULL,
                     &err),
                 &err,
                 "anira_em_pipeline_add_js_engine");
    check_status(
        anira_em_pipeline_add_js_processor(
            pipeline,
            SMOKE_PROCESSOR_KEY,
            ANIRA_EM_PROCESSOR_HOOK_PRE | ANIRA_EM_PROCESSOR_HOOK_POST |
                ANIRA_EM_PROCESSOR_HOOK_RESET | ANIRA_EM_PROCESSOR_HOOK_INIT |
                ANIRA_EM_PROCESSOR_HOOK_PREPARE | ANIRA_EM_PROCESSOR_HOOK_UNPREPARE |
                ANIRA_EM_PROCESSOR_HOOK_RELEASE,
            ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS) | ANIRA_PHASE_BIT(ANIRA_PHASE_POST_PROCESS) |
                ANIRA_PHASE_BIT(ANIRA_PHASE_RESET),
            &err),
        &err,
        "anira_em_pipeline_add_js_processor");
    check(anira_em_pipeline_add_js_processor(pipeline,
                                             SMOKE_PROCESSOR_KEY,
                                             ANIRA_EM_PROCESSOR_HOOK_PRE,
                                             ANIRA_PHASE_BIT(ANIRA_PHASE_PRE_PROCESS),
                                             &err) == ANIRA_ERROR_INVALID_STATE,
          "a second JavaScript processor is refused");
    check_query_engine(pipeline, context);

    anira_handler* handler = NULL;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    anira_contract* contract = NULL;
    check_status(anira_contract_create_hard(SMOKE_BLOCK, SMOKE_BLOCK, 48000.0, &contract, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(contract, ANIRA_BUDGET_EXPLICIT, 1.0),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(contract, ANIRA_WARMUP_FIXED, 0),
                 NULL,
                 "anira_contract_hard_set_warmup");
    /* No hybrid execution on WebAssembly (#260): the prepare refuses a forced hybrid first, before
       it loads or calls anything, and the handler prepares as before once the contract is back to
       its default. */
    check_status(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_HYBRID),
                 NULL,
                 "anira_contract_hard_set_execution");
    check(anira_handler_prepare(handler, contract, &err) == ANIRA_ERROR_NOT_SUPPORTED,
          "a forced hybrid is refused on WebAssembly");
    check(strstr(err.message, "hybrid") != NULL, "the refusal names hybrid");
    /* Nor a forced inline over a JavaScript engine (#259): its calls cross into the registry of
       an inference thread's realm, which the driver thread does not have. */
    check_status(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_INLINE),
                 NULL,
                 "anira_contract_hard_set_execution");
    err = ANIRA_ERROR_INIT;
    check(anira_handler_prepare(handler, contract, &err) == ANIRA_ERROR_NOT_SUPPORTED,
          "a forced inline over a JavaScript engine is refused on WebAssembly");
    check(strstr(err.message, SMOKE_ENGINE_ID) != NULL && strstr(err.message, "inline") != NULL,
          "the refusal names inline and the JavaScript engine");
    check(strstr(err.message, "use ANIRA_EXECUTION_WORKER, or ANIRA_EXECUTION_AUTO") != NULL,
          "the forced inline's refusal names worker or auto as the remedy");
    check(anira_handler_get_execution(handler) == ANIRA_EXECUTION_AUTO,
          "a refused prepare leaves the handler unprepared: nothing resolved");
    check(anira_handler_get_execution(NULL) == ANIRA_EXECUTION_AUTO,
          "a NULL handler has no execution resolved");
    check_status(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_AUTO),
                 NULL,
                 "anira_contract_hard_set_execution");
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    /* The contract leaves the execution to its default, ANIRA_EXECUTION_AUTO, and the engine
       declares ANIRA_ENGINE_FLAG_REALTIME_SAFE: a JavaScript engine never counts for auto, so the
       handler runs on the inference threads (#259, #268). */
    check(anira_handler_get_execution(handler) == ANIRA_EXECUTION_WORKER,
          "auto keeps a JavaScript engine on worker, whatever flags it declared");
    check(smoke_count("init") == 1u, "the processor's init crossed once");
    check(smoke_count("prepare") == 1u, "the processor's prepare crossed once");

    anira_inference_thread* thread = NULL;
    check_status(anira_inference_thread_create(context, ANIRA_THREAD_REALTIME, &thread, &err),
                 &err,
                 "anira_inference_thread_create");
    const uint32_t latency = anira_handler_get_latency(handler, 0);
    printf("handler latency: %u samples\n", latency);
    float in[SMOKE_BLOCK];
    float out[SMOKE_BLOCK];
    int64_t shape[2] = {1, SMOKE_BLOCK};
    anira_tensor in_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&in_tensor, in, ANIRA_DTYPE_F32, 2, shape);
    anira_tensor_init_host(&out_tensor, out, ANIRA_DTYPE_F32, 2, shape);
    /* The output of a block is the input of `latency` samples ago, doubled: every block from
       the lag on is one the JavaScript engine processed. */
    const uint32_t lag = latency / SMOKE_BLOCK;
    int matched = 0;
    for (uint32_t block = 0; block < SMOKE_BLOCKS; ++block) {
        for (uint32_t i = 0; i < SMOKE_BLOCK; ++i) { in[i] = (float)(block + 1u); }
        size_t delivered = 0;
        check_status(anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered),
                     NULL,
                     "anira_handler_process");
        if (block >= lag && delivered == SMOKE_BLOCK &&
            out[0] == 2.0f * (float)(block + 1u - lag) &&
            out[SMOKE_BLOCK - 1u] == 2.0f * (float)(block + 1u - lag)) {
            ++matched;
        }
        while (anira_inference_thread_execute(thread) != 0u) {}
    }
    printf("blocks doubled by the JavaScript engine: %d of %u\n", matched, SMOKE_BLOCKS);
    check(
        matched >= (int)(SMOKE_BLOCKS - lag),
        "every block from the handler's latency on is the input doubled by the JavaScript engine");
    check(smoke_count("process") >= SMOKE_BLOCKS - 1u, "the engine's process crossed per block");
    check(smoke_count("pre") >= SMOKE_BLOCKS - 1u, "the processor's pre_process crossed per block");
    check(smoke_count("post") >= SMOKE_BLOCKS - 2u,
          "the processor's post_process crossed per block");
    check(smoke_count("reset") == 1u, "the processor's reset crossed once, for the first chunk");

    /* Destroys the handler, and a second handler of the pipeline it makes. */
    check_unload_crossing(context, pipeline, contract, handler, thread);
    anira_inference_thread_destroy(thread);
    check(smoke_count("prepare") == 2u && smoke_count("unprepare") == 2u,
          "the processor's unprepare crossed at the anira_handler_destroy of each prepared "
          "handler");
    anira_pipeline_destroy(pipeline);
    check(smoke_count("release") == 1u, "the processor's release crossed with the last carrier");
    check_unpromised_processor(context, contract);
    anira_contract_destroy(contract);
    anira_model_config_destroy(model);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
}

/* A C engine of the module that promises real-time safety: output 0 is input 0. */
static anira_status ANIRA_CALL promised_copy_engine(const anira_engine_ctx* ctx,
                                                    void* prepared,
                                                    void* user_data) {
    (void)prepared;
    (void)user_data;
    if (ctx->num_inputs == 0u || ctx->num_outputs == 0u) { return ANIRA_OK; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == NULL || out == NULL) { return ANIRA_ERROR_ENGINE; }
    const size_t count = anira_tensor_num_elements(&ctx->outputs[0]);
    for (size_t i = 0; i < count; ++i) { out[i] = in[i]; }
    return ANIRA_OK;
}

/* ANIRA_EXECUTION_AUTO takes inline over the C engine (its promise, and an explicit budget far
   below the block's period). An add keeps the execution, so a variant on the JavaScript engine,
   which declares ANIRA_ENGINE_FLAG_REALTIME_SAFE too, would run inline on the driver thread,
   which the JavaScript engine's registry does not reach (#259): the add is refused with
   ANIRA_ERROR_NOT_SUPPORTED naming the engine, the handler keeps its one plan and its execution,
   and no record is written. */
static void check_auto_inline_refuses_a_javascript_variant(void) {
    static const char k_c_json[] = SMOKE_MODEL_JSON_ON(SMOKE_C_ENGINE_ID, "never-opened.bin");
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    check_status(anira_context_config_set_realtime_threads(config, 0),
                 NULL,
                 "anira_context_config_set_realtime_threads");
    check_status(anira_context_config_set_log_level(config, ANIRA_LOG_WARNING),
                 NULL,
                 "anira_context_config_set_log_level");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");
    anira_model_config* on_c = model_of(k_c_json, sizeof k_c_json - 1, &err);
    anira_model_config* on_js = smoke_model(&err);
    anira_pipeline* pipeline = NULL;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {on_c};
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, NULL, 0, &err),
                 &err,
                 "anira_pipeline_add_inference");
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE;
    desc.process = promised_copy_engine;
    anira_custom_engine* engine = NULL;
    check_status(anira_custom_engine_create(SMOKE_C_ENGINE_ID, &desc, &engine, &err),
                 &err,
                 "anira_custom_engine_create");
    check_status(anira_pipeline_add_engine(pipeline, engine, &err),
                 &err,
                 "anira_pipeline_add_engine");
    check_status(anira_em_pipeline_add_js_engine(
                     pipeline,
                     SMOKE_ENGINE_ID,
                     SMOKE_ENGINE_KEY,
                     0,
                     ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL | ANIRA_ENGINE_FLAG_REALTIME_SAFE,
                     NULL,
                     NULL,
                     &err),
                 &err,
                 "anira_em_pipeline_add_js_engine");
    anira_handler* handler = NULL;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    anira_contract* contract = NULL;
    check_status(anira_contract_create_hard(SMOKE_BLOCK, SMOKE_BLOCK, 48000.0, &contract, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(contract, ANIRA_BUDGET_EXPLICIT, 0.1),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(contract, ANIRA_WARMUP_FIXED, 0),
                 NULL,
                 "anira_contract_hard_set_warmup");
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    check(anira_handler_get_execution(handler) == ANIRA_EXECUTION_INLINE,
          "auto takes inline over a C engine of the module that promises it");

    anira_em_set_log_hook(1u);
    uint32_t variant = 77u;
    err = ANIRA_ERROR_INIT;
    check(anira_handler_add_variant(handler, on_js, &variant, &err) == ANIRA_ERROR_NOT_SUPPORTED,
          "the add of a JavaScript engine's variant beside an auto-chosen inline stream is "
          "refused");
    anira_em_set_log_hook(0u);
    check(strstr(err.message, SMOKE_ENGINE_ID) != NULL && strstr(err.message, "inline") != NULL,
          "the refusal names inline and the JavaScript engine");
    check(strstr(err.message, "as ANIRA_EXECUTION_AUTO chose") != NULL &&
              strstr(err.message, "ANIRA_EXECUTION_WORKER") != NULL,
          "the refusal says auto chose inline and names the worker prepare as a remedy");
    check(variant == 77u, "a refused add hands out no index");
    check(anira_handler_get_execution(handler) == ANIRA_EXECUTION_INLINE,
          "the handler keeps its execution");
    check(anira_plan_report_num_plans(anira_handler_plan_report(handler)) == 1u,
          "the handler keeps its one plan");
    check(smoke_count("autoJavaScript") == 0u, "a refused add writes no record of its plans");

    anira_handler_destroy(handler);
    anira_contract_destroy(contract);
    anira_custom_engine_destroy(engine);
    anira_pipeline_destroy(pipeline);
    anira_model_config_destroy(on_js);
    anira_model_config_destroy(on_c);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
}

/* A record of the core reaches the registry's log while the hook is registered, none after. */
static void check_log_hook(void) {
    anira_em_set_log_hook(1u);
    anira_em_set_log_hook(1u); /* a repeated call changes nothing */
    anira_log(ANIRA_LOG_ERROR, "anira.smoke", "smoke: a record for the JavaScript log hook");
    check(smoke_count("log") == 1u, "the record reached the hook once");
    anira_em_set_log_hook(0u);
    anira_log(ANIRA_LOG_ERROR, "anira.smoke", "smoke: a record after the hook was removed");
    check(smoke_count("log") == 1u, "no record reaches a removed hook");
}

int main(void) {
    smoke_set_layout((uint32_t)offsetof(anira_engine_ctx, inputs),
                     (uint32_t)offsetof(anira_engine_ctx, outputs),
                     (uint32_t)offsetof(anira_log_record, level),
                     (uint32_t)offsetof(anira_log_record, message));
    check_throwing_hook();
    check_pipeline();
    check_auto_inline_refuses_a_javascript_variant();
    check_log_hook();
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
