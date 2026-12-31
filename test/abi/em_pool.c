/*
 * The node test of the context's pool on WebAssembly: a context of two inference threads, which
 * anira starts as Wasm Workers (InferenceThread::start), each importing the worker module named
 * on the command line (em_pool_module.mjs: a JavaScript engine that doubles its input, defined on
 * the registry of the Worker's scope) before it enters its loop. The main thread pushes blocks
 * through a Hard handler over that engine and waits for each (anira_handler_process_wait); the
 * blocks come back doubled at the handler's latency. Prepared again under driver_ratio 1, the
 * ordinary anira_handler_process spins for each block's own inference (no latency, no miss).
 * Destroying the handler unloads the engine's
 * model, which both parked Workers are woken for at once (each releases what its engine built
 * for it); destroying the context stops the pool: its Workers return from their loops and are
 * terminated, and the core reports no thread and no loop afterwards. Exit code 0 on success;
 * every failed check prints one line.
 * usage: node anira_em_pool.js <path of em_pool_module.mjs>
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/anira_em.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The wasm32 layout of the records the package writes by offset (web/src/Context.ts
   THREAD_POLICY, web/src/Pipeline.ts ENGINE_EDGE; docs/anira-v3-architecture.md invariant 11): a
   field that moves fails this build instead of the package's writes. */
#define POOL_FIELD(record, field, offset) \
    _Static_assert(offsetof(record, field) == (offset), "the package writes " #record "." #field)
_Static_assert(sizeof(anira_thread_policy) == 48u, "Context.ts writes 48 bytes");
POOL_FIELD(anira_thread_policy, priority, 4u);
POOL_FIELD(anira_thread_policy, linux_fifo_priority, 8u);
POOL_FIELD(anira_thread_policy, linux_nice, 12u);
POOL_FIELD(anira_thread_policy, apple_computation_ms, 16u);
POOL_FIELD(anira_thread_policy, apple_constraint_ms, 24u);
POOL_FIELD(anira_thread_policy, apple_period_ms, 32u);
POOL_FIELD(anira_thread_policy, apple_relative_priority, 40u);
_Static_assert(sizeof(anira_engine_edge) == 12u, "Pipeline.ts writes 12 bytes");
POOL_FIELD(anira_engine_edge, edge_class, 4u);
POOL_FIELD(anira_engine_edge, reason, 8u);

#define POOL_THREADS 2u
#define POOL_BLOCK 128u
#define POOL_BLOCKS 32u
#define POOL_ENGINE_ID "org.anira-test.pool-double"
#define POOL_WAIT_MS 5000.0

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

/* The engine's key on the registry: FNV-1a of the id, as the package's keyOf computes it. */
static uint32_t key_of(const char* name) {
    uint32_t hash = 0x811c9dc5u;
    for (const char* c = name; *c != '\0'; ++c) {
        hash ^= (uint32_t)(unsigned char)*c;
        hash *= 0x01000193u;
    }
    return hash;
}

int main(int argc, char** argv) {
    static const char k_json[] =
        "{\"models\": [{\"engine\": \"" POOL_ENGINE_ID
        "\", \"path\": \"never-opened.bin\"}],"
        " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\", \"role\": \"streamed\","
        " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
        " \"window\": {\"min\": 128, \"max\": 128}}],"
        " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\", \"role\": \"streamed\","
        " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
        " \"window\": {\"min\": 128, \"max\": 128}}]}";
    if (argc < 2) {
        printf("FAILED: usage: anira_em_pool <path of em_pool_module.mjs>\n");
        return 1;
    }
    char url[1024];
    snprintf(url, sizeof url, "file://%s", argv[1]);

    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    anira_model_config* model = NULL;
    anira_pipeline* pipeline = NULL;
    anira_handler* handler = NULL;
    anira_contract* contract = NULL;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    check_status(anira_context_config_set_realtime_threads(config, POOL_THREADS),
                 NULL,
                 "anira_context_config_set_realtime_threads");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_em_context_config_set_worker_module(config, url, &err),
                 &err,
                 "anira_em_context_config_set_worker_module");
    check(
        anira_em_context_config_set_worker_module(NULL, url, NULL) == ANIRA_ERROR_INVALID_ARGUMENT,
        "the worker module setter refuses a NULL config");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");
    check_status(anira_model_config_from_json(k_json, sizeof k_json - 1, NULL, &model, &err),
                 &err,
                 "anira_model_config_from_json");
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, NULL, 0, &err),
                 &err,
                 "anira_pipeline_add_inference");
    check_status(anira_em_pipeline_add_js_engine(pipeline,
                                                 POOL_ENGINE_ID,
                                                 key_of(POOL_ENGINE_ID),
                                                 0,
                                                 ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL,
                                                 NULL,
                                                 NULL,
                                                 &err),
                 &err,
                 "anira_em_pipeline_add_js_engine");
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    check_status(anira_contract_create_hard(POOL_BLOCK, POOL_BLOCK, 48000.0, &contract, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(contract, ANIRA_BUDGET_EXPLICIT, 1.0),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(contract, ANIRA_WARMUP_NONE, 0),
                 NULL,
                 "anira_contract_hard_set_warmup");
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    check(anira_num_realtime_threads() == POOL_THREADS,
          "the context's pool runs two inference threads");
    /* The normal threads' ANIRA_THREADS_AUTO is SHARED on WebAssembly: no normal Worker starts,
     * a realtime SHARED beside it is refused (no group would have threads of its own), and an
     * idle wait set for it is accepted and without effect (one context file serves both
     * targets). */
    check(anira_num_normal_threads() == 0u, "the normal threads are SHARED on WebAssembly");
    {
        anira_context_config* shared = NULL;
        anira_context* refused = NULL;
        anira_error refusal = ANIRA_ERROR_INIT;
        check_status(anira_context_config_create(&shared, &err),
                     &err,
                     "anira_context_config_create");
        check_status(anira_context_config_set_realtime_threads(shared, ANIRA_THREADS_SHARED),
                     NULL,
                     "anira_context_config_set_realtime_threads");
        check(anira_context_create(shared, &refused, &refusal) == ANIRA_ERROR_CONFIG &&
                  refused == NULL,
              "a realtime SHARED beside the normal threads' AUTO is both groups SHARED");
        check(strstr(refusal.message, "on WebAssembly") != NULL, refusal.message);
        /* The pool's own count, so that the context grows no group. */
        check_status(anira_context_config_set_realtime_threads(shared, POOL_THREADS),
                     NULL,
                     "anira_context_config_set_realtime_threads");
        check_status(anira_context_config_set_normal_idle_wait(shared, ANIRA_WAIT_SPIN_BACKOFF),
                     NULL,
                     "anira_context_config_set_normal_idle_wait");
        /* A thread policy likewise: accepted and without effect where the normal threads are
         * SHARED by their AUTO, and refused as natively where it cannot apply anywhere (a
         * realtime level not above the normal level: a context file fails the same everywhere). */
        anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
        policy.priority = ANIRA_THREAD_PRIORITY_LOW;
        check_status(anira_context_config_set_normal_thread_policy(shared, &policy),
                     NULL,
                     "anira_context_config_set_normal_thread_policy");
        anira_context* accepted = NULL;
        check_status(anira_context_create(shared, &accepted, &err),
                     &err,
                     "anira_context_create with an idle wait and a policy for the normal "
                     "threads' AUTO");
        anira_context_destroy(accepted);
        check_status(anira_context_config_set_normal_thread_policy(shared, NULL),
                     NULL,
                     "anira_context_config_set_normal_thread_policy");
        check_status(anira_context_config_set_realtime_thread_policy(shared, &policy),
                     NULL,
                     "anira_context_config_set_realtime_thread_policy");
        refusal = ANIRA_ERROR_INIT;
        check(anira_context_create(shared, &refused, &refusal) == ANIRA_ERROR_CONFIG &&
                  refused == NULL,
              "a realtime level below the normal level is refused on WebAssembly too");
        check(strstr(refusal.message, "is not above") != NULL, refusal.message);
        anira_context_config_destroy(shared);
        check(anira_num_realtime_threads() == POOL_THREADS && anira_num_normal_threads() == 0u,
              "the accepted context grew no group");
    }

    float in[POOL_BLOCK];
    float out[POOL_BLOCK];
    int64_t shape[2] = {1, POOL_BLOCK};
    anira_tensor in_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&in_tensor, in, ANIRA_DTYPE_F32, 2, shape);
    anira_tensor_init_host(&out_tensor, out, ANIRA_DTYPE_F32, 2, shape);
    const uint32_t lag = anira_handler_get_latency(handler, 0) / POOL_BLOCK;
    uint32_t matched = 0;
    for (uint32_t block = 0; block < POOL_BLOCKS; ++block) {
        for (uint32_t i = 0; i < POOL_BLOCK; ++i) { in[i] = (float)(block + 1u); }
        size_t delivered = 0;
        /* The first blocks wait for the Workers to import their module. */
        const anira_status status = anira_handler_process_wait(handler,
                                                               &in_tensor,
                                                               0,
                                                               &out_tensor,
                                                               0,
                                                               &delivered,
                                                               POOL_WAIT_MS);
        if (status != ANIRA_OK && status != ANIRA_MISSED) {
            check_status(status, NULL, "anira_handler_process_wait");
            continue;
        }
        if (block >= lag && delivered == POOL_BLOCK && out[0] == 2.0f * (float)(block + 1u - lag) &&
            out[POOL_BLOCK - 1u] == 2.0f * (float)(block + 1u - lag)) {
            ++matched;
        }
    }
    printf("blocks doubled by the pool's Wasm Workers: %u of %u\n", matched, POOL_BLOCKS);
    check(matched >= POOL_BLOCKS - lag - 1u, "the pool's Workers ran the blocks");

    /* The ordinary entry under a driver ratio above 0 (#264): at driver_ratio 1 and a host rate
     * that makes a block last one second, the latency counts on the wait (none at all), and each
     * anira_handler_process spins on the main thread until a Worker has doubled the call's own
     * block, never a miss. */
    check_status(anira_contract_hard_set_host_blocks(contract, POOL_BLOCK, POOL_BLOCK, POOL_BLOCK),
                 NULL,
                 "anira_contract_hard_set_host_blocks");
    check_status(anira_contract_hard_set_driver_ratio(contract, 1.0),
                 NULL,
                 "anira_contract_hard_set_driver_ratio");
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    check(anira_handler_get_driver_ratio(handler) == 1.0, "the prepare resolved driver_ratio 1");
    check(anira_handler_get_latency(handler, 0) == 0u, "the latency counts on the wait");
    uint32_t waited = 0;
    for (uint32_t block = 0; block < POOL_BLOCKS; ++block) {
        for (uint32_t i = 0; i < POOL_BLOCK; ++i) { in[i] = (float)(block + 1u); }
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered);
        if (status == ANIRA_OK && delivered == POOL_BLOCK && out[0] == 2.0f * (float)(block + 1u) &&
            out[POOL_BLOCK - 1u] == 2.0f * (float)(block + 1u)) {
            ++waited;
        }
    }
    printf("blocks the ordinary entry waited for under driver_ratio 1: %u of %u\n",
           waited,
           POOL_BLOCKS);
    check(waited == POOL_BLOCKS, "the ordinary entry waited for every block, never a miss");
    check(anira_handler_rt_error(handler) == ANIRA_OK, "nothing was recorded");

    anira_handler_destroy(handler);
    anira_pipeline_destroy(pipeline);
    anira_contract_destroy(contract);
    anira_model_config_destroy(model);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
    check(anira_num_realtime_threads() == 0u, "the pool stopped with the last context");
    /* A Worker that left its loop by its own return, not one that died inside it: a thread that
     * never unwinds stays counted. */
    check(anira_em_inference_threads_in_loop() == 0u,
          "every Worker of the pool returned from its loop");

    /* The next generation's shape is its first context's: under a realtime SHARED the normal
     * threads run the Hard handlers' work, and on WebAssembly the context starts them. */
    {
        anira_context_config* shared = NULL;
        anira_context* normal_only = NULL;
        check_status(anira_context_config_create(&shared, &err),
                     &err,
                     "anira_context_config_create");
        check_status(anira_context_config_set_realtime_threads(shared, ANIRA_THREADS_SHARED),
                     NULL,
                     "anira_context_config_set_realtime_threads");
        check_status(anira_context_config_set_normal_threads(shared, 1u),
                     NULL,
                     "anira_context_config_set_normal_threads");
        check_status(anira_context_config_set_log_drain(shared, ANIRA_LOG_DRAIN_MANUAL, 10),
                     NULL,
                     "anira_context_config_set_log_drain");
        check_status(anira_em_context_config_set_worker_module(shared, url, &err),
                     &err,
                     "anira_em_context_config_set_worker_module");
        check_status(anira_context_create(shared, &normal_only, &err),
                     &err,
                     "anira_context_create with the realtime threads SHARED");
        check(anira_num_normal_threads() == 1u && anira_num_realtime_threads() == 0u,
              "under a realtime SHARED the context starts a normal Worker and no realtime one");
        anira_context_destroy(normal_only);
        anira_context_config_destroy(shared);
        check(anira_num_normal_threads() == 0u, "the normal threads stopped with the context");
    }
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
