/*
 * The node test of Async jobs on WebAssembly (#361): a context of two inference threads, which
 * anira starts as Wasm Workers, and a C engine of the module that doubles a Static tensor of four
 * floats behind a gate. The main thread submits jobs and reads them back as a page's end pump
 * does (web/src/InferenceHandler.ts): the handler's end word (anira_em_handler_end_word), then
 * anira_handler_ended, the status, the outputs and the close.
 * - The job options refuse an on_end function (ANIRA_ERROR_NOT_SUPPORTED: a wake in a Worker's
 *   realm cannot settle the page's Promise) and take NULL.
 * - A Wasm Worker of the test asleep on the end word in memory.atomic.wait32 (what the page's
 *   Atomics.waitAsync waits on) is woken by the end of a job the gate held, not by its timeout,
 *   and finds the word one higher.
 * - Sixteen jobs move the word by sixteen, and anira_handler_ended lists the sixteen tickets,
 *   each DONE with its input doubled.
 * - A job cancelled while it is queued ends CANCELLED on an inference thread, which moves the
 *   word as well.
 * - The word keeps its address and its value across a prepare of the handler.
 * Exit code 0 on success; every failed check prints one line.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <anira/abi/thread.h>
#include <anira/abi/ticket.h>
#include <anira/anira_em.h>
#include <emscripten/emscripten.h>
#include <emscripten/wasm_worker.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* The wasm32 layout of the two records the package reads by offset (web/src/Ticket.ts TICKET_INFO,
   web/src/InferenceHandler.ts JOB_COUNTS_FIELDS): a Tier-2 record has no layout that holds on
   every target, so abi/layout-0.txt does not list it, and a field that moves fails this build
   instead of the package's reads. */
#define JOBS_FIELD(record, field, offset) \
    _Static_assert(offsetof(record, field) == (offset), "the package reads " #record "." #field)
_Static_assert(sizeof(anira_ticket_info) == 72u, "Ticket.ts reads 72 bytes of anira_ticket_info");
JOBS_FIELD(anira_ticket_info, status, 4u);
JOBS_FIELD(anira_ticket_info, plan, 8u);
JOBS_FIELD(anira_ticket_info, chunks, 12u);
JOBS_FIELD(anira_ticket_info, chunks_done, 16u);
JOBS_FIELD(anira_ticket_info, chunks_in_order, 20u);
JOBS_FIELD(anira_ticket_info, input_copies, 24u);
JOBS_FIELD(anira_ticket_info, output_copies, 28u);
JOBS_FIELD(anira_ticket_info, submit_ms, 32u);
JOBS_FIELD(anira_ticket_info, start_ms, 40u);
JOBS_FIELD(anira_ticket_info, end_ms, 48u);
JOBS_FIELD(anira_ticket_info, deadline_ms, 56u);
JOBS_FIELD(anira_ticket_info, sequence, 64u);
JOBS_FIELD(anira_ticket_info, discontinuity, 68u);
_Static_assert(sizeof(anira_job_counts) == 36u, "InferenceHandler.ts reads 36 bytes");
JOBS_FIELD(anira_job_counts, submitted, 4u);
JOBS_FIELD(anira_job_counts, refused, 8u);
JOBS_FIELD(anira_job_counts, open, 12u);
JOBS_FIELD(anira_job_counts, pending, 16u);
JOBS_FIELD(anira_job_counts, done, 20u);
JOBS_FIELD(anira_job_counts, late, 24u);
JOBS_FIELD(anira_job_counts, cancelled, 28u);
JOBS_FIELD(anira_job_counts, failed, 32u);

#define JOBS_THREADS 2u
#define JOBS_ELEMENTS 4u
#define JOBS_MANY 16u
#define JOBS_ENGINE_ID "org.anira-test.c-double-gated"
#define JOBS_WAIT_MS 10000.0

static int s_failures = 0;
/* The engine's gate: a call waits while it is 0 (on its inference Worker, which may spin). */
static atomic_int s_gate_open = 1;
/* The engine calls inside the gate's wait now. */
static atomic_int s_at_gate = 0;
/* The end word, and what the test's waiter Worker saw of it. */
static const uint32_t* s_word = NULL;
static atomic_int s_waiter_ready = 0;
static atomic_int s_waiter_result = -1;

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

static uint32_t word_now(void) {
    return __atomic_load_n(s_word, __ATOMIC_SEQ_CST);
}

/* Spins until `done` holds, at most JOBS_WAIT_MS; whether it held. */
static int until(int (*done)(void)) {
    const double deadline = emscripten_get_now() + JOBS_WAIT_MS;
    while (!done()) {
        if (emscripten_get_now() > deadline) { return 0; }
    }
    return 1;
}

static uint32_t s_word_target = 0;
static int word_reached(void) {
    return word_now() == s_word_target;
}
static int threads_in_loop(void) {
    return anira_em_inference_threads_in_loop() == JOBS_THREADS;
}
static int one_at_gate(void) {
    return atomic_load(&s_at_gate) == 1;
}
static int waiter_ready(void) {
    return atomic_load(&s_waiter_ready) != 0;
}
static int waiter_returned(void) {
    return atomic_load(&s_waiter_result) != -1;
}

/* out = 2 * in, after the gate. */
static anira_status ANIRA_CALL doubled(const anira_engine_ctx* ctx,
                                       void* prepared,
                                       void* user_data) {
    (void)prepared;
    (void)user_data;
    atomic_fetch_add(&s_at_gate, 1);
    while (atomic_load(&s_gate_open) == 0) {}
    atomic_fetch_sub(&s_at_gate, 1);
    if (ctx->num_inputs == 0 || ctx->num_outputs == 0) { return ANIRA_ERROR_ENGINE; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == NULL || out == NULL) { return ANIRA_ERROR_ENGINE; }
    for (uint32_t i = 0; i < JOBS_ELEMENTS; ++i) { out[i] = 2.0f * in[i]; }
    return ANIRA_OK;
}

/* The test's waiter: asleep on the end word until a notify, at most 10 s. 0 is a wake ("ok"),
   1 a word that had changed before the sleep, 2 the timeout. */
static void waiter(void) {
    const uint32_t seen = word_now();
    atomic_store(&s_waiter_ready, 1);
    /* The builtin takes an int*; it only reads the word. */
    const int result =
        __builtin_wasm_memory_atomic_wait32((int*)(uintptr_t)s_word, (int)seen, 10000000000LL);
    atomic_store(&s_waiter_result, result);
}

static void ANIRA_CALL on_end(anira_handler* handler,
                              anira_ticket ticket,
                              anira_ticket_status status,
                              void* user_data) {
    (void)handler;
    (void)ticket;
    (void)status;
    (void)user_data;
}

/* One job of `value` (its four inputs value, value + 1, ...) into `out`. */
static anira_ticket submit(anira_handler* handler, float value, float* in, float* out) {
    const int64_t shape[1] = {JOBS_ELEMENTS};
    for (uint32_t i = 0; i < JOBS_ELEMENTS; ++i) {
        in[i] = value + (float)i;
        out[i] = 0.0f;
    }
    anira_tensor tensors[2];
    anira_tensor_init_host(&tensors[0], in, ANIRA_DTYPE_F32, 1, shape);
    anira_tensor_init_host(&tensors[1], out, ANIRA_DTYPE_F32, 1, shape);
    anira_ticket ticket = ANIRA_TICKET_INVALID;
    check_status(
        anira_handler_submit(handler, &tensors[0], 1, &tensors[1], 1, NULL, -1.0, NULL, &ticket),
        NULL,
        "anira_handler_submit");
    return ticket;
}

static int doubled_out(const float* in, const float* out) {
    for (uint32_t i = 0; i < JOBS_ELEMENTS; ++i) {
        if (out[i] != 2.0f * in[i]) { return 0; }
    }
    return 1;
}

int main(void) {
    static const char k_json[] =
        "{\"models\": [{\"engine\": \"" JOBS_ENGINE_ID
        "\", \"path\": \"never-opened.bin\"}],"
        " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\", \"role\": \"static\","
        " \"axes\": [[\"any\", 4]]}],"
        " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\", \"role\": \"static\","
        " \"axes\": [[\"any\", 4]]}]}";
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    anira_model_config* model = NULL;
    anira_pipeline* pipeline = NULL;
    anira_custom_engine* engine = NULL;
    anira_handler* handler = NULL;
    anira_contract* contract = NULL;

    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    check_status(anira_context_config_set_realtime_threads(config, JOBS_THREADS),
                 NULL,
                 "anira_context_config_set_realtime_threads");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");
    check_status(anira_model_config_from_json(k_json, sizeof k_json - 1, NULL, &model, &err),
                 &err,
                 "anira_model_config_from_json");
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, NULL, 0, &err),
                 &err,
                 "anira_pipeline_add_inference");
    anira_engine_desc desc = ANIRA_ENGINE_DESC_INIT;
    desc.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;
    desc.process = doubled;
    check_status(anira_custom_engine_create(JOBS_ENGINE_ID, &desc, &engine, &err),
                 &err,
                 "anira_custom_engine_create");
    check_status(anira_pipeline_add_engine(pipeline, engine, &err),
                 &err,
                 "anira_pipeline_add_engine");
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    if (s_failures != 0) { return 1; }

    check(anira_em_handler_end_word(NULL) == NULL, "a NULL handler has no end word");
    s_word = anira_em_handler_end_word(handler);
    check(s_word != NULL && ((uintptr_t)s_word & 3u) == 0u, "the end word is a 4-byte word");
    if (s_word == NULL) { return 1; }
    check(word_now() == 0u, "the end word starts at 0");

    /* The Workers enter their loops while the main thread waits (node starts them at once). */
    check(until(threads_in_loop), "both inference Workers entered their loops");
    check_status(anira_contract_create_async(&contract, &err), &err, "anira_contract_create_async");
    /* One job at a time: a second one stays queued behind one the gate holds. */
    check_status(anira_contract_async_set_policy(contract, ANIRA_LATE_FINISH, 1, 0),
                 NULL,
                 "anira_contract_async_set_policy");
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    if (s_failures != 0) { return 1; }

    /* No wake in a Worker's realm on the web: the options refuse a function and take NULL. */
    {
        anira_job_options* options = NULL;
        check_status(anira_job_options_create(&options, &err), &err, "anira_job_options_create");
        check(anira_job_options_set_on_end(options, on_end, NULL) == ANIRA_ERROR_NOT_SUPPORTED,
              "an on_end function is refused on WebAssembly");
        check(anira_job_options_set_on_end(options, NULL, NULL) == ANIRA_OK,
              "a NULL on_end is accepted on WebAssembly");
        anira_job_options_destroy(options);
    }

    float in[JOBS_MANY][JOBS_ELEMENTS];
    float out[JOBS_MANY][JOBS_ELEMENTS];

    /* The notify: a waiter asleep on the word is woken by the end of a job the gate held. */
    {
        atomic_store(&s_gate_open, 0);
        const anira_ticket held = submit(handler, 1.0f, in[0], out[0]);
        check(until(one_at_gate), "the held job reached the engine");
        const emscripten_wasm_worker_t worker = emscripten_malloc_wasm_worker(1u << 16);
        check(worker != 0, "emscripten_malloc_wasm_worker");
        if (worker != 0) {
            emscripten_wasm_worker_post_function_v(worker, waiter);
            check(until(waiter_ready), "the waiter read the word");
            /* Long enough for the waiter to be inside its wait. */
            const double asleep = emscripten_get_now() + 200.0;
            while (emscripten_get_now() < asleep) {}
            check(word_now() == 0u, "no end before the gate opens");
            atomic_store(&s_gate_open, 1);
            check(until(waiter_returned), "the waiter returned");
            printf("the waiter's wait returned %d (0: woken)\n", atomic_load(&s_waiter_result));
            check(atomic_load(&s_waiter_result) == 0,
                  "the end's notify woke the waiter, not its timeout");
            emscripten_terminate_wasm_worker(worker);
        } else {
            atomic_store(&s_gate_open, 1);
        }
        s_word_target = 1u;
        check(until(word_reached), "one end moved the word by one");
        anira_ticket listed[2] = {ANIRA_TICKET_INVALID, ANIRA_TICKET_INVALID};
        uint32_t count = 2;
        check_status(anira_handler_ended(handler, listed, &count), NULL, "anira_handler_ended");
        check(count == 1u && listed[0] == held, "ended lists the held job's ticket");
        check(anira_handler_ticket_status(handler, held) == ANIRA_TICKET_DONE,
              "the held job ended DONE");
        check(doubled_out(in[0], out[0]), "the held job's output is its input doubled");
        check_status(anira_handler_ticket_close(handler, held), NULL, "anira_handler_ticket_close");
    }

    /* Many jobs: one move of the word per end, and every ticket listed. */
    {
        const uint32_t before = word_now();
        anira_ticket tickets[JOBS_MANY];
        for (uint32_t job = 0; job < JOBS_MANY; ++job) {
            tickets[job] = submit(handler, (float)(10u * (job + 1u)), in[job], out[job]);
        }
        s_word_target = before + JOBS_MANY;
        check(until(word_reached), "sixteen ends moved the word by sixteen");
        anira_ticket listed[JOBS_MANY + 1u];
        uint32_t count = JOBS_MANY + 1u;
        check_status(anira_handler_ended(handler, listed, &count), NULL, "anira_handler_ended");
        printf("tickets ended behind %u moves of the word: %u\n", word_now() - before, count);
        check(count == JOBS_MANY, "ended lists the sixteen tickets");
        uint32_t done = 0;
        for (uint32_t job = 0; job < JOBS_MANY; ++job) {
            if (anira_handler_ticket_status(handler, tickets[job]) == ANIRA_TICKET_DONE &&
                doubled_out(in[job], out[job])) {
                ++done;
            }
            check_status(anira_handler_ticket_close(handler, tickets[job]),
                         NULL,
                         "anira_handler_ticket_close");
        }
        check(done == JOBS_MANY, "every job ended DONE with its input doubled");
        anira_job_counts counts = ANIRA_JOB_COUNTS_INIT;
        check_status(anira_handler_job_counts(handler, &counts), NULL, "anira_handler_job_counts");
        check(counts.done == JOBS_MANY + 1u && counts.open == 0u, "the counts say so");
    }

    /* A cancel: the queued job ends CANCELLED on an inference thread, a move of the word too. */
    {
        atomic_store(&s_gate_open, 0);
        const uint32_t before = word_now();
        const anira_ticket held = submit(handler, 100.0f, in[0], out[0]);
        check(until(one_at_gate), "the held job reached the engine");
        const anira_ticket queued = submit(handler, 200.0f, in[1], out[1]);
        check_status(anira_handler_ticket_cancel(handler, queued),
                     NULL,
                     "anira_handler_ticket_cancel");
        check(word_now() == before, "a cancel ends nothing itself");
        atomic_store(&s_gate_open, 1);
        s_word_target = before + 2u;
        check(until(word_reached), "the two ends moved the word by two");
        check(anira_handler_ticket_status(handler, held) == ANIRA_TICKET_DONE,
              "the held job ended DONE");
        check(anira_handler_ticket_status(handler, queued) == ANIRA_TICKET_CANCELLED,
              "the queued job ended CANCELLED");
        check_status(anira_handler_ticket_close(handler, held), NULL, "anira_handler_ticket_close");
        check_status(anira_handler_ticket_close(handler, queued),
                     NULL,
                     "anira_handler_ticket_close");
    }

    /* The handler's word, across a prepare. */
    {
        const uint32_t before = word_now();
        check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
        check(anira_em_handler_end_word(handler) == s_word, "the word keeps its address");
        check(word_now() == before, "the word keeps its value");
    }

    anira_handler_destroy(handler);
    anira_custom_engine_destroy(engine);
    anira_pipeline_destroy(pipeline);
    anira_contract_destroy(contract);
    anira_model_config_destroy(model);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
