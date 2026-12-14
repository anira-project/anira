/*
 * The node test of the driver's wait on WebAssembly (#265): the module's default for a Hard
 * contract's driver_wait is ANIRA_WAIT_SPIN_BACKOFF, since the driver thread there (the audio
 * worklet, the page's main thread) may not block. A new contract and a contract file without the
 * key read it back; a prepare of such a contract logs nothing about it, and every slot row of
 * the plan report says SPIN_BACKOFF. A contract set to ANIRA_WAIT_BLOCKING (the setter, or the
 * file's "driver_wait": "blocking") keeps what was set, and its prepare resolves it to
 * SPIN_BACKOFF with one Info record; the slots say SPIN_BACKOFF. One thread, no inference thread:
 * a C engine of the module (a pass-through) under an explicit budget and no warm-up. Exit code 0
 * on success; every failed check prints one line.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define GATE_BLOCK 128u
#define GATE_ENGINE_ID "org.anira-test.c-passthrough"

static int s_failures = 0;
static unsigned s_driver_wait_records = 0;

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

/* The context's sink: counts the Info records that name driver_wait. */
static void ANIRA_CALL count_records(const anira_log_record* record, void* user_data) {
    (void)user_data;
    if (record->level == ANIRA_LOG_INFO && strstr(record->message, "driver_wait") != NULL) {
        ++s_driver_wait_records;
    }
}

/* The engine: copies the first input into the first output. */
static anira_status ANIRA_CALL passthrough(const anira_engine_ctx* ctx,
                                           void* prepared,
                                           void* user_data) {
    (void)prepared;
    (void)user_data;
    if (ctx->num_inputs > 0u && ctx->num_outputs > 0u) {
        const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
        float* out = anira_tensor_data_f32(&ctx->outputs[0]);
        const size_t count = anira_tensor_num_elements(&ctx->outputs[0]);
        size_t i = 0;
        if (in == NULL || out == NULL) { return ANIRA_ERROR_ENGINE; }
        for (i = 0; i < count; ++i) { out[i] = in[i]; }
    }
    return ANIRA_OK;
}

static anira_wait_strategy stored_wait(const anira_contract* contract) {
    anira_wait_strategy wait = ANIRA_WAIT_STRATEGY_FORCE32;
    check_status(anira_contract_hard_driver_wait(contract, &wait),
                 NULL,
                 "anira_contract_hard_driver_wait");
    return wait;
}

/* A contract file's hard object with `entry` beside an explicit budget and no warm-up. */
static anira_contract* contract_file(const char* entry) {
    char text[256];
    anira_contract* contract = NULL;
    anira_error err = ANIRA_ERROR_INIT;
    snprintf(text,
             sizeof text,
             "{\"hard\": {\"host_block_min\": %u, \"host_block_max\": %u, \"host_rate\": 48000,"
             " \"budget\": {\"ms\": 1}, \"warmup\": \"none\"%s%s}}",
             GATE_BLOCK,
             GATE_BLOCK,
             entry[0] != '\0' ? ", " : "",
             entry);
    check_status(anira_contract_from_json(text, strlen(text), &contract, &err),
                 &err,
                 "anira_contract_from_json");
    return contract;
}

/* Every slot row of every plan says `wait`. */
static void check_slots(const anira_handler* handler, anira_wait_strategy wait, const char* what) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    const uint32_t num_plans = anira_plan_report_num_plans(report);
    uint32_t plan = 0;
    uint32_t rows = 0;
    check(num_plans > 0u, "the report has a plan");
    for (plan = 0; plan < num_plans; ++plan) {
        uint32_t is_input = 0;
        for (is_input = 0; is_input < 2u; ++is_input) {
            anira_plan_slot slot = ANIRA_PLAN_SLOT_INIT;
            uint32_t count = 1;
            const anira_status status =
                anira_plan_report_slots(report, plan, is_input, sizeof slot, &count, &slot);
            check(status == ANIRA_OK || status == ANIRA_INCOMPLETE, "anira_plan_report_slots");
            if (count == 1u) {
                ++rows;
                check(slot.wait_strategy == (uint32_t)wait, what);
            }
        }
    }
    check(rows > 0u, "the report has slot rows");
}

/* A prepare of `contract` on a handler of the pass-through: the records that name driver_wait
   and the strategy every slot row says. */
static void check_prepare(anira_handler* handler,
                          const anira_contract* contract,
                          unsigned expected_records,
                          const char* what) {
    anira_error err = ANIRA_ERROR_INIT;
    const unsigned before = s_driver_wait_records;
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    (void)anira_drain_log();
    if (s_driver_wait_records - before != expected_records) {
        printf("FAILED: %s: %u driver_wait record(s), expected %u\n",
               what,
               s_driver_wait_records - before,
               expected_records);
        ++s_failures;
    }
    check_slots(handler, ANIRA_WAIT_SPIN_BACKOFF, "every slot row says SPIN_BACKOFF");
}

int main(void) {
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = NULL;
    anira_context* context = NULL;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    check_status(anira_context_config_set_threads(config, 0, ANIRA_WAIT_SPIN_BACKOFF),
                 NULL,
                 "anira_context_config_set_threads");
    check_status(anira_context_config_set_log_level(config, ANIRA_LOG_INFO),
                 NULL,
                 "anira_context_config_set_log_level");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 NULL,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_config_set_log_sink(config, count_records, NULL),
                 NULL,
                 "anira_context_config_set_log_sink");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");

    /* The contracts: the module's default, as stored and as a file without the key leaves it. */
    anira_contract* plain = NULL;
    check_status(anira_contract_create_hard(GATE_BLOCK, GATE_BLOCK, 48000.0, &plain, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(plain, ANIRA_BUDGET_EXPLICIT, 1.0),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(plain, ANIRA_WARMUP_NONE, 0),
                 NULL,
                 "anira_contract_hard_set_warmup");
    check(stored_wait(plain) == ANIRA_WAIT_SPIN_BACKOFF,
          "a new contract reads back SPIN_BACKOFF, the module's default");
    anira_contract* unkeyed = contract_file("");
    check(stored_wait(unkeyed) == ANIRA_WAIT_SPIN_BACKOFF,
          "a contract file without driver_wait reads back SPIN_BACKOFF");
    anira_contract* blocking_file = contract_file("\"driver_wait\": \"blocking\"");
    check(stored_wait(blocking_file) == ANIRA_WAIT_BLOCKING,
          "a contract file's \"blocking\" is stored as set");
    anira_contract* blocking = NULL;
    check_status(anira_contract_create_hard(GATE_BLOCK, GATE_BLOCK, 48000.0, &blocking, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(blocking, ANIRA_BUDGET_EXPLICIT, 1.0),
                 NULL,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(blocking, ANIRA_WARMUP_NONE, 0),
                 NULL,
                 "anira_contract_hard_set_warmup");
    check_status(anira_contract_hard_set_driver_wait(blocking, ANIRA_WAIT_BLOCKING),
                 NULL,
                 "anira_contract_hard_set_driver_wait");
    check(stored_wait(blocking) == ANIRA_WAIT_BLOCKING, "the setter's BLOCKING is stored as set");

    /* The handler: the pass-through as a C engine of the module. */
    static const char k_model[] =
        "{\"models\": [{\"engine\": \"" GATE_ENGINE_ID
        "\", \"path\": \"never-opened.bin\"}],"
        " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\", \"role\": \"streamed\","
        " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
        " \"window\": {\"min\": 128, \"max\": 128}}],"
        " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\", \"role\": \"streamed\","
        " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
        " \"window\": {\"min\": 128, \"max\": 128}}]}";
    anira_model_config* model = NULL;
    check_status(anira_model_config_from_json(k_model, sizeof k_model - 1, NULL, &model, &err),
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
    candidate.engine_id = GATE_ENGINE_ID;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    anira_engine_desc engine = ANIRA_ENGINE_DESC_INIT;
    engine.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;
    engine.process = passthrough;
    anira_custom_engine* custom = NULL;
    check_status(anira_custom_engine_create(GATE_ENGINE_ID, &engine, &custom, &err),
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

    check_prepare(handler, plain, 0u, "the module's default resolves without a record");
    check_prepare(handler, unkeyed, 0u, "a file without the key resolves without a record");
    check_prepare(handler, blocking, 1u, "a BLOCKING that was set resolves with one Info record");
    check_prepare(handler, blocking_file, 1u, "a file's \"blocking\" resolves with one record");
    check(stored_wait(blocking) == ANIRA_WAIT_BLOCKING,
          "the prepare resolves its snapshot, never the host's contract");

    anira_handler_destroy(handler);
    anira_contract_destroy(blocking_file);
    anira_contract_destroy(blocking);
    anira_contract_destroy(unkeyed);
    anira_contract_destroy(plain);
    anira_context_destroy(context);
    anira_context_config_destroy(config);
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
