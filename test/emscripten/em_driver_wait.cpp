/*
 * The node test of the driver's wait on WebAssembly (#265). The module's default for a Hard
 * contract's driver_wait is ANIRA_WAIT_SPIN_BACKOFF, since the driver thread there (the audio
 * worklet, the page's main thread) may not block:
 * - a new contract and a contract file without the key read it back; a prepare of such a
 *   contract logs nothing about it, and every slot row of the plan report says SPIN_BACKOFF;
 * - a contract set to ANIRA_WAIT_BLOCKING (the setter, or the file's "driver_wait": "blocking")
 *   keeps what was set, and its prepare resolves it to SPIN_BACKOFF with one Info record; the
 *   slots say SPIN_BACKOFF;
 * - a _wait twin of such a handler spins: the pool's Wasm Workers run a C engine of the module
 *   that holds each inference until the driver thread polled a completion word since the
 *   inference began (anira::CompletionWord::polls, the library's counted seam), so every block
 *   is delivered only through polls, and a wait that blocked instead would leave the engine to
 *   its time bound, which the case reports;
 * - so does the ordinary entry of a worker handler under a driver ratio above 0, an audio node's
 *   call when its waitMs is 0 (#271), with the module's default driver_wait.
 * Exit code 0 on success; every failed check prints one line.
 *
 * The target is anira_em_driver_wait (test/abi/CMakeLists.txt, with the other node gates). The
 * file lies in test/emscripten/ because the Emscripten toolchain alone compiles it (it reads a
 * private header of the library): clang-tidy checks every .cpp under test/abi/ against the
 * native compile database, which has no command for it.
 */
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/engine.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/tensor.h>
#include <emscripten/emscripten.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#include "scheduler/CompletionWord.h"

namespace {

constexpr uint32_t k_block = 128;
constexpr uint32_t k_threads = 2;
constexpr uint32_t k_blocks = 8;
constexpr const char* k_passthrough_id = "org.anira-test.c-passthrough";
constexpr const char* k_held_id = "org.anira-test.c-held";
// The engine's bound on a hold: a wait that polls releases it at once, one that blocked would
// leave it to this.
constexpr double k_hold_bound_ms = 2000.0;
constexpr double k_twin_timeout_ms = 10000.0;

int s_failures = 0;
unsigned s_driver_wait_records = 0;
// The held engine's verdicts, written on the Workers: inferences released by a poll, and by the
// time bound.
std::atomic<uint32_t> s_released_by_poll{0};
std::atomic<uint32_t> s_released_by_bound{0};

void check(bool ok, const char* what) {
    if (!ok) {
        printf("FAILED: %s\n", what);
        ++s_failures;
    }
}

void check_status(anira_status status, const anira_error* err, const char* what) {
    if (status != ANIRA_OK) {
        printf("FAILED: %s: %s (%s)\n",
               what,
               anira_status_string(status),
               err != nullptr ? err->message : "");
        ++s_failures;
    }
}

// The context's sink: counts the Info records that name driver_wait.
void ANIRA_CALL count_records(const anira_log_record* record, void* /*user_data*/) {
    if (record->level == ANIRA_LOG_INFO && strstr(record->message, "driver_wait") != nullptr) {
        ++s_driver_wait_records;
    }
}

// Copies the first input into the first output.
anira_status copy(const anira_engine_ctx* ctx) {
    if (ctx->num_inputs == 0 || ctx->num_outputs == 0) { return ANIRA_OK; }
    const float* in = anira_tensor_data_f32(&ctx->inputs[0]);
    float* out = anira_tensor_data_f32(&ctx->outputs[0]);
    if (in == nullptr || out == nullptr) { return ANIRA_ERROR_ENGINE; }
    const size_t count = anira_tensor_num_elements(&ctx->outputs[0]);
    for (size_t i = 0; i < count; ++i) { out[i] = in[i]; }
    return ANIRA_OK;
}

anira_status ANIRA_CALL passthrough(const anira_engine_ctx* ctx,
                                    void* /*prepared*/,
                                    void* /*user_data*/) {
    return copy(ctx);
}

// Holds the inference until a completion word was polled since it began (the driver thread's
// spin), at most k_hold_bound_ms.
anira_status ANIRA_CALL held(const anira_engine_ctx* ctx, void* /*prepared*/, void* /*user_data*/) {
    const uint32_t polls = anira::CompletionWord::polls();
    const double start = emscripten_get_now();
    while (anira::CompletionWord::polls() == polls &&
           emscripten_get_now() - start < k_hold_bound_ms) {}
    if (anira::CompletionWord::polls() != polls) {
        s_released_by_poll.fetch_add(1);
    } else {
        s_released_by_bound.fetch_add(1);
    }
    return copy(ctx);
}

anira_wait_strategy stored_wait(const anira_contract* contract) {
    anira_wait_strategy wait = ANIRA_WAIT_STRATEGY_FORCE32;
    check_status(anira_contract_hard_driver_wait(contract, &wait),
                 nullptr,
                 "anira_contract_hard_driver_wait");
    return wait;
}

// A Hard contract of k_block-sample blocks at `rate`, an explicit budget and no warm-up.
anira_contract* hard_contract(double rate) {
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    check_status(anira_contract_create_hard(k_block, k_block, rate, &contract, &err),
                 &err,
                 "anira_contract_create_hard");
    check_status(anira_contract_hard_set_budget(contract, ANIRA_BUDGET_EXPLICIT, 1.0),
                 nullptr,
                 "anira_contract_hard_set_budget");
    check_status(anira_contract_hard_set_warmup(contract, ANIRA_WARMUP_NONE, 0),
                 nullptr,
                 "anira_contract_hard_set_warmup");
    return contract;
}

// A contract file's hard object with `entry` beside an explicit budget and no warm-up.
anira_contract* contract_file(const char* entry) {
    std::string text =
        "{\"hard\": {\"host_block_min\": 128, \"host_block_max\": 128,"
        " \"host_rate\": 48000, \"budget\": {\"ms\": 1}, \"warmup\": \"none\"";
    if (entry[0] != '\0') { text.append(", ").append(entry); }
    text.append("}}");
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    check_status(anira_contract_from_json(text.c_str(), text.size(), &contract, &err),
                 &err,
                 "anira_contract_from_json");
    return contract;
}

// A handler over a mono 128-sample stream on the C engine `id`, whose process is `process`.
anira_handler* handler_on(anira_context* context, const char* id, anira_engine_process_fn process) {
    const std::string json = std::string("{\"models\": [{\"engine\": \"") + id +
                             "\", \"path\": \"never-opened.bin\"}],"
                             " \"inputs\": [{\"name\": \"in\", \"dtype\": \"float32\","
                             " \"role\": \"streamed\","
                             " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
                             " \"window\": {\"min\": 128, \"max\": 128}}],"
                             " \"outputs\": [{\"name\": \"out\", \"dtype\": \"float32\","
                             " \"role\": \"streamed\","
                             " \"axes\": [[\"batch\", 1], [\"channel\", 1], [\"time\", 128]],"
                             " \"window\": {\"min\": 128, \"max\": 128}}]}";
    anira_error err = ANIRA_ERROR_INIT;
    anira_model_config* model = nullptr;
    check_status(anira_model_config_from_json(json.c_str(), json.size(), nullptr, &model, &err),
                 &err,
                 "anira_model_config_from_json");
    anira_pipeline* pipeline = nullptr;
    check_status(anira_pipeline_create(&pipeline, &err), &err, "anira_pipeline_create");
    const anira_model_config* variants[1] = {model};
    anira_backend_id candidate{};
    candidate.struct_size = sizeof candidate;
    candidate.engine = ANIRA_ENGINE_CUSTOM;
    candidate.provider = ANIRA_PROVIDER_CPU;
    candidate.engine_id = id;
    check_status(anira_pipeline_add_inference(pipeline, variants, 1, &candidate, 1, &err),
                 &err,
                 "anira_pipeline_add_inference");
    anira_engine_desc engine = ANIRA_ENGINE_DESC_INIT;
    engine.flags = ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;
    engine.process = process;
    anira_custom_engine* custom = nullptr;
    check_status(anira_custom_engine_create(id, &engine, &custom, &err),
                 &err,
                 "anira_custom_engine_create");
    check_status(anira_pipeline_add_engine(pipeline, custom, &err),
                 &err,
                 "anira_pipeline_add_engine");
    anira_custom_engine_destroy(custom);
    anira_handler* handler = nullptr;
    check_status(anira_handler_create(context, pipeline, &handler, &err),
                 &err,
                 "anira_handler_create");
    anira_pipeline_destroy(pipeline);
    anira_model_config_destroy(model);
    return handler;
}

// Every slot row of every plan says SPIN_BACKOFF.
void check_slots(const anira_handler* handler) {
    const anira_plan_report* report = anira_handler_plan_report(handler);
    const uint32_t num_plans = anira_plan_report_num_plans(report);
    uint32_t rows = 0;
    check(num_plans > 0, "the report has a plan");
    for (uint32_t plan = 0; plan < num_plans; ++plan) {
        for (uint32_t is_input = 0; is_input < 2; ++is_input) {
            anira_plan_slot slot = ANIRA_PLAN_SLOT_INIT;
            uint32_t count = 1;
            const anira_status status =
                anira_plan_report_slots(report, plan, is_input, sizeof slot, &count, &slot);
            check(status == ANIRA_OK || status == ANIRA_INCOMPLETE, "anira_plan_report_slots");
            if (count == 1) {
                ++rows;
                check(slot.wait_strategy == static_cast<uint32_t>(ANIRA_WAIT_SPIN_BACKOFF),
                      "every slot row says SPIN_BACKOFF");
            }
        }
    }
    check(rows > 0, "the report has slot rows");
}

// A prepare of `contract`: the records that name driver_wait, and the slots.
void check_prepare(anira_handler* handler,
                   const anira_contract* contract,
                   unsigned expected_records,
                   const char* what) {
    anira_error err = ANIRA_ERROR_INIT;
    const unsigned before = s_driver_wait_records;
    check_status(anira_handler_prepare(handler, contract, &err), &err, "anira_handler_prepare");
    static_cast<void>(anira_drain_log());
    if (s_driver_wait_records - before != expected_records) {
        printf("FAILED: %s: %u driver_wait record(s), expected %u\n",
               what,
               s_driver_wait_records - before,
               expected_records);
        ++s_failures;
    }
    check_slots(handler);
}

// The defaults and the resolution, on the pass-through engine.
void check_defaults(anira_context* context) {
    anira_contract* plain = hard_contract(48000.0);
    check(stored_wait(plain) == ANIRA_WAIT_SPIN_BACKOFF,
          "a new contract reads back SPIN_BACKOFF, the module's default");
    anira_contract* unkeyed = contract_file("");
    check(stored_wait(unkeyed) == ANIRA_WAIT_SPIN_BACKOFF,
          "a contract file without driver_wait reads back SPIN_BACKOFF");
    anira_contract* blocking_file = contract_file("\"driver_wait\": \"blocking\"");
    check(stored_wait(blocking_file) == ANIRA_WAIT_BLOCKING,
          "a contract file's \"blocking\" is stored as set");
    anira_contract* blocking = hard_contract(48000.0);
    check_status(anira_contract_hard_set_driver_wait(blocking, ANIRA_WAIT_BLOCKING),
                 nullptr,
                 "anira_contract_hard_set_driver_wait");
    check(stored_wait(blocking) == ANIRA_WAIT_BLOCKING, "the setter's BLOCKING is stored as set");

    anira_handler* handler = handler_on(context, k_passthrough_id, passthrough);
    check_prepare(handler, plain, 0, "the module's default resolves without a record");
    check_prepare(handler, unkeyed, 0, "a file without the key resolves without a record");
    check_prepare(handler, blocking, 1, "a BLOCKING that was set resolves with one Info record");
    check_prepare(handler, blocking_file, 1, "a file's \"blocking\" resolves with one record");
    check(stored_wait(blocking) == ANIRA_WAIT_BLOCKING,
          "the prepare resolves its snapshot, never the host's contract");
    anira_handler_destroy(handler);
    anira_contract_destroy(blocking_file);
    anira_contract_destroy(blocking);
    anira_contract_destroy(unkeyed);
    anira_contract_destroy(plain);
}

// A twin of a handler whose contract asks for BLOCKING spins: a block lasts a second
// (k_block samples at a host rate of k_block) and the driver ratio is 1, so the latency is 0 and
// every block is its own inference, which the held engine releases only to a poll.
void check_twin_spins(anira_context* context) {
    anira_contract* contract = hard_contract(static_cast<double>(k_block));
    check_status(anira_contract_hard_set_driver_ratio(contract, 1.0),
                 nullptr,
                 "anira_contract_hard_set_driver_ratio");
    check_status(anira_contract_hard_set_driver_wait(contract, ANIRA_WAIT_BLOCKING),
                 nullptr,
                 "anira_contract_hard_set_driver_wait");
    anira_handler* handler = handler_on(context, k_held_id, held);
    check_prepare(handler, contract, 1, "the twin's handler resolves BLOCKING with one record");
    check(anira_handler_get_latency(handler, 0) == 0, "the latency counts on the wait");

    std::array<float, k_block> in{};
    std::array<float, k_block> out{};
    std::array<int64_t, 2> shape{1, k_block};
    anira_tensor in_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&in_tensor, in.data(), ANIRA_DTYPE_F32, 2, shape.data());
    anira_tensor_init_host(&out_tensor, out.data(), ANIRA_DTYPE_F32, 2, shape.data());
    const uint32_t polls = anira::CompletionWord::polls();
    uint32_t delivered_blocks = 0;
    for (uint32_t block = 0; block < k_blocks; ++block) {
        in.fill(static_cast<float>(block + 1));
        out.fill(-1.0F);
        size_t delivered = 0;
        const anira_status status = anira_handler_process_wait(handler,
                                                               &in_tensor,
                                                               0,
                                                               &out_tensor,
                                                               0,
                                                               &delivered,
                                                               k_twin_timeout_ms);
        if (status == ANIRA_OK && delivered == k_block && out[0] == static_cast<float>(block + 1) &&
            out[k_block - 1] == static_cast<float>(block + 1)) {
            ++delivered_blocks;
        } else {
            check_status(status, nullptr, "anira_handler_process_wait");
        }
    }
    const uint32_t by_poll = s_released_by_poll.load();
    const uint32_t by_bound = s_released_by_bound.load();
    printf(
        "blocks the twin delivered: %u of %u; inferences released by a poll %u, by the bound "
        "%u; polls %u\n",
        delivered_blocks,
        k_blocks,
        by_poll,
        by_bound,
        anira::CompletionWord::polls() - polls);
    check(delivered_blocks == k_blocks, "the twin delivered every block, its own inference");
    check(anira::CompletionWord::polls() != polls, "the twin's wait polled the words: it spun");
    check(by_poll == k_blocks && by_bound == 0,
          "every inference was released by the driver thread's poll, none by the bound");
    anira_handler_destroy(handler);
    anira_contract_destroy(contract);
}

// The ordinary entry of a worker handler under a driver ratio above 0 spins too (#271): what an
// audio node's quantum calls when its waitMs is 0. The contract leaves driver_wait to the
// module's default; a block lasts a second and the ratio is 1, so the call's deadline is a second
// after its start, and the held engine is released by the poll long before that.
void check_ordinary_entry_spins(anira_context* context) {
    anira_contract* contract = hard_contract(static_cast<double>(k_block));
    check_status(anira_contract_hard_set_driver_ratio(contract, 1.0),
                 nullptr,
                 "anira_contract_hard_set_driver_ratio");
    check_status(anira_contract_hard_set_execution(contract, ANIRA_EXECUTION_WORKER),
                 nullptr,
                 "anira_contract_hard_set_execution");
    anira_handler* handler = handler_on(context, k_held_id, held);
    check_prepare(handler, contract, 0, "the ordinary entry's handler resolves without a record");
    check(anira_handler_get_latency(handler, 0) == 0, "the latency counts on the wait");

    std::array<float, k_block> in{};
    std::array<float, k_block> out{};
    std::array<int64_t, 2> shape{1, k_block};
    anira_tensor in_tensor;
    anira_tensor out_tensor;
    anira_tensor_init_host(&in_tensor, in.data(), ANIRA_DTYPE_F32, 2, shape.data());
    anira_tensor_init_host(&out_tensor, out.data(), ANIRA_DTYPE_F32, 2, shape.data());
    s_released_by_poll.store(0);
    s_released_by_bound.store(0);
    const uint32_t polls = anira::CompletionWord::polls();
    uint32_t delivered_blocks = 0;
    for (uint32_t block = 0; block < k_blocks; ++block) {
        in.fill(static_cast<float>(block + 1));
        out.fill(-1.0F);
        size_t delivered = 0;
        const anira_status status =
            anira_handler_process(handler, &in_tensor, 0, &out_tensor, 0, &delivered);
        if (status == ANIRA_OK && delivered == k_block && out[0] == static_cast<float>(block + 1) &&
            out[k_block - 1] == static_cast<float>(block + 1)) {
            ++delivered_blocks;
        } else {
            check_status(status, nullptr, "anira_handler_process");
        }
    }
    const uint32_t by_poll = s_released_by_poll.load();
    const uint32_t by_bound = s_released_by_bound.load();
    printf(
        "blocks the ordinary entry delivered: %u of %u; inferences released by a poll %u, by the "
        "bound %u; polls %u\n",
        delivered_blocks,
        k_blocks,
        by_poll,
        by_bound,
        anira::CompletionWord::polls() - polls);
    check(delivered_blocks == k_blocks,
          "the ordinary entry delivered every block, its own inference");
    check(anira::CompletionWord::polls() != polls, "the ordinary entry's wait polled the words");
    check(by_poll == k_blocks && by_bound == 0,
          "every inference was released by the driver thread's poll, none by the bound");
    anira_handler_destroy(handler);
    anira_contract_destroy(contract);
}

}  // namespace

int main() {
    anira_error err = ANIRA_ERROR_INIT;
    anira_context_config* config = nullptr;
    anira_context* context = nullptr;
    check_status(anira_context_config_create(&config, &err), &err, "anira_context_config_create");
    check_status(anira_context_config_set_threads(config, k_threads, ANIRA_WAIT_SPIN_BACKOFF),
                 nullptr,
                 "anira_context_config_set_threads");
    check_status(anira_context_config_set_log_level(config, ANIRA_LOG_INFO),
                 nullptr,
                 "anira_context_config_set_log_level");
    check_status(anira_context_config_set_log_drain(config, ANIRA_LOG_DRAIN_MANUAL, 10),
                 nullptr,
                 "anira_context_config_set_log_drain");
    check_status(anira_context_config_set_log_sink(config, count_records, nullptr),
                 nullptr,
                 "anira_context_config_set_log_sink");
    check_status(anira_context_create(config, &context, &err), &err, "anira_context_create");

    check_defaults(context);
    check_twin_spins(context);
    check_ordinary_entry_spins(context);

    anira_context_destroy(context);
    anira_context_config_destroy(config);
    printf("%s: %d failed check(s)\n", s_failures == 0 ? "PASSED" : "FAILED", s_failures);
    return s_failures == 0 ? 0 : 1;
}
