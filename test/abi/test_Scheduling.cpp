// A handler's scheduling class and value (#336, D15): anira_contract_set_scheduling on both
// contract kinds (its read-back and the contract file's key are test_ReadBack.cpp's and
// test_Json.cpp's), what a prepare resolves (AUTO from the contract alone: a Hard handler REALTIME
// 80, an Async one REALTIME 50 under a deadline and NORMAL 0 without), anira_handler_get_scheduling
// before and after a prepare, and the prepare's Info record that names the pair. The order the
// inference threads take chunks in by it is the run list's (#337).
#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <utility>

#include "../support/log_record_collector.h"
#include "capi/handles.h"
#include "capi/words.h"
#include "handler_support.h"

namespace {

using anira_test::Context;
using anira_test::Handler;

std::pair<anira_scheduling, int32_t> scheduling_of(const anira_handler* handler) {
    anira_scheduling policy = ANIRA_SCHEDULING_FORCE32;
    int32_t value = -99;
    EXPECT_EQ(anira_handler_get_scheduling(handler, &policy, &value), ANIRA_OK);
    return {policy, value};
}

constexpr std::pair<anira_scheduling, int32_t> k_auto{ANIRA_SCHEDULING_AUTO, 0};
constexpr std::pair<anira_scheduling, int32_t> k_realtime_80{ANIRA_SCHEDULING_REALTIME, 80};

}  // namespace

// The acceptance of #336: a Hard handler answers AUTO before its prepare and REALTIME 80 after,
// what AUTO resolves a Hard contract to, and the prepare's record names it. A NULL handler answers
// AUTO as anira_handler_get_execution does; a NULL out-parameter writes nothing. A refused prepare
// leaves the handler unprepared: AUTO again.
TEST(AbiScheduling, AHardHandlerAnswersAutoBeforePrepareAndRealtime80After) {
    EXPECT_EQ(scheduling_of(nullptr), k_auto);
    const Context context(2, anira_test::k_default_wait, ANIRA_LOG_INFO);
    Handler handler(context, anira_test::mono_stream_model());
    EXPECT_EQ(scheduling_of(handler.m_handler), k_auto) << "unprepared";
    {
        anira_test::RecordCollector collector;
        ASSERT_EQ(handler.prepare(anira_test::explicit_contract()), ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(scheduling_of(handler.m_handler), k_realtime_80);
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector,
                                            "anira_handler_prepare: scheduling realtime, priority "
                                            "80 (auto resolves the contract to it)",
                                            "native"),
                  1U);
#endif
    }
    anira_scheduling policy = ANIRA_SCHEDULING_NORMAL;
    int32_t value = 7;
    EXPECT_EQ(anira_handler_get_scheduling(handler.m_handler, nullptr, &value),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_handler_get_scheduling(handler.m_handler, &policy, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(policy, ANIRA_SCHEDULING_NORMAL);
    EXPECT_EQ(value, 7);

    // A refused prepare (the host blocks left unset) leaves the handler unprepared.
    EXPECT_EQ(handler.prepare(anira::ContractHandle(anira::Hard{})), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(scheduling_of(handler.m_handler), k_auto) << "a refused prepare";
}

// A pair the contract sets is the pair the handler runs with, under worker and inline execution
// alike (the class is the handler's, whether or not its chunks ever wait for an inference thread),
// and the record says the contract set it. Back to AUTO, the next prepare resolves it again.
TEST(AbiScheduling, APriorityTheContractSetsIsThePairTheHandlerRunsWith) {
    for (const anira_execution execution : {ANIRA_EXECUTION_WORKER, ANIRA_EXECUTION_INLINE}) {
        const char* const word = anira::capi::execution_word(execution);
        const Context context(execution == ANIRA_EXECUTION_WORKER ? 2U : 0U,
                              anira_test::k_default_wait,
                              ANIRA_LOG_INFO);
        Handler handler(context, anira_test::mono_stream_model());
        anira::ContractHandle contract = anira_test::explicit_contract();
        contract.hard_execution(execution).scheduling(
            {.policy = ANIRA_SCHEDULING_REALTIME, .value = 60});
        {
            anira_test::RecordCollector collector;
            ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << word << ": " << handler.m_err.message;
            EXPECT_EQ(anira_handler_get_execution(handler.m_handler), execution);
            EXPECT_EQ(scheduling_of(handler.m_handler),
                      std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{60}))
                << word;
#ifdef ENABLE_LOGGING
            EXPECT_EQ(anira_test::count_records(collector,
                                                "anira_handler_prepare: scheduling realtime, "
                                                "priority 60 (as the contract sets it)",
                                                "native"),
                      1U)
                << word;
#endif
        }
        // The contract the host holds reads back what it set.
        anira_scheduling policy = ANIRA_SCHEDULING_FORCE32;
        int32_t value = 0;
        ASSERT_EQ(anira_contract_scheduling(contract.native(), &policy, &value), ANIRA_OK);
        EXPECT_EQ(std::pair(policy, value), std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{60}));
        contract.scheduling({});
        ASSERT_EQ(handler.prepare(contract), ANIRA_OK) << word << ": " << handler.m_err.message;
        EXPECT_EQ(scheduling_of(handler.m_handler), k_realtime_80) << word;
    }
}

// The C++ handler answers the same pair through InferenceHandler::get_scheduling: AUTO while
// unprepared, the resolved pair once prepared, and AUTO from a moved-from handler.
TEST(AbiScheduling, TheCxxHandlerAnswersTheScheduling) {
    anira::Context context(anira::ContextConfig{}.realtime_threads(0).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = anira_test::mono_stream_model();
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model, {});
    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.get_scheduling(), anira::Scheduling{}) << "unprepared: nothing resolved";
    anira::Hard hard{.host_block_min = static_cast<double>(anira_test::k_block),
                     .host_block_max = static_cast<double>(anira_test::k_block),
                     .host_rate = anira_test::k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    hard.execution = ANIRA_EXECUTION_INLINE;
    hard.scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 42};
    ASSERT_NO_THROW(static_cast<void>(handler.prepare(hard)));
    EXPECT_EQ(handler.get_scheduling(),
              (anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 42}));
    hard.scheduling = {};
    ASSERT_NO_THROW(static_cast<void>(handler.prepare(hard)));
    EXPECT_EQ(handler.get_scheduling(),
              (anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 80}));
    const anira::InferenceHandler taker(std::move(handler));
    // NOLINTNEXTLINE(bugprone-use-after-move,clang-analyzer-cplusplus.Move): the empty handler
    EXPECT_EQ(handler.get_scheduling(), anira::Scheduling{});
    EXPECT_EQ(taker.get_scheduling(),
              (anira::Scheduling{.policy = ANIRA_SCHEDULING_REALTIME, .value = 80}));
}

// AUTO resolves once, from the contract alone (D15): a Hard contract to REALTIME 80, an Async one
// to REALTIME 50 under a deadline and to NORMAL 0 without one; a pair the contract sets stays as it
// is. An Async contract is refused at prepare in this pre-release, so its resolution is the rule's
// alone here.
TEST(AbiScheduling, AutoResolvesFromTheContractAlone) {
    const auto resolved = [](const anira::ContractHandle& contract) {
        const anira::capi::Scheduling scheduling =
            anira::capi::resolved_scheduling(*contract.native());
        return std::pair(scheduling.m_policy, scheduling.m_value);
    };
    EXPECT_EQ(resolved(anira_test::explicit_contract()), k_realtime_80);
    EXPECT_EQ(
        resolved(anira::ContractHandle(anira::Async{.deadline = std::chrono::milliseconds{20}})),
        std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{50}));
    EXPECT_EQ(
        resolved(anira::ContractHandle(anira::Async{.deadline = std::chrono::milliseconds{0}})),
        std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{50}))
        << "a deadline of 0 is a deadline";
    EXPECT_EQ(resolved(anira::ContractHandle(anira::Async{})),
              std::pair(ANIRA_SCHEDULING_NORMAL, int32_t{0}));
    EXPECT_EQ(resolved(anira::ContractHandle(
                  anira::Async{.scheduling = {.policy = ANIRA_SCHEDULING_NORMAL, .value = -5}})),
              std::pair(ANIRA_SCHEDULING_NORMAL, int32_t{-5}));
    EXPECT_EQ(resolved(anira::ContractHandle(
                  anira::Async{.deadline = std::chrono::milliseconds{20},
                               .scheduling = {.policy = ANIRA_SCHEDULING_NORMAL, .value = 10}})),
              std::pair(ANIRA_SCHEDULING_NORMAL, int32_t{10}))
        << "a deadline never changes the class the contract sets";
    EXPECT_EQ(resolved(anira::ContractHandle(
                  anira::Hard{.budget = anira::Budget::measured(),
                              .scheduling = {.policy = ANIRA_SCHEDULING_REALTIME, .value = 99}})),
              std::pair(ANIRA_SCHEDULING_REALTIME, int32_t{99}));
}

// The acceptance of #336: a Hard contract refuses NORMAL, at the C setter, through the C++ wrapper
// and in a contract file, with ANIRA_ERROR_CONFIG, whatever the nice value. An Async contract
// takes it.
TEST(AbiScheduling, AHardContractRefusesNormal) {
    anira::ContractHandle hard = anira_test::explicit_contract();
    for (const int32_t nice : {-20, 0, 19}) {
        EXPECT_EQ(anira_contract_set_scheduling(hard.native(), ANIRA_SCHEDULING_NORMAL, nice),
                  ANIRA_ERROR_CONFIG)
            << nice;
    }
    try {
        hard.scheduling({.policy = ANIRA_SCHEDULING_NORMAL});
        ADD_FAILURE() << "NORMAL on a Hard handle";
    } catch (const anira::Error& error) { EXPECT_EQ(error.status, ANIRA_ERROR_CONFIG); }
    const char* text = R"({"hard": {}, "scheduling": {"policy": "normal", "nice": 0}})";
    anira_contract* contract = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_contract_from_json(text, std::strlen(text), &contract, &err),
              ANIRA_ERROR_CONFIG);
    EXPECT_EQ(contract, nullptr);
    anira::ContractHandle async_contract(anira::Async{});
    EXPECT_EQ(anira_contract_set_scheduling(async_contract.native(), ANIRA_SCHEDULING_NORMAL, 0),
              ANIRA_OK);
}
