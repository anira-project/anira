// The Hard contract's driver_ratio (#264): the share of each host block's period the driver thread
// may spend on inference, waiting for it. Its surface (the C setter and getter, the contract file's
// key, anira::Hard, ANIRA_DRIVER_RATIO_AUTO), what a prepare resolves it to
// (anira_handler_get_driver_ratio), the latency sized with the resolved value, and the 2.x key
// blocking_ratio mapped onto it.
#include <anira/abi/config.h>
#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <gtest/gtest.h>

#include <anira/anira.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include "../support/log_record_collector.h"
#include "handler_support.h"
#include "utils/Logger.h"

namespace {

using anira_test::Context;
using anira_test::explicit_contract;
using anira_test::Handler;
using anira_test::k_block;
using anira_test::k_rate;
using anira_test::mono_stream_model;

constexpr double k_nan = std::numeric_limits<double>::quiet_NaN();

/// A Hard contract handle of the C surface, destroyed with the object.
struct HardContract {
    HardContract() {
        EXPECT_EQ(anira_contract_create_hard(k_block, k_block, k_rate, &m_contract, &m_err),
                  ANIRA_OK)
            << m_err.message;
    }
    ~HardContract() { anira_contract_destroy(m_contract); }
    HardContract(const HardContract&) = delete;
    HardContract& operator=(const HardContract&) = delete;

    double ratio() const {
        double ratio = 0.25;
        EXPECT_EQ(anira_contract_hard_driver_ratio(m_contract, &ratio), ANIRA_OK);
        return ratio;
    }

    anira_contract* m_contract = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A contract file's text parsed: the status, the message, the contract (NULL on a refusal).
struct Parsed {
    explicit Parsed(const std::string& text) {
        m_status = anira_contract_from_json(text.c_str(), text.size(), &m_contract, &m_err);
    }
    ~Parsed() { anira_contract_destroy(m_contract); }
    Parsed(const Parsed&) = delete;
    Parsed& operator=(const Parsed&) = delete;

    anira_status m_status = ANIRA_OK;
    anira_contract* m_contract = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A v3 Hard contract file whose hard object carries `entry` beside an explicit budget.
std::string hard_file(const std::string& entry) {
    std::string text = R"({"hard": {"budget": {"ms": 5}, "warmup": "none")";
    if (!entry.empty()) { text += ", " + entry; }
    return text + "}}";
}

/// A version 2 document of the custom row whose inference_config carries `entry`.
std::string v2_document(const std::string& entry) {
    std::string text = R"({ "inference_config": {
    "model_data": [ { "model_path": "placeholder", "inference_backend": "CUSTOM" } ],
    "tensor_shape": [ { "input_shape": [1, 1, 512], "output_shape": [1, 1, 512] } ],
    "processing_spec": { "preprocess_input_channels": [1], "postprocess_output_channels": [1],
                         "preprocess_input_size": [512], "postprocess_output_size": [512] },
    "max_inference_time": 5.0)";
    if (!entry.empty()) { text += ", " + entry; }
    return text + " } }";
}

}  // namespace

// ---- the surface -------------------------------------------------------------------------------

TEST(AbiDriverRatio, TheSetterTakesAutoOrAShareFromZeroToOne) {
    const HardContract hard;
    EXPECT_EQ(hard.ratio(), ANIRA_DRIVER_RATIO_AUTO) << "never set: the default, as stored";
    for (const double ratio : {0.0, 0.5, 1.0, ANIRA_DRIVER_RATIO_AUTO}) {
        EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, ratio), ANIRA_OK) << ratio;
        EXPECT_EQ(hard.ratio(), ratio) << "the getter returns what was stored";
    }
    ASSERT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, 0.5), ANIRA_OK);
    for (const double ratio : {-0.5, 1.5, -2.0, k_nan, std::numeric_limits<double>::infinity()}) {
        EXPECT_EQ(anira_contract_hard_set_driver_ratio(hard.m_contract, ratio),
                  ANIRA_ERROR_INVALID_ARGUMENT)
            << ratio;
        EXPECT_EQ(hard.ratio(), 0.5) << "a refusal stores nothing";
    }
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(nullptr, 0.5), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_contract* async = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(anira_contract_create_async(&async, &err), ANIRA_OK) << err.message;
    double ratio = 0.0;
    EXPECT_EQ(anira_contract_hard_set_driver_ratio(async, 0.5), ANIRA_ERROR_WRONG_CONTRACT);
    EXPECT_EQ(anira_contract_hard_driver_ratio(async, &ratio), ANIRA_ERROR_WRONG_CONTRACT);
    anira_contract_destroy(async);
}

TEST(AbiDriverRatio, AContractFileSaysAutoOrAShare) {
    const auto ratio_of = [](const std::string& entry) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_OK) << entry << ": " << parsed.m_err.message;
        double ratio = 0.25;
        if (parsed.m_contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_driver_ratio(parsed.m_contract, &ratio), ANIRA_OK);
        }
        return ratio;
    };
    EXPECT_EQ(ratio_of(""), ANIRA_DRIVER_RATIO_AUTO) << "no key: the default";
    EXPECT_EQ(ratio_of(R"("driver_ratio": "auto")"), ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 0)"), 0.0);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 0.25)"), 0.25);
    EXPECT_EQ(ratio_of(R"("driver_ratio": 1)"), 1.0);

    for (const char* entry : {R"("driver_ratio": 1.5)",
                              R"("driver_ratio": -0.5)",
                              R"("driver_ratio": "fast")",
                              R"("driver_ratio": true)"}) {
        const Parsed parsed(hard_file(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_ERROR_JSON) << entry;
        EXPECT_NE(std::strstr(parsed.m_err.message, "driver_ratio"), nullptr)
            << entry << ": " << parsed.m_err.message;
    }
    // The alpha's key is refused, and the message names the one that replaced it.
    const Parsed renamed(hard_file(R"("wait_ratio": 0.5)"));
    EXPECT_EQ(renamed.m_status, ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(renamed.m_err.message, "\"driver_ratio\""), nullptr)
        << renamed.m_err.message;
}

TEST(AbiDriverRatio, TheCxxHardDefaultsToAutoAndRoundTrips) {
    const anira::Hard plain{};
    EXPECT_EQ(plain.driver_ratio, ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(anira::ContractHandle(plain).hard().driver_ratio, ANIRA_DRIVER_RATIO_AUTO);
    anira::Hard half{.host_block_min = 512, .host_block_max = 512, .host_rate = k_rate};
    half.driver_ratio = 0.5;
    anira::ContractHandle contract(half);
    EXPECT_EQ(contract.hard().driver_ratio, 0.5);
    contract.hard_driver_ratio(1.0);
    EXPECT_EQ(contract.hard().driver_ratio, 1.0);
    EXPECT_THROW(contract.hard_driver_ratio(1.5), anira::Error);
    EXPECT_EQ(contract.hard().driver_ratio, 1.0);
}

// ---- the resolution ----------------------------------------------------------------------------

// The handler's getter answers what the last prepare resolved: an explicit share as it is, AUTO
// as 0 under worker execution, and ANIRA_DRIVER_RATIO_AUTO while unprepared.
TEST(AbiDriverRatio, PrepareResolvesAutoToZeroUnderWorker) {
    EXPECT_EQ(anira_handler_get_driver_ratio(nullptr), ANIRA_DRIVER_RATIO_AUTO);
    const Context context;
    Handler handler(context, mono_stream_model());
    anira_handler* h = handler.m_handler;
    EXPECT_EQ(anira_handler_get_driver_ratio(h), ANIRA_DRIVER_RATIO_AUTO) << "unprepared";

    ASSERT_EQ(handler.prepare(
                  explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ANIRA_DRIVER_RATIO_AUTO)),
              ANIRA_OK)
        << handler.m_err.message;
    EXPECT_EQ(anira_handler_get_driver_ratio(h), 0.0) << "AUTO under worker";
    for (const double ratio : {0.0, 0.25, 1.0}) {
        ASSERT_EQ(handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ratio)),
                  ANIRA_OK)
            << handler.m_err.message;
        EXPECT_EQ(anira_handler_get_driver_ratio(h), ratio) << "an explicit share as it is";
    }
    // A refused prepare (the host blocks left unset) leaves the handler unprepared: AUTO again.
    EXPECT_EQ(handler.prepare(anira::ContractHandle(anira::Hard{})), ANIRA_ERROR_CONFIG);
    EXPECT_EQ(anira_handler_get_driver_ratio(h), ANIRA_DRIVER_RATIO_AUTO);
}

TEST(AbiDriverRatio, TheCxxHandlerAnswersTheResolvedRatio) {
    anira::Context context(anira::ContextConfig{}.threads(2).log_level(ANIRA_LOG_ERROR));
    const anira::ModelConfig model = mono_stream_model();
    anira::Pipeline pipe;
    anira_test::add_passthrough(pipe.native());
    pipe.add_inference(model, {});
    anira::InferenceHandler handler(context, pipe);
    EXPECT_EQ(handler.get_driver_ratio(), ANIRA_DRIVER_RATIO_AUTO) << "unprepared";
    anira::Hard hard{.host_block_min = static_cast<double>(k_block),
                     .host_block_max = static_cast<double>(k_block),
                     .host_rate = k_rate,
                     .budget = std::chrono::milliseconds(5)};
    hard.warmup = ANIRA_WARMUP_NONE;
    static_cast<void>(handler.prepare(hard));
    EXPECT_EQ(handler.get_driver_ratio(), 0.0) << "AUTO under worker";
    hard.driver_ratio = 0.75;
    static_cast<void>(handler.prepare(hard));
    EXPECT_EQ(handler.get_driver_ratio(), 0.75);
}

// The latency calculation's beta is the resolved ratio: AUTO sizes as 0, and a share that covers
// the inference time takes the hop of waiting out of the latency. 5 ms at 48 kHz is 0.47 of a
// 512-sample hop: at 0 the result is collected one callback later (one block of latency), at 0.5
// or 1 in the callback that submitted it.
TEST(AbiDriverRatio, TheLatencyIsSizedWithTheResolvedRatio) {
    const Context context;
    const auto latency_at = [&](double ratio) {
        Handler handler(context, mono_stream_model());
        EXPECT_EQ(handler.prepare(explicit_contract(k_block, k_rate, ANIRA_MISS_ZEROS, ratio)),
                  ANIRA_OK)
            << handler.m_err.message;
        return anira_handler_get_latency(handler.m_handler, 0);
    };
    EXPECT_EQ(latency_at(ANIRA_DRIVER_RATIO_AUTO), k_block);
    EXPECT_EQ(latency_at(0.0), k_block);
    EXPECT_EQ(latency_at(0.5), 0U);
    EXPECT_EQ(latency_at(1.0), 0U);
}

// ---- the 2.x blocking_ratio
// ----------------------------------------------------------------------

// A version 2 document's blocking_ratio is the legacy contract's driver_ratio one-to-one up to 1;
// a larger one is clamped to 1 with a Warning, and a document without the key keeps the default.
TEST(AbiDriverRatio, TheTwoXBlockingRatioMapsOneToOneUpToOne) {
    const auto legacy_ratio = [](const std::string& entry) {
        const Parsed parsed(v2_document(entry));
        EXPECT_EQ(parsed.m_status, ANIRA_SUCCESS_UPGRADED) << entry << ": " << parsed.m_err.message;
        double ratio = 0.75;
        if (parsed.m_contract != nullptr) {
            EXPECT_EQ(anira_contract_hard_driver_ratio(parsed.m_contract, &ratio), ANIRA_OK);
        }
        return ratio;
    };
    EXPECT_EQ(legacy_ratio(""), ANIRA_DRIVER_RATIO_AUTO);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 0)"), 0.0);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 0.25)"), 0.25);
    EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 1)"), 1.0);
    const anira_log_level previous = anira::get_log_level();
    anira::set_log_level(ANIRA_LOG_WARNING);
    {
        anira_test::RecordCollector collector;
        EXPECT_EQ(legacy_ratio(R"("blocking_ratio": 1.5)"), 1.0) << "clamped";
#ifdef ENABLE_LOGGING
        EXPECT_EQ(anira_test::count_records(collector, "clamped to 1", "native"), 1U);
#endif
    }
    anira::set_log_level(previous);
    const Parsed negative(v2_document(R"("blocking_ratio": -0.5)"));
    EXPECT_EQ(negative.m_status, ANIRA_ERROR_JSON);
}
