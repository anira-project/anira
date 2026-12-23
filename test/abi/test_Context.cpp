// anira/abi/context.h: the context handle over the core, its sink, its flags, the Host-only
// capabilities, the enabled-backends query, the clock and the shutdown family.
#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/core.h>
#include <anira/abi/enums.h>
#include <anira/abi/log.h>
#include <anira/abi/status.h>
#include <anira/abi/thread.h>
#include <gtest/gtest.h>
#include <tanh/core/Logger.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "../support/log_record_collector.h"
#include "capi/capi_internal.h"
#include "engines/Adapter.h"
#include "engines/Adapters.h"
#include "handler_support.h"
#include "scheduler/Core.h"

using namespace anira;
using anira_test::Instance;
using anira_test::RecordCollector;

namespace {

/// A context config with its lifetime.
struct Config {
    Config() { EXPECT_EQ(anira_context_config_create(&m_config, &m_err), ANIRA_OK); }
    ~Config() { anira_context_config_destroy(m_config); }
    Config(const Config&) = delete;
    Config& operator=(const Config&) = delete;
    anira_context_config* m_config = nullptr;
    anira_error m_err = ANIRA_ERROR_INIT;
};

/// A sink of one context, given to anira_context_config_set_log_sink.
struct Sink {
    static void on_record(const anira_log_record* record, void* user_data) {
        auto* self = static_cast<Sink*>(user_data);
        RecordCollector::Record copy;
        copy.m_level = record->level;
        copy.m_flags = record->flags;
        copy.m_dropped_before = record->dropped_before;
        copy.m_sequence = record->sequence;
        copy.m_group = record->group != nullptr ? record->group : "";
        copy.m_message = record->message != nullptr ? record->message : "";
        const std::scoped_lock<std::mutex> lock(self->m_mutex);
        self->m_records.push_back(copy);
    }
    bool has(const char* fragment) {
        const std::scoped_lock<std::mutex> lock(m_mutex);
        for (const auto& record : m_records) {
            if (record.m_message.find(fragment) != std::string::npos) { return true; }
        }
        return false;
    }
    bool wait_for(const char* fragment) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        while (std::chrono::steady_clock::now() < deadline) {
            if (has(fragment)) { return true; }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return false;
    }
    std::vector<RecordCollector::Record> find(const char* fragment) {
        std::vector<RecordCollector::Record> out;
        const std::scoped_lock<std::mutex> lock(m_mutex);
        for (const auto& record : m_records) {
            if (record.m_message.find(fragment) != std::string::npos) { out.push_back(record); }
        }
        return out;
    }
    std::mutex m_mutex;
    std::vector<RecordCollector::Record> m_records;
};

anira_context* create(const Config& config, anira_error* err = nullptr) {
    anira_context* context = nullptr;
    anira_error local = ANIRA_ERROR_INIT;
    const anira_status status = anira_context_create(config.m_config, &context, err ? err : &local);
    EXPECT_EQ(status, ANIRA_OK) << (err ? err->message : local.message);
    return context;
}

/// Starts a test from a core nobody uses (a context's config is anchored only then); skips
/// when another test's objects still hold the core.
bool fresh_core() {
    Core::shutdown();
    return Core::release_core_if_idle() || !Core::has_core();
}

std::vector<anira_engine> compiled_engines() {
    std::vector<anira_engine> engines;
#ifdef USE_ONNXRUNTIME
    engines.push_back(ANIRA_ENGINE_ONNXRUNTIME);
#endif
#ifdef USE_EXECUTORCH
    engines.push_back(ANIRA_ENGINE_EXECUTORCH);
#endif
#ifdef USE_LITERT
    engines.push_back(ANIRA_ENGINE_LITERT);
#endif
#ifdef USE_LIBTORCH
    engines.push_back(ANIRA_ENGINE_LIBTORCH);
#endif
#ifdef USE_TFLITE
    engines.push_back(ANIRA_ENGINE_TFLITE);
#endif
    return engines;
}

}  // namespace

// ---- lifetime ------------------------------------------------------------------------------

TEST(AbiContext, CreateAndDestroy) {
    const Config config;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_context_create(nullptr, nullptr, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "config"), nullptr);
    EXPECT_EQ(anira_context_create(config.m_config, nullptr, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    EXPECT_NE(anira_has_core(), 0U);
    EXPECT_EQ(Core::get_num_contexts(), 1U);
    EXPECT_NE(anira_context_capabilities(context), nullptr);
    EXPECT_EQ(anira_context_capabilities(nullptr), nullptr);
    anira_context_destroy(context);
    EXPECT_EQ(Core::get_num_contexts(), 0U);
    anira_context_destroy(nullptr);
}

TEST(AbiContext, TheConfigIsCopied) {
    // The sink outlives the context that delivers to it (a record an earlier test of the binary
    // left in the queue reaches it at the drain below); the config does not.
    Sink sink;
    anira_context* context = nullptr;
    {
        const Config config;
        EXPECT_EQ(anira_context_config_set_log_sink(config.m_config, &Sink::on_record, &sink),
                  ANIRA_OK);
        context = create(config);
    }
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(anira_drain_log(), 0U);
    uint32_t count = 0;
    EXPECT_EQ(anira_capabilities_domains(anira_context_capabilities(context), &count, nullptr),
              ANIRA_OK);
    EXPECT_EQ(count, 1U);
    anira_context_destroy(context);
}

TEST(AbiContext, ADeviceBlockIsRefused) {
    const Config config;
    const anira_cuda_desc cuda = ANIRA_CUDA_DESC_INIT;
    ASSERT_EQ(anira_context_config_set_cuda(config.m_config, &cuda), ANIRA_OK);
    anira_context* context = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_context_create(config.m_config, &context, &err), ANIRA_ERROR_NOT_SUPPORTED);
    EXPECT_EQ(context, nullptr);
    EXPECT_NE(std::strstr(err.message, "device"), nullptr) << err.message;
    EXPECT_EQ(Core::get_num_contexts(), 0U);
}

// The "provider_options" extension on the context config: consumed by the ONNX Runtime
// adapter of a build that carries it (the create's walk names no candidate: every consumer of
// the build reads), unconsumed and refused by name in a build without it; the JSON form round
// trips through the context file.
TEST(AbiContext, ProviderOptionsAreConsumedByTheOnnxRuntimeAdapter) {
    const Config config;
    anira_error err = ANIRA_ERROR_INIT;
    const char* text =
        R"({"sets": [{"engine": "onnxruntime", "provider": "cuda", "options": {"device_id": "0"}}]})";
    ASSERT_EQ(anira_context_config_set_ext_json(config.m_config,
                                                "provider_options",
                                                text,
                                                std::strlen(text),
                                                &err),
              ANIRA_OK)
        << err.message;
    anira_context* context = nullptr;
    const anira_status status = anira_context_create(config.m_config, &context, &err);
#ifdef USE_ONNXRUNTIME
    ASSERT_EQ(status, ANIRA_OK) << err.message;
    ASSERT_NE(context, nullptr);
    anira_context_destroy(context);
#else
    EXPECT_EQ(status, ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_EQ(context, nullptr);
    EXPECT_NE(std::strstr(err.message, "provider_options"), nullptr) << err.message;
#endif
    // The context file carries the extension under its kind.
    size_t len = 0;
    EXPECT_EQ(anira_context_config_to_json(config.m_config, nullptr, 0, &len),
              ANIRA_ERROR_BUFFER_TOO_SMALL);
    std::string json(len + 1, '\0');
    ASSERT_EQ(anira_context_config_to_json(config.m_config, json.data(), json.size(), &len),
              ANIRA_OK);
    json.resize(len);
    EXPECT_NE(json.find("\"provider_options\""), std::string::npos) << json;
    EXPECT_NE(json.find("\"cuda\""), std::string::npos) << json;
}

// A provider_options set is consumed set by set: a set for an engine no adapter of this build
// reads the kind for (LiteRT's takes no provider options, and a build without LiteRT has no
// adapter for it at all) is refused at create as unconsumed, naming the backend, even in a
// build whose ONNX Runtime adapter reads the kind; it never rides into the plans' keys to be
// ignored there.
TEST(AbiContext, AProviderOptionsSetForAnEngineWithoutAReaderIsRefused) {
    const Config config;
    anira_error err = ANIRA_ERROR_INIT;
    const char* text =
        R"({"sets": [{"engine": "litert", "provider": "gpu", "options": {"x": "1"}}]})";
    ASSERT_EQ(anira_context_config_set_ext_json(config.m_config,
                                                "provider_options",
                                                text,
                                                std::strlen(text),
                                                &err),
              ANIRA_OK)
        << err.message;
    anira_context* context = nullptr;
    EXPECT_EQ(anira_context_create(config.m_config, &context, &err),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_EQ(context, nullptr);
    EXPECT_NE(std::strstr(err.message, "provider_options"), nullptr) << err.message;
    EXPECT_NE(std::strstr(err.message, "'litert:gpu'"), nullptr) << err.message;
}

TEST(AbiContext, AnUnconsumedContextExtensionIsRefused) {
    const Config config;
    anira_error err = ANIRA_ERROR_INIT;
    const char* text = "{}";
    ASSERT_EQ(anira_context_config_set_ext_json(config.m_config, "nobody.consumes", text, 2, &err),
              ANIRA_OK)
        << err.message;
    anira_context* context = nullptr;
    EXPECT_EQ(anira_context_create(config.m_config, &context, &err), ANIRA_ERROR_EXTENSION_UNKNOWN);
    EXPECT_EQ(context, nullptr);
    EXPECT_NE(std::strstr(err.message, "nobody.consumes"), nullptr) << err.message;
}

// ---- sinks ---------------------------------------------------------------------------------

TEST(AbiContext, TwoContextsTwoSinksOneCore) {
    Sink sink_a;
    Sink sink_b;
    const Config config_a;
    const Config config_b;
    ASSERT_EQ(anira_context_config_set_log_sink(config_a.m_config, &Sink::on_record, &sink_a),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_sink(config_b.m_config, &Sink::on_record, &sink_b),
              ANIRA_OK);
    anira_context* a = create(config_a);
    anira_context* b = create(config_b);
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_EQ(Core::get_num_contexts(), 2U);
    anira_log(ANIRA_LOG_ERROR, "anira.test", "to both contexts");
    EXPECT_TRUE(sink_a.has("to both contexts"));
    EXPECT_TRUE(sink_b.has("to both contexts"));
    anira_context_destroy(a);
    anira_log(ANIRA_LOG_ERROR, "anira.test", "to the second context only");
    EXPECT_FALSE(sink_a.has("to the second context only")) << "a destroyed context's sink";
    EXPECT_TRUE(sink_b.has("to the second context only"));
    anira_context_destroy(b);
    anira_log(ANIRA_LOG_ERROR, "anira.test", "to nobody");
    EXPECT_FALSE(sink_b.has("to nobody"));
}

TEST(AbiContext, TheSinkFiltersByItsContextsLevel) {
    Sink verbose;
    Sink errors_only;
    const Config config_a;
    const Config config_b;
    ASSERT_EQ(anira_context_config_set_log_level(config_a.m_config, ANIRA_LOG_DEBUG), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_sink(config_a.m_config, &Sink::on_record, &verbose),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(config_b.m_config, ANIRA_LOG_ERROR), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_sink(config_b.m_config, &Sink::on_record, &errors_only),
              ANIRA_OK);
    anira_context* a = create(config_a);
    anira_context* b = create(config_b);
    // The runtime level is the most verbose request across the live contexts (read through
    // thl, which the test shares with the library; anira::get_log_level() is an inline whose
    // static is per module in a shared build).
    EXPECT_EQ(thl::Logger::get_level(), thl::Logger::LogLevel::Debug);
    anira_log(ANIRA_LOG_WARNING, "anira.test", "a warning for the verbose sink");
    anira_log(ANIRA_LOG_ERROR, "anira.test", "an error for both sinks");
    EXPECT_TRUE(verbose.has("a warning for the verbose sink"));
    EXPECT_FALSE(errors_only.has("a warning for the verbose sink"));
    EXPECT_TRUE(verbose.has("an error for both sinks"));
    EXPECT_TRUE(errors_only.has("an error for both sinks"));
    for (const auto& record : verbose.find("a warning for the verbose sink")) {
        EXPECT_EQ(record.m_level, static_cast<uint32_t>(ANIRA_LOG_WARNING));
        EXPECT_EQ(record.m_group, "anira.test");
        EXPECT_EQ(record.m_flags, 0U) << "a control-path record";
    }
    anira_context_destroy(a);
    anira_context_destroy(b);
}

TEST(AbiContext, TheRecordProjectionOfARealTimeRecord) {
    Sink sink;
    const Config config;
    ASSERT_EQ(anira_context_config_set_log_drain(config.m_config, ANIRA_LOG_DRAIN_MANUAL, 0),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_sink(config.m_config, &Sink::on_record, &sink),
              ANIRA_OK);
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
#ifdef ENABLE_LOGGING
    anira_log_rt(ANIRA_LOG_ERROR, "anira.test", "rt projection", 3, 4);
    EXPECT_FALSE(sink.has("rt projection")) << "still in the queue";
    EXPECT_GE(anira_drain_log(), 1U);
    const std::vector<RecordCollector::Record> records = sink.find("rt projection");
    ASSERT_EQ(records.size(), 1U);
    EXPECT_EQ(records[0].m_message, "rt projection [3 4]");
    EXPECT_EQ(records[0].m_group, "anira.test");
    EXPECT_EQ(records[0].m_level, static_cast<uint32_t>(ANIRA_LOG_ERROR));
    EXPECT_NE(records[0].m_flags & ANIRA_LOG_RECORD_REALTIME, 0U);
    EXPECT_EQ(records[0].m_dropped_before, 0U);
    // A queue overrun is reported on the first record of the next drain.
    constexpr int k_more_than_any_queue = 65536 + 64;
    for (int i = 0; i < k_more_than_any_queue; ++i) {
        anira_log_rt(ANIRA_LOG_ERROR, "anira.test", "flood", i, 0);
    }
    const size_t delivered = anira_drain_log();
    EXPECT_GT(delivered, 0U);
    EXPECT_LT(delivered, static_cast<size_t>(k_more_than_any_queue));
    uint64_t dropped = 0;
    for (const auto& record : sink.find("flood")) { dropped += record.m_dropped_before; }
    EXPECT_EQ(dropped + delivered, static_cast<uint64_t>(k_more_than_any_queue))
        << "every drop is counted exactly once";
#endif
    anira_context_destroy(context);
}

TEST(AbiContext, DestroyWaitsForAnInFlightSink) {
    struct SlowSink {
        static void on_record(const anira_log_record* record, void* user_data) {
            auto* self = static_cast<SlowSink*>(user_data);
            if (std::strstr(record->message, "slow record") == nullptr) { return; }
            self->m_entered.store(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            self->m_finished.store(true);
        }
        std::atomic<bool> m_entered{false};
        std::atomic<bool> m_finished{false};
    } slow;
    const Config config;
    ASSERT_EQ(anira_context_config_set_log_sink(config.m_config, &SlowSink::on_record, &slow),
              ANIRA_OK);
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    std::thread logger([] { anira_log(ANIRA_LOG_ERROR, "anira.test", "slow record"); });
    while (!slow.m_entered.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    anira_context_destroy(context);
    EXPECT_TRUE(slow.m_finished.load()) << "destroy returned while the sink was still running";
    logger.join();
}

TEST(AbiContext, DestroyFromInsideTheSinkIsRefused) {
    struct SelfDestroyingSink {
        static void on_record(const anira_log_record* record, void* user_data) {
            auto* self = static_cast<SelfDestroyingSink*>(user_data);
            if (std::strstr(record->message, "destroy me") == nullptr) { return; }
            anira_context_destroy(self->m_context);
            self->m_called.store(true);
        }
        anira_context* m_context = nullptr;
        std::atomic<bool> m_called{false};
    } sink;
    const Config config;
    ASSERT_EQ(
        anira_context_config_set_log_sink(config.m_config, &SelfDestroyingSink::on_record, &sink),
        ANIRA_OK);
    sink.m_context = create(config);
    ASSERT_NE(sink.m_context, nullptr);
    const unsigned int before = Core::get_num_contexts();
    anira_log(ANIRA_LOG_ERROR, "anira.test", "destroy me");
    EXPECT_TRUE(sink.m_called.load());
    EXPECT_EQ(Core::get_num_contexts(), before) << "the destroy from inside the sink did nothing";
    // The context is intact: a destroy from outside the sink works.
    anira_context_destroy(sink.m_context);
    EXPECT_EQ(Core::get_num_contexts(), before - 1);
}

// ---- the flags -----------------------------------------------------------------------------

TEST(AbiContext, TraceFailuresIsHeldWhileAContextAsksForIt) {
    anira::capi::set_trace_failures(false);
    const Config config_a;
    const Config config_b;
    ASSERT_EQ(anira_context_config_set_log_flags(config_a.m_config, ANIRA_LOG_FLAG_TRACE_FAILURES),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_flags(config_b.m_config, ANIRA_LOG_FLAG_TRACE_FAILURES),
              ANIRA_OK);
    anira_context* a = create(config_a);
    EXPECT_TRUE(anira::capi::trace_failures());
    anira_context* b = create(config_b);
    EXPECT_TRUE(anira::capi::trace_failures());
    anira_context_destroy(a);
    EXPECT_TRUE(anira::capi::trace_failures()) << "the second context still asks for it";
    anira_context_destroy(b);
    EXPECT_FALSE(anira::capi::trace_failures());
}

TEST(AbiContext, ThePlatformSinkIsOffWhileAContextAsksForIt) {
    EXPECT_TRUE(thl::Logger::get_config().m_platform_enabled);
    const Config config_a;
    const Config config_b;
    ASSERT_EQ(
        anira_context_config_set_log_flags(config_a.m_config, ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK),
        ANIRA_OK);
    ASSERT_EQ(
        anira_context_config_set_log_flags(config_b.m_config, ANIRA_LOG_FLAG_DISABLE_PLATFORM_SINK),
        ANIRA_OK);
    anira_context* a = create(config_a);
    EXPECT_FALSE(thl::Logger::get_config().m_platform_enabled);
    anira_context* b = create(config_b);
    EXPECT_FALSE(thl::Logger::get_config().m_platform_enabled);
    anira_context_destroy(a);
    EXPECT_FALSE(thl::Logger::get_config().m_platform_enabled) << "the second still asks";
    anira_context_destroy(b);
    EXPECT_TRUE(thl::Logger::get_config().m_platform_enabled);
    EXPECT_FALSE(thl::Logger::rt::is_running()) << "tanh-lib's own drain thread was started";
}

// ---- reconciliation ------------------------------------------------------------------------

TEST(AbiContext, LaterContextsReconcilePerField) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RecordCollector collector;
    const Config config_a;
    ASSERT_EQ(anira_context_config_set_realtime_threads(config_a.m_config, 2), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_realtime_idle_wait(config_a.m_config, ANIRA_WAIT_BLOCKING),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(config_a.m_config, ANIRA_LOG_ERROR), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_drain(config_a.m_config, ANIRA_LOG_DRAIN_MANUAL, 5),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_queue_capacity(config_a.m_config, 128), ANIRA_OK);
    anira_context* a = create(config_a);
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(thl::Logger::get_level(), thl::Logger::LogLevel::Error);
    EXPECT_EQ(anira_num_realtime_threads(), 0U) << "no handler, no pool";

    const Config config_b;
    ASSERT_EQ(anira_context_config_set_realtime_threads(config_b.m_config, 1), ANIRA_OK);
    ASSERT_EQ(
        anira_context_config_set_realtime_idle_wait(config_b.m_config, ANIRA_WAIT_SPIN_BACKOFF),
        ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(config_b.m_config, ANIRA_LOG_DEBUG), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_drain(config_b.m_config, ANIRA_LOG_DRAIN_THREAD, 10),
              ANIRA_OK);
    anira_context* b = create(config_b);
    ASSERT_NE(b, nullptr);
    // Log level: the most verbose wins. The realtime threads' idle wait and the drain: the first
    // wins, with a warning each (the level is applied before the warnings are logged).
    EXPECT_EQ(thl::Logger::get_level(), thl::Logger::LogLevel::Debug);
    if (thl::Logger::is_enabled(thl::Logger::LogLevel::Warning)) {
        EXPECT_TRUE(collector.has("idle wait mismatch", "native"));
        EXPECT_TRUE(collector.has("log drain mismatch", "native"));
    }
    {
        // The realtime threads start with the first session, at the largest count among the
        // live contexts (two and one) and the session's own context's four: a count only grows.
        const Instance instance{4, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_ERROR};
        EXPECT_EQ(anira_num_realtime_threads(), 4U);
        EXPECT_EQ(anira_num_normal_threads(), 0U) << "no handler runs NORMAL work";
    }
    EXPECT_EQ(anira_num_realtime_threads(), 0U) << "the group goes with the last session";
    anira_context_destroy(b);
    anira_context_destroy(a);
}

// ---- the thread groups (#333) ------------------------------------------------------------------

// anira_context_create refuses the groups that cannot run, with ANIRA_ERROR_CONFIG naming the
// settings: both ANIRA_THREADS_SHARED (no thread at all; 0 and 0 is how a host brings every
// thread) and an idle wait set for a SHARED group (no thread of its own waits). The setters take
// every value in any order. One SHARED group beside the other's count, 0 or AUTO is legal, and so
// is the idle wait of the group that has threads.
TEST(AbiContext, TheThreadGroupsThatCannotRunAreRefused) {
    struct Groups {
        uint32_t m_realtime;
        uint32_t m_normal;
        bool m_realtime_wait;
        bool m_normal_wait;
        const char* m_refusal;  ///< nullptr: created
    };
    for (const Groups& groups : {
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = ANIRA_THREADS_SHARED,
                    .m_realtime_wait = false,
                    .m_normal_wait = false,
                    .m_refusal = "both"},
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = 2,
                    .m_realtime_wait = true,
                    .m_normal_wait = false,
                    .m_refusal = "realtime_idle_wait is set"},
             Groups{.m_realtime = 2,
                    .m_normal = ANIRA_THREADS_SHARED,
                    .m_realtime_wait = false,
                    .m_normal_wait = true,
                    .m_refusal = "normal_idle_wait is set"},
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = 0,
                    .m_realtime_wait = true,
                    .m_normal_wait = true,
                    .m_refusal = "realtime_idle_wait is set"},
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = 2,
                    .m_realtime_wait = false,
                    .m_normal_wait = true,
                    .m_refusal = nullptr},
             Groups{.m_realtime = 2,
                    .m_normal = ANIRA_THREADS_SHARED,
                    .m_realtime_wait = true,
                    .m_normal_wait = false,
                    .m_refusal = nullptr},
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = 0,
                    .m_realtime_wait = false,
                    .m_normal_wait = false,
                    .m_refusal = nullptr},
             Groups{.m_realtime = 0,
                    .m_normal = ANIRA_THREADS_SHARED,
                    .m_realtime_wait = false,
                    .m_normal_wait = false,
                    .m_refusal = nullptr},
             Groups{.m_realtime = 0,
                    .m_normal = 0,
                    .m_realtime_wait = true,
                    .m_normal_wait = true,
                    .m_refusal = nullptr},
             Groups{.m_realtime = ANIRA_THREADS_SHARED,
                    .m_normal = ANIRA_THREADS_AUTO,
                    .m_realtime_wait = false,
                    .m_normal_wait = false,
                    .m_refusal = nullptr},
         }) {
        SCOPED_TRACE(groups.m_refusal != nullptr ? groups.m_refusal : "created");
        const Config config;
        ASSERT_EQ(anira_context_config_set_realtime_threads(config.m_config, groups.m_realtime),
                  ANIRA_OK);
        ASSERT_EQ(anira_context_config_set_normal_threads(config.m_config, groups.m_normal),
                  ANIRA_OK);
        if (groups.m_realtime_wait) {
            ASSERT_EQ(
                anira_context_config_set_realtime_idle_wait(config.m_config, ANIRA_WAIT_BLOCKING),
                ANIRA_OK);
        }
        if (groups.m_normal_wait) {
            ASSERT_EQ(
                anira_context_config_set_normal_idle_wait(config.m_config, ANIRA_WAIT_BLOCKING),
                ANIRA_OK);
        }
        anira_context* context = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status = anira_context_create(config.m_config, &context, &err);
        if (groups.m_refusal == nullptr) {
            EXPECT_EQ(status, ANIRA_OK) << err.message;
            anira_context_destroy(context);
            continue;
        }
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
        EXPECT_EQ(context, nullptr);
        EXPECT_NE(std::strstr(err.message, groups.m_refusal), nullptr) << err.message;
        EXPECT_NE(std::strstr(err.message, "ANIRA_THREADS_SHARED"), nullptr) << err.message;
    }
}

// A thread policy anira_context_create refuses, with ANIRA_ERROR_CONFIG naming the field, the same
// on every platform: a value out of its range, a field the level does not read, a realtime level
// not strictly above the normal level, and a policy on a group set to ANIRA_THREADS_SHARED (as its
// idle wait). What is legal beside them: every range's ends, a SHARED group's AUTO policy, and the
// other group's policy at any level when one group is SHARED.
TEST(AbiContext, TheThreadPoliciesThatCannotApplyAreRefused) {
    struct Case {
        const char* m_name;
        uint32_t m_realtime_threads = 2;
        uint32_t m_normal_threads = ANIRA_THREADS_AUTO;
        std::optional<anira_thread_policy> m_realtime;  ///< empty: never set
        std::optional<anira_thread_policy> m_normal;
        const char* m_refusal = nullptr;  ///< nullptr: created
    };
    const auto with = [](void (*fill)(anira_thread_policy&)) {
        anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
        fill(policy);
        return std::optional<anira_thread_policy>(policy);
    };
    const std::vector<Case> cases{
        {.m_name = "every field AUTO"},
        {.m_name = "a priority past REALTIME",
         .m_realtime = with([](anira_thread_policy& p) { p.priority = 7; }),
         .m_refusal = "realtime_thread_policy.priority 7 names no anira_thread_priority"},
        {.m_name = "SCHED_FIFO 100",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_fifo_priority = 100; }),
         .m_refusal = "realtime_thread_policy.linux_fifo_priority 100 is outside 1 to 99"},
        {.m_name = "SCHED_FIFO -1",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_fifo_priority = -1; }),
         .m_refusal = "linux_fifo_priority -1 is outside 1 to 99"},
        {.m_name = "SCHED_FIFO 99",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_fifo_priority = 99; }),
         .m_normal = with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_LOW; })},
        {.m_name = "a FIFO priority off REALTIME",
         .m_normal = with([](anira_thread_policy& p) { p.linux_fifo_priority = 3; }),
         .m_refusal = "normal_thread_policy.linux_fifo_priority 3 is read by the realtime level "
                      "only, not by normal"},
        {.m_name = "nice -21",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_nice = -21; }),
         .m_refusal = "realtime_thread_policy.linux_nice -21 is outside -20 to 19"},
        {.m_name = "nice 20",
         .m_normal = with([](anira_thread_policy& p) { p.linux_nice = 20; }),
         .m_refusal = "normal_thread_policy.linux_nice 20 is outside -20 to 19"},
        {.m_name = "nice -20 and 19",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_nice = -20; }),
         .m_normal = with([](anira_thread_policy& p) { p.linux_nice = 19; })},
        {.m_name = "a computation below 0.05 ms",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_computation_ms = 0.01; }),
         .m_refusal = "realtime_thread_policy.apple_computation_ms 0.01 is outside 0.05 to 50 ms"},
        {.m_name = "a computation past 50 ms",
         .m_realtime = with([](anira_thread_policy& p) {
             p.apple_computation_ms = 60.0;
             p.apple_constraint_ms = 100.0;
         }),
         .m_refusal = "apple_computation_ms 60 is outside 0.05 to 50 ms"},
        {.m_name = "a constraint below the computation",
         .m_realtime = with([](anira_thread_policy& p) {
             p.apple_computation_ms = 4.0;
             p.apple_constraint_ms = 3.0;
         }),
         .m_refusal =
             "realtime_thread_policy.apple_constraint_ms 3 ms is below the computation, 4 ms"},
        {.m_name = "a computation past the AUTO constraint",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_computation_ms = 20.0; }),
         .m_refusal = "apple_constraint_ms 15 ms is below the computation, 20 ms"},
        {.m_name = "a negative period",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_period_ms = -1.0; }),
         .m_refusal = "realtime_thread_policy.apple_period_ms -1 is negative"},
        {.m_name = "a period that is no number",
         .m_realtime = with([](anira_thread_policy& p) {
             p.apple_period_ms = std::numeric_limits<double>::quiet_NaN();
         }),
         .m_refusal = "realtime_thread_policy.apple_period_ms is not a finite number"},
        {.m_name = "Apple's constraint and period, set",
         .m_realtime = with([](anira_thread_policy& p) {
             p.apple_computation_ms = 0.05;
             p.apple_constraint_ms = 50.0;
             p.apple_period_ms = 10.0;
         })},
        {.m_name = "a time constraint off REALTIME",
         .m_realtime = with([](anira_thread_policy& p) {
             p.priority = ANIRA_THREAD_PRIORITY_VERY_HIGH;
             p.apple_constraint_ms = 15.0;
         }),
         .m_refusal = "realtime_thread_policy.apple_constraint_ms 15 is read by the realtime "
                      "level only, not by very_high"},
        {.m_name = "a relative priority of -16",
         .m_normal = with([](anira_thread_policy& p) { p.apple_relative_priority = -16; }),
         .m_refusal = "normal_thread_policy.apple_relative_priority -16 is outside -15 to 0"},
        {.m_name = "a relative priority of 1",
         .m_normal = with([](anira_thread_policy& p) { p.apple_relative_priority = 1; }),
         .m_refusal = "apple_relative_priority 1 is outside -15 to 0"},
        {.m_name = "a relative priority on REALTIME",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_relative_priority = -2; }),
         .m_refusal = "realtime_thread_policy.apple_relative_priority -2 is read by the levels "
                      "below realtime only"},
        {.m_name = "a relative priority of -15 below REALTIME",
         .m_normal = with([](anira_thread_policy& p) { p.apple_relative_priority = -15; })},
        {.m_name = "a realtime level below the normal level",
         .m_realtime = with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_LOW; }),
         .m_refusal = "realtime_thread_policy.priority low is not above "
                      "normal_thread_policy.priority normal"},
        {.m_name = "the two levels equal",
         .m_realtime =
             with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_HIGH; }),
         .m_normal = with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_HIGH; }),
         .m_refusal = "priority high is not above normal_thread_policy.priority high"},
        {.m_name = "a normal level at REALTIME",
         .m_normal =
             with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_REALTIME; }),
         .m_refusal = "priority realtime is not above normal_thread_policy.priority realtime"},
        {.m_name = "a realtime level just above the normal level",
         .m_realtime = with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_LOW; }),
         .m_normal =
             with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_BACKGROUND; })},
        {.m_name = "a policy on a SHARED realtime group",
         .m_realtime_threads = ANIRA_THREADS_SHARED,
         .m_normal_threads = 2,
         .m_realtime = with([](anira_thread_policy& p) { p.linux_nice = -5; }),
         .m_refusal = "realtime_thread_policy is set for realtime_threads ANIRA_THREADS_SHARED"},
        {.m_name = "a policy on a SHARED normal group",
         .m_normal_threads = ANIRA_THREADS_SHARED,
         .m_normal = with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_LOW; }),
         .m_refusal = "normal_thread_policy is set for normal_threads ANIRA_THREADS_SHARED"},
        {.m_name = "a policy of every field AUTO, set on a SHARED group",
         .m_realtime_threads = ANIRA_THREADS_SHARED,
         .m_normal_threads = 2,
         .m_realtime = std::optional<anira_thread_policy>(ANIRA_THREAD_POLICY_INIT),
         .m_refusal = "realtime_thread_policy is set for realtime_threads ANIRA_THREADS_SHARED"},
        {.m_name = "a linux_nice outside the order rule (the level alone counts, D16)",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_nice = 5; })},
        {.m_name = "a VERY_HIGH normal group beside a REALTIME one",
         .m_normal =
             with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_VERY_HIGH; })},
        {.m_name = "the normal nice set above the realtime one",
         .m_realtime = with([](anira_thread_policy& p) { p.linux_nice = -15; }),
         .m_normal = with([](anira_thread_policy& p) {
             p.priority = ANIRA_THREAD_PRIORITY_VERY_HIGH;
             p.linux_nice = -12;
         })},
        {.m_name = "an Apple constraint past the kernel's fields",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_constraint_ms = 5000.0; }),
         .m_refusal = "realtime_thread_policy.apple_constraint_ms 5000 ms is above 4294 ms"},
        {.m_name = "an Apple period past the kernel's fields",
         .m_realtime = with([](anira_thread_policy& p) { p.apple_period_ms = 4295.0; }),
         .m_refusal = "realtime_thread_policy.apple_period_ms 4295 ms is above 4294 ms"},
        {.m_name = "Apple's longest constraint and period",
         .m_realtime = with([](anira_thread_policy& p) {
             p.apple_constraint_ms = 4294.0;
             p.apple_period_ms = 4294.0;
         })},
        {.m_name = "one group SHARED, the other at any level",
         .m_realtime_threads = ANIRA_THREADS_SHARED,
         .m_normal_threads = 2,
         .m_normal =
             with([](anira_thread_policy& p) { p.priority = ANIRA_THREAD_PRIORITY_REALTIME; })},
    };
    for (const Case& test_case : cases) {
        SCOPED_TRACE(test_case.m_name);
        const Config config;
        ASSERT_EQ(anira_context_config_set_realtime_threads(config.m_config,
                                                            test_case.m_realtime_threads),
                  ANIRA_OK);
        ASSERT_EQ(
            anira_context_config_set_normal_threads(config.m_config, test_case.m_normal_threads),
            ANIRA_OK);
        if (test_case.m_realtime) {
            ASSERT_EQ(anira_context_config_set_realtime_thread_policy(config.m_config,
                                                                      &*test_case.m_realtime),
                      ANIRA_OK)
                << "the setter checks nothing but the size";
        }
        if (test_case.m_normal) {
            ASSERT_EQ(anira_context_config_set_normal_thread_policy(config.m_config,
                                                                    &*test_case.m_normal),
                      ANIRA_OK);
        }
        anira_context* context = nullptr;
        anira_error err = ANIRA_ERROR_INIT;
        const anira_status status = anira_context_create(config.m_config, &context, &err);
        if (test_case.m_refusal == nullptr) {
            EXPECT_EQ(status, ANIRA_OK) << err.message;
            anira_context_destroy(context);
            continue;
        }
        EXPECT_EQ(status, ANIRA_ERROR_CONFIG);
        EXPECT_EQ(context, nullptr);
        EXPECT_NE(std::strstr(err.message, test_case.m_refusal), nullptr) << err.message;
    }
}

// NULL to a policy setter unsets the policy, as no idle wait set: a SHARED group then takes the
// config, and the context file writes no key.
TEST(AbiContext, ANullPolicyUnsetsIt) {
    const Config config;
    ASSERT_EQ(anira_context_config_set_realtime_threads(config.m_config, ANIRA_THREADS_SHARED),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_normal_threads(config.m_config, 2), ANIRA_OK);
    const anira_thread_policy policy = ANIRA_THREAD_POLICY_INIT;
    ASSERT_EQ(anira_context_config_set_realtime_thread_policy(config.m_config, &policy), ANIRA_OK);
    anira_context* context = nullptr;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_context_create(config.m_config, &context, &err), ANIRA_ERROR_CONFIG)
        << "set, every field AUTO";
    ASSERT_EQ(anira_context_config_set_realtime_thread_policy(config.m_config, nullptr), ANIRA_OK);
    EXPECT_FALSE(config.m_config->m_realtime_thread_policy.has_value());
    ASSERT_EQ(anira_context_create(config.m_config, &context, &err), ANIRA_OK) << err.message;
    anira_context_destroy(context);
    size_t length = 0;
    ASSERT_EQ(anira_context_config_to_json(config.m_config, nullptr, 0, &length),
              ANIRA_ERROR_BUFFER_TOO_SMALL);
    std::string text(length + 1, '\0');
    ASSERT_EQ(anira_context_config_to_json(config.m_config, text.data(), text.size(), &length),
              ANIRA_OK);
    EXPECT_EQ(text.find("thread_policy"), std::string::npos) << text;
}

// Each group's thread policy is the first context's, as its idle wait: a later context whose
// resolved policy differs is reported by group and field, one that spells the AUTO values out is
// not.
TEST(AbiContext, ALaterContextWithAnotherThreadPolicyIsReported) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RecordCollector collector;
    const Config first;
    ASSERT_EQ(anira_context_config_set_log_level(first.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* a = create(first);
    const Config spelled;
    anira_thread_policy auto_values = ANIRA_THREAD_POLICY_INIT;
    auto_values.priority = ANIRA_THREAD_PRIORITY_REALTIME;
    auto_values.linux_fifo_priority = 4;
    auto_values.apple_computation_ms = 7.5;
    auto_values.apple_constraint_ms = 15.0;
    ASSERT_EQ(anira_context_config_set_realtime_thread_policy(spelled.m_config, &auto_values),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(spelled.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* b = create(spelled);
    EXPECT_FALSE(collector.has("thread policy mismatch", "native")) << "AUTO's own values";
    const Config later;
    anira_thread_policy other = ANIRA_THREAD_POLICY_INIT;
    other.linux_fifo_priority = 10;
    other.linux_nice = -5;
    ASSERT_EQ(anira_context_config_set_realtime_thread_policy(later.m_config, &other), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(later.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* c = create(later);
    EXPECT_TRUE(
        collector.has("thread policy mismatch: the core's realtime threads run under "
                      "their first context's policy, but a new context or session asks "
                      "for another (linux_fifo_priority, linux_nice)",
                      "native"));
    EXPECT_FALSE(collector.has("the core's normal threads run under", "native"));
    // The normal threads' policy likewise; a level's own nice spelled out is no mismatch.
    const Config normal_later;
    anira_thread_policy normal_spelled = ANIRA_THREAD_POLICY_INIT;
    normal_spelled.linux_nice = 0;
    ASSERT_EQ(anira_context_config_set_normal_thread_policy(normal_later.m_config, &normal_spelled),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(normal_later.m_config, ANIRA_LOG_WARNING),
              ANIRA_OK);
    anira_context* d = create(normal_later);
    EXPECT_FALSE(collector.has("the core's normal threads run under", "native")) << "NORMAL's nice";
    const Config normal_other;
    anira_thread_policy low = ANIRA_THREAD_POLICY_INIT;
    low.priority = ANIRA_THREAD_PRIORITY_LOW;
    ASSERT_EQ(anira_context_config_set_normal_thread_policy(normal_other.m_config, &low), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(normal_other.m_config, ANIRA_LOG_WARNING),
              ANIRA_OK);
    anira_context* e = create(normal_other);
    EXPECT_TRUE(
        collector.has("thread policy mismatch: the core's normal threads run under their "
                      "first context's policy, but a new context or session asks for "
                      "another (priority, linux_nice)",
                      "native"));
    anira_context_destroy(e);
    anira_context_destroy(d);
    anira_context_destroy(c);
    anira_context_destroy(b);
    anira_context_destroy(a);
}

// Each group's idle wait is the first context's, a later one that differs is reported by group: the
// normal threads' as the realtime threads'
// (ContextConfigMismatchTest.MismatchedIdleWaitIsReported).
TEST(AbiContext, ALaterContextWithAnotherNormalIdleWaitIsReported) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RecordCollector collector;
    const Config first;
    ASSERT_EQ(anira_context_config_set_normal_idle_wait(first.m_config, ANIRA_WAIT_BLOCKING),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(first.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* a = create(first);
    const Config later;
    ASSERT_EQ(anira_context_config_set_normal_idle_wait(later.m_config, ANIRA_WAIT_SPIN_BACKOFF),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(later.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* b = create(later);
    EXPECT_TRUE(
        collector.has("idle wait mismatch: the core's normal threads wait for work by "
                      "'blocking' but a new context or session requested 'spin_backoff'",
                      "native"));
    EXPECT_FALSE(collector.has("idle wait mismatch: the core's realtime threads", "native"));
    anira_context_destroy(b);
    anira_context_destroy(a);
}

// The first context's shape holds for the core while it has users: a later context that sets
// the other group SHARED, or its own threads for a group the core has SHARED, logs a Warning and
// changes nothing.
TEST(AbiContext, ALaterContextWithAnotherSharedGroupIsReported) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    RecordCollector collector;
    const Config first;
    ASSERT_EQ(anira_context_config_set_normal_threads(first.m_config, ANIRA_THREADS_SHARED),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(first.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* a = create(first);
    const Config later;
    ASSERT_EQ(anira_context_config_set_realtime_threads(later.m_config, ANIRA_THREADS_SHARED),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_normal_threads(later.m_config, 2), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(later.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* b = create(later);
    EXPECT_TRUE(
        collector.has("thread group mismatch: the core's realtime threads are a group of "
                      "their own",
                      "native"));
    EXPECT_TRUE(
        collector.has("thread group mismatch: the core's normal threads are "
                      "ANIRA_THREADS_SHARED",
                      "native"));
    anira_context_destroy(b);
    anira_context_destroy(a);
}

TEST(AbiContext, TheNextContextTakesEffectWholeAfterTheLast) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    {
        const Config config;
        ASSERT_EQ(anira_context_config_set_realtime_threads(config.m_config, 3), ANIRA_OK);
        ASSERT_EQ(anira_context_config_set_realtime_idle_wait(config.m_config, ANIRA_WAIT_BLOCKING),
                  ANIRA_OK);
        ASSERT_EQ(anira_context_config_set_log_level(config.m_config, ANIRA_LOG_DEBUG), ANIRA_OK);
        anira_context* first = create(config);
        EXPECT_EQ(thl::Logger::get_level(), thl::Logger::LogLevel::Debug);
        anira_context_destroy(first);
    }
    RecordCollector collector;
    const Config config;
    ASSERT_EQ(anira_context_config_set_realtime_threads(config.m_config, 1), ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_realtime_idle_wait(config.m_config, ANIRA_WAIT_SPIN_BACKOFF),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_level(config.m_config, ANIRA_LOG_WARNING), ANIRA_OK);
    anira_context* second = create(config);
    // Nothing to reconcile against: the level moved to the less verbose request, and no
    // mismatch was reported.
    EXPECT_EQ(thl::Logger::get_level(), thl::Logger::LogLevel::Warning);
    EXPECT_FALSE(collector.has("idle wait mismatch", "native"));
    {
        // The destroyed first context's three count no more: the largest of the contexts live
        // now is one.
        const Instance instance{1, ANIRA_WAIT_SPIN_BACKOFF, ANIRA_LOG_ERROR};
        EXPECT_EQ(anira_num_realtime_threads(), 1U);
    }
    anira_context_destroy(second);
}

// ---- the drain thread ----------------------------------------------------------------------

#if defined(ENABLE_LOGGING) && !defined(__EMSCRIPTEN__)
TEST(AbiContext, TheDrainThreadDeliversAndTheLastContextFlushes) {
    if (!fresh_core()) { GTEST_SKIP() << "the core is held by another test's objects"; }
    Sink sink;
    const Config config;
    ASSERT_EQ(anira_context_config_set_log_drain(config.m_config, ANIRA_LOG_DRAIN_THREAD, 1),
              ANIRA_OK);
    ASSERT_EQ(anira_context_config_set_log_sink(config.m_config, &Sink::on_record, &sink),
              ANIRA_OK);
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    EXPECT_FALSE(thl::Logger::rt::is_running()) << "tanh-lib's own drain thread runs";
    anira_log_rt(ANIRA_LOG_ERROR, "anira.test", "rt through the drain thread", 1, 2);
    EXPECT_TRUE(sink.wait_for("rt through the drain thread"));
    for (const auto& record : sink.find("rt through the drain thread")) {
        EXPECT_NE(record.m_flags & ANIRA_LOG_RECORD_REALTIME, 0U);
    }
    anira_log_rt(ANIRA_LOG_ERROR, "anira.test", "queued right before destroy", 0, 0);
    anira_context_destroy(context);
    // The last user's destroy stopped the drain thread and flushed the queue through the
    // sink before unregistering it.
    EXPECT_TRUE(sink.has("queued right before destroy"));
    EXPECT_FALSE(thl::Logger::rt::is_running());
}
#endif

// ---- capabilities --------------------------------------------------------------------------

TEST(AbiContext, EnabledBackendsAreTheCompiledSet) {
    const std::vector<anira_engine> expected = compiled_engines();
    uint32_t count = 0;
    EXPECT_EQ(anira_enabled_engines(sizeof(anira_backend_id), nullptr, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_enabled_engines(sizeof(anira_backend_id), &count, nullptr), ANIRA_OK);
    EXPECT_EQ(count, expected.size());
    std::vector<anira_backend_id> rows(expected.size() + 1);
    count = static_cast<uint32_t>(rows.size());
    EXPECT_EQ(anira_enabled_engines(sizeof(anira_backend_id), &count, rows.data()), ANIRA_OK);
    EXPECT_EQ(count, expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(rows[i].struct_size, sizeof(anira_backend_id));
        EXPECT_EQ(rows[i].engine, static_cast<uint32_t>(expected[i]));
        EXPECT_EQ(rows[i].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU));
        EXPECT_EQ(rows[i].engine_id, nullptr);
    }
    if (expected.size() > 1) {
        count = 1;
        EXPECT_EQ(anira_enabled_engines(sizeof(anira_backend_id), &count, rows.data()),
                  ANIRA_INCOMPLETE);
        EXPECT_EQ(count, expected.size());
    }
    // The stride is the caller's: a wider record keeps its tail.
    struct Wide {
        anira_backend_id m_id;
        uint32_t m_sentinel;
    };
    std::vector<Wide> wide(expected.size() + 1,
                           Wide{.m_id = ANIRA_BACKEND_ID_INIT, .m_sentinel = 0xABCDU});
    count = static_cast<uint32_t>(wide.size());
    EXPECT_EQ(anira_enabled_engines(sizeof(Wide), &count, &wide[0].m_id), ANIRA_OK);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(wide[i].m_id.engine, static_cast<uint32_t>(expected[i]));
        EXPECT_EQ(wide[i].m_sentinel, 0xABCDU);
    }
    EXPECT_EQ(anira_enabled_engines(2, &count, rows.data()), ANIRA_ERROR_INVALID_ARGUMENT);
}

namespace {

/// The backend rows of one engine, in the capabilities' order.
std::vector<anira_backend_id> rows_of(const std::vector<anira_backend_id>& backends,
                                      anira_engine engine) {
    std::vector<anira_backend_id> rows;
    for (const anira_backend_id& row : backends) {
        if (row.engine == static_cast<uint32_t>(engine)) { rows.push_back(row); }
    }
    return rows;
}

/// Whether a backend row names a provider (the enum's value, or a custom name).
bool names(const anira_backend_id& row, const anira::engine::ProviderInfo& provider) {
    const std::string id = row.provider_id != nullptr ? row.provider_id : "";
    return row.provider == static_cast<uint32_t>(provider.m_provider) &&
           id == provider.m_provider_id;
}

/// A lookup's answer is the listed row: every field, the strings by their pointers.
void expect_same_row(const anira_edge_info& found, const anira_edge_info& listed) {
    EXPECT_EQ(found.struct_size, listed.struct_size);
    EXPECT_EQ(found.from_domain, listed.from_domain);
    EXPECT_EQ(found.from_engine, listed.from_engine);
    EXPECT_EQ(found.from_provider, listed.from_provider);
    EXPECT_EQ(found.to_domain, listed.to_domain);
    EXPECT_EQ(found.to_engine, listed.to_engine);
    EXPECT_EQ(found.to_provider, listed.to_provider);
    EXPECT_EQ(found.available, listed.available);
    EXPECT_EQ(found.edge_class, listed.edge_class);
    EXPECT_EQ(found.moved_by, listed.moved_by);
    EXPECT_EQ(found.memory_kind, listed.memory_kind);
    EXPECT_EQ(found.rung, listed.rung);
    EXPECT_EQ(found.reason, listed.reason);
    EXPECT_EQ(found.from_engine_id, listed.from_engine_id);
    EXPECT_EQ(found.from_provider_id, listed.from_provider_id);
    EXPECT_EQ(found.to_engine_id, listed.to_engine_id);
    EXPECT_EQ(found.to_provider_id, listed.to_provider_id);
}

}  // namespace

// The capabilities of a context: one backend row per compiled-in engine and provider its
// runtime reports usable here (the CPU path first, then the runtime's list, the adapters' own
// query being the oracle), a custom provider carried by its name beside ANIRA_PROVIDER_CUSTOM;
// the host domain; the registered extension kinds; two edge rows per backend row, from the
// host domain to the backend and back with the same class and mover (a device's reason names
// each direction's move), zero-copy to and from a CPU provider
// and to and from a device one the engine's move whose class is the memory kind's (whatever
// this machine's devices answer), found by both ends in either direction (a custom provider by
// its name); a probe asks the runtimes again and answers the same. The enumeration convention
// throughout: the count, a short buffer, the caller's stride.
TEST(AbiContext, TheCapabilitiesListTheRuntimesProviders) {
    const Config config;
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    const anira_capabilities* caps = anira_context_capabilities(context);
    ASSERT_NE(caps, nullptr);
    const std::vector<anira_engine> expected = compiled_engines();

    uint32_t count = 0;
    EXPECT_EQ(anira_capabilities_backends(caps, sizeof(anira_backend_id), &count, nullptr),
              ANIRA_OK);
    std::vector<anira_backend_id> backends(count + 1);
    count = static_cast<uint32_t>(backends.size());
    EXPECT_EQ(anira_capabilities_backends(caps, sizeof(anira_backend_id), &count, backends.data()),
              ANIRA_OK);
    backends.resize(count);
    size_t total = 0;
    for (const anira_engine engine : expected) {
        SCOPED_TRACE(static_cast<int>(engine));
        const std::vector<anira::engine::ProviderInfo> oracle =
            anira::engine::builtin_providers(engine);
        const std::vector<anira_backend_id> rows = rows_of(backends, engine);
        ASSERT_EQ(rows.size(), oracle.size()) << "one row per provider the runtime reports";
        ASSERT_FALSE(rows.empty());
        EXPECT_EQ(rows[0].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU))
            << "the CPU path first";
        EXPECT_EQ(rows[0].provider_id, nullptr);
        for (size_t i = 0; i < rows.size(); ++i) {
            EXPECT_EQ(rows[i].struct_size, sizeof(anira_backend_id));
            EXPECT_EQ(rows[i].engine_id, nullptr);
            EXPECT_TRUE(names(rows[i], oracle[i])) << "row " << i;
            if (rows[i].provider_id != nullptr) {
                EXPECT_EQ(rows[i].provider, static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM))
                    << "a custom provider is ANIRA_PROVIDER_CUSTOM beside its name";
                EXPECT_NE(rows[i].provider_id[0], '\0');
            }
        }
        total += rows.size();
    }
    EXPECT_EQ(total, backends.size()) << "every row is a compiled-in engine's";
    if (backends.size() > 1) {
        count = 1;
        EXPECT_EQ(
            anira_capabilities_backends(caps, sizeof(anira_backend_id), &count, backends.data()),
            ANIRA_INCOMPLETE);
        EXPECT_EQ(count, backends.size());
    }

    count = 0;
    EXPECT_EQ(anira_capabilities_domains(caps, &count, nullptr), ANIRA_OK);
    ASSERT_EQ(count, 1U);
    anira_domain domain = ANIRA_DOMAIN_CUDA;
    EXPECT_EQ(anira_capabilities_domains(caps, &count, &domain), ANIRA_OK);
    EXPECT_EQ(domain, ANIRA_DOMAIN_HOST);

    count = 0;
    EXPECT_EQ(anira_capabilities_ext_kinds(caps, &count, nullptr), ANIRA_OK);
    uint32_t registered = 0;
    EXPECT_EQ(anira_registered_ext_kinds(&registered, nullptr), ANIRA_OK);
    EXPECT_EQ(count, registered);
    std::vector<const char*> kinds(count);
    EXPECT_EQ(anira_capabilities_ext_kinds(caps, &count, kinds.data()), ANIRA_OK);
    bool has_entry = false;
    for (const char* kind : kinds) { has_entry = has_entry || std::strcmp(kind, "entry") == 0; }
    EXPECT_TRUE(has_entry);

    // Two edge rows per backend row, in row order: edges[2i] from the host domain to
    // backends[i], edges[2i + 1] from backends[i] back, each by the provider rule for its
    // direction.
    count = 0;
    EXPECT_EQ(anira_capabilities_edges(caps, sizeof(anira_edge_info), &count, nullptr), ANIRA_OK);
    EXPECT_EQ(count, 2 * backends.size()) << "two edge rows per backend row";
    std::vector<anira_edge_info> edges(count + 1);
    count = static_cast<uint32_t>(edges.size());
    EXPECT_EQ(anira_capabilities_edges(caps, sizeof(anira_edge_info), &count, edges.data()),
              ANIRA_OK);
    edges.resize(count);
    ASSERT_EQ(edges.size(), 2 * backends.size());
    constexpr auto k_host = static_cast<uint32_t>(ANIRA_DOMAIN_HOST);
    constexpr auto k_no_engine = static_cast<uint32_t>(ANIRA_ENGINE_NONE);
    constexpr auto k_no_provider = static_cast<uint32_t>(ANIRA_PROVIDER_NONE);
    for (size_t i = 0; i < backends.size(); ++i) {
        SCOPED_TRACE(i);
        const anira_edge_info& input = edges[2 * i];
        const anira_edge_info& output = edges[2 * i + 1];
        // The ends: the host domain on one side, the backend (the backend row's own pointers)
        // on the other, whose domain field reads ANIRA_DOMAIN_HOST.
        EXPECT_EQ(input.from_domain, k_host);
        EXPECT_EQ(input.from_engine, k_no_engine);
        EXPECT_EQ(input.from_provider, k_no_provider);
        EXPECT_EQ(input.from_engine_id, nullptr);
        EXPECT_EQ(input.from_provider_id, nullptr);
        EXPECT_EQ(input.to_domain, k_host);
        EXPECT_EQ(input.to_engine, backends[i].engine);
        EXPECT_EQ(input.to_provider, backends[i].provider);
        EXPECT_EQ(input.to_engine_id, nullptr) << "a built-in engine has no id";
        EXPECT_EQ(input.to_provider_id, backends[i].provider_id) << "the row's own pointer";
        EXPECT_EQ(output.from_domain, k_host);
        EXPECT_EQ(output.from_engine, backends[i].engine);
        EXPECT_EQ(output.from_provider, backends[i].provider);
        EXPECT_EQ(output.from_engine_id, nullptr);
        EXPECT_EQ(output.from_provider_id, backends[i].provider_id);
        EXPECT_EQ(output.to_domain, k_host);
        EXPECT_EQ(output.to_engine, k_no_engine);
        EXPECT_EQ(output.to_provider, k_no_provider);
        EXPECT_EQ(output.to_engine_id, nullptr);
        EXPECT_EQ(output.to_provider_id, nullptr);
        // The facts: the provider's edge, the same class and mover both ways.
        const bool cpu = backends[i].provider_id == nullptr &&
                         (backends[i].provider == static_cast<uint32_t>(ANIRA_PROVIDER_CPU) ||
                          backends[i].provider == static_cast<uint32_t>(ANIRA_PROVIDER_XNNPACK));
        EXPECT_EQ(input.struct_size, sizeof(anira_edge_info));
        EXPECT_EQ(input.available, 1U);
        EXPECT_NE(input.reason, nullptr);
        const bool unified = input.memory_kind == ANIRA_MEMORY_UNIFIED;
        EXPECT_TRUE(!cpu || unified) << "a CPU provider computes in host memory";
        const anira_edge_class device_class = unified ? ANIRA_EDGE_UNIFIED_TRANSFER
                                              : input.memory_kind == ANIRA_MEMORY_DEDICATED
                                                  ? ANIRA_EDGE_DEDICATED_TRANSFER
                                                  : ANIRA_EDGE_UNKNOWN;
        EXPECT_EQ(input.edge_class,
                  static_cast<uint32_t>(cpu ? ANIRA_EDGE_ZERO_COPY : device_class));
        EXPECT_EQ(input.moved_by,
                  static_cast<uint32_t>(cpu ? ANIRA_MOVER_NONE : ANIRA_MOVER_ENGINE));
        EXPECT_EQ(input.rung, static_cast<uint32_t>(cpu ? ANIRA_RUNG_STATIC : ANIRA_RUNG_IDENTITY));
        EXPECT_EQ(output.struct_size, input.struct_size);
        EXPECT_EQ(output.available, input.available);
        EXPECT_EQ(output.edge_class, input.edge_class);
        EXPECT_EQ(output.moved_by, input.moved_by);
        EXPECT_EQ(output.memory_kind, input.memory_kind);
        EXPECT_EQ(output.rung, input.rung);
        ASSERT_NE(output.reason, nullptr);
        if (cpu || input.memory_kind == ANIRA_MEMORY_UNKNOWN) {
            EXPECT_EQ(output.reason, input.reason) << "one reason for both rows";
        } else {
            EXPECT_STRNE(output.reason, input.reason)
                << "a device's input row names the upload, its output row the readback";
        }
    }

    // The lookup by both ends, in either direction: each listed row whole, a custom provider by
    // its name (not its pointer); two domain ends, two backend ends, another domain, and a
    // custom engine, a custom provider the rows lack and a provider no built-in engine serves in
    // either direction are unreachable, the record untouched.
    const auto lookup = [&](anira_edge_info query) {
        const anira_status status = anira_capabilities_edge(caps, &query);
        return std::pair<anira_status, anira_edge_info>{status, query};
    };
    for (size_t i = 0; i < backends.size(); ++i) {
        SCOPED_TRACE(i);
        const auto [input_status, input] = lookup(anira_test::host_to(backends[i]));
        ASSERT_EQ(input_status, ANIRA_OK);
        expect_same_row(input, edges[2 * i]);
        const auto [output_status, output] = lookup(anira_test::to_host(backends[i]));
        ASSERT_EQ(output_status, ANIRA_OK);
        expect_same_row(output, edges[2 * i + 1]);
        if (backends[i].provider_id == nullptr) { continue; }
        const std::string name = backends[i].provider_id;
        anira_backend_id by_name = backends[i];
        by_name.provider_id = name.c_str();
        const auto [named_status, named] = lookup(anira_test::to_host(by_name));
        ASSERT_EQ(named_status, ANIRA_OK) << name;
        EXPECT_EQ(named.from_provider_id, backends[i].provider_id) << "the context's string";
    }
    if (!expected.empty()) {
        anira_backend_id cpu = ANIRA_BACKEND_ID_INIT;
        cpu.engine = static_cast<uint32_t>(expected[0]);
        cpu.provider = static_cast<uint32_t>(ANIRA_PROVIDER_CPU);
        anira_edge_info query = anira_test::host_to(cpu);
        query.from_domain = static_cast<uint32_t>(ANIRA_DOMAIN_CUDA);
        const auto [cuda_status, cuda_row] = lookup(query);
        EXPECT_EQ(cuda_status, ANIRA_ERROR_EDGE_UNREACHABLE) << "another domain";
        EXPECT_EQ(cuda_row.available, 0U) << "untouched";
        EXPECT_EQ(cuda_row.edge_class, static_cast<uint32_t>(ANIRA_EDGE_UNKNOWN)) << "untouched";
        query = anira_test::to_host(cpu);
        query.to_domain = static_cast<uint32_t>(ANIRA_DOMAIN_CUDA);
        EXPECT_EQ(lookup(query).first, ANIRA_ERROR_EDGE_UNREACHABLE) << "another domain";
        EXPECT_EQ(lookup(ANIRA_EDGE_INFO_INIT).first, ANIRA_ERROR_EDGE_UNREACHABLE)
            << "Host -> Host: two domain ends";
        query = anira_test::host_to(cpu);
        query.from_engine = cpu.engine;
        query.from_provider = cpu.provider;
        EXPECT_EQ(lookup(query).first, ANIRA_ERROR_EDGE_UNREACHABLE) << "two backend ends";
        anira_backend_id custom = cpu;
        custom.engine = static_cast<uint32_t>(ANIRA_ENGINE_CUSTOM);
        custom.engine_id = "com.example.custom";
        anira_backend_id nobody = cpu;
        nobody.provider = static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM);
        nobody.provider_id = "com.example.nobody";
        anira_backend_id vulkan = cpu;
        vulkan.provider = static_cast<uint32_t>(ANIRA_PROVIDER_VULKAN);
        for (const anira_backend_id& unlisted : {custom, nobody, vulkan}) {
            EXPECT_EQ(lookup(anira_test::host_to(unlisted)).first, ANIRA_ERROR_EDGE_UNREACHABLE);
            EXPECT_EQ(lookup(anira_test::to_host(unlisted)).first, ANIRA_ERROR_EDGE_UNREACHABLE);
        }
    }
    anira_edge_info row = ANIRA_EDGE_INFO_INIT;
    EXPECT_EQ(anira_capabilities_edge(caps, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_capabilities_edge(nullptr, &row), ANIRA_ERROR_INVALID_ARGUMENT);
    if (!backends.empty()) {
        // The baseline record ends with to_provider_id: a shorter one is refused; a newer
        // header's tail beyond the library's record is left as the caller set it.
        row = anira_test::host_to(backends[0]);
        row.struct_size = static_cast<uint32_t>(offsetof(anira_edge_info, to_provider_id));
        EXPECT_EQ(anira_capabilities_edge(caps, &row), ANIRA_ERROR_INVALID_ARGUMENT)
            << "below the baseline";
        row.struct_size = 8;
        EXPECT_EQ(anira_capabilities_edge(caps, &row), ANIRA_ERROR_INVALID_ARGUMENT);
        struct Newer {
            anira_edge_info m_edge;
            uint32_t m_tail;
        };
        Newer newer{.m_edge = anira_test::host_to(backends[0]), .m_tail = 0xABCDU};
        newer.m_edge.struct_size = sizeof(Newer);
        EXPECT_EQ(anira_capabilities_edge(caps, &newer.m_edge), ANIRA_OK);
        EXPECT_EQ(newer.m_tail, 0xABCDU) << "beyond the library's record";
        EXPECT_EQ(newer.m_edge.struct_size, sizeof(anira_edge_info))
            << "the library's record size, as the enumerators write a row";
    }
    EXPECT_EQ(anira_capabilities_backends(nullptr, sizeof(anira_backend_id), &count, nullptr),
              ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_EQ(anira_capabilities_domains(caps, nullptr, nullptr), ANIRA_ERROR_INVALID_ARGUMENT);

    // A probe asks the runtimes again and answers the same rows.
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira_context_probe(context, &err), ANIRA_OK) << err.message;
    EXPECT_EQ(anira_context_probe(nullptr, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    count = 0;
    EXPECT_EQ(anira_capabilities_backends(caps, sizeof(anira_backend_id), &count, nullptr),
              ANIRA_OK);
    ASSERT_EQ(count, backends.size());
    std::vector<anira_backend_id> again(count);
    EXPECT_EQ(anira_capabilities_backends(caps, sizeof(anira_backend_id), &count, again.data()),
              ANIRA_OK);
    for (size_t i = 0; i < again.size(); ++i) {
        EXPECT_EQ(again[i].engine, backends[i].engine);
        EXPECT_EQ(again[i].provider, backends[i].provider);
        EXPECT_EQ(again[i].provider_id == nullptr, backends[i].provider_id == nullptr);
        if (again[i].provider_id != nullptr && backends[i].provider_id != nullptr) {
            EXPECT_STREQ(again[i].provider_id, backends[i].provider_id);
        }
    }
    count = 0;
    EXPECT_EQ(anira_capabilities_edges(caps, sizeof(anira_edge_info), &count, nullptr), ANIRA_OK);
    EXPECT_EQ(count, 2 * backends.size());
    anira_context_destroy(context);
}

TEST(AbiContext, ByteImageBytesIsTheDenseEncoding) {
    const Config config;
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(anira_context_byte_image_bytes(context, 10, ANIRA_DTYPE_F32), 40U);
    EXPECT_EQ(anira_context_byte_image_bytes(context, 10, ANIRA_DTYPE_F64), 80U);
    EXPECT_EQ(anira_context_byte_image_bytes(context, 10, ANIRA_DTYPE_F16), 20U);
    EXPECT_EQ(anira_context_byte_image_bytes(context, 10, ANIRA_DTYPE_BOOL8), 10U);
    EXPECT_EQ(
        anira_context_byte_image_bytes(context, 10, ANIRA_MAKE_DTYPE(ANIRA_DTYPE_FLOAT, 32, 4)),
        160U);
    EXPECT_EQ(
        anira_context_byte_image_bytes(context, 10, ANIRA_MAKE_DTYPE(ANIRA_DTYPE_OPAQUE, 0, 1)),
        0U);
    EXPECT_EQ(anira_context_byte_image_bytes(nullptr, 10, ANIRA_DTYPE_F32), 0U);
    anira_context_destroy(context);
}

// ---- the clock -----------------------------------------------------------------------------

TEST(AbiContext, TheClockIsSteady) {
    const uint64_t first = anira_now_ns();
    const double first_ms = anira_now_ms();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    const uint64_t second = anira_now_ns();
    const double second_ms = anira_now_ms();
    EXPECT_GT(second, first);
    EXPECT_GE(second - first, 2'000'000U);
    EXPECT_GT(second_ms, first_ms);
    EXPECT_NEAR(second_ms - first_ms, static_cast<double>(second - first) / 1.0e6, 1.0);
}

// ---- the shutdown family -------------------------------------------------------------------

TEST(AbiContext, ShutdownIsRefusedWhileAContextOrASessionLives) {
    const Config config;
    anira_context* context = create(config);
    ASSERT_NE(context, nullptr);
    EXPECT_EQ(anira_shutdown(), ANIRA_ERROR_INVALID_STATE);
    EXPECT_NE(anira_has_core(), 0U);
    EXPECT_EQ(anira_release_core_if_idle(), 0U) << "a live context uses the core";
    anira_context_destroy(context);
    {
        const Instance instance{1, ANIRA_WAIT_BLOCKING, ANIRA_LOG_ERROR};
        EXPECT_EQ(anira_shutdown(), ANIRA_ERROR_INVALID_STATE);
        EXPECT_GE(anira_num_realtime_threads(), 1U);
    }
    EXPECT_EQ(anira_shutdown(), ANIRA_OK);
    EXPECT_EQ(anira_shutdown(), ANIRA_OK) << "idempotent";
    EXPECT_EQ(anira_num_realtime_threads(), 0U);
    if (anira_has_core() != 0U) { EXPECT_NE(anira_release_core_if_idle(), 0U); }
    EXPECT_EQ(anira_shutdown(), ANIRA_OK) << "without a core";
}
