#include <anira/abi/config.h>
#include <anira/abi/context.h>
#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "capi/ext_registry.h"
#include "capi/handles.h"

using anira::capi::EntryPayload;
using anira::capi::ExtBag;
using anira::capi::ExtSlot;

namespace {

anira_ext_entry make_entry(const char* name) {
    anira_ext_entry entry = ANIRA_EXT_ENTRY_INIT;
    entry.name = name;
    return entry;
}

}  // namespace

TEST(AbiExtRegistry, RegistryRowsAndKinds) {
    const std::vector<anira::capi::ExtRow>& rows = anira::capi::ext_rows();
    ASSERT_EQ(rows.size(), 4u);
    EXPECT_STREQ(rows[0].m_kind, "entry");
    EXPECT_EQ(rows[0].m_version, 1u);
    EXPECT_EQ(rows[0].m_struct_size, sizeof(anira_ext_entry));
    EXPECT_NE(rows[0].m_from_json, nullptr) << "entry has a JSON form";
    EXPECT_STREQ(rows[1].m_kind, "provider_options");
    EXPECT_EQ(rows[1].m_version, 1u);
    EXPECT_EQ(rows[1].m_struct_size, sizeof(anira_ext_provider_options));
    EXPECT_NE(rows[1].m_from_json, nullptr) << "provider_options has a JSON form";
    EXPECT_STREQ(rows[2].m_kind, "job_variant");
    EXPECT_EQ(rows[2].m_version, 1u);
    EXPECT_EQ(rows[2].m_struct_size, sizeof(anira_ext_job_variant));
    EXPECT_NE(rows[2].m_from_json, nullptr) << "job_variant has a JSON form";
    EXPECT_STREQ(rows[3].m_kind, "job_backend");
    EXPECT_EQ(rows[3].m_version, 1u);
    EXPECT_EQ(rows[3].m_struct_size, sizeof(anira_ext_job_backend));
    EXPECT_NE(rows[3].m_from_json, nullptr) << "job_backend has a JSON form";
    ASSERT_EQ(anira::capi::ext_kinds().size(), 4u);
    EXPECT_STREQ(anira::capi::ext_kinds()[0], "entry");
    EXPECT_STREQ(anira::capi::ext_kinds()[1], "provider_options");
    EXPECT_STREQ(anira::capi::ext_kinds()[2], "job_variant");
    EXPECT_STREQ(anira::capi::ext_kinds()[3], "job_backend");
}

// The two kinds a job's options carry for the submit itself (D13): a C record is read within its
// struct_size (a record that ends before its field, or a backend against the pair rule, is
// refused at the set call naming the kind) and becomes a payload whose header points into
// itself; the JSON twin spells a variant's index, and a backend as the two keys a model entry
// spells it, each one optional (left out: any).
TEST(AbiExtRegistry, JobVariantAndJobBackendRoundTripInCAndJson) {
    anira_error err = ANIRA_ERROR_INIT;
    ExtBag bag;
    anira_ext_job_variant variant = ANIRA_EXT_JOB_VARIANT_INIT;
    variant.variant = 3;
    ASSERT_EQ(bag.set(&variant.header, &err), ANIRA_OK) << err.message;
    const auto* chosen = bag.payload<anira::capi::JobVariantPayload>("job_variant");
    ASSERT_NE(chosen, nullptr);
    EXPECT_EQ(chosen->m_hdr.variant, 3u);
    EXPECT_EQ(bag.find("job_variant")->to_json(), R"({"variant":3})");

    std::string engine_id = "org.example.engine";  // the caller's strings may die after the call
    anira_ext_job_backend backend = ANIRA_EXT_JOB_BACKEND_INIT;
    backend.backend.engine = ANIRA_ENGINE_CUSTOM;
    backend.backend.engine_id = engine_id.c_str();
    backend.backend.provider = ANIRA_PROVIDER_CUSTOM;
    backend.backend.provider_id = "com.example.npu";
    ASSERT_EQ(bag.set(&backend.header, &err), ANIRA_OK) << err.message;
    engine_id = "gone";
    const auto* on = bag.payload<anira::capi::JobBackendPayload>("job_backend");
    ASSERT_NE(on, nullptr);
    EXPECT_STREQ(on->m_hdr.backend.engine_id, "org.example.engine");
    EXPECT_STREQ(on->m_hdr.backend.provider_id, "com.example.npu");
    EXPECT_EQ(bag.find("job_backend")->to_json(),
              R"({"engine":"org.example.engine","provider":"com.example.npu"})");
    const ExtBag copy = bag;  // NOLINT(performance-unnecessary-copy-initialization) the copy is the
                              // test
    const auto* copied = copy.payload<anira::capi::JobBackendPayload>("job_backend");
    ASSERT_NE(copied, nullptr);
    EXPECT_NE(copied->m_hdr.backend.engine_id, on->m_hdr.backend.engine_id);
    EXPECT_STREQ(copied->m_hdr.backend.engine_id, "org.example.engine");

    // The refusals of a C record, at the set call.
    anira_ext_job_variant short_variant = ANIRA_EXT_JOB_VARIANT_INIT;
    short_variant.header.struct_size = sizeof(anira_ext_header);
    EXPECT_EQ(bag.set(&short_variant.header, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "job_variant"), nullptr) << err.message;
    anira_ext_job_backend unpaired = ANIRA_EXT_JOB_BACKEND_INIT;
    unpaired.backend.engine = ANIRA_ENGINE_CUSTOM;  // without its id
    EXPECT_EQ(bag.set(&unpaired.header, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "pair rule"), nullptr) << err.message;

    // The JSON twin: a backend's keys each optional, "cpu" a provider like any other.
    ExtBag parsed;
    ASSERT_EQ(parsed.set_json("job_variant", R"({"version": 1, "variant": 1})", &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(parsed.payload<anira::capi::JobVariantPayload>("job_variant")->m_hdr.variant, 1u);
    ASSERT_EQ(
        parsed.set_json("job_backend", R"({"engine": "onnxruntime", "provider": "cpu"})", &err),
        ANIRA_OK)
        << err.message;
    const auto* cpu = parsed.payload<anira::capi::JobBackendPayload>("job_backend");
    ASSERT_NE(cpu, nullptr);
    EXPECT_EQ(cpu->m_hdr.backend.engine, static_cast<uint32_t>(ANIRA_ENGINE_ONNXRUNTIME));
    EXPECT_EQ(cpu->m_hdr.backend.provider, static_cast<uint32_t>(ANIRA_PROVIDER_CPU));
    EXPECT_EQ(cpu->m_hdr.backend.engine_id, nullptr);
    EXPECT_EQ(cpu->m_hdr.backend.provider_id, nullptr);
    ASSERT_EQ(parsed.set_json("job_backend", R"({"provider": "com.example.npu"})", &err), ANIRA_OK)
        << err.message;
    const auto* npu = parsed.payload<anira::capi::JobBackendPayload>("job_backend");
    ASSERT_NE(npu, nullptr);
    EXPECT_EQ(npu->m_hdr.backend.engine, static_cast<uint32_t>(ANIRA_ENGINE_NONE));
    EXPECT_EQ(npu->m_hdr.backend.provider, static_cast<uint32_t>(ANIRA_PROVIDER_CUSTOM));
    EXPECT_STREQ(npu->m_hdr.backend.provider_id, "com.example.npu");
    EXPECT_EQ(parsed.find("job_backend")->to_json(), R"({"provider":"com.example.npu"})");
    // The refusals name the key.
    EXPECT_EQ(parsed.set_json("job_variant", R"({"variant": -1})", &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "job_variant.variant"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("job_variant", R"({"variant": 4294967295})", &err), ANIRA_ERROR_JSON)
        << "ANIRA_VARIANT_ANY is no variant's index";
    EXPECT_EQ(parsed.set_json("job_variant", R"({"variant": 1, "plan": 2})", &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "job_variant.plan"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("job_backend", R"({"engine": "nobody"})", &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "job_backend.engine"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("job_backend", R"({"provider": "none"})", &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "job_backend.provider"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("job_variant", R"({"version": 2, "variant": 1})", &err),
              ANIRA_ERROR_EXTENSION_VERSION);
}

// The "provider_options" kind: a C record of sets (each read within its struct_size at the
// array's stride, the strings and arrays copied) becomes a payload whose C view points into itself
// and survives a copy of the bag; the JSON twin spells a set's backend as its two keys, "engine"
// and "provider", as a model entry does, and the options as an object of strings; find answers by
// the two-axis id.
TEST(AbiExtRegistry, ProviderOptionsRoundTripInCAndJson) {
    std::string device = "0";  // the caller's strings may die after the call
    const std::array<const char*, 2> keys{"device_id", "arena_extend_strategy"};
    const std::array<const char*, 2> values{device.c_str(), "kNextPowerOfTwo"};
    std::array<anira_provider_option_set, 3> sets{ANIRA_PROVIDER_OPTION_SET_INIT,
                                                  ANIRA_PROVIDER_OPTION_SET_INIT,
                                                  ANIRA_PROVIDER_OPTION_SET_INIT};
    sets[0].engine = ANIRA_ENGINE_ONNXRUNTIME;
    sets[0].provider = ANIRA_PROVIDER_CUDA;
    sets[0].keys = keys.data();
    sets[0].values = values.data();
    sets[0].num_options = 2;
    sets[1].engine = ANIRA_ENGINE_ONNXRUNTIME;
    sets[1].provider = ANIRA_PROVIDER_CUSTOM;
    sets[1].provider_id = "QNNExecutionProvider";
    sets[1].keys = keys.data();
    sets[1].values = values.data();
    sets[1].num_options = 1;
    sets[2].engine = ANIRA_ENGINE_CUSTOM;
    sets[2].engine_id = "org.example.engine";
    sets[2].provider = ANIRA_PROVIDER_CUSTOM;
    sets[2].provider_id = "fast";
    sets[2].num_options = 0;  // no options (a count without arrays is refused, below)
    anira_ext_provider_options record = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
    record.sets = sets.data();
    record.num_sets = 3;
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(bag.set(&record.header, &err), ANIRA_OK) << err.message;
    device = "9";
    const auto* payload = bag.payload<anira::capi::ProviderOptionsPayload>("provider_options");
    ASSERT_NE(payload, nullptr);
    ASSERT_EQ(payload->m_sets.size(), 3u);
    EXPECT_EQ(payload->m_sets[0].m_engine, ANIRA_ENGINE_ONNXRUNTIME);
    EXPECT_EQ(payload->m_sets[0].m_provider, ANIRA_PROVIDER_CUDA);
    EXPECT_EQ(payload->m_sets[0].m_options,
              (std::vector<std::pair<std::string, std::string>>{
                  {"arena_extend_strategy", "kNextPowerOfTwo"},
                  {"device_id", "0"}}));
    EXPECT_EQ(payload->m_sets[1].m_provider_id, "QNNExecutionProvider");
    EXPECT_EQ(payload->m_sets[1].m_options.size(), 1u);
    EXPECT_EQ(payload->m_sets[2].m_engine_id, "org.example.engine");
    EXPECT_EQ(payload->m_sets[2].m_provider_id, "fast");
    EXPECT_TRUE(payload->m_sets[2].m_options.empty());
    // The C view points into the payload.
    ASSERT_EQ(payload->m_hdr.num_sets, 3u);
    EXPECT_NE(payload->m_hdr.sets, sets.data());
    EXPECT_STREQ(payload->m_hdr.sets[0].keys[0], "arena_extend_strategy");
    EXPECT_STREQ(payload->m_hdr.sets[0].values[0], "kNextPowerOfTwo");
    EXPECT_STREQ(payload->m_hdr.sets[1].provider_id, "QNNExecutionProvider");
    EXPECT_EQ(payload->m_hdr.sets[2].keys, nullptr);
    // find: by value for a built-in engine and a provider of the enum, by name else.
    EXPECT_EQ(payload->find(ANIRA_ENGINE_ONNXRUNTIME, "", ANIRA_PROVIDER_CUDA, ""),
              &payload->m_sets[0]);
    EXPECT_EQ(
        payload->find(ANIRA_ENGINE_ONNXRUNTIME, "", ANIRA_PROVIDER_CUSTOM, "QNNExecutionProvider"),
        &payload->m_sets[1]);
    EXPECT_EQ(
        payload->find(ANIRA_ENGINE_CUSTOM, "org.example.engine", ANIRA_PROVIDER_CUSTOM, "fast"),
        &payload->m_sets[2]);
    EXPECT_EQ(payload->find(ANIRA_ENGINE_ONNXRUNTIME, "", ANIRA_PROVIDER_CPU, ""), nullptr);
    EXPECT_EQ(payload->find(ANIRA_ENGINE_LIBTORCH, "", ANIRA_PROVIDER_CUDA, ""), nullptr);
    // A copy of the bag re-clones through the payload's own C view.
    const ExtBag copy = bag;  // NOLINT(performance-unnecessary-copy-initialization) the copy is the
                              // test
    const auto* copied = copy.payload<anira::capi::ProviderOptionsPayload>("provider_options");
    ASSERT_NE(copied, nullptr);
    EXPECT_NE(copied, payload);
    ASSERT_EQ(copied->m_sets.size(), 3u);
    EXPECT_EQ(copied->m_sets[0].m_options, payload->m_sets[0].m_options);
    EXPECT_STREQ(copied->m_hdr.sets[0].keys[1], "device_id");
    // The JSON twin, both ways.
    EXPECT_EQ(
        bag.find("provider_options")->to_json(),
        R"({"sets":[{"engine":"onnxruntime","provider":"cuda","options":{"arena_extend_strategy":"kNextPowerOfTwo","device_id":"0"}},)"
        R"({"engine":"onnxruntime","provider":"QNNExecutionProvider","options":{"device_id":"0"}},)"
        R"({"engine":"org.example.engine","provider":"fast","options":{}}]})");
    ExtBag parsed;
    ASSERT_EQ(
        parsed.set_json(
            "provider_options",
            R"({"sets": [{"engine": "onnxruntime", "provider": "coreml", "options": {"MLComputeUnits": "ALL"}},
                                           {"engine": "executorch", "provider": "xnnpack"}]})",
            &err),
        ANIRA_OK)
        << err.message;
    const auto* from_json = parsed.payload<anira::capi::ProviderOptionsPayload>("provider_options");
    ASSERT_NE(from_json, nullptr);
    ASSERT_EQ(from_json->m_sets.size(), 2u);
    EXPECT_EQ(from_json->m_sets[0].m_provider, ANIRA_PROVIDER_COREML);
    EXPECT_EQ(from_json->m_sets[0].m_options,
              (std::vector<std::pair<std::string, std::string>>{{"MLComputeUnits", "ALL"}}));
    EXPECT_EQ(from_json->m_sets[1].m_engine, ANIRA_ENGINE_EXECUTORCH);
    EXPECT_EQ(from_json->m_sets[1].m_provider, ANIRA_PROVIDER_XNNPACK);
    EXPECT_TRUE(from_json->m_sets[1].m_options.empty());
    // The refusals name the path.
    EXPECT_EQ(parsed.set_json("provider_options", R"({"sets": 1})", &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "provider_options.sets"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("provider_options",
                              R"({"sets": [{"engine": "nobody", "provider": "cuda"}]})",
                              &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "sets[0].engine"), nullptr) << err.message;
    // The pair is two keys: a suffix on the engine word is refused naming the key.
    EXPECT_EQ(parsed.set_json("provider_options",
                              R"({"sets": [{"engine": "onnxruntime:cuda", "provider": "cuda"}]})",
                              &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "sets[0].engine"), nullptr) << err.message;
    // A set names its provider, never "cpu" (the CPU path takes no options) and never a
    // reserved word ("default", "none").
    EXPECT_EQ(parsed.set_json("provider_options", R"({"sets": [{"engine": "onnxruntime"}]})", &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "sets[0].provider"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("provider_options",
                              R"({"sets": [{"engine": "onnxruntime", "provider": "cpu"}]})",
                              &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "takes no options"), nullptr) << err.message;
    EXPECT_EQ(parsed.set_json("provider_options",
                              R"({"sets": [{"engine": "onnxruntime", "provider": "default"}]})",
                              &err),
              ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "'default' is no provider's name"), nullptr) << err.message;
    EXPECT_EQ(
        parsed.set_json(
            "provider_options",
            R"({"sets": [{"engine": "onnxruntime", "provider": "cuda", "options": {"device_id": 0}}]})",
            &err),
        ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "sets[0].options.device_id"), nullptr) << err.message;
}

// The sets are read at the caller's stride, the first record's struct_size: a caller whose
// record is wider than the library's (a later header, here a padded layout) is read at its own
// stride, min(struct_size, the library's size) bytes per record. A malformed record is refused
// at the set call, naming the set: a foreign stride, no provider, a provider of the enum beside
// a provider_id, an empty provider_id, a count of options without both arrays, a NULL entry,
// an engine or provider value the header does not name, a struct_size below the head.
TEST(AbiExtRegistry, ProviderOptionSetsAreReadAtTheCallersStrideAndCheckedAtSet) {
    constexpr size_t k_stride = sizeof(anira_provider_option_set) + 16;
    std::array<unsigned char, 2 * k_stride> bytes{};
    const std::array<const char*, 1> keys{"device_id"};
    const std::array<const char*, 1> values{"0"};
    anira_provider_option_set first = ANIRA_PROVIDER_OPTION_SET_INIT;
    first.struct_size = static_cast<uint32_t>(k_stride);
    first.engine = ANIRA_ENGINE_ONNXRUNTIME;
    first.provider = ANIRA_PROVIDER_CUDA;
    first.keys = keys.data();
    first.values = values.data();
    first.num_options = 1;
    anira_provider_option_set second = ANIRA_PROVIDER_OPTION_SET_INIT;
    second.struct_size = static_cast<uint32_t>(k_stride);
    second.engine = ANIRA_ENGINE_CUSTOM;
    second.engine_id = "org.example.engine";
    second.provider = ANIRA_PROVIDER_CUSTOM;
    second.provider_id = "fast";
    std::memcpy(bytes.data(), &first, sizeof(first));
    std::memcpy(bytes.data() + k_stride, &second, sizeof(second));
    anira_ext_provider_options record = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) the caller's array at its stride
    record.sets = reinterpret_cast<const anira_provider_option_set*>(bytes.data());
    record.num_sets = 2;
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(bag.set(&record.header, &err), ANIRA_OK) << err.message;
    const auto* payload = bag.payload<anira::capi::ProviderOptionsPayload>("provider_options");
    ASSERT_NE(payload, nullptr);
    ASSERT_EQ(payload->m_sets.size(), 2u);
    EXPECT_EQ(payload->m_sets[0].m_provider, ANIRA_PROVIDER_CUDA);
    EXPECT_EQ(payload->m_sets[0].m_options,
              (std::vector<std::pair<std::string, std::string>>{{"device_id", "0"}}));
    EXPECT_EQ(payload->m_sets[1].m_engine_id, "org.example.engine");
    EXPECT_EQ(payload->m_sets[1].m_provider_id, "fast");

    // The refusals, each naming its set; a refused record leaves the bag as it was.
    const auto refused = [&](const anira_provider_option_set& bad, const char* fragment) {
        std::array<anira_provider_option_set, 2> sets{first, bad};
        sets[0].struct_size = sizeof(anira_provider_option_set);
        anira_ext_provider_options two = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
        two.sets = sets.data();
        two.num_sets = 2;
        anira_error local = ANIRA_ERROR_INIT;
        EXPECT_EQ(bag.set(&two.header, &local), ANIRA_ERROR_INVALID_ARGUMENT) << fragment;
        EXPECT_NE(std::strstr(local.message, "sets[1]"), nullptr) << local.message;
        EXPECT_NE(std::strstr(local.message, fragment), nullptr) << local.message;
    };
    anira_provider_option_set bad = ANIRA_PROVIDER_OPTION_SET_INIT;
    bad.engine = ANIRA_ENGINE_ONNXRUNTIME;
    bad.provider = ANIRA_PROVIDER_CUDA;
    bad.struct_size = sizeof(anira_provider_option_set) + 8;
    refused(bad, "one stride");
    bad.struct_size = sizeof(anira_provider_option_set);
    bad.provider = ANIRA_PROVIDER_NONE;
    refused(bad, "names no provider");
    bad.provider = ANIRA_PROVIDER_CPU;
    refused(bad, "takes no options");
    bad.provider = ANIRA_PROVIDER_CUDA;
    bad.provider_id = "cuda";
    refused(bad, "the provider_id is set if and only if");
    bad.provider = ANIRA_PROVIDER_CUSTOM;
    bad.provider_id = "";
    refused(bad, "never empty");
    bad.provider_id = nullptr;
    bad.provider = ANIRA_PROVIDER_CUDA;
    bad.num_options = 2;
    refused(bad, "without both arrays");
    const std::array<const char*, 2> holed{"a", nullptr};
    bad.keys = holed.data();
    bad.values = holed.data();
    refused(bad, "is NULL");
    bad.num_options = 0;
    bad.keys = nullptr;
    bad.values = nullptr;
    bad.engine = 99;
    refused(bad, "neither a built-in engine nor ANIRA_ENGINE_CUSTOM");
    bad.engine = ANIRA_ENGINE_NONE;
    refused(bad, "neither a built-in engine nor ANIRA_ENGINE_CUSTOM");
    bad.engine = ANIRA_ENGINE_CUSTOM;
    refused(bad, "the engine_id is set if and only if");
    bad.engine = ANIRA_ENGINE_ONNXRUNTIME;
    bad.provider = 99;
    refused(bad, "not a provider");
    bad.provider = ANIRA_PROVIDER_CUDA;
    bad.engine_id = "org.example.engine";
    refused(bad, "the engine_id is set if and only if");
    bad.engine_id = nullptr;
    bad.provider_id = "fast";
    refused(bad, "the provider_id is set if and only if");
    bad.provider = ANIRA_PROVIDER_CUSTOM;
    bad.provider_id = nullptr;
    refused(bad, "the provider_id is set if and only if");
    bad.provider = ANIRA_PROVIDER_CUDA;
    bad.struct_size = 4;
    // A short first record is the stride's fault, named as sets[0].
    std::array<anira_provider_option_set, 1> one{bad};
    anira_ext_provider_options short_record = ANIRA_EXT_PROVIDER_OPTIONS_INIT;
    short_record.sets = one.data();
    short_record.num_sets = 1;
    EXPECT_EQ(bag.set(&short_record.header, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "sets[0].struct_size"), nullptr) << err.message;
    EXPECT_EQ(bag.payload<anira::capi::ProviderOptionsPayload>("provider_options")->m_sets.size(),
              2u)
        << "a refused record leaves the bag as it was";
}

TEST(AbiExtRegistry, SetDeepCopiesAKnownKind) {
    std::string name = "encode";
    const anira_ext_entry entry = make_entry(name.c_str());
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(bag.set(&entry.header, &err), ANIRA_OK) << err.message;
    name = "changed";  // the caller's strings may die or change after the call
    const ExtSlot* slot = bag.find("entry");
    ASSERT_NE(slot, nullptr);
    EXPECT_TRUE(slot->known());
    const auto* payload = bag.payload<EntryPayload>("entry");
    ASSERT_NE(payload, nullptr);
    EXPECT_EQ(payload->m_name, "encode");
    EXPECT_STREQ(payload->m_hdr.name, "encode") << "the header points into the payload";
    EXPECT_STREQ(payload->m_hdr.header.kind, "entry");
    EXPECT_EQ(slot->to_json(), R"({"name":"encode"})");
    // A second set of the same kind replaces the first.
    const anira_ext_entry other = make_entry("decode");
    ASSERT_EQ(bag.set(&other.header, &err), ANIRA_OK);
    EXPECT_EQ(bag.slots().size(), 1u);
    EXPECT_EQ(bag.payload<EntryPayload>("entry")->m_name, "decode");
}

TEST(AbiExtRegistry, CopyingABagDeepCopiesItsPayloads) {
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    const anira_ext_entry entry = make_entry("forward");
    ASSERT_EQ(bag.set(&entry.header, &err), ANIRA_OK);
    const ExtBag copy = bag;  // NOLINT(performance-unnecessary-copy-initialization): the copy is
                              // the test
    const auto* a = bag.payload<EntryPayload>("entry");
    const auto* b = copy.payload<EntryPayload>("entry");
    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    EXPECT_NE(a, b);
    EXPECT_EQ(b->m_name, "forward");
    EXPECT_STREQ(b->m_hdr.name, "forward");
}

TEST(AbiExtRegistry, RejectionsAndUnknownKinds) {
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(bag.set(nullptr, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    const anira_ext_header short_header{.struct_size = 4, .version = 1, .kind = "entry"};
    EXPECT_EQ(bag.set(&short_header, &err), ANIRA_ERROR_INVALID_ARGUMENT);
    EXPECT_NE(std::strstr(err.message, "struct_size"), nullptr);
    anira_ext_entry v2 = make_entry("x");
    v2.header.version = 2;
    EXPECT_EQ(bag.set(&v2.header, &err), ANIRA_ERROR_EXTENSION_VERSION);
    EXPECT_NE(std::strstr(err.message, "version 2"), nullptr);
    EXPECT_TRUE(bag.empty()) << "nothing stored on rejection";
    // An unknown kind is stored, not rejected: prepare names it.
    const anira_ext_header unknown{.struct_size = sizeof(anira_ext_header),
                                   .version = 1,
                                   .kind = "quant"};
    EXPECT_EQ(bag.set(&unknown, &err), ANIRA_OK);
    const ExtSlot* slot = bag.find("quant");
    ASSERT_NE(slot, nullptr);
    EXPECT_FALSE(slot->known());
    EXPECT_EQ(slot->raw_header().size(), sizeof(anira_ext_header));
}

TEST(AbiExtRegistry, JsonTwinParsesKnownKindsAndKeepsUnknownText) {
    ExtBag bag;
    anira_error err = ANIRA_ERROR_INIT;
    ASSERT_EQ(bag.set_json("entry", R"({"name": "decode"})", &err), ANIRA_OK) << err.message;
    EXPECT_EQ(bag.payload<EntryPayload>("entry")->m_name, "decode");
    ASSERT_EQ(bag.set_json("entry", R"({"version": 1, "name": "encode"})", &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(bag.payload<EntryPayload>("entry")->m_name, "encode");
    EXPECT_EQ(bag.set_json("entry", R"({"version": 2, "name": "x"})", &err),
              ANIRA_ERROR_EXTENSION_VERSION);
    EXPECT_EQ(bag.set_json("entry", R"({"name": 3})", &err), ANIRA_ERROR_JSON);
    EXPECT_NE(std::strstr(err.message, "entry.name"), nullptr);
    EXPECT_EQ(bag.set_json("entry", "{not json", &err), ANIRA_ERROR_JSON);
    EXPECT_EQ(bag.set_json("entry", R"({"version": "one", "name": "x"})", &err), ANIRA_ERROR_JSON);
    EXPECT_EQ(bag.set_json("", R"({})", &err), ANIRA_ERROR_INVALID_ARGUMENT);
    ASSERT_EQ(bag.set_json("quant", R"({"scale": 0.5})", &err), ANIRA_OK);
    const ExtSlot* slot = bag.find("quant");
    ASSERT_NE(slot, nullptr);
    EXPECT_FALSE(slot->known());
    EXPECT_EQ(slot->to_json(), R"({"scale": 0.5})") << "the text is kept verbatim";
}

TEST(AbiExtRegistry, ConsumedOrFailWalkNamesTheOffender) {
    anira_model_config model;
    anira_error err = ANIRA_ERROR_INIT;
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err), ANIRA_OK)
        << "nothing set";

    anira_tensor_spec spec;
    spec.m_name = "audio_in";
    const anira_ext_header unknown{.struct_size = sizeof(anira_ext_header),
                                   .version = 1,
                                   .kind = "quant"};
    ASSERT_EQ(spec.m_ext.set(&unknown, &err), ANIRA_OK);
    model.m_inputs.push_back(spec);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err),
              ANIRA_ERROR_EXTENSION_UNKNOWN);
    EXPECT_STREQ(err.message, "extension 'quant' on tensor 'audio_in' is not known to this build");
    model.m_inputs.clear();

    // A known kind on a host no consumer reads it from.
    const anira_ext_entry entry = make_entry("forward");
    ASSERT_EQ(spec.m_ext.set(&entry.header, &err), ANIRA_OK);
    spec.m_ext = ExtBag();
    ASSERT_EQ(spec.m_ext.set(&entry.header, &err), ANIRA_OK);
    model.m_inputs.push_back(spec);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_STREQ(
        err.message,
        "extension 'entry' on tensor 'audio_in' is consumed by no engine or processor of this "
        "pipeline");
    model.m_inputs.clear();

    anira::capi::ModelEntry libtorch;
    libtorch.m_engine = ANIRA_ENGINE_LIBTORCH;
    libtorch.m_path = "model.pt";
    ASSERT_EQ(libtorch.m_ext.set(&entry.header, &err), ANIRA_OK);
    model.m_models.push_back(libtorch);
    const anira_backend_id only_onnx{.struct_size = sizeof(anira_backend_id),
                                     .engine = ANIRA_ENGINE_ONNXRUNTIME,
                                     .provider = ANIRA_PROVIDER_CPU,
                                     .engine_id = nullptr};
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, &only_onnx, 1, &err),
              ANIRA_OK)
        << "a LibTorch entry that is not a candidate is not walked";
    const anira_backend_id only_libtorch{.struct_size = sizeof(anira_backend_id),
                                         .engine = ANIRA_ENGINE_LIBTORCH,
                                         .provider = ANIRA_PROVIDER_CPU,
                                         .engine_id = nullptr};
#ifdef USE_LIBTORCH
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err), ANIRA_OK)
        << err.message;
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, &only_libtorch, 1, &err),
              ANIRA_OK)
        << err.message;
#else
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, &only_libtorch, 1, &err),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_STREQ(
        err.message,
        "extension 'entry' on model 0 is consumed by no engine or processor of this pipeline");
#endif

    // The same kind on an engine that has no adapter reading it fails by name.
    anira::capi::ModelEntry onnx;
    onnx.m_engine = ANIRA_ENGINE_ONNXRUNTIME;
    onnx.m_path = "model.onnx";
    ASSERT_EQ(onnx.m_ext.set(&entry.header, &err), ANIRA_OK);
    model.m_models.push_back(onnx);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, &only_onnx, 1, &err),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_STREQ(
        err.message,
        "extension 'entry' on model 1 is consumed by no engine or processor of this pipeline");

    // Context and contract hosts are walked when given.
    model.m_models.clear();
    anira_context_config context;
    ASSERT_EQ(context.m_ext.set(&unknown, &err), ANIRA_OK);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, &context, nullptr, nullptr, 0, &err),
              ANIRA_ERROR_EXTENSION_UNKNOWN);
    EXPECT_NE(std::strstr(err.message, "on context"), nullptr);
    anira_contract contract;
    ASSERT_EQ(contract.m_ext.set(&entry.header, &err), ANIRA_OK);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, &contract, nullptr, 0, &err),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_NE(std::strstr(err.message, "on contract"), nullptr);
}

// A pipeline's registered engine joins the walk as a consumer keyed by its id: its "model:"
// kinds read the entries of its own id alone (the rule of the build's adapters, keyed by the
// engine), its other kinds any host, and only while it is a candidate; the processor's consumer
// stays unfiltered. The plan rows name the engine by its id.
TEST(AbiExtRegistry, AnEngineConsumerKeyedByIdReadsItsOwnEntriesOnly) {
    anira_model_config model;
    anira_error err = ANIRA_ERROR_INIT;
    const anira_ext_entry entry = make_entry("forward");
    anira::capi::ModelEntry first;
    first.m_engine_id = "org.example.first";
    first.m_path = "first.bin";
    ASSERT_EQ(first.m_ext.set(&entry.header, &err), ANIRA_OK);
    anira::capi::ModelEntry second;
    second.m_engine_id = "org.example.second";
    second.m_path = "second.bin";
    ASSERT_EQ(second.m_ext.set(&entry.header, &err), ANIRA_OK);
    model.m_models.push_back(first);
    model.m_models.push_back(second);

    const anira::capi::ExtConsumer first_engine{.m_name = "org.example.first",
                                                .m_engine = ANIRA_ENGINE_CUSTOM,
                                                .m_engine_id = "org.example.first",
                                                .m_consumed = {"model:entry"}};
    const anira::capi::ExtConsumer second_engine{.m_name = "org.example.second",
                                                 .m_engine = ANIRA_ENGINE_CUSTOM,
                                                 .m_engine_id = "org.example.second",
                                                 .m_consumed = {"model:entry"}};
    // One engine: its own entry is consumed, the other engine's is not, named by its index.
    std::vector<anira::capi::ExtConsumer> pipeline{first_engine};
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err, &pipeline),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_STREQ(
        err.message,
        "extension 'entry' on model 1 is consumed by no engine or processor of this pipeline");
    // Both engines: every entry has its consumer.
    pipeline.push_back(second_engine);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err, &pipeline),
              ANIRA_OK)
        << err.message;
    // A plan's rows are keyed by its candidate: the second engine's plan sees its own entry
    // and its own consumer alone.
    const anira_backend_id only_second{.struct_size = sizeof(anira_backend_id),
                                       .engine = ANIRA_ENGINE_CUSTOM,
                                       .provider = ANIRA_PROVIDER_CPU,
                                       .engine_id = "org.example.second"};
    const std::vector<anira::capi::ExtPlanRow> rows =
        anira::capi::ext_consumed_rows(model, nullptr, &only_second, 1, &pipeline);
    ASSERT_EQ(rows.size(), 1U);
    EXPECT_EQ(rows[0].m_host, "model 1");
    EXPECT_EQ(rows[0].m_kind, "entry");
    EXPECT_EQ(rows[0].m_consumer, "org.example.second");
    // An engine that is no candidate reads nothing: the first engine's entry is not walked
    // under the second's candidate, and under a built-in candidate no custom entry is.
    const anira_backend_id only_onnx{.struct_size = sizeof(anira_backend_id),
                                     .engine = ANIRA_ENGINE_ONNXRUNTIME,
                                     .provider = ANIRA_PROVIDER_CPU,
                                     .engine_id = nullptr};
    EXPECT_TRUE(anira::capi::ext_consumed_rows(model, nullptr, &only_onnx, 1, &pipeline).empty());

    // A kind on another host than the entry ("tensor_spec:entry") is read from any spec by an
    // engine that declares it, and by the processor, which reads a slot wherever it sits.
    anira_tensor_spec spec;
    spec.m_name = "audio_in";
    ASSERT_EQ(spec.m_ext.set(&entry.header, &err), ANIRA_OK);
    model.m_inputs.push_back(spec);
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err, &pipeline),
              ANIRA_ERROR_EXTENSION_UNCONSUMED);
    EXPECT_STREQ(
        err.message,
        "extension 'entry' on tensor 'audio_in' is consumed by no engine or processor of this "
        "pipeline");
    const anira::capi::ExtConsumer spec_reader{.m_name = "org.example.second",
                                               .m_engine = ANIRA_ENGINE_CUSTOM,
                                               .m_engine_id = "org.example.second",
                                               .m_consumed = {"model:entry", "tensor_spec:entry"}};
    pipeline.back() = spec_reader;
    EXPECT_EQ(anira::capi::ext_check_consumed(model, nullptr, nullptr, nullptr, 0, &err, &pipeline),
              ANIRA_OK)
        << err.message;
    const std::vector<anira::capi::ExtPlanRow> spec_rows =
        anira::capi::ext_consumed_rows(model, nullptr, &only_second, 1, &pipeline);
    ASSERT_EQ(spec_rows.size(), 2U);
    EXPECT_EQ(spec_rows[0].m_host, "tensor 'audio_in'");
    EXPECT_EQ(spec_rows[0].m_consumer, "org.example.second");
    EXPECT_EQ(spec_rows[1].m_host, "model 1");
    const anira::capi::ExtConsumer processor{.m_name = "processor",
                                             .m_engine = ANIRA_ENGINE_NONE,
                                             .m_engine_id = "",
                                             .m_consumed = {"tensor_spec:entry"}};
    const std::vector<anira::capi::ExtConsumer> processor_only{processor,
                                                               first_engine,
                                                               second_engine};
    EXPECT_EQ(anira::capi::ext_check_consumed(model,
                                              nullptr,
                                              nullptr,
                                              &only_onnx,
                                              1,
                                              &err,
                                              &processor_only),
              ANIRA_OK)
        << "the processor reads the spec's slot whatever the candidates: " << err.message;
}
