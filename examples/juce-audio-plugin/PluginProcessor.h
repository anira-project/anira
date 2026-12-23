#pragma once

// Include anira before JuceHeader.h. JuceHeader.h does `using namespace juce;`, which leaks the
// type `juce::var` into the global namespace; the engine headers a host may include beside
// anira (LibTorch's custom_function.h uses an unqualified loop variable named `var`) then hit
// MSVC's two-phase lookup as an ambiguous symbol (error C2872). Parsing anira first avoids it.
// clang-format off
#include <anira/anira.hpp>
#include <JuceHeader.h>
// clang-format on

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../../extras/models/BypassEngine.h"
#include "../../extras/models/model_files.h"
#include "PluginParameters.h"

#if MODEL_TO_USE == 1
#include <BinaryData.h>

#include <cstddef>
#include <filesystem>
#include <span>
#include <string_view>
#endif
#if MODEL_TO_USE == 2
#include "../../extras/models/hybrid-nn/HybridNNProcessor.h"
#endif

// The model this plugin runs is picked at configure time (MODEL_TO_USE, see CMakeLists.txt):
// the model file and the contract file of a bundled model (extras/models). Value 1 runs the
// CNN of value 0 from files compiled into the plugin; value 7 runs RAVE as an encoder and a
// decoder handler; value 8 runs three models of one form in one handler, as the variants of its
// inference stage, and the "Model" parameter switches between them while audio runs.
#if MODEL_TO_USE == 0 || MODEL_TO_USE == 1
#define MODEL_FILE k_cnn_model_json
#define CONTRACT_FILE k_cnn_contract_json
#elif MODEL_TO_USE == 2
#define MODEL_FILE k_hybridnn_model_json
#define CONTRACT_FILE k_hybridnn_contract_json
#elif MODEL_TO_USE == 3
#define MODEL_FILE k_rnn_model_json
#define CONTRACT_FILE k_rnn_contract_json
#elif MODEL_TO_USE == 4
#define MODEL_FILE k_gain_model_json
#define CONTRACT_FILE k_gain_contract_json
#elif MODEL_TO_USE == 5
#define MODEL_FILE k_stereo_gain_model_json
#define CONTRACT_FILE k_stereo_gain_contract_json
#elif MODEL_TO_USE == 6
#define MODEL_FILE k_rave_funk_drum_model_json
#define CONTRACT_FILE k_rave_funk_drum_contract_json
#elif MODEL_TO_USE == 8
#define MODEL_FILE k_variant_gain_half_model_json
#define CONTRACT_FILE k_variant_gain_contract_json
#elif MODEL_TO_USE != 7
#error "MODEL_TO_USE must be 0 to 8; see CMakeLists.txt"
#endif

#if MODEL_TO_USE == 1
/// An embedded file (juce_add_binary_data, CMakeLists.txt) by its original file name.
inline std::span<const std::byte> embedded(std::string_view file_name) {
    for (int i = 0; i < BinaryData::namedResourceListSize; ++i) {
        const char* name = BinaryData::namedResourceList[i];
        if (file_name == BinaryData::getNamedResourceOriginalFilename(name)) {
            int size = 0;
            const char* data = BinaryData::getNamedResource(name, size);
            return std::as_bytes(std::span{data, static_cast<size_t>(size)});
        }
    }
    return {};
}

/// The model file and every export it names, from the plugin binary: each entry's source is
/// the embedded file of the same name, borrowed (BinaryData is static).
inline anira::ModelConfig embedded_model_config() {
    const std::span<const std::byte> json = embedded("cnn.model.json");
    anira::ModelConfig config =
        anira::ModelConfig::from_json({reinterpret_cast<const char*>(json.data()), json.size()});
    for (uint32_t i = 0; i < config.model_count(); ++i) {
        const std::string name = std::filesystem::path(config.model_path(i)).filename().string();
        config.set_model_bytes(i, embedded(name), ANIRA_BYTES_BORROW);
    }
    return config;
}

inline anira::ContractHandle embedded_contract() {
    const std::span<const std::byte> json = embedded("cnn.contract.json");
    return anira::ContractHandle::from_json(
        {reinterpret_cast<const char*>(json.data()), json.size()});
}
#endif

/// A model running on one handler: its model config (with the entry of the bypass engine, the
/// plan behind the "BYPASS" choice), its contract, the handler, and the plan report of the
/// last prepare, which processBlock looks the backend choice up in.
struct AniraModel {
    AniraModel(anira::Context& context, anira::ModelConfig config, anira::ContractHandle hard)
        : model_config([&] {
            config.add_model(k_bypass_engine_id);
            return std::move(config);
        }())
        , contract(std::move(hard))
        , handler(context,
                  anira::Pipeline()
                      .add_engine(std::make_shared<BypassEngine>())
#if MODEL_TO_USE == 8
                      // The inference stage over three variants: one plan per variant and
                      // backend, every one loaded and measured by the one prepare.
                      .add_inference({model_config, double_config, invert_config}, {})
#else
                      .add_inference(model_config)
#endif
#if MODEL_TO_USE == 2
                      .add_processor(std::make_shared<HybridNNProcessor>())
#endif
          ) {
    }

    /// The host blocks complete the contract, blocks of 1 to host_block_max samples; prepare
    /// returns the plan report.
    void prepare(double host_block_max, double sample_rate) {
        contract.hard_host_blocks(1, host_block_max, sample_rate);
        plan_report = handler.prepare(contract);
    }
    /// The plan of the report that runs the query's backend; none: the selection stays.
    void select(const anira::PlanQuery& query) noexcept {
        if (const std::optional<uint32_t> plan = plan_report.find(query)) {
            handler.set_plan(*plan);
        }
    }

    anira::ModelConfig model_config;  // outlives the handler: an embedded entry is borrowed
#if MODEL_TO_USE == 8
    // Variants 1 and 2 of the inference stage, beside model_config (variant 0, y = 0.5 x): the
    // same architecture with other weights, y = 2 x and y = -x. Models of one form (the same
    // tensors, window and latency), so one handler runs the three in one stream. Each carries
    // the bypass entry, so every variant has its "BYPASS" plan.
    anira::ModelConfig double_config = [] {
        anira::ModelConfig config = anira::ModelConfig::from_file(k_variant_gain_double_model_json);
        config.add_model(k_bypass_engine_id);
        return config;
    }();
    anira::ModelConfig invert_config = [] {
        anira::ModelConfig config = anira::ModelConfig::from_file(k_variant_gain_invert_model_json);
        config.add_model(k_bypass_engine_id);
        return config;
    }();
#endif
    anira::ContractHandle contract;
    anira::InferenceHandler handler;
    anira::PlanReport plan_report{nullptr};
};

/// A "Backend Type" choice: the name the parameter shows and the plan it stands for.
struct BackendChoice {
    juce::String name;
    anira::PlanQuery query;
};

class AudioPluginAudioProcessor : public juce::AudioProcessor,
                                  private juce::AudioProcessorValueTreeState::Listener {
public:
    AudioPluginAudioProcessor();
    ~AudioPluginAudioProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;

    bool isBusesLayoutSupported(const BusesLayout& layouts) const override;

    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;
    using AudioProcessor::processBlock;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override;

    //==============================================================================
    const juce::String getName() const override;

    bool acceptsMidi() const override;
    bool producesMidi() const override;
    bool isMidiEffect() const override;
    double getTailLengthSeconds() const override;

    //==============================================================================
    int getNumPrograms() override;
    int getCurrentProgram() override;
    void setCurrentProgram(int index) override;
    const juce::String getProgramName(int index) override;
    void changeProgramName(int index, const juce::String& newName) override;

    //==============================================================================
    void getStateInformation(juce::MemoryBlock& destData) override;
    void setStateInformation(const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getValueTreeState() { return parameters; }

    /// For the editor, on the message thread: the line about the chosen backend's real-time
    /// verdict (empty when it plays without a note), whether it waits for "Try nonetheless", and
    /// the click that accepts it.
    juce::String verdict_line() const;
    bool waits_for_consent() const;
    void try_nonetheless();

private:
    void parameterChanged(const juce::String& parameterID, float newValue) override;

    void processesNonRealtime(const juce::AudioBuffer<float>& buffer) const;

private:
    // The realtime threads run the plugin's Hard handlers: ANIRA_THREADS_AUTO, the library's
    // default (half the hardware threads), is what this plugin wants; the context guide's thread
    // groups show how to change it. A plugin of Hard handlers never starts normal threads (they
    // run the Async contract's background jobs).
    anira::Context context{anira::ContextConfig{}.realtime_threads(ANIRA_THREADS_AUTO)};
#if MODEL_TO_USE == 7
    AniraModel encoder{context,
                       anira::ModelConfig::from_file(k_rave_funk_drum_encoder_model_json),
                       anira::ContractHandle::from_file(k_rave_funk_drum_encoder_contract_json)};
    AniraModel decoder{context,
                       anira::ModelConfig::from_file(k_rave_funk_drum_decoder_model_json),
                       anira::ContractHandle::from_file(k_rave_funk_drum_decoder_contract_json)};
    // One latent frame: four channels of one sample, a planar tensor over them.
    std::array<float, 4> latent_space{};
    std::array<float*, 4> latent_space_ptrs{};
    anira::Tensor latent{};
    // The "Latent 0" to "Latent 3" offsets: stored by the parameter listener, added to every
    // latent frame by processBlock.
    std::array<std::atomic<float>, 4> latent_offsets{};
    // Input samples towards the next latent frame; reset by prepareToPlay with the handlers.
    int m_count_input_samples = 0;
#elif MODEL_TO_USE == 1
    AniraModel model{context, embedded_model_config(), embedded_contract()};
#else
    AniraModel model{context,
                     anira::ModelConfig::from_file(MODEL_FILE),
                     anira::ContractHandle::from_file(CONTRACT_FILE)};
#endif
#if MODEL_TO_USE == 4 || MODEL_TO_USE == 5
    // The gain parameter, written into the model's Static input (slot 1) on the audio thread.
    std::atomic<float> gain{1.0F};
    float gain_value = 1.0F;
    anira::Tensor gain_tensor{};
#endif
#if MODEL_TO_USE == 8
    // The "Model" choice: the variant of the inference stage that runs, stored by the parameter
    // listener and applied by processBlock.
    std::atomic<int> model_variant{0};
#endif
    // The "Backend Type" choices: the backends of this build that the model has an export for,
    // then BYPASS, the plan that runs while a backend waits for "Try nonetheless". The default
    // choice, and the choice the parameter listener stores and processBlock applies.
    std::vector<BackendChoice> backends;
    size_t bypass_choice = 0;
    int default_backend = 0;
    std::atomic<int> backend{0};

    // The parameters, made of the choices above (so declared after them).
    juce::AudioProcessorValueTreeState parameters;

    // Per backend choice, what prepareToPlay read off the plan report: whether it has a plan
    // (every handler's, with MODEL_TO_USE 7; an engine can fail to load the model on this
    // machine), the real-time verdict of the plan it runs (anira_rt_verdict; the worse of the
    // encoder's and the decoder's with MODEL_TO_USE 7; the first variant's with MODEL_TO_USE 8,
    // whose variants are one architecture), its real-time factor and its parallel inferences; and
    // the worst verdict the user accepted for it ("Try nonetheless"), kept across prepares, so that
    // a re-prepare asks again only when the verdict got worse.
    struct BackendVerdict {
        std::atomic<bool> has_plan{true};
        std::atomic<uint32_t> verdict{ANIRA_RT_UNMEASURED};
        std::atomic<float> rt_factor{0.0F};
        std::atomic<uint32_t> rt_parallel{1};
        std::atomic<uint32_t> accepted{ANIRA_RT_UNMEASURED};
    };
    static constexpr size_t k_max_backends = 8;
    std::array<BackendVerdict, k_max_backends> verdicts{};
    /// Whether a backend choice is held: not real-time here and not accepted.
    bool held_back(size_t choice) const noexcept;

    // The host's audio as one planar tensor over its channel pointers.
    std::array<float*, 2> channels{};
    anira::Tensor audio{};

    // The dry path is delayed by the reported latency through a delay line of this many samples
    // (juce::dsp::DryWetMixer delays sample by sample, so a latency above the block is fine; it
    // clamps one above its capacity).
    static constexpr int k_max_dry_latency = 32768;
    juce::dsp::DryWetMixer<float> dry_wet_mixer;

    std::atomic<bool> non_realtime = false;
    //==============================================================================
    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(AudioPluginAudioProcessor)
};
