// Per-call windows under a Hard contract, run inline: the case of no added latency.
//
// A model whose Time axis the call sets (ANIRA_DYNAMIC) declares a flexible window, the Time
// extents one inference accepts: here any length from 64 to 4096 samples. Each call of a Hard
// session runs the largest legal windows its samples allow: a block below the smallest legal
// window waits for the next call, a block above the largest runs as several inferences. Here
// the host passes blocks of 64 to 512 samples in steps of 64, as a plugin host whose buffers
// are multiples of 64 does: every block is itself a legal window, so each call runs one
// inference of exactly its block and nothing ever waits. Under inline execution the inference
// runs inside the process call, so the handler adds no latency, whatever sequence of blocks the
// host passes. (A block of 37 samples would wait for the next call, and the latency would hold
// what may wait: 63 samples.)
//
// A flexible window promises that the engine runs any legal length per call
// (ANIRA_ENGINE_FLAG_DYNAMIC_TIME). Inline execution runs those lengths on the driver thread, so
// it also needs the engine's real-time promise (ANIRA_ENGINE_FLAG_REALTIME_SAFE), which no
// built-in engine makes: this example brings its own engine, a gain of 2 that needs no model
// file. On a built-in engine the same model runs under worker execution, at the latency the
// prepare reports.

#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>

#include <anira/anira.hpp>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <memory>
#include <vector>

namespace {

constexpr const char* k_gain_engine_id = "org.anira.examples.gain";
constexpr float k_gain = 2.0F;

// The Time extent of every inference the engine ran, in order, so that main can print the
// windows each call ran. process is real-time: a fixed array and an atomic count, no allocation.
struct WindowLog {
    std::array<int64_t, 64> m_windows{};
    std::atomic<size_t> m_count{0};
};

// The engine: out = 2 * in, over whatever Time extent the call's tensors carry.
class GainEngine final : public anira::Engine {
public:
    explicit GainEngine(WindowLog& log) : anira::Engine(k_gain_engine_id), m_log(log) {}

    uint32_t flags() const noexcept override {
        return ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL    // a model entry without a file
               | ANIRA_ENGINE_FLAG_DYNAMIC_TIME    // any legal length per call
               | ANIRA_ENGINE_FLAG_REALTIME_SAFE;  // process allocates, locks and blocks nothing
    }

    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& /*info*/) override {
        return std::make_unique<Loaded>(m_log);
    }

private:
    class Prepared final : public anira::Engine::Prepared {
    public:
        explicit Prepared(WindowLog& log) : m_log(log) {}

        anira_status process(anira::EngineContext& ctx) noexcept override {
            const anira::Tensor& in = ctx.inputs()[0];
            const anira::Tensor& out = ctx.outputs()[0];
            const float* source = in.data_f32();
            float* target = out.data_f32();
            if (source == nullptr || target == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            // Every extent comes from this call's tensors: each inference may have its own length.
            const size_t samples = in.num_elements();
            for (size_t i = 0; i < samples; ++i) { target[i] = k_gain * source[i]; }
            const size_t index = m_log.m_count.fetch_add(1, std::memory_order_relaxed);
            m_log.m_windows[index % m_log.m_windows.size()] = static_cast<int64_t>(samples);
            return ANIRA_OK;
        }

    private:
        WindowLog& m_log;
    };

    class Loaded final : public anira::Engine::Loaded {
    public:
        explicit Loaded(WindowLog& log) : m_log(log) {}

        std::unique_ptr<anira::Engine::Prepared> prepare(
            const anira::PrepareInfo& /*info*/) override {
            return std::make_unique<Prepared>(m_log);
        }

    private:
        WindowLog& m_log;
    };

    WindowLog& m_log;
};

const char* verdict_word(uint32_t verdict) {
    switch (verdict) {
        case ANIRA_RT_COMFORTABLE: return "comfortable";
        case ANIRA_RT_MARGINAL: return "marginal";
        case ANIRA_RT_NOT_REALTIME: return "NOT real-time";
        default: return "unmeasured";
    }
}

// Sample n of the input stream.
float input_sample(size_t n) {
    return static_cast<float>(n % 1000) / 1000.0F;
}

}  // namespace

int main() {
    // Every refusal of anira's (a prepare that cannot run the model as asked, say an engine
    // without the promises above) throws anira::Error, its message naming the reason.
    try {
        WindowLog log;

        // The context: the engines and the inference threads (an inline handler runs on none).
        anira::Context context{anira::ContextConfig{}};

        // The model: one mono Streamed input and output, [batch, channel, time], the Time extent
        // set per call, and the flexible window [64, 4096]. Its one entry names the engine, no
        // file.
        anira::ModelConfig model;
        model.add_model(k_gain_engine_id);
        model.input(anira::TensorSpec("audio_in", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                        .axis(0, ANIRA_AXIS_BATCH, 1)
                        .axis(1, ANIRA_AXIS_CHANNEL, 1)
                        .axis(2, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                        .window(64, 4096, 0));
        model.output(anira::TensorSpec("audio_out", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                         .axis(0, ANIRA_AXIS_BATCH, 1)
                         .axis(1, ANIRA_AXIS_CHANNEL, 1)
                         .axis(2, ANIRA_AXIS_TIME, ANIRA_DYNAMIC)
                         .window(64, 4096, 0));

        // The contract: a host whose blocks vary from 64 to 512 samples in steps of 64 at 48 kHz,
        // the inferences run inline (inside the process call); the budget is measured.
        anira::Hard hard{.host_block_min = 64,
                         .host_block_max = 512,
                         .host_block_quantum = 64,
                         .host_rate = 48000.0};
        hard.execution = ANIRA_EXECUTION_INLINE;

        anira::Pipeline pipeline;
        pipeline.add_engine(std::make_shared<GainEngine>(log));
        pipeline.add_inference(model);
        anira::InferenceHandler handler(context, pipeline);
        const anira::PlanReport report = handler.prepare(hard);

        // What the prepare measured: a warm-up pass at the smallest legal window, at the largest a
        // call runs and at one in the middle; every window's time is estimated from the three.
        const anira_plan_info plan = report.plans().at(0);
        std::cout << "warm-up: window " << plan.measured_low_window << " " << plan.measured_low_ms
                  << " ms, window " << plan.measured_mid_window << " " << plan.measured_mid_ms
                  << " ms, window " << plan.measured_high_window << " " << plan.measured_high_ms
                  << " ms; real-time factor " << plan.rt_factor << ": "
                  << verdict_word(plan.rt_verdict) << '\n';

        // One latency per session: 0, since nothing ever waits and the inferences run in the call.
        const uint32_t latency = handler.get_latency(0);
        std::cout << "latency: " << latency << " samples\n";

        // A block sequence such as a host that splits its device buffer passes, in any order,
        // four times over. Each call runs one window of its own block, and its output is its own
        // input times the gain: no sample of delay.
        const std::vector<size_t> blocks = {512, 64, 128, 448, 64, 64, 320, 192, 512, 256, 384, 64};
        std::vector<float> in(512);
        std::vector<float> out(512);
        size_t position = 0;
        bool exact = latency == 0;
        for (int round = 0; round < 4; ++round) {
            for (const size_t block : blocks) {
                for (size_t i = 0; i < block; ++i) { in[i] = input_sample(position + i); }
                // A block is [channels, samples]: its sample count is the call's own.
                const std::array<int64_t, 2> shape = {1, static_cast<int64_t>(block)};
                const anira::Tensor in_block =
                    anira::Tensor::from_host(in.data(), ANIRA_DTYPE_F32, shape);
                const anira::Tensor out_block =
                    anira::Tensor::from_host(out.data(), ANIRA_DTYPE_F32, shape);

                const size_t first = log.m_count.load(std::memory_order_relaxed);
                size_t delivered = 0;
                const anira_status status = handler.process(in_block, 0, out_block, 0, &delivered);
                const size_t last = log.m_count.load(std::memory_order_relaxed);

                if (round == 0) {
                    std::cout << "block " << block << ": windows";
                    for (size_t window = first; window < last; ++window) {
                        std::cout << " " << log.m_windows[window % log.m_windows.size()];
                    }
                    std::cout << '\n';
                }
                exact = exact && status == ANIRA_OK && delivered == block;
                for (size_t i = 0; i < block; ++i) {
                    exact = exact && out[i] == k_gain * input_sample(position + i);
                }
                position += block;
            }
        }

        std::cout << (exact ? "every block delivered at once, no sample of delay"
                            : "a block was late or missed")
                  << '\n';
        return exact ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "anira: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
