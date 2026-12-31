// A file fed in blocks as continued jobs of an Async handler.
//
// An Async handler takes jobs, not a stream of host blocks. A job of a model with a Streamed
// tensor is a whole stretch of its stream, cut into windows: a NEW job (the default) starts with
// zero history and runs to its end. A CONTINUE job (ANIRA_JOB_STREAM_CONTINUE) continues the
// handler's stream instead: its samples are copied into the stream's ring at submit, and the
// stream's history (the overlap of the windows, and the samples no window has used yet) carries
// from one job to the next, so the windows span jobs. That is what an analyser fed from a host's
// audio thread needs, a block per callback; here the blocks come from a file read in pieces.
//
// The model is an analyser of the example's own: a level meter whose window is 1024 samples, half
// of it the window before it (an overlap of 512), so each window advances the stream by a hop of
// 512 samples and gives one value, the window's RMS level. Its engine needs no model file.
//
// The example renders the file twice. Once as one NEW job over all of it, what an offline render
// does. Once as continued jobs of blocks of the sizes a host passes, some shorter than the hop
// (such a job may complete no window), the last flushing the stream's tail. The one block buffer
// serves every job: submit copies the block, so the host may reuse the buffer once submit returns.
// The jobs' levels are reaped with ended() as the jobs end, and each job's go where its first
// window sits in the stream (anira_ticket_info.sequence, one level per window). The two renders are
// equal, level for level, or the example fails.

#include <anira/abi/enums.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>

#include <algorithm>
#include <anira/anira.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr const char* k_level_engine_id = "org.anira.examples.level";
constexpr int64_t k_window = 1024;
constexpr int64_t k_overlap = 512;
constexpr int64_t k_hop = k_window - k_overlap;
constexpr double k_rate = 48000.0;

// The block sizes the host passes, in turn: three shorter than the hop, two longer. The windows
// fall wherever the stream reaches a hop, across the blocks' bounds. The longest block is the
// host's block maximum, which the contract declares.
constexpr std::array<int64_t, 5> k_blocks = {480, 1024, 37, 2048, 333};
constexpr int64_t k_longest_block = 2048;

// The engine: the RMS level of a window's samples, one value per window.
class LevelEngine final : public anira::Engine {
public:
    LevelEngine() : anira::Engine(k_level_engine_id) {}

    uint32_t flags() const noexcept override {
        return ANIRA_ENGINE_FLAG_NEEDS_NO_MODEL;  // a model entry without a file
    }

    std::unique_ptr<anira::Engine::Loaded> load(const anira::EngineLoadInfo& /*info*/) override {
        return std::make_unique<Loaded>();
    }

private:
    class Prepared final : public anira::Engine::Prepared {
    public:
        anira_status process(anira::EngineContext& ctx) noexcept override {
            const anira::Tensor& in = ctx.inputs()[0];
            const anira::Tensor& out = ctx.outputs()[0];
            const float* window = in.data_f32();
            float* level = out.data_f32();
            if (window == nullptr || level == nullptr) { return ANIRA_ERROR_INVALID_ARGUMENT; }
            const size_t samples = in.num_elements();
            double sum = 0.0;
            for (size_t i = 0; i < samples; ++i) {
                sum += static_cast<double>(window[i]) * static_cast<double>(window[i]);
            }
            level[0] = static_cast<float>(std::sqrt(sum / static_cast<double>(samples)));
            return ANIRA_OK;
        }
    };

    class Loaded final : public anira::Engine::Loaded {
    public:
        std::unique_ptr<anira::Engine::Prepared> prepare(
            const anira::PrepareInfo& /*info*/) override {
            return std::make_unique<Prepared>();
        }
    };
};

// The file's samples: two seconds of a 440 Hz tone that swells and fades. The example generates
// them so that it needs no file; read a file's samples here instead.
std::vector<float> read_the_file() {
    const auto length = static_cast<size_t>(2.0 * k_rate);
    std::vector<float> samples(length);
    for (size_t n = 0; n < length; ++n) {
        const double t = static_cast<double>(n) / k_rate;
        const double swell = std::sin(std::numbers::pi * t / 2.0);
        samples[n] = static_cast<float>(0.8 * swell * std::sin(2.0 * std::numbers::pi * 440.0 * t));
    }
    return samples;
}

}  // namespace

int main() {
    // Every refusal of anira's at a setup step (a prepare that cannot run the model as asked)
    // throws anira::Error, its message naming the reason.
    try {
        // The context: the engines and the inference threads, which run the jobs.
        anira::Context context{anira::ContextConfig{}};

        // The model: one mono Streamed input, [channel, time], its window 1024 samples with an
        // overlap of 512; and the level, one value per hop (a time ratio of 1/512 of the input's).
        // Its one entry names the engine, no file.
        anira::ModelConfig model;
        model.add_model(k_level_engine_id);
        model.input(anira::TensorSpec("audio", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                        .axis(0, ANIRA_AXIS_CHANNEL, 1)
                        .axis(1, ANIRA_AXIS_TIME, k_window)
                        .window(k_window, k_window, k_overlap));
        model.output(anira::TensorSpec("level", ANIRA_DTYPE_F32, ANIRA_ROLE_STREAMED)
                         .axis(0, ANIRA_AXIS_CHANNEL, 1)
                         .axis(1, ANIRA_AXIS_TIME, 1)
                         .window(1, 1, 0)
                         .time_ratio(1, k_hop));

        anira::Pipeline pipeline;
        pipeline.add_engine(std::make_shared<LevelEngine>());
        pipeline.add_inference(model);
        anira::InferenceHandler handler(context, pipeline);

        // The contract: Async, without a deadline (NORMAL work, on the normal threads). The host's
        // block maximum sizes the stream's ring for blocks of up to 2048 samples; without it a
        // continued job holds up to 2 * parallel + 1 hops.
        handler.prepare(anira::Async{.host_block_max = k_longest_block});

        std::vector<float> file = read_the_file();
        const auto length = static_cast<int64_t>(file.size());
        // One level per hop the stream starts: the last over the file's tail and the zeros past it.
        const int64_t levels = (length + k_hop - 1) / k_hop;

        // 1. The file as one NEW job: the whole stretch, cut into windows, its tail flushed (a NEW
        // job's default). The job borrows its tensors until it ends.
        std::vector<float> whole(static_cast<size_t>(levels), -1.0F);
        {
            const std::array<int64_t, 2> in_shape = {1, length};
            const std::array<int64_t, 2> out_shape = {1, levels};
            const std::array<anira::Tensor, 1> inputs = {
                anira::Tensor::from_host(file.data(), ANIRA_DTYPE_F32, in_shape)};
            const std::array<anira::Tensor, 1> outputs = {
                anira::Tensor::from_host(whole.data(), ANIRA_DTYPE_F32, out_shape)};
            anira::Ticket ticket;
            if (handler.submit(inputs, outputs, ticket) != ANIRA_OK ||
                ticket.wait() != ANIRA_TICKET_DONE) {
                std::cerr << "the one-job render failed\n";
                return EXIT_FAILURE;
            }
        }  // the Ticket's destructor closes its ticket

        // 2. The file as continued jobs. Each job's destination holds the levels its windows
        // complete: at most one per hop of its block and the rest the stream carried, and the last
        // job's flush one more. A destination stays the job's until the job ended, so every job's
        // is made ahead, and the feeding loop allocates nothing.
        std::vector<std::vector<float>> destinations;
        for (int64_t at = 0, job = 0; at < length; ++job) {
            const int64_t size =
                std::min(k_blocks.at(static_cast<size_t>(job) % k_blocks.size()), length - at);
            destinations.emplace_back(static_cast<size_t>((size / k_hop) + 2));
            at += size;
        }
        const anira::JobOptionsHandle along(anira::JobOptions{.stream = ANIRA_JOB_STREAM_CONTINUE});
        const anira::JobOptionsHandle last(
            anira::JobOptions{.tail_flush = true, .stream = ANIRA_JOB_STREAM_CONTINUE});

        // What the continued jobs made: each job's levels at the stream's windows it ran.
        std::vector<float> stream(static_cast<size_t>(levels), -1.0F);
        size_t windows = 0;
        size_t idle_jobs = 0;
        bool exact = true;
        anira_handler* const h = handler.native();

        // One loop feeds the blocks and collects what ended, while a block is left or a job is
        // open. Each pass submits the next block, then reaps the jobs that ended.
        std::vector<float> block(static_cast<size_t>(k_longest_block));
        int64_t at = 0;
        size_t job = 0;
        int refusals = 0;  // in a row: a stream that never drains fails the example, not hangs it
        while (job < destinations.size() || handler.job_counts().open > 0) {
            if (job < destinations.size()) {
                const int64_t size = std::min(k_blocks.at(job % k_blocks.size()), length - at);
                std::copy_n(file.begin() + at, size, block.begin());
                const std::array<int64_t, 2> in_shape = {1, size};
                const std::array<int64_t, 2> out_shape = {
                    1,
                    static_cast<int64_t>(destinations[job].size())};
                const anira::Tensor in =
                    anira::Tensor::from_host(block.data(), ANIRA_DTYPE_F32, in_shape);
                const anira::Tensor out =
                    anira::Tensor::from_host(destinations[job].data(), ANIRA_DTYPE_F32, out_shape);
                const anira_job_options* options =
                    job + 1 == destinations.size() ? last.native() : along.native();

                // The C entry, nonblocking: what a host's audio thread calls. The job's user data
                // names its destination.
                anira_ticket ticket = ANIRA_TICKET_INVALID;
                const anira_status status = anira_handler_submit(h,
                                                                 &in,
                                                                 1,
                                                                 &out,
                                                                 1,
                                                                 options,
                                                                 -1.0,
                                                                 &destinations[job],
                                                                 &ticket);
                if (status == ANIRA_OK) {
                    at += size;  // the block was copied: the buffer is free for the next one
                    ++job;
                    refusals = 0;
                } else if (status == ANIRA_ERROR_CAPACITY && ++refusals < 1000) {
                    // Back-pressure: the stream's ring still holds what the jobs ahead read, or
                    // every ticket is open. Wait for an end (at once while an ended ticket is
                    // open); the next pass reaps it and submits the block again. (A host's audio
                    // thread would not wait: it would keep the block for its next call.)
                    static_cast<void>(handler.wait_ended(10.0));
                } else if (status == ANIRA_ERROR_CAPACITY) {
                    std::cerr << "anira: the stream did not drain: the block at sample " << at
                              << " was refused 1000 times in a row\n";
                    return EXIT_FAILURE;
                } else {
                    std::cerr << "anira: submit refused the block at sample " << at << ": "
                              << anira_status_string(status) << '\n';
                    return EXIT_FAILURE;
                }
            } else if (handler.wait_ended(10000.0) == ANIRA_TIMEOUT) {
                // Every block is in, and the jobs still running had 10 s to end.
                std::cerr << "anira: no job ended within 10 s\n";
                return EXIT_FAILURE;
            }

            // The jobs that ended, earliest end first (ended() is nonblocking: any thread may
            // look). Each job's levels go into the stream from its first window's index, its
            // ticket's sequence; then its ticket is closed.
            std::array<anira_ticket, 16> ended{};
            uint32_t count = 0;
            static_cast<void>(handler.ended(ended, count));  // ANIRA_INCOMPLETE: the rest later
            count = std::min(count, static_cast<uint32_t>(ended.size()));
            for (uint32_t i = 0; i < count; ++i) {
                anira_ticket_info info = ANIRA_TICKET_INFO_INIT;
                void* user_data = nullptr;
                size_t extent = 0;
                // This loop is the one reaper, so the ticket is open until its close below.
                const bool read =
                    anira_handler_ticket_info(h, ended.at(i), &info) == ANIRA_OK &&
                    anira_handler_ticket_user_data(h, ended.at(i), &user_data) == ANIRA_OK &&
                    anira_handler_ticket_output_extent(h, ended.at(i), 0, &extent) == ANIRA_OK;
                // No job was cancelled or failed, so no break was reported: the stream is whole.
                const bool done = read && info.status == ANIRA_TICKET_DONE &&
                                  info.discontinuity == 0U &&
                                  info.sequence + extent <= stream.size();
                if (done) {
                    const auto& levels_made = *static_cast<const std::vector<float>*>(user_data);
                    std::copy_n(levels_made.begin(),
                                extent,
                                stream.begin() + static_cast<std::ptrdiff_t>(info.sequence));
                }
                exact = exact && done;
                windows += info.chunks;
                idle_jobs += info.chunks == 0U ? 1U : 0U;
                static_cast<void>(anira_handler_ticket_close(h, ended.at(i)));
            }
        }

        std::cout << "the file: " << length << " samples at " << k_rate / 1000.0 << " kHz, "
                  << levels << " windows of " << k_window << " samples, a hop of " << k_hop << '\n';
        std::cout << "continued: " << destinations.size() << " jobs of up to " << k_longest_block
                  << " samples ran " << windows << " windows (" << idle_jobs
                  << " jobs completed none)\n";
        // A coarse meter: every 16th level, in dB of full scale.
        for (size_t k = 0; k < stream.size(); k += 16) {
            const double db = 20.0 * std::log10(std::max(1.0e-6, static_cast<double>(stream[k])));
            const auto bar = static_cast<size_t>(std::max(0.0, (db + 40.0) / 2.0));
            std::cout << std::fixed << std::setprecision(2) << std::setw(5)
                      << static_cast<double>(k) * static_cast<double>(k_hop) / k_rate << " s "
                      << std::setw(7) << std::setprecision(1) << db << " dB "
                      << std::string(bar, '#') << '\n';
        }

        exact = exact && std::cmp_equal(windows, levels) && stream == whole;
        std::cout << (exact ? "the continued jobs made the one-job render, level for level"
                            : "the continued jobs differ from the one-job render")
                  << '\n';
        return exact ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "anira: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
