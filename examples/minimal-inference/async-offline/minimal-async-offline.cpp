// A whole buffer through a streaming model as one job: an offline render.
//
// Under an Async contract a handler takes jobs instead of a stream of host blocks. A job of a
// streaming model (one with a Streamed tensor: here RAVE funk drum, audio in and audio out) is a
// whole stretch of the stream, from its first sample to its last. anira cuts it into the model's
// windows (2048 samples) and runs them on the inference threads, one at a time for a stateful
// model such as RAVE (a stateless one runs up to the contract's parallel count at once), each
// window writing its output into the job's destination.
//
// The job holds the whole stream, so the handler adds no buffering latency: what is left is the
// model's own, the 2048 samples by which RAVE's output lags its input (its output spec's latency).
// Two job options deal with it. The head trim -1 drops that latency at the head of the
// destination, so output sample n is the model's answer to input sample n; the tail flush (on by
// default) runs the stream on past the input's end, on zeros, until the destination is complete,
// so its last 2048 samples are rendered instead of left zeros. With neither (the default trim is
// none), the destination holds the raw stream, the latency's samples first, as a Hard handler of
// the same model delivers it.
//
// While the job runs, the host reads its progress from the ticket (anira_ticket_info): the job's
// windows, those done, and the done prefix, up to which the destination is final.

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
#include <iostream>
#include <random>
#include <span>
#include <vector>

#include "../../../extras/models/model_files.h"

namespace {

// The buffer to render: 96000 samples, two seconds at 48 kHz.
constexpr int64_t k_samples = 96000;

// A drum-like input: a decaying noise burst every 12000 samples (eight per buffer).
std::vector<float> drum_hits() {
    std::vector<float> samples(static_cast<size_t>(k_samples));
    std::minstd_rand noise(348);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    for (size_t n = 0; n < samples.size(); ++n) {
        const auto since_hit = static_cast<float>(n % 12000);
        samples[n] = 0.5F * uniform(noise) * std::exp(-since_hit / 1500.0F);
    }
    return samples;
}

}  // namespace

int main() {
    // Every refusal of anira's (a prepare that cannot run the model as asked) throws
    // anira::Error, its message naming the reason.
    try {
        // The context: the engines and the inference threads. An Async handler without a
        // deadline runs as NORMAL work, on the normal threads.
        anira::Context context{anira::ContextConfig{}};

        // The model: RAVE funk drum (LibTorch), one mono Streamed tensor each way,
        // [batch, channel, time] with a fixed window of 2048 samples. The output's spec declares
        // the model's own latency, the samples by which its output lags its input.
        const anira::ModelConfig model = anira::ModelConfig::from_file(k_rave_funk_drum_model_json);
        const int64_t latency = model.output_spec(0).latency();
        std::cout << "the model's latency: " << latency << " samples\n";

        anira::Pipeline pipeline;
        pipeline.add_inference(model);
        anira::InferenceHandler handler(context, pipeline);

        // The contract: Async, on its defaults (no deadline; parallel and max_tickets auto).
        static_cast<void>(handler.prepare(anira::Async{}));

        // The job's tensors, in the spec's rank: the input [1, 1, samples] and its destination of
        // the same length, both the host's memory, borrowed until the job has ended.
        std::vector<float> input = drum_hits();
        std::vector<float> output(static_cast<size_t>(k_samples));
        const std::array<int64_t, 3> shape{1, 1, k_samples};
        const std::array<anira::Tensor, 1> inputs{
            anira::Tensor::from_host(input.data(), ANIRA_DTYPE_F32, shape)};
        const std::array<anira::Tensor, 1> outputs{
            anira::Tensor::from_host(output.data(), ANIRA_DTYPE_F32, shape)};

        // The job's options: trim each output's own latency (-1, one value per output) and flush
        // the tail (the default, spelled out).
        const anira::JobOptionsHandle options(
            anira::JobOptions{.head_trim = {-1}, .tail_flush = true});

        anira::Ticket ticket;
        const anira_status submitted = handler.submit(inputs, outputs, ticket, &options);
        if (submitted != ANIRA_OK) {
            std::cerr << "submit refused: " << anira_status_string(submitted) << '\n';
            return EXIT_FAILURE;
        }

        // Progress: wait up to 50 ms for the end, and print how far the render is meanwhile.
        anira_ticket_info info{};
        anira_ticket_status ended = ticket.wait(50.0);
        while (ended == ANIRA_TICKET_PENDING) {
            if (ticket.info(info) == ANIRA_OK) {
                std::cout << "rendered " << info.chunks_in_order << " of " << info.chunks
                          << " windows\n";
            }
            ended = ticket.wait(50.0);
        }
        if (ended != ANIRA_TICKET_DONE) {
            anira_error error{};
            static_cast<void>(ticket.error(error));
            std::cerr << "the job did not end DONE: " << error.message << '\n';
            return EXIT_FAILURE;
        }

        // The job's windows: the input's samples and the latency's behind the trim, 2048 per
        // window, the last padded with the stream's zeros. And what anira staged, copied between
        // the host's memory and its own (the edges guide): LibTorch returns tensors of its own, so
        // its output row is a copy and every window that writes the destination is staged; an
        // input window is bound in place where the vector's data starts on the plan's 64-byte
        // boundary, which a std::vector does not promise, and staged where it reaches past the
        // input's end.
        if (ticket.info(info) != ANIRA_OK) { return EXIT_FAILURE; }
        std::cout << "done: " << info.chunks << " windows in " << (info.end_ms - info.start_ms)
                  << " ms; staged " << info.input_copies << " input and " << info.output_copies
                  << " output windows\n";

        // The destination: every sample finite, and its last `latency` samples rendered by the
        // flush (without it no window would reach them, and they would stay zeros).
        double energy = 0.0;
        bool finite = true;
        for (const float sample : output) {
            finite = finite && std::isfinite(sample);
            energy += static_cast<double>(sample) * static_cast<double>(sample);
        }
        const double rms = std::sqrt(energy / static_cast<double>(output.size()));
        const bool tail_rendered =
            std::ranges::any_of(std::span(output).last(static_cast<size_t>(latency)),
                                [](float sample) { return sample != 0.0F; });
        std::cout << "output: " << output.size() << " samples, RMS " << rms << "; the last "
                  << latency << (tail_rendered ? " rendered" : " zeros") << '\n';

        const bool rendered = finite && tail_rendered && info.chunks_in_order == info.chunks;
        std::cout << (rendered ? "the whole buffer rendered in one job"
                               : "the render is incomplete")
                  << '\n';
        return rendered ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "anira: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
