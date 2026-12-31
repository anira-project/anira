// One image through an image model as one job, both tensors bound in place.
//
// Under an Async contract a handler takes jobs instead of a stream of host blocks. A model whose
// tensors are Buffer tensors, each the whole tensor of an inference, runs a job as one inference.
// Here the model is TinyImageNetwork (anira-project/example-models): an RGB image [1, 3, 32, 32]
// in, its luma at half the resolution [1, 1, 16, 16] out, l = 0.25 R + 0.5 G + 0.25 B averaged
// over each 2x2 block. The job's output destination has the model's output shape, not the
// input's.
//
// Zero copy: a job's tensor is bound in place, the inference reading or writing the memory the
// host submits, where the plan binds the slot in place (the plan report's edge class
// ANIRA_EDGE_ZERO_COPY: ONNX Runtime on the CPU, on both sides) and the tensor conforms: host
// memory, packed, its data on the plan's buffer alignment (64 bytes for every built-in engine).
// Any other tensor is staged, copied into anira's own storage ahead of the inference (an output
// back behind it), and counted in the ticket's info (input_copies, output_copies). The tensors of
// allocate_input and allocate_output conform by construction, so this job's counts are 0; a
// host's own memory conforms when it lies on that boundary. (A contract whose edge cost is
// ANIRA_EDGE_ZERO_COPY refuses a tensor that would be staged at submit.)

#include <anira/abi/enums.h>
#include <anira/abi/handler.h>
#include <anira/abi/status.h>
#include <anira/abi/ticket.h>

#include <anira/anira.hpp>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>

#include "../../../extras/models/model_files.h"

namespace {

const char* edge_word(uint32_t edge_class) {
    switch (edge_class) {
        case ANIRA_EDGE_ZERO_COPY: return "zero copy";
        case ANIRA_EDGE_COPY: return "copy";
        case ANIRA_EDGE_UNIFIED_TRANSFER: return "unified transfer";
        case ANIRA_EDGE_DEDICATED_TRANSFER: return "dedicated transfer";
        default: return "unknown";
    }
}

// An 8-bit test image: pixel (c, y, x) of a [1, C, H, W] tensor, a gradient per channel.
float pixel(int64_t c, int64_t y, int64_t x) {
    return static_cast<float>((c * 85 + y * 7 + x * 5) % 256);
}

}  // namespace

int main() {
    // Every refusal of anira's (a prepare or an allocation it cannot do) throws anira::Error, its
    // message naming the reason.
    try {
        // The context: the engines and the inference threads. An Async handler without a
        // deadline runs as NORMAL work, on the normal threads.
        anira::Context context{anira::ContextConfig{}};

        // The model file names the ONNX export and the two Buffer specs, image and luma; the
        // contract file is an Async contract on its defaults.
        const anira::ModelConfig model = anira::ModelConfig::from_file(k_tiny_image_model_json);
        const anira::ContractHandle contract =
            anira::ContractHandle::from_file(k_tiny_image_contract_json);

        anira::Pipeline pipeline;
        pipeline.add_inference(model);
        anira::InferenceHandler handler(context, pipeline);
        const anira::PlanReport report = handler.prepare(contract);

        // What the plan does with each slot's memory: ONNX Runtime binds both in place.
        for (const bool inputs : {true, false}) {
            for (const anira_plan_slot& slot : report.slots(0, inputs)) {
                std::cout << (inputs ? "input " : "output ") << slot.slot << ": "
                          << edge_word(slot.edge_class) << '\n';
            }
        }

        // The job's tensors: anira's own (host memory, zeroed, packed, on the plan's alignment),
        // each in its spec's shape, so the destination has the model's output shape.
        anira::Tensor image = handler.allocate_input(0);
        anira::Tensor luma = handler.allocate_output(0);
        std::cout << "image [" << image.shape[0] << ", " << image.shape[1] << ", " << image.shape[2]
                  << ", " << image.shape[3] << "] -> luma [" << luma.shape[0] << ", "
                  << luma.shape[1] << ", " << luma.shape[2] << ", " << luma.shape[3] << "]\n";

        // Fill the image in place.
        const int64_t channels = image.shape[1];
        const int64_t height = image.shape[2];
        const int64_t width = image.shape[3];
        float* pixels = image.data_f32();
        for (int64_t c = 0; c < channels; ++c) {
            for (int64_t y = 0; y < height; ++y) {
                for (int64_t x = 0; x < width; ++x) {
                    pixels[(c * height + y) * width + x] = pixel(c, y, x);
                }
            }
        }

        // One job, one inference: submit, wait, read.
        bool ok = false;
        {
            const std::array<anira::Tensor, 1> inputs{image};
            const std::array<anira::Tensor, 1> outputs{luma};
            anira::Ticket ticket;
            const anira_status submitted = handler.submit(inputs, outputs, ticket);
            if (submitted != ANIRA_OK) {
                std::cerr << "submit refused: " << anira_status_string(submitted) << '\n';
                return EXIT_FAILURE;
            }
            const anira_ticket_status ended = ticket.wait();

            // The ticket's info: one inference, and the tensors anira staged for it.
            anira_ticket_info info{};
            if (ended != ANIRA_TICKET_DONE || ticket.info(info) != ANIRA_OK) {
                std::cerr << "the job did not end DONE\n";
                return EXIT_FAILURE;
            }
            std::cout << "done: " << info.chunks << " inference, " << info.input_copies
                      << " input copies, " << info.output_copies << " output copies\n";

            // The output against the closed form, which is exact for 8-bit pixels: every weight
            // is a power of two.
            const float* out = luma.data_f32();
            bool exact = true;
            for (int64_t y = 0; y < height / 2; ++y) {
                for (int64_t x = 0; x < width / 2; ++x) {
                    float sum = 0.0F;
                    for (int64_t dy = 0; dy < 2; ++dy) {
                        for (int64_t dx = 0; dx < 2; ++dx) {
                            sum += 0.25F * pixel(0, 2 * y + dy, 2 * x + dx) +
                                   0.5F * pixel(1, 2 * y + dy, 2 * x + dx) +
                                   0.25F * pixel(2, 2 * y + dy, 2 * x + dx);
                        }
                    }
                    exact = exact && out[y * (width / 2) + x] == 0.25F * sum;
                }
            }
            std::cout << (exact ? "luma equals its closed form" : "luma differs") << '\n';
            ok = exact && info.input_copies == 0 && info.output_copies == 0;
        }  // the Ticket's destructor closes the ticket: the job has ended

        // anira's tensors go back to the handler (the next prepare or the destroy would take them
        // too).
        static_cast<void>(handler.free_tensor(image));
        static_cast<void>(handler.free_tensor(luma));
        std::cout << (ok ? "one image, one inference, nothing copied" : "the job copied or differs")
                  << '\n';
        return ok ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& error) {
        std::cerr << "anira: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
