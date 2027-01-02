#include "simba/runtime.hpp"

#include <cmath>
#include <cstddef>
#include <exception>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        const auto model = simba::Runtime::load(argv[1]);
        if (model.config().vocab_size < 260) return 1;
        const auto ids = model.encode("SIMBA — cache");
        if (ids.empty()) return 1;
        std::string streamed;
        if (!model.generate_stream("SIMBA", 8, [&streamed](const std::string& chunk) {
                streamed += chunk;
                return true;
            })) return 1;
        const std::string complete = model.generate("SIMBA", 8);
        if (complete.rfind("SIMBA", 0) != 0 || complete.substr(5) != streamed) return 1;

        const auto sample = [&model](const simba::SamplingConfig& sampling) {
            std::string text;
            model.generate_stream("SIMBA", 8, [&text](const std::string& chunk) {
                text += chunk;
                return true;
            }, {}, sampling);
            return text;
        };
        // The same seed repeats; top_k == 1 is the same as greedy decoding.
        if (sample({1.0F, 0, 1.0F, 42}) != sample({1.0F, 0, 1.0F, 42})) return 1;
        if (sample({1.0F, 1, 1.0F, 42}) != streamed) return 1;

        bool callback_called = false;
        const bool completed_after_cancel = model.generate_stream("SIMBA", 8,
            [&callback_called](const std::string&) {
                callback_called = true;
                return false;
            });
        if (callback_called && completed_after_cancel) return 1;

        for (std::size_t length = 1; length <= ids.size(); ++length) {
            const std::vector<std::uint32_t> prefix(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(length));
            const auto reference = model.logits(prefix);
            const auto cached = model.logits_cached(prefix);
            if (reference.size() != model.config().vocab_size || cached.size() != reference.size()) return 1;
            for (std::size_t i = 0; i < reference.size(); ++i)
                if (!std::isfinite(cached[i]) || std::fabs(reference[i] - cached[i]) > 2.0e-4F) return 1;
        }
    } catch (const std::exception&) { return 1; }
    return 0;
}
