#include "simba/runtime.hpp"

#include <exception>
#include <string>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        const auto model = simba::Runtime::load(argv[1]);
        if (model.config().vocab_size < 260) return 1;
        const auto ids = model.encode("SIMBA");
        if (ids.empty()) return 1;
        const auto scores = model.logits(ids);
        if (scores.size() != model.config().vocab_size) return 1;
    } catch (const std::exception&) { return 1; }
    return 0;
}
