#include "simba/runtime.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: simba-logits <model.simba> [--cached] <token-id> [token-id ...]\n";
        return 2;
    }
    try {
        const auto model = simba::Runtime::load(argv[1]);
        const bool cached = std::string(argv[2]) == "--cached";
        const int first_id = cached ? 3 : 2;
        if (argc <= first_id) {
            std::cerr << "At least one token ID is required\n";
            return 2;
        }
        std::vector<std::uint32_t> ids;
        for (int i = first_id; i < argc; ++i)
            ids.push_back(static_cast<std::uint32_t>(std::stoul(argv[i])));
        const auto values = cached ? model.logits_cached(ids) : model.logits(ids);
        std::cout << std::setprecision(9);
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i) std::cout << ' ';
            std::cout << values[i];
        }
        std::cout << '\n';
    } catch (const std::exception& error) {
        std::cerr << "SIMBA error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
