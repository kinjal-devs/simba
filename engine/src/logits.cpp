#include "simba/runtime.hpp"

#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: simba-logits <model.simba> <token-id> [token-id ...]\n";
        return 2;
    }
    try {
        const auto model = simba::Runtime::load(argv[1]);
        std::vector<std::uint32_t> ids;
        for (int i = 2; i < argc; ++i) ids.push_back(static_cast<std::uint32_t>(std::stoul(argv[i])));
        const auto values = model.logits(ids);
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
