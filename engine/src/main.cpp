#include "simba/runtime.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: simba-generate <model.simba> <prompt> [max-new-tokens]\n";
        return 2;
    }
    try {
        const auto count = argc > 3 ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 32U;
        const auto model = simba::Runtime::load(argv[1]);
        std::cout << model.generate(argv[2], count) << '\n';
    } catch (const std::exception& error) {
        std::cerr << "SIMBA error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
