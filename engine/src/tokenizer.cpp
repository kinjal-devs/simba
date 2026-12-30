#include "simba/runtime.hpp"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "usage: simba-tokenizer MODEL encode TEXT | decode TOKEN_ID...\n";
        return 2;
    }
    try {
        const auto runtime = simba::Runtime::load(argv[1]);
        const std::string mode = argv[2];
        if (mode == "encode") {
            if (argc != 4) throw std::runtime_error("encode expects one text argument");
            const auto ids = runtime.encode(argv[3]);
            for (std::size_t i = 0; i < ids.size(); ++i)
                std::cout << (i ? " " : "") << ids[i];
            std::cout << "\n";
        } else if (mode == "decode") {
            std::vector<std::uint32_t> ids;
            for (int i = 3; i < argc; ++i) {
                const auto value = std::stoul(argv[i]);
                if (value > UINT32_MAX) throw std::runtime_error("token ID is too large");
                ids.push_back(static_cast<std::uint32_t>(value));
            }
            const auto bytes = runtime.decode(ids);
            for (const unsigned char byte : bytes)
                std::cout << std::hex << std::setw(2) << std::setfill('0') << static_cast<unsigned int>(byte);
            std::cout << "\n";
        } else {
            throw std::runtime_error("mode must be encode or decode");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
    return 0;
}
