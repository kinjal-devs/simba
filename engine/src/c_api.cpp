#define SIMBA_C_API_BUILD
#include "simba/c_api.h"
#include "simba/runtime.hpp"

#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <stdexcept>

struct simba_handle {
    simba::Runtime runtime;
    explicit simba_handle(simba::Runtime value) : runtime(std::move(value)) {}
};

namespace {
thread_local std::string last_error;
}

extern "C" {

simba_handle* simba_model_load(const char* model_path) {
    try {
        if (model_path == nullptr || *model_path == '\0')
            throw std::invalid_argument("model_path must not be empty");
        last_error.clear();
        return new simba_handle(simba::Runtime::load(model_path));
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    } catch (...) {
        last_error = "unknown SIMBA error";
        return nullptr;
    }
}

void simba_model_unload(simba_handle* handle) { delete handle; }

char* simba_generate(simba_handle* handle, const char* prompt, uint32_t max_new_tokens, uint64_t* output_length) {
    try {
        if (handle == nullptr || prompt == nullptr)
            throw std::invalid_argument("handle and prompt are required");
        last_error.clear();
        const std::string output = handle->runtime.generate(prompt, max_new_tokens);
        auto* result = static_cast<char*>(std::malloc(output.size() + 1));
        if (result == nullptr) throw std::bad_alloc();
        std::memcpy(result, output.data(), output.size());
        result[output.size()] = '\0';
        if (output_length != nullptr) *output_length = static_cast<uint64_t>(output.size());
        return result;
    } catch (const std::exception& error) {
        last_error = error.what();
        return nullptr;
    } catch (...) {
        last_error = "unknown SIMBA error";
        return nullptr;
    }
}

int simba_generate_stream(simba_handle* handle, const char* prompt,
    uint32_t max_new_tokens, simba_stream_callback callback, void* user_data) {
    return simba_generate_stream_sampled(
        handle, prompt, max_new_tokens, 0.0F, 0, 1.0F, 0, callback, user_data);
}

int simba_generate_stream_sampled(simba_handle* handle, const char* prompt,
    uint32_t max_new_tokens, float temperature, uint32_t top_k, float top_p, uint64_t seed,
    simba_stream_callback callback, void* user_data) {
    try {
        if (handle == nullptr || prompt == nullptr || callback == nullptr)
            throw std::invalid_argument("handle, prompt and callback are required");
        last_error.clear();
        const bool completed = handle->runtime.generate_stream(prompt, max_new_tokens,
            [callback, user_data](const std::string& chunk) {
                return callback(chunk.data(), static_cast<uint64_t>(chunk.size()), user_data) != 0;
            }, {}, simba::SamplingConfig{temperature, top_k, top_p, seed});
        return completed ? 0 : 1;
    } catch (const std::exception& error) {
        last_error = error.what();
        return -1;
    } catch (...) {
        last_error = "unknown SIMBA error";
        return -1;
    }
}

void simba_free_string(char* value) { std::free(value); }
const char* simba_last_error(void) { return last_error.c_str(); }
const char* simba_version(void) { return "0.1.0"; }

}
