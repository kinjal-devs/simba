#ifndef SIMBA_C_API_H
#define SIMBA_C_API_H

#include <stdint.h>

#ifdef _WIN32
  #ifdef SIMBA_C_API_BUILD
    #define SIMBA_API __declspec(dllexport)
  #else
    #define SIMBA_API __declspec(dllimport)
  #endif
#else
  #define SIMBA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct simba_handle simba_handle;
typedef int (*simba_stream_callback)(const char* utf8, uint64_t length, void* user_data);

SIMBA_API simba_handle* simba_model_load(const char* model_path);
SIMBA_API void simba_model_unload(simba_handle* handle);
SIMBA_API char* simba_generate(simba_handle* handle, const char* prompt, uint32_t max_new_tokens, uint64_t* output_length);
SIMBA_API int simba_generate_stream(simba_handle* handle, const char* prompt,
    uint32_t max_new_tokens, simba_stream_callback callback, void* user_data);
/* Like simba_generate_stream, with temperature, top-k and top-p sampling. */
SIMBA_API int simba_generate_stream_sampled(simba_handle* handle, const char* prompt,
    uint32_t max_new_tokens, float temperature, uint32_t top_k, float top_p, uint64_t seed,
    simba_stream_callback callback, void* user_data);
SIMBA_API void simba_free_string(char* value);
SIMBA_API const char* simba_last_error(void);
SIMBA_API const char* simba_version(void);

#ifdef __cplusplus
}
#endif
#endif
