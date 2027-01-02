#include <jni.h>
#include "simba/runtime.hpp"

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <stdexcept>
#include <vector>

namespace {
void throw_java(JNIEnv* env, const char* message) {
    jclass type = env->FindClass("java/lang/IllegalStateException");
    if (type != nullptr) env->ThrowNew(type, message);
}

void append_utf8(std::string& output, std::uint32_t codepoint) {
    if (codepoint <= 0x7F) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
        output.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0xFFFF) {
        output.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        output.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    }
}

std::string from_java(JNIEnv* env, jstring value) {
    const jsize length = env->GetStringLength(value);
    const jchar* chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) throw std::runtime_error("could not read Java string");
    std::string output;
    for (jsize i = 0; i < length; ++i) {
        std::uint32_t codepoint = chars[i];
        if (codepoint >= 0xD800 && codepoint <= 0xDBFF && i + 1 < length &&
            chars[i + 1] >= 0xDC00 && chars[i + 1] <= 0xDFFF) {
            codepoint = 0x10000 + ((codepoint - 0xD800) << 10) +
                (static_cast<std::uint32_t>(chars[++i]) - 0xDC00);
        } else if (codepoint >= 0xD800 && codepoint <= 0xDFFF) {
            codepoint = 0xFFFD;
        }
        append_utf8(output, codepoint);
    }
    env->ReleaseStringChars(value, chars);
    return output;
}

jstring to_java(JNIEnv* env, const std::string& input) {
    std::vector<jchar> output;
    const auto* bytes = reinterpret_cast<const unsigned char*>(input.data());
    std::size_t i = 0;
    while (i < input.size()) {
        const unsigned char lead = bytes[i];
        std::size_t count = 0;
        std::uint32_t codepoint = 0;
        if (lead <= 0x7F) { count = 1; codepoint = lead; }
        else if (lead >= 0xC2 && lead <= 0xDF) { count = 2; codepoint = lead & 0x1F; }
        else if (lead >= 0xE0 && lead <= 0xEF) { count = 3; codepoint = lead & 0x0F; }
        else if (lead >= 0xF0 && lead <= 0xF4) { count = 4; codepoint = lead & 0x07; }
        else { codepoint = 0xFFFD; count = 1; }
        if (i + count > input.size()) { codepoint = 0xFFFD; count = 1; }
        else if (count > 1) {
            bool valid = true;
            for (std::size_t j = 1; j < count; ++j) {
                if ((bytes[i + j] & 0xC0) != 0x80) { valid = false; break; }
                codepoint = (codepoint << 6) | (bytes[i + j] & 0x3F);
            }
            if (!valid || (count == 3 && codepoint < 0x800) ||
                (count == 4 && codepoint < 0x10000) ||
                (codepoint >= 0xD800 && codepoint <= 0xDFFF) || codepoint > 0x10FFFF) {
                codepoint = 0xFFFD;
                count = 1;
            }
        }
        if (codepoint <= 0xFFFF) {
            output.push_back(static_cast<jchar>(codepoint));
        } else {
            codepoint -= 0x10000;
            output.push_back(static_cast<jchar>(0xD800 + (codepoint >> 10)));
            output.push_back(static_cast<jchar>(0xDC00 + (codepoint & 0x3FF)));
        }
        i += count;
    }
    return env->NewString(output.data(), static_cast<jsize>(output.size()));
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_simba_NativeRuntime_nativeLoad(JNIEnv* env, jclass, jstring path) {
    if (path == nullptr) {
        throw_java(env, "model path is required");
        return 0;
    }
    try {
        const std::string model_path = from_java(env, path);
        auto runtime = std::make_unique<simba::Runtime>(simba::Runtime::load(model_path));
        return reinterpret_cast<jlong>(runtime.release());
    } catch (const std::exception& error) {
        throw_java(env, error.what());
        return 0;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_ai_simba_NativeRuntime_nativeGenerate(JNIEnv* env, jclass, jlong handle,
    jstring prompt, jint max_tokens) {
    if (handle == 0 || prompt == nullptr || max_tokens < 0) {
        throw_java(env, "invalid runtime, prompt or token limit");
        return nullptr;
    }
    try {
        const std::string prompt_text = from_java(env, prompt);
        auto* runtime = reinterpret_cast<simba::Runtime*>(handle);
        // Collect the streamed text so the reply does not repeat the prompt.
        std::string reply;
        runtime->generate_stream(prompt_text, static_cast<std::uint32_t>(max_tokens),
            [&reply](const std::string& chunk) {
                reply += chunk;
                return true;
            });
        return to_java(env, reply);
    } catch (const std::exception& error) {
        throw_java(env, error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_ai_simba_NativeRuntime_nativeClose(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<simba::Runtime*>(handle);
}
