#include <jni.h>
#include "simba/runtime.hpp"

#include <exception>
#include <memory>
#include <string>

namespace {
void throw_java(JNIEnv* env, const char* message) {
    jclass type = env->FindClass("java/lang/IllegalStateException");
    if (type != nullptr) env->ThrowNew(type, message);
}
}

extern "C" JNIEXPORT jlong JNICALL
Java_ai_simba_NativeRuntime_nativeLoad(JNIEnv* env, jclass, jstring path) {
    if (path == nullptr) {
        throw_java(env, "model path is required");
        return 0;
    }
    const char* chars = env->GetStringUTFChars(path, nullptr);
    if (chars == nullptr) return 0;
    try {
        auto runtime = std::make_unique<simba::Runtime>(simba::Runtime::load(chars));
        env->ReleaseStringUTFChars(path, chars);
        return reinterpret_cast<jlong>(runtime.release());
    } catch (const std::exception& error) {
        env->ReleaseStringUTFChars(path, chars);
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
    const char* chars = env->GetStringUTFChars(prompt, nullptr);
    if (chars == nullptr) return nullptr;
    try {
        auto* runtime = reinterpret_cast<simba::Runtime*>(handle);
        const std::string output = runtime->generate(chars, static_cast<std::uint32_t>(max_tokens));
        env->ReleaseStringUTFChars(prompt, chars);
        return env->NewStringUTF(output.c_str());
    } catch (const std::exception& error) {
        env->ReleaseStringUTFChars(prompt, chars);
        throw_java(env, error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_ai_simba_NativeRuntime_nativeClose(JNIEnv*, jclass, jlong handle) {
    delete reinterpret_cast<simba::Runtime*>(handle);
}
