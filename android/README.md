# Android native bridge

SIMBA exposes a small JNI wrapper for Android applications. It calls the same C++17
reference runtime and does not require a cloud API or Python at runtime.

## Integrate

1. Copy `android/src/main/java/ai/simba/NativeRuntime.java` into the Android app's Java source tree.
2. Add the SIMBA repository as a CMake subdirectory or include its CMake project from the app's native build.
3. Build with the Android NDK (API 24 or newer) and enable the `simba_jni` target.
4. Place a compatible `.simba` model in app-private storage and pass its absolute path to `new NativeRuntime(path)`.
5. Call `generate(prompt, maxNewTokens)` off the UI thread; always call `close()` when finished.

Example:

```java
try (NativeRuntime runtime = new NativeRuntime(modelFile.getAbsolutePath())) {
    String answer = runtime.generate("Hello", 64);
}
```

The bridge is intentionally small. Android UI, lifecycle integration, background scheduling,
and streaming UI remain responsibilities of the host application. The JNI target requires an
Android NDK and is not built by the Termux or desktop CMake configuration.
