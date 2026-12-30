package ai.simba;

/** Minimal JNI wrapper for the SIMBA native inference runtime. */
public final class NativeRuntime implements AutoCloseable {
    static {
        System.loadLibrary("simba_jni");
    }

    private long handle;

    public NativeRuntime(String modelPath) {
        handle = nativeLoad(modelPath);
        if (handle == 0) {
            throw new IllegalStateException("Could not load SIMBA model");
        }
    }

    public synchronized String generate(String prompt, int maxNewTokens) {
        if (handle == 0) {
            throw new IllegalStateException("SIMBA runtime is closed");
        }
        return nativeGenerate(handle, prompt, maxNewTokens);
    }

    @Override
    public synchronized void close() {
        if (handle != 0) {
            nativeClose(handle);
            handle = 0;
        }
    }

    private static native long nativeLoad(String modelPath);
    private static native String nativeGenerate(long handle, String prompt, int maxNewTokens);
    private static native void nativeClose(long handle);
}
