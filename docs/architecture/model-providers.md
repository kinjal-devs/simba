# SIMBA model-provider interface

SIMBA's native .simba runtime remains the first-party inference path. The provider
interface lets the application use a separately operated inference server without
making that server part of SIMBA's application or changing the .simba format.

## OpenAI-compatible HTTP adapter

OpenAICompatibleProvider implements chat completions using only Python's standard
library. It is compatible with llama.cpp's OpenAI-compatible server and other
servers exposing /v1/chat/completions.

Example:

    from simba_core.providers import OpenAICompatibleProvider, ProviderRouter

    router = ProviderRouter()
    router.register(OpenAICompatibleProvider(
        "http://127.0.0.1:8080",
        "qwen-local",
    ))
    answer = router.chat(
        "openai-compatible",
        [{"role": "user", "content": "Explain SIMBA briefly."}],
    )
    print(answer.content)

Configure base_url, model name, timeout and optional bearer token explicitly.
The adapter does not download models, start servers, or send requests until
chat() is called. Provider selection is explicit; there is no hidden fallback
that might send conversation data to another endpoint.

## Deployment boundaries

- llama.cpp is an optional, independently deployed inference server, not a SIMBA
  dependency or a model.
- A GGUF model served by llama.cpp is separate from SIMBA's .simba model format.
- The native SIMBA runtime remains available for .simba artifacts.
- This adapter has no paid API requirement. A local or self-hosted endpoint can
  be used without a paid service. Free hosted endpoints are not guaranteed to be
  available or permanently free.
- Never put provider credentials in source control. Supply tokens through a
  protected environment or secret store.
- HTTPS is recommended for remote endpoints; use loopback HTTP for local servers.

The current adapter is non-streaming and text-chat only. Image/audio routing is
handled by the separate multimodal interfaces.
