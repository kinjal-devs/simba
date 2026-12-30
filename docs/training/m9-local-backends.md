# M9 local multimodal backends

SIMBA's multimodal router can now be connected to separately installed local
model servers without sending media off-device. The adapters use only Python's
standard library and reject non-loopback endpoints and redirects.

## Supported local endpoint contracts

- Vision: OpenAI-compatible `POST /v1/chat/completions` with an image data URI.
- Speech recognition: multipart `POST /v1/audio/transcriptions`, returning JSON
  with a non-empty `text` field.
- Speech generation: JSON `POST /v1/audio/speech`, returning audio bytes.

A backend must be bound to `localhost`, `127.0.0.1`, or `::1`. The adapters
do not start servers, download model weights, or assume a particular model is
installed. The vision server must support image inputs; the speech server must
implement the relevant transcription and/or speech-generation route.

## Example

```python
from simba_core.multimodal import MediaInput, MultimodalRouter
from simba_core.multimodal.local_http import LocalSpeechAdapter, LocalVisionAdapter

vision = LocalVisionAdapter(
    "http://127.0.0.1:8080", model="your-local-vision-model",
    prompt="Describe the image and identify visible text.",
)
speech = LocalSpeechAdapter(
    "http://127.0.0.1:8081", stt_model="your-local-whisper-model",
    tts_model="your-local-tts-model",
)
router = MultimodalRouter([vision, speech])

description = router.process(MediaInput("image", "image/png", image_bytes)).content
transcript = router.process(MediaInput("audio", "audio/wav", audio_bytes)).content
spoken_audio = speech.synthesize("SIMBA response", response_format="wav")
```

## Security and limits

- Only loopback HTTP endpoints are accepted; HTTPS and LAN/remote endpoints are
  deliberately rejected to prevent accidental media transmission.
- Redirects are rejected, so a local server cannot redirect media to a remote host.
- Request and response sizes are bounded. The shared router also enforces its
  configured input size limit.
- Model identifiers are labels supplied by the caller; adapters never fetch them.
- Do not expose the local model server to a LAN or the public internet.

## Honest capability boundary

These adapters provide real inference only when connected to compatible, running
local model servers with actual model weights. Unit tests use mocked HTTP responses
to verify request construction and safety; they do not prove semantic model quality.
Cross-modal reasoning still requires feeding returned image descriptions or audio
transcripts into SIMBA's text/agent layer and evaluating the complete workflow.

Android app packaging, camera/microphone lifecycle integration, NDK installation,
and on-device model acceptance remain separate device work and are not claimed as
complete by these Python adapters.
