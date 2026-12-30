# M9 cross-modal assistant pipeline

`CrossModalAssistant` connects the multimodal router to a caller-provided text
generation function. It can combine a local vision adapter's image observation
and a local speech adapter's transcript into one bounded prompt, then pass that
prompt to the text model for a unified response.

The pipeline:
1. Validates question and modality inputs.
2. Routes image and audio through their registered adapters.
3. Rejects empty observations and bounds combined context.
4. Asks the text model to answer from the supplied observations and state when
   evidence is insufficient.
5. Returns the answer plus the intermediate observations for auditability.

Example:

```python
from simba_core.multimodal import MediaInput, MultimodalRouter
from simba_core.multimodal.local_http import LocalSpeechAdapter, LocalVisionAdapter
from simba_core.multimodal.pipeline import CrossModalAssistant

router = MultimodalRouter([
    LocalVisionAdapter("http://127.0.0.1:8080", "local-vision"),
    LocalSpeechAdapter("http://127.0.0.1:8081", "local-whisper"),
])
assistant = CrossModalAssistant(router, generate_text=your_local_text_model.generate)
result = assistant.answer(
    "Summarize the image and spoken instruction.",
    image=MediaInput("image", "image/png", image_bytes),
    audio=MediaInput("audio", "audio/wav", audio_bytes),
)
print(result.answer)
```

The callback is deliberately injected: SIMBA does not assume every runtime has
the same text-model API. Configure it to a local model for offline processing.
The pipeline performs image description plus speech transcription; it is not a
general acoustic event classifier or native joint vision-language-audio model.
Adapter and pipeline fixture tests do not establish semantic quality. Evaluate
with held-out media and real installed model weights before claiming accuracy.
