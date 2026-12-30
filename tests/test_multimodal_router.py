import pytest

from simba_core.multimodal.router import MediaInput, MultimodalRouter


class FakeImage:
    name = "test-image"
    modality = "image"

    def process(self, item):
        return {"size": len(item.data)}


class FakeAudio:
    name = "test-audio"
    modality = "audio"

    def process(self, item):
        return {"size": len(item.data)}


def test_image_and_audio_routes():
    image = MultimodalRouter([FakeImage()]).process(MediaInput("image", "image/png", b"png"))
    audio = MultimodalRouter([FakeAudio()]).process(MediaInput("audio", "audio/wav", b"RIFF"))
    assert image.backend == "test-image" and audio.modality == "audio"


def test_invalid_mime_missing_adapter_and_size_limit():
    with pytest.raises(ValueError):
        MultimodalRouter().process(MediaInput("image", "audio/wav", b"x"))
    with pytest.raises(RuntimeError):
        MultimodalRouter().process(MediaInput("image", "image/png", b"x"))
    with pytest.raises(ValueError):
        MultimodalRouter([FakeImage()], max_bytes=2).process(MediaInput("image", "image/png", b"abc"))
