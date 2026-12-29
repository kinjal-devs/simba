import json
import zipfile

import pytest

from simba_core.tokenizer import BPETrainer
from simba_core.training.release import create_release_bundle


def test_release_bundle_contains_manifest_and_checksums(tmp_path):
    tokenizer = BPETrainer(vocab_size=260).train(["hello world"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    model_path = tmp_path / "model.simba"
    model_path.write_bytes(b"SIMBA01\0" + b"test")
    output = create_release_bundle(model_path, tokenizer_path, tmp_path / "release.zip")
    with zipfile.ZipFile(output) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["tokenizer_vocab_size"] == 260
        assert "MODEL_CARD.md" in archive.namelist()
        assert manifest["model_sha256"]


def test_release_bundle_rejects_non_simba_artifact(tmp_path):
    tokenizer = BPETrainer(vocab_size=260).train(["hello"])
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    model_path = tmp_path / "bad.bin"
    model_path.write_bytes(b"not a model")
    with pytest.raises(ValueError):
        create_release_bundle(model_path, tokenizer_path, tmp_path / "release.zip")
