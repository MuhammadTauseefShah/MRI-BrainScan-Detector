"""Regression tests for Streamlit's graceful recovery paths."""

from __future__ import annotations

from io import BytesIO

from PIL import Image
from streamlit.testing.v1 import AppTest


def png_bytes() -> bytes:
    content = BytesIO()
    Image.new("RGB", (32, 32), (120, 80, 40)).save(content, format="PNG")
    return content.getvalue()


def test_app_explains_when_checkpoint_is_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("MRI_MODEL_PATH", str(tmp_path / "missing.pt"))
    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception
    assert "No trained checkpoint found" in app.info[0].value


def test_app_handles_a_corrupt_checkpoint_after_upload(monkeypatch, tmp_path):
    checkpoint = tmp_path / "broken.pt"
    checkpoint.write_bytes(b"not a pytorch checkpoint")
    monkeypatch.setenv("MRI_MODEL_PATH", str(checkpoint))
    app = AppTest.from_file("app.py").run(timeout=30)
    app.file_uploader[0].upload("scan.png", png_bytes(), "image/png").run(timeout=30)
    assert not app.exception
    assert "could not be loaded" in app.error[0].value
