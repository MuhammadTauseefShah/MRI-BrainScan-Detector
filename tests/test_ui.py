from io import BytesIO

from PIL import Image

from mri_classifier.ui import open_uploaded_image


def test_open_uploaded_image_returns_rgb_image():
    source = BytesIO()
    Image.new("L", (12, 8), 100).save(source, format="PNG")
    source.seek(0)
    image = open_uploaded_image(source)
    assert image is not None
    assert image.mode == "RGB"
    assert image.size == (12, 8)


def test_open_uploaded_image_rejects_corrupt_content():
    assert open_uploaded_image(BytesIO(b"not an image")) is None


def test_open_uploaded_image_accepts_missing_upload():
    assert open_uploaded_image(None) is None
