"""Small UI helpers kept independent of Streamlit for easy testing."""

from __future__ import annotations

from typing import BinaryIO

from PIL import Image, UnidentifiedImageError


def open_uploaded_image(uploaded_file: BinaryIO | None) -> Image.Image | None:
    """Load a user upload safely; extensions alone do not guarantee a valid image."""
    if uploaded_file is None:
        return None
    try:
        with Image.open(uploaded_file) as source:
            return source.convert("RGB")
    except (UnidentifiedImageError, OSError, AttributeError, TypeError, ValueError):
        return None
