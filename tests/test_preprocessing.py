"""Automated tests for image loading, validation, and preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import config
from modules.preprocessing import (
    InvalidImageError,
    load_image_from_bytes,
    load_image_from_path,
    preprocess_image,
    validate_uploaded_file,
)


def _make_sample_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (320, 240)) -> bytes:
    arr = np.full((size[1], size[0], 3), 240, dtype=np.uint8)
    arr[40:120, 60:200] = [30, 60, 120]
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_load_valid_png_and_jpg(tmp_path: Path) -> None:
    png_bytes = _make_sample_image_bytes("PNG")
    jpg_bytes = _make_sample_image_bytes("JPEG")

    img_png = load_image_from_bytes(png_bytes, "doc.png")
    img_jpg = load_image_from_bytes(jpg_bytes, "doc.jpg")

    assert img_png.mode == "RGB"
    assert img_png.size == (320, 240)
    assert img_jpg.mode == "RGB"

    disk_path = tmp_path / "sample.jpg"
    disk_path.write_bytes(jpg_bytes)
    loaded_from_disk = load_image_from_path(disk_path)
    assert loaded_from_disk.size == (320, 240)


def test_invalid_image_handling() -> None:
    # Unsupported extension
    ok, msg = validate_uploaded_file("document.pdf", b"%PDF-1.4")
    assert not ok
    assert "Unsupported file format" in msg

    # Empty bytes
    ok, msg = validate_uploaded_file("empty.png", b"")
    assert not ok
    assert "empty" in msg.lower()

    # Corrupted bytes
    with pytest.raises(InvalidImageError):
        load_image_from_bytes(b"not-a-real-image-payload", "corrupt.jpg")

    # Oversized file
    too_large = b"a" * (config.MAX_FILE_SIZE_BYTES + 1)
    ok, msg = validate_uploaded_file("huge.jpg", too_large)
    assert not ok
    assert "exceeds" in msg.lower()

    # Missing path
    with pytest.raises(InvalidImageError):
        load_image_from_path("non_existent_doc_12345.png")


def test_preprocess_image_outputs() -> None:
    img_bytes = _make_sample_image_bytes("JPEG", size=(800, 600))
    img = load_image_from_bytes(img_bytes, "test.jpeg")

    result = preprocess_image(img)

    assert result["original_size"] == (800, 600)
    assert result["analysis_size"] == config.ANALYSIS_SIZE
    assert result["resized_rgb"].shape == (config.ANALYSIS_SIZE[1], config.ANALYSIS_SIZE[0], 3)
    assert result["gray"].shape == (config.ANALYSIS_SIZE[1], config.ANALYSIS_SIZE[0])
    assert result["normalized_gray"].dtype == np.float32
    assert 0.0 <= float(result["normalized_gray"].min()) <= float(result["normalized_gray"].max()) <= 1.0
    assert result["quality"]["laplacian_variance"] >= 0.0
    assert result["noise"]["noise_mean"] >= 0.0
