"""Synthetic document dataset generator for DocuGuard AI.

Generates document-like synthetic templates (invoices, certificates, forms), splits
source templates into independent train/test pools BEFORE creating untampered and
tampered variants (preventing data leakage), and extracts forensic features.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

# Ensure project root is importable when executed as `python scripts/generate_dataset.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from modules.feature_extraction import FEATURE_NAMES, extract_features


def _get_font(size: int) -> ImageFont.ImageFont:
    """Load default bitmap/TrueType font safely across platforms."""
    for font_name in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(font_name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _create_base_document_template(
    template_id: int,
    rng: np.random.Generator,
    size: tuple[int, int] = (640, 640),
) -> Image.Image:
    """Render a synthetic document template (invoice, certificate, or form)."""
    w, h = size
    # Subtle off-white paper tint
    base_tint = rng.integers(236, 252, size=3, dtype=np.int16)
    canvas = np.ones((h, w, 3), dtype=np.int16) * base_tint
    # Subtle paper grain
    grain = rng.normal(0.0, 1.8, size=(h, w, 3))
    canvas = np.clip(canvas + grain, 0, 255).astype(np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    doc_style = template_id % 3
    accent_colors = [(22, 58, 112), (30, 78, 140), (15, 45, 90), (40, 65, 95)]
    accent = accent_colors[int(rng.integers(0, len(accent_colors)))]
    ink = (25, 30, 40)
    muted = (95, 105, 120)

    font_title = _get_font(22)
    font_sub = _get_font(14)
    font_body = _get_font(12)

    if doc_style == 0:
        # Invoice / billing statement layout
        draw.rectangle([28, 28, w - 28, 92], fill=accent)
        draw.text((44, 46), f"INVOICE #{1000 + template_id * 7}", fill=(255, 255, 255), font=font_title)
        draw.text((w - 190, 52), f"Date: 2026-{(template_id % 12) + 1:02d}-15", fill=(225, 235, 250), font=font_sub)

        draw.text((40, 115), f"Billed To: Client Account {template_id + 101}", fill=ink, font=font_sub)
        draw.text((40, 138), "Reference: Verification & Forensic Screening Sample", fill=muted, font=font_body)

        # Table header and rows
        y = 180
        draw.rectangle([36, y, w - 36, y + 30], fill=(225, 232, 244), outline=accent, width=1)
        draw.text((48, y + 7), "Item Description", fill=accent, font=font_sub)
        draw.text((380, y + 7), "Qty", fill=accent, font=font_sub)
        draw.text((470, y + 7), "Amount", fill=accent, font=font_sub)

        total_amount = 0.0
        for row_idx in range(5):
            ry = y + 30 + row_idx * 38
            draw.rectangle([36, ry, w - 36, ry + 38], outline=(180, 190, 205), width=1)
            qty = int(rng.integers(1, 9))
            price = float(rng.integers(45, 420))
            total_amount += qty * price
            draw.text((48, ry + 11), f"Service Line Item {row_idx + 1} - Code {template_id}-{row_idx}", fill=ink, font=font_body)
            draw.text((385, ry + 11), str(qty), fill=ink, font=font_body)
            draw.text((470, ry + 11), f"${qty * price:,.2f}", fill=ink, font=font_body)

        # Total box
        ty = y + 240
        draw.rectangle([340, ty, w - 36, ty + 48], fill=(240, 245, 252), outline=accent, width=2)
        draw.text((356, ty + 14), f"TOTAL DUE:  ${total_amount:,.2f}", fill=accent, font=font_sub)

        # Circular stamp
        cx, cy = 140, ty + 95
        draw.ellipse([cx - 42, cy - 42, cx + 42, cy + 42], outline=accent, width=3)
        draw.text((cx - 28, cy - 7), "VERIFIED", fill=accent, font=font_body)

    elif doc_style == 1:
        # Certificate / official letter layout
        draw.rectangle([24, 24, w - 24, h - 24], outline=accent, width=4)
        draw.rectangle([34, 34, w - 34, h - 34], outline=(140, 165, 200), width=1)
        draw.text((130, 66), "CERTIFICATE OF COMPLETION", fill=accent, font=font_title)
        draw.line([(90, 108), (w - 90, 108)], fill=accent, width=2)

        draw.text((70, 145), "This synthetic record confirms document registration for:", fill=muted, font=font_sub)
        draw.text((150, 190), f"Candidate ID: DG-{202600 + template_id}", fill=ink, font=font_title)

        for idx in range(6):
            ly = 250 + idx * 28
            draw.text(
                (70, ly),
                f"Section {idx + 1}: Standardized synthetic text line for forensic evaluation #{template_id * 3 + idx}.",
                fill=ink,
                font=font_body,
            )

        # Signature & seal blocks
        draw.line([(75, 495), (255, 495)], fill=ink, width=2)
        draw.text((90, 505), "Authorized Signatory", fill=muted, font=font_body)
        draw.rectangle([w - 220, 445, w - 65, 530], outline=accent, width=2)
        draw.text((w - 205, 478), f"REG #{template_id:04d}", fill=accent, font=font_sub)

    else:
        # Structured ID / administrative form layout
        draw.rectangle([28, 28, w - 28, h - 28], outline=(120, 135, 160), width=2)
        draw.rectangle([28, 28, w - 28, 84], fill=accent)
        draw.text((48, 44), f"APPLICATION FORM - REF {template_id:03d}", fill=(255, 255, 255), font=font_title)

        # Simulated photo/badge box
        draw.rectangle([48, 110, 178, 260], fill=(210, 222, 238), outline=accent, width=2)
        draw.ellipse([85, 132, 141, 188], fill=(150, 170, 200))
        draw.rectangle([72, 196, 154, 248], fill=(120, 145, 185))

        fields = [
            ("Applicant Ref", f"USR-{1000 + template_id}"),
            ("Department", f"Unit {(template_id % 8) + 1}"),
            ("Issue Year", "2026"),
            ("Status", "ACTIVE"),
        ]
        for idx, (k, v) in enumerate(fields):
            fy = 115 + idx * 38
            draw.text((205, fy), f"{k}:", fill=muted, font=font_sub)
            draw.rectangle([335, fy - 4, w - 48, fy + 24], outline=(170, 180, 195), width=1)
            draw.text((345, fy), v, fill=ink, font=font_sub)

        # Additional form grid
        for row in range(5):
            gy = 305 + row * 48
            draw.rectangle([48, gy, w - 48, gy + 38], fill=(246, 249, 253), outline=(180, 192, 210), width=1)
            draw.text((62, gy + 11), f"Field Entry {row + 1}: Record code {rng.integers(10000, 99999)}", fill=ink, font=font_body)

    return img


def _jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    """Re-encode PIL image through JPEG at the requested quality."""
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def _create_untampered_variant(
    base_img: Image.Image,
    variant_idx: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, str]:
    """Generate a realistic untampered variant (benign compression/lighting variation)."""
    arr = np.array(base_img, dtype=np.float32)
    # Mild global camera/scanner exposure + noise variation
    gain = float(rng.uniform(0.96, 1.03))
    bias = float(rng.uniform(-5.0, 5.0))
    noise = rng.normal(0.0, float(rng.uniform(0.8, 2.2)), size=arr.shape)
    arr = np.clip(arr * gain + bias + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr, mode="RGB")

    # Apply realistic JPEG capture + optional re-save matching tampered pipeline
    capture_q = int(rng.integers(82, 94))
    out = _jpeg_roundtrip(out, quality=capture_q)
    if variant_idx == 0:
        final_q = int(rng.integers(85, 95))
        out = _jpeg_roundtrip(out, quality=final_q)
        return out, f"untampered_jpeg_q{final_q}"
    return out, "untampered_png_resave"


def _create_tampered_variant(
    base_img: Image.Image,
    variant_idx: int,
    rng: np.random.Generator,
) -> tuple[Image.Image, str]:
    """Generate a controlled synthetic manipulation (patch splice, copy-move, or local edit)."""
    # Simulate source document saved once as JPEG before manipulation
    source_quality = int(rng.integers(82, 93))
    working = _jpeg_roundtrip(base_img, quality=source_quality)
    arr = np.array(working, dtype=np.uint8).copy()
    h, w = arr.shape[:2]

    if variant_idx == 0:
        # Manipulation A: Spliced/altered text patch compressed at a different JPEG quality
        patch_w = int(rng.integers(130, 210))
        patch_h = int(rng.integers(48, 82))
        px = int(rng.integers(60, w - patch_w - 60))
        py = int(rng.integers(120, h - patch_h - 80))

        patch_img = Image.new("RGB", (patch_w, patch_h), color=(248, 248, 250))
        p_draw = ImageDraw.Draw(patch_img)
        font = _get_font(16)
        p_draw.rectangle([2, 2, patch_w - 3, patch_h - 3], outline=(210, 215, 225), width=1)
        p_draw.text((12, patch_h // 3), f"MODIFIED ${rng.integers(1000, 9999)}", fill=(20, 25, 35), font=font)

        # Save patch at lower JPEG quality + slightly higher noise before splicing
        patch_jpeg = _jpeg_roundtrip(patch_img, quality=int(rng.integers(45, 68)))
        p_arr = np.array(patch_jpeg, dtype=np.float32)
        p_arr = np.clip(p_arr + rng.normal(0.0, 4.5, size=p_arr.shape), 0, 255).astype(np.uint8)
        arr[py : py + patch_h, px : px + patch_w] = p_arr
        tamper_type = "spliced_altered_patch"
    else:
        # Manipulation B: Copy-move duplication + localized brightness/contrast shift
        box_w = int(rng.integers(85, 130))
        box_h = int(rng.integers(65, 95))
        sx = int(rng.integers(40, w // 2 - 20))
        sy = int(rng.integers(90, h // 2 - 20))
        dx = int(rng.integers(w // 2, w - box_w - 40))
        dy = int(rng.integers(h // 2, h - box_h - 40))

        copied_region = arr[sy : sy + box_h, sx : sx + box_w].astype(np.float32)
        # Paste duplicated region into new location
        arr[dy : dy + box_h, dx : dx + box_w] = np.clip(copied_region, 0, 255).astype(np.uint8)

        # Also apply a localized brightness/noise perturbation on another small block
        bx = int(rng.integers(50, w - 160))
        by = int(rng.integers(110, h - 90))
        sub = arr[by : by + 55, bx : bx + 110].astype(np.float32)
        sub = np.clip(sub * 1.12 + rng.normal(12.0, 5.0, size=sub.shape), 0, 255).astype(np.uint8)
        arr[by : by + 55, bx : bx + 110] = sub
        tamper_type = "copy_move_and_local_edit"

    composed = Image.fromarray(arr, mode="RGB")
    if variant_idx == 0:
        final_img = _jpeg_roundtrip(composed, quality=int(rng.integers(85, 95)))
    else:
        final_img = composed
    return final_img, tamper_type


def generate_synthetic_dataset(
    num_templates: int = config.NUM_SYNTHETIC_TEMPLATES,
    seed: int = config.RANDOM_SEED,
    save_images: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic dataset with template-level train/test splitting.

    Returns:
        Tuple of (manifest_df, features_df).
    """
    rng = np.random.default_rng(seed)

    template_ids = np.arange(num_templates)
    rng.shuffle(template_ids)
    split_idx = int(round(num_templates * config.TRAIN_TEMPLATE_RATIO))
    train_templates = set(template_ids[:split_idx].tolist())

    config.DATASET_DIR.mkdir(parents=True, exist_ok=True)
    if save_images:
        for split_name in ("train", "test"):
            for cls_name in ("untampered", "tampered"):
                (config.SYNTHETIC_IMAGES_DIR / split_name / cls_name).mkdir(
                    parents=True, exist_ok=True
                )

    manifest_rows: list[dict[str, object]] = []
    feature_rows: list[dict[str, object]] = []

    for template_id in range(num_templates):
        split_name = "train" if template_id in train_templates else "test"
        base_img = _create_base_document_template(template_id, rng)

        # Generate 2 untampered and 2 tampered variants per template (format-balanced: 1 jpg + 1 png each)
        variants: list[tuple[int, Image.Image, str, str]] = []
        for v_idx in range(2):
            ext = "png" if v_idx == 1 else "jpg"
            img_u, desc_u = _create_untampered_variant(base_img, v_idx, rng)
            variants.append((0, img_u, desc_u, ext))

            img_t, desc_t = _create_tampered_variant(base_img, v_idx, rng)
            variants.append((1, img_t, desc_t, ext))

        for idx, (label, img_obj, variant_desc, ext) in enumerate(variants):
            cls_name = "tampered" if label == 1 else "untampered"
            sample_id = f"tpl_{template_id:03d}_v{idx}_{cls_name}"
            rel_path = f"images/{split_name}/{cls_name}/{sample_id}.{ext}"
            full_path = config.DATASET_DIR / rel_path

            if save_images:
                img_obj.save(full_path)

            features, _ = extract_features(img_obj)

            manifest_rows.append(
                {
                    "sample_id": sample_id,
                    "template_id": template_id,
                    "split": split_name,
                    "label": label,
                    "variant_type": variant_desc,
                    "relative_path": rel_path,
                }
            )

            feat_row: dict[str, object] = {
                "sample_id": sample_id,
                "template_id": template_id,
                "split": split_name,
                "label": label,
                "variant_type": variant_desc,
            }
            for fname in FEATURE_NAMES:
                feat_row[fname] = features[fname]
            feature_rows.append(feat_row)

    manifest_df = pd.DataFrame(manifest_rows)
    features_df = pd.DataFrame(feature_rows)

    manifest_df.to_csv(config.DATASET_METADATA_PATH, index=False)
    features_df.to_csv(config.DATASET_FEATURES_PATH, index=False)
    return manifest_df, features_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DocuGuard AI synthetic dataset.")
    parser.add_argument(
        "--templates",
        type=int,
        default=config.NUM_SYNTHETIC_TEMPLATES,
        help="Number of independent document templates to synthesize.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed for reproducibility.",
    )
    args = parser.parse_args()

    print(f"Generating synthetic dataset with {args.templates} independent templates...")
    manifest_df, features_df = generate_synthetic_dataset(
        num_templates=args.templates,
        seed=args.seed,
    )
    train_count = int((features_df["split"] == "train").sum())
    test_count = int((features_df["split"] == "test").sum())
    print(f"Dataset generated successfully: {len(manifest_df)} total samples.")
    print(f"  Train samples: {train_count} | Test samples: {test_count}")
    print(f"  Manifest saved to: {config.DATASET_METADATA_PATH}")
    print(f"  Features saved to: {config.DATASET_FEATURES_PATH}")


if __name__ == "__main__":
    main()
