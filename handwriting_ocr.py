"""Full handwriting recognition module (letters, words, numbers, multi-line notes).
Uses adaptive paper/shadow cleanup, OpenCV line segmentation, and Microsoft TrOCR
(microsoft/trocr-small-handwritten) running on PyTorch.
"""
import os
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')

import numpy as np
import cv2
from PIL import Image, ImageOps

_PROCESSOR = None
_MODEL = None
MODEL_ID = os.environ.get('TROCR_MODEL_ID', 'microsoft/trocr-small-handwritten')


def get_trocr():
    """Lazy-load and cache TrOCR processor and model."""
    global _PROCESSOR, _MODEL
    if _PROCESSOR is None or _MODEL is None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        _PROCESSOR = TrOCRProcessor.from_pretrained(MODEL_ID, use_fast=False)
        _MODEL = VisionEncoderDecoderModel.from_pretrained(MODEL_ID)
        _MODEL.eval()
    return _PROCESSOR, _MODEL


def clean_handwriting_image(image):
    """Normalize any handwriting image (canvas, paper photo, scan) to dark ink on clean white background."""
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))

    if image.mode in ('RGBA', 'LA'):
        alpha = np.array(image.split()[-1])
        # Pick a background that contrasts with the visible ink
        rgba = image.convert('RGBA')
        visible = alpha > 0
        light_ink = visible.any() and np.median(np.asarray(rgba.convert('L'))[visible]) > 127
        rgb = Image.new('RGB', image.size, (0, 0, 0) if light_ink else (255, 255, 255))
        rgb.paste(rgba, mask=rgba.split()[-1])
        image = rgb if alpha.max() > 0 else image.convert('RGB')
    else:
        image = image.convert('RGB')

    gray = np.asarray(ImageOps.grayscale(image), dtype=np.uint8)

    # Detect polarity from borders: if dark background (e.g. black canvas), invert to white paper
    borders = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if np.median(borders) < 127:
        gray = 255 - gray

    # Estimate smooth paper background via morphological closing so shadows/gradients are removed
    h, w = gray.shape
    k = max(15, (min(h, w) // 12) | 1)
    k = min(k, 61)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    bg = np.maximum(bg, 1)

    # Normalize illumination: ink stays dark, paper becomes ~255
    norm = np.clip((gray.astype(np.float32) / bg.astype(np.float32)) * 255.0, 0, 255).astype(np.uint8)

    # Stretch contrast slightly to sharpen faint pen/pencil strokes
    p_low = float(np.percentile(norm, 2))
    p_high = float(np.percentile(norm, 90))
    if p_high - p_low > 20.0:
        norm = np.clip((norm.astype(np.float32) - p_low) / (p_high - p_low) * 255.0, 0, 255).astype(np.uint8)

    return Image.fromarray(norm).convert('RGB')


def segment_lines(cleaned_rgb, min_line_height=12):
    """Split a multi-line handwritten image into individual line images using horizontal projection."""
    gray = np.asarray(ImageOps.grayscale(cleaned_rgb), dtype=np.uint8)
    # Ink mask (dark pixels on light background)
    inv = 255 - gray
    _, binary = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Remove tiny noise specks
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean_bin = np.zeros_like(binary)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= 6:
            clean_bin[labels == lbl] = 255

    # Horizontal projection: number of ink pixels per row
    row_proj = (clean_bin > 0).sum(axis=1)
    if row_proj.max() == 0:
        return []

    # Smooth slightly to bridge small vertical gaps (e.g. dotted 'i', 'j')
    row_thresh = max(2, int(row_proj.max() * 0.03))
    in_line = row_proj >= row_thresh

    # Merge tiny vertical gaps (< 6 px) within the same line
    gap_limit = 6
    gap_count = 0
    for r in range(len(in_line)):
        if not in_line[r]:
            gap_count += 1
        else:
            if 0 < gap_count <= gap_limit and r - gap_count > 0:
                in_line[r - gap_count:r] = True
            gap_count = 0

    lines = []
    start = None
    h, w = gray.shape
    for r, active in enumerate(in_line):
        if active and start is None:
            start = r
        elif not active and start is not None:
            if r - start >= min_line_height:
                lines.append((start, r))
            start = None
    if start is not None and h - start >= min_line_height:
        lines.append((start, h))

    if not lines:
        # Fallback: crop entire foreground bounding box
        ys, xs = np.where(clean_bin > 0)
        if len(xs) == 0:
            return []
        lines = [(int(ys.min()), int(ys.max()) + 1)]

    line_crops = []
    arr = np.asarray(cleaned_rgb)
    for y1, y2 in lines:
        band_bin = clean_bin[y1:y2, :]
        xs = np.where(band_bin.sum(axis=0) > 0)[0]
        if len(xs) == 0:
            continue
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        pad_y = max(8, int((y2 - y1) * 0.15))
        pad_x = max(12, int((y2 - y1) * 0.25))
        cy1 = max(0, y1 - pad_y)
        cy2 = min(h, y2 + pad_y)
        cx1 = max(0, x1 - pad_x)
        cx2 = min(w, x2 + pad_x)
        crop = Image.fromarray(arr[cy1:cy2, cx1:cx2])
        # Add clean white border so TrOCR doesn't clip edge characters
        padded = ImageOps.expand(crop, border=16, fill=(255, 255, 255))
        line_crops.append(padded)

    return line_crops


def recognize_handwriting(image, max_new_tokens=64):
    """Recognize full handwritten text (single or multi-line) from an image.

    Returns a dict with:
      - 'text': full recognized text (lines joined by newline)
      - 'lines': list of {'text': str, 'image': PIL.Image}
      - 'cleaned_image': PIL.Image
    """
    import torch

    cleaned = clean_handwriting_image(image)
    line_images = segment_lines(cleaned)
    if not line_images:
        return {'text': '', 'lines': [], 'cleaned_image': cleaned}

    proc, model = get_trocr()
    results = []
    with torch.no_grad():
        for line_img in line_images:
            pixel_values = proc(images=line_img, return_tensors='pt').pixel_values
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=max_new_tokens,
                num_beams=4,
                early_stopping=True,
            )
            line_text = proc.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
            results.append({'text': line_text, 'image': line_img})

    full_text = '\n'.join(item['text'] for item in results if item['text'])
    return {
        'text': full_text,
        'lines': results,
        'cleaned_image': cleaned,
    }
