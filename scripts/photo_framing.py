"""Align legacy diagrams whose original crops are baked into the JPEGs."""

from math import ceil
from pathlib import Path

from PIL import Image

# Pose order. Axle x, y (JPEG pixels) and pixels per observation unit,
# fitted from the pivot, plate and contact marks on the published overlays.
# Remove the entry when replacing a sequence with fixed-viewport renders.
PHOTO_FRAMES = {
    "hammer-strength-ground-base-combo-twist": [
        (512.8, 627.0, 1.0632), (545.0, 623.1, 1.1254), (570.7, 651.7, 1.1772),
        (559.9, 677.7, 1.2870), (521.0, 656.0, 1.149), (480.8, 647.8, 1.0015),
    ],
    "hammer-strength-iso-lateral-super-incline-press": [
        (660.5, 90.0, 1.3480), (660.3, 85.7, 1.2868),
        (660.0, 85.0, 1.2791), (660.2, 124.3, 1.3080),
    ],
    "hammer-strength-iso-lateral-wide-chest": [
        (594.4, 102.4, .9979), (605.3, 106.5, .9945), (600.0, 116.5, 1.041),
        (611.0, 125.9, 1.0953), (631.6, 140.0, 1.2051),
    ],
    "hammer-strength-plate-loaded-v-squat": [
        (660.3, 349.0, 1.6389), (659.4, 460.1, 1.8159), (642.1, 491.5, 1.8192),
    ],
}


def align_photos(folder: Path):
    """Pad only the temporary site copies. Keep every annotation in view."""
    for slug, frames in PHOTO_FRAMES.items():
        paths = sorted((folder / slug).glob("pose-*.jpg"))
        if not paths:
            continue
        scale = min(px for _, _, px in frames)
        layout = []
        for path, (x, y, px) in zip(paths, frames, strict=True):
            with Image.open(path) as image:
                ratio = scale / px
                layout.append((x * ratio, y * ratio, image.width * ratio, image.height * ratio))
        left = max(x for x, _, _, _ in layout)
        top = max(y for _, y, _, _ in layout)
        width = ceil(left + max(w - x for x, _, w, _ in layout))
        height = ceil(top + max(h - y for _, y, _, h in layout))
        for path, (x, y, w, h) in zip(paths, layout):
            canvas = Image.new("RGB", (width, height), "white")
            with Image.open(path) as image:
                frame = image.resize((round(w), round(h)), Image.Resampling.LANCZOS)
                canvas.paste(frame, (round(left - x), round(top - y)))
            canvas.save(path, quality=95, subsampling=0)
