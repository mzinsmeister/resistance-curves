#!/usr/bin/env python3
"""Render annotated force-diagram evidence images for every observation-based machine."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from resistance_curves.mechanics import estimate
from resistance_curves.report import draw_force_diagram, stroke_viewport
from scripts.illustrations import ILLUSTRATED, prepare_illustrations, register_illustrations


def find_pose_views(slug, pose_count):
    candidates = [
        ROOT / "work" / slug / "reviewed-poses",
        ROOT / "work" / slug / "poses",
        ROOT / "work" / slug / "session",
        ROOT / "work" / slug,
    ]
    if slug == "innerscene-inclined-leg-press":
        candidates.insert(0, ROOT / "work/innerscene/session")
    elif slug == "hammer-strength-preacher-curl":
        candidates.insert(0, ROOT / "work/pl-bi-manufacturer")
    for folder in candidates:
        if not folder.is_dir():
            continue
        imgs = sorted(folder.glob("pose-*.jpg")) + sorted(folder.glob("pose-*.png"))
        imgs = sorted(set(imgs))
        if len(imgs) == pose_count:
            return imgs
    model_view = ROOT / "site/static/model-views" / f"{slug}.jpg"
    if pose_count == 1 and model_view.is_file():
        return [model_view]
    return [None] * pose_count


def image_bounds(path):
    """Ignore white letterboxing without recentering each pose individually."""
    with Image.open(path) as image:
        mask = image.convert("L").point(lambda value: 255 if value < 248 else 0)
        box = mask.getbbox() or (0, 0, image.width, image.height)
        return tuple(v * 1000 / size for v, size in zip(box, image.size * 2))


def render_all(force=False, *, slugs=(), schematic=False, paths=False):
    for path in sorted((ROOT / "catalog/machines").glob("*.json")):
        slug = path.stem
        if slugs and slug not in slugs:
            continue
        record = json.loads(path.read_text())
        if "observation" not in record:
            continue
        obs = record["observation"]
        poses = obs.get("poses", [])
        if not poses:
            continue
        out_dir = ROOT / "site/static/evidence" / slug
        illustrated = slug in ILLUSTRATED
        views = [None] * len(poses) if schematic or illustrated else find_pose_views(slug, len(poses))
        # Skip if existing evidence images are present and we have no local photo views to re-render
        existing = sorted(out_dir.glob("pose-*.jpg")) if out_dir.is_dir() else []
        if not (force or schematic) and len(existing) == len(poses) and all(v is None for v in views):
            continue
        result = estimate(obs, record["plate_kg"])
        out_dir.mkdir(parents=True, exist_ok=True)
        # Replace an evidence set only after every new pose rendered successfully.
        with TemporaryDirectory(dir=out_dir) as temporary:
            viewport = None
            if illustrated:
                poses = register_illustrations(poses)
                views, viewport = prepare_illustrations(slug, poses, Path(temporary))
            elif len(poses) > 1:
                viewport = stroke_viewport(poses, (image_bounds(v) for v in views if v))
            for idx, (pose, view, meta) in enumerate(zip(poses, views, result["poses"]), 1):
                draw_force_diagram(
                    pose, result["mechanism"], view, Path(temporary) / f"pose-{idx:03}.jpg",
                    pose_index=idx, pose_meta=meta, jpeg_quality=88,
                    stroke=poses if paths else (), viewport=viewport,
                )
            updated = set()
            for image in Path(temporary).glob("pose-*.jpg"):
                updated.add(image.replace(out_dir / image.name))
            for old in set(existing) - updated:
                old.unlink()
        src_note = "illustrations" if illustrated else "views" if any(views) else "schematic"
        print(f"Rendered {len(poses)} force diagram(s) for {slug} ({src_note})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("slugs", nargs="*", help="Limit rendering to these machine IDs.")
    parser.add_argument("--force", action="store_true", help="Replace evidence even without local views.")
    parser.add_argument("--schematic", action="store_true", help="Use illustrations where available and omit source photos.")
    parser.add_argument("--paths", action="store_true", help="Trace the stroke for registered, same-scale poses.")
    render_all(**vars(parser.parse_args()))
