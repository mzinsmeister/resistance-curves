"""Static force plots and collision-free annotated force-diagram overlays."""

from math import atan2, cos, degrees, dist, hypot, pi, sin
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.patheffects as pe
import numpy as np
from PIL import Image

from .anatomy import LANDMARKS
from .curves import evaluate_curve
from .mechanics import FIELDS, moment_arm, rail_coordinates

ROTARY = FIELDS.keys() - {"sled"}

# High-contrast, colorblind-friendly engineering palette for force diagrams.
C_LOAD = "#38bdf8"     # Sky cyan: load arm, plates, gravity
C_LOAD_TXT = "#0284c7" # Deeper cyan for white pill text readability
C_OUT = "#f59e0b"      # Amber: output/contact arm, contact force
C_OUT_TXT = "#b45309"  # Deeper amber for white pill text
C_BELT = "#ec4899"     # Magenta: taut belt span & belt moment arms
C_PIVOT = "#ef4444"    # Crimson: fixed axles / pivots
C_PIVOT_TXT = "#dc2626"
C_ANAT = "#10b981"     # Emerald: anatomical joint & limb segments
C_ANAT_TXT = "#047857"
C_SCALE = "#8b5cf6"    # Violet: metric reference scale bar

HALO = [pe.Stroke(linewidth=5.2, foreground="#0f172a", alpha=0.72), pe.Normal()]
HALO_THIN = [pe.Stroke(linewidth=3.4, foreground="#0f172a", alpha=0.68), pe.Normal()]


def _unit(dx, dy):
    length = hypot(dx, dy)
    if length < 1e-9:
        return 0.0, 0.0
    return dx / length, dy / length


def _project_on_line(point, start, end):
    dx, dy = end[0] - start[0], end[1] - start[1]
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return start
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / denom
    return (start[0] + t * dx, start[1] + t * dy)


def _detect_viewport(photo_arr, active_points):
    """Trim pure-white letterbox margins and gently zoom if landmarks are tightly clustered."""
    h, w = photo_arr.shape[:2]
    # Detect non-white rows/cols (ImageOps.pad fills with 255)
    non_white = (photo_arr < 248).any(axis=2)
    rows = np.where(non_white.any(axis=1))[0]
    cols = np.where(non_white.any(axis=0))[0]
    if len(rows) > 40 and len(cols) > 40:
        y0, y1 = float(rows[0]) * 1000.0 / h, float(rows[-1] + 1) * 1000.0 / h
        x0, x1 = float(cols[0]) * 1000.0 / w, float(cols[-1] + 1) * 1000.0 / w
    else:
        x0, y0, x1, y1 = 0.0, 0.0, 1000.0, 1000.0

    # Ensure every active point stays comfortably inside the crop
    if active_points:
        pxs = [p[0] for p in active_points]
        pys = [p[1] for p in active_points]
        lx0, lx1 = min(pxs), max(pxs)
        ly0, ly1 = min(pys), max(pys)
        x0 = min(x0, max(0.0, lx0 - 65))
        x1 = max(x1, min(1000.0, lx1 + 65))
        y0 = min(y0, max(0.0, ly0 - 65))
        y1 = max(y1, min(1000.0, ly1 + 65))

        # Gently zoom in on wide shots where the mechanism fills <48% of the photo width
        vw, vh = x1 - x0, y1 - y0
        lw, lh = lx1 - lx0, ly1 - ly0
        if lw < 0.44 * vw and lh < 0.56 * vh and vw > 550:
            cx, cy = (lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0
            target_span = max(lw * 2.55, lh * 2.15, 480.0)
            target_w = min(vw, max(target_span, 520.0))
            target_h = min(vh, max(target_span * (vh / vw), 440.0))
            nx0 = max(x0, min(x1 - target_w, cx - target_w / 2.0))
            ny0 = max(y0, min(y1 - target_h, cy - target_h / 2.0))
            x0, x1 = nx0, nx0 + target_w
            y0, y1 = ny0, ny0 + target_h

    return x0, x1, y0, y1


def stroke_viewport(poses, image_bounds):
    """Frame the union of the artwork and landmarks once, in 1000 px coordinates.

    Input boxes are (left, top, right, bottom). Return Matplotlib axis limits.
    Keeping both limits fixed also fixes the scale inside a square output image.
    """
    boxes = list(image_bounds)
    keys = set(LANDMARKS).union(*FIELDS.values(), ("pull_toward", "secondary_plates",
                                                  "observed_plate_center", "arm_pad"))
    for pose in poses:
        for key in keys.intersection(pose):
            x, y = pose[key]
            boxes.append((x, y, x, y))
    left, top, right, bottom = zip(*boxes)
    span = min(max(right) - min(left), max(bottom) - min(top))
    # Reserve room for arrows across the entire stroke. A swivel's force
    # arrow lies between the mount and the hand, already inside the drawing.
    reach = .22 * span
    for pose in poses:
        if "grip" in pose and "pull_toward" not in pose:
            x, y = pose["grip"]
            boxes.append((x - reach, y - reach, x + reach, y + reach))
        if "roller" in pose:
            x, y = pose["roller"]
            radius = reach * dist(pose["pivot"], pose["grip"]) / dist(pose["pivot"], pose["roller"])
            boxes.append((x - radius, y - radius, x + radius, y + radius))
        for key in ("plates", "secondary_plates", "observed_plate_center"):
            if key in pose:
                x, y = pose[key]
                boxes.append((x, y, x, y + reach))
    left, top, right, bottom = zip(*boxes)
    margin = .06 * span
    viewport = (min(left) - margin, max(right) + margin,
                min(top) - 2 * margin, max(bottom) + 2 * margin)
    return viewport


def _box_overlap_area(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _point_to_seg_dist(px, py, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    denom = dx * dx + dy * dy
    if denom < 1e-9:
        return hypot(px - a[0], py - a[1])
    t = max(0.0, min(1.0, ((px - a[0]) * dx + (py - a[1]) * dy) / denom))
    return hypot(px - (a[0] + t * dx), py - (a[1] + t * dy))


def _place_labels(ax, items, segments, dots, viewport, hud_boxes):
    """Place non-overlapping label pills radially outward from mechanism with leader lines."""
    x0, x1, y0, y1 = viewport
    vw, vh = x1 - x0, y1 - y0
    span = min(vw, vh)
    margin_x, margin_y = vw * 0.025, vh * 0.032

    if dots:
        cx = sum(p[0] for p in dots) / len(dots)
        cy = sum(p[1] for p in dots) / len(dots)
    else:
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    placed = list(hud_boxes)
    char_w = vw * 0.0112
    pad_w = vw * 0.026
    box_h = vh * 0.044

    # 16 candidate directions around the clock
    angles = [2.0 * pi * k / 16.0 for k in range(16)]
    radii = [span * f for f in (0.075, 0.115, 0.16, 0.21, 0.27)]

    for item in items:
        ax_pt = item["point"]
        text = item["text"]
        color = item["color"]
        pref = item.get("prefer")

        bw = max(vw * 0.055, len(text) * char_w + pad_w)
        bh = box_h

        # Preferred outward vector away from mechanism center
        if pref is not None:
            ux, uy = _unit(pref[0], pref[1])
        else:
            ux, uy = _unit(ax_pt[0] - cx, ax_pt[1] - cy)
            if ux == 0.0 and uy == 0.0:
                ux, uy = 1.0, -0.5

        best_score = float("inf")
        best_center = (ax_pt[0] + ux * span * 0.09, ax_pt[1] + uy * span * 0.09)

        for r in radii:
            for ang in angles:
                dx, dy = cos(ang), sin(ang)
                # Offset box center so edge clears the anchor cleanly
                bx = ax_pt[0] + dx * (r + bw * 0.35)
                by = ax_pt[1] + dy * (r + bh * 0.45)
                box = (bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0)

                score = 0.0
                # Stay strictly inside visible image bounds
                if box[0] < x0 + margin_x:
                    score += 50000.0 + (x0 + margin_x - box[0]) * 500.0
                if box[2] > x1 - margin_x:
                    score += 50000.0 + (box[2] - (x1 - margin_x)) * 500.0
                if box[1] < y0 + margin_y:
                    score += 50000.0 + (y0 + margin_y - box[1]) * 500.0
                if box[3] > y1 - margin_y:
                    score += 50000.0 + (box[3] - (y1 - margin_y)) * 500.0

                # Hard penalty against overlapping any existing label or HUD pill (with breathing gap)
                pad_gap_x, pad_gap_y = vw * 0.010, vh * 0.012
                padded = (box[0] - pad_gap_x, box[1] - pad_gap_y, box[2] + pad_gap_x, box[3] + pad_gap_y)
                for other in placed:
                    area = _box_overlap_area(padded, other)
                    if area > 0.0:
                        score += 20000.0 + area * 8.0

                # Penalize covering landmark dots
                for d in dots:
                    if box[0] - vw * 0.018 <= d[0] <= box[2] + vw * 0.018 and box[1] - vh * 0.018 <= d[1] <= box[3] + vh * 0.018:
                        score += 1800.0

                # Penalize sitting directly on top of force lines
                for s0, s1 in segments:
                    d_seg = _point_to_seg_dist(bx, by, s0, s1)
                    if d_seg < min(bw, bh) * 0.58:
                        score += (min(bw, bh) * 0.58 - d_seg) * 14.0

                # Gentle preference for outward direction & reasonable proximity
                align = dx * ux + dy * uy
                score += (1.0 - align) * 28.0
                score += (r / span) * 180.0

                if score < best_score:
                    best_score = score
                    best_center = (bx, by)

        bx, by = best_center
        final_box = (bx - bw / 2.0, by - bh / 2.0, bx + bw / 2.0, by + bh / 2.0)
        placed.append(final_box)

        # Draw crisp leader line from pill center to exact anchor point
        if hypot(bx - ax_pt[0], by - ax_pt[1]) > span * 0.035:
            ax.plot(
                [ax_pt[0], bx], [ax_pt[1], by],
                color="#ffffff", lw=2.3, alpha=0.85, zorder=9, solid_capstyle="round",
            )
            ax.plot(
                [ax_pt[0], bx], [ax_pt[1], by],
                color=color, lw=1.15, alpha=0.95, zorder=9.5, solid_capstyle="round",
            )

        ax.text(
            bx, by, text,
            fontsize=8.6, fontweight="bold", color=color,
            va="center", ha="center", zorder=11,
            bbox={
                "facecolor": "#ffffff", "alpha": 0.94, "edgecolor": color,
                "linewidth": 1.15, "boxstyle": "round,pad=0.28",
            },
        )


def _arrow(ax, start, end, color, lw=3.0, ms=16, zorder=6):
    # Dark halo underneath for readability on light or dark photos
    bg = FancyArrowPatch(
        start, end,
        arrowstyle=f"-|>,head_length={ms * 0.58},head_width={ms * 0.36}",
        color="#0f172a", alpha=0.65, linewidth=lw + 2.2, zorder=zorder - 0.1, mutation_scale=1.0,
    )
    fg = FancyArrowPatch(
        start, end,
        arrowstyle=f"-|>,head_length={ms * 0.55},head_width={ms * 0.34}",
        color=color, linewidth=lw, zorder=zorder, mutation_scale=1.0,
    )
    ax.add_patch(bg)
    ax.add_patch(fg)


def _visible_load_arm(pose):
    """Translate the load arm into the plane of the photographed plate hub."""
    if "lever_pivot" in pose:
        return pose["lever_pivot"], pose["plates"]
    pivot, plates = pose["pivot"], pose["plates"]
    if "observed_plate_center" not in pose:
        return pivot, plates
    hub = pose["observed_plate_center"]
    axle = [p + h - q for p, h, q in zip(pivot, hub, plates)]
    return axle, hub


def _review_details(fig, photo, points, radius):
    """Keep the original pixels under each crosshair visible beside the annotated view."""
    w, h = fig.get_size_inches()
    side = min(1.95, h / len(points) - 0.30)
    radius = min(radius, side * fig.dpi / 3)
    for i, (title, (x, y)) in enumerate(points):
        cy = 1 - (i + 0.5) / len(points) - 0.08 / h
        inset = fig.add_axes([1 - (side + 0.12) / w, cy - side / (2 * h), side / w, side / h])
        inset.imshow(photo, extent=(0, 1000, 1000, 0))
        inset.axhline(y, color="#facc15", lw=1.2, alpha=0.9)
        inset.axvline(x, color="#facc15", lw=1.2, alpha=0.9)
        inset.scatter([x], [y], facecolors="none", edgecolors=C_PIVOT, linewidth=1.8, s=90, zorder=5)
        inset.set(xlim=(max(0, x - radius), min(1000, x + radius)),
                  ylim=(min(1000, y + radius), max(0, y - radius)), xticks=[], yticks=[])
        for spine in inset.spines.values():
            spine.set_edgecolor("#facc15")
            spine.set_linewidth(1.8)
        inset.set_title(title, fontsize=7.5, fontweight="bold", color="#f8fafc",
                        backgroundcolor="#0f172a", pad=2)


def register_rail(source, target, point):
    """Map a point between views using both ends of a fixed rail."""
    along, across = rail_coordinates(source, point)
    dx, dy = np.subtract(target["rail_high"], target["rail_low"])
    return np.add(target["rail_low"], [along * dx - across * dy, along * dy + across * dx])


def _stroke_paths(poses, pose):
    """Register paths to the current guide or the appropriate stationary bearing."""
    for key, color in (("plates", C_LOAD_TXT), ("secondary_plates", C_LOAD_TXT),
                       ("grip", C_OUT_TXT), ("pull_toward", C_BELT), ("arm_pad", C_OUT_TXT),
                       ("roller", C_OUT_TXT), ("crank_upper", C_BELT), ("crank_lower", C_BELT),
                       ("rod_upper", C_BELT), ("rod_lower", C_BELT)):
        if key not in pose:
            continue
        if "rail_low" in pose:
            path = [register_rail(p, pose, p[key]) for p in poses]
        elif "lever_pivot" in pose and key in ("plates", "rod_lower"):
            path = [np.subtract(p[key], p["lever_pivot"]) + pose["lever_pivot"] for p in poses]
        elif key == "plates" and "observed_plate_center" in pose:
            # The moment-arm points live in the contact plane. Translate
            # that path to the photographed sleeve in this frame.
            axle, _ = _visible_load_arm(pose)
            path = [np.subtract(p[key], p["pivot"]) + axle for p in poses]
        else:
            anchor = "cam_pivot" if key in ("grip", "pull_toward", "arm_pad") and "cam_pivot" in pose else "pivot"
            path = [np.subtract(p[key], p[anchor]) + pose[anchor] for p in poses]
        yield np.asarray(path), color


def _crank_links(pose):
    for start, end in (("upper_pin", "crank_upper"), ("lower_pin", "crank_lower"),
                       ("crank", "crank_upper"), ("crank", "crank_lower")):
        yield pose[start], pose[end]


def draw_force_diagram(pose, mechanism, view_path, out_path, *,
                       pose_index=None, pose_meta=None, jpeg_quality=88, review_zoom=False,
                       stroke=(), viewport=None):
    """Render a clean, collision-free free-body / force diagram over a prepared pose image."""
    photo_arr = None
    if view_path is not None and Path(view_path).is_file():
        with Image.open(view_path) as photo:
            photo_arr = np.asarray(photo.convert("RGB"))

    # Collect geometry first to compute smart viewport
    segments = []
    dots = []
    labels = []
    share = (pose_meta or {}).get("secondary_plate_fraction")
    first_loaded, second_loaded = share != 1, share != 0
    second_label = "Second stack" if second_loaded else "Empty sleeve"

    if mechanism == "sled":
        low, high = pose["rail_low"], pose["rail_high"]
        active = [low, high]
        active.extend(pose[k] for k in ("plates", "secondary_plates", "grip") if k in pose)
    elif mechanism in ROTARY:
        pivot = pose["pivot"]
        plates_math = pose["plates"]
        grip = pose["grip"]
        axis = pose.get("cam_pivot", pivot)
        plate_pivot, plates_vis = _visible_load_arm(pose)
        active = [pivot, plate_pivot, plates_vis, grip, axis]
        active.extend(pose[k] for k in ("secondary_plates", "pull_toward", "arm_pad") if k in pose)
        if mechanism == "belt_cam":
            active.extend([pose["belt_load"], pose["belt_cam"]])
        elif mechanism == "tie_rod":
            axis = pose["rod_arm"]
            active.extend([axis, pose["rod_fixed"], pose["swivel_start"], pose["swivel_end"]])
        elif mechanism == "linked_lever":
            active.extend([pose["rod_upper"], pose["rod_lower"]])
        elif mechanism == "coupled_crank":
            active.append(pose["roller"])
            for link in _crank_links(pose):
                active.extend(link)
    else:
        active = []

    for k in ("joint", "proximal", "distal", "scale_start", "scale_end"):
        if k in pose:
            active.append(pose[k])

    paths = list(_stroke_paths(stroke, pose)) if len(stroke) > 1 else []
    for path, _ in paths:
        active.extend(path)
    if viewport is not None:
        x0, x1, y0, y1 = viewport
    elif photo_arr is not None:
        x0, x1, y0, y1 = _detect_viewport(photo_arr, active)
    elif paths:
        left, top = np.min(active, axis=0)
        right, bottom = np.max(active, axis=0)
        pad = max(60, 0.24 * max(right - left, bottom - top))
        x0, x1, y0, y1 = left - pad, right + pad, top - pad, bottom + pad
    else:
        x0, x1, y0, y1 = 0.0, 1000.0, 0.0, 1000.0
    if mechanism == "tie_rod" and (not pose_meta or "effort_direction" not in pose_meta):
        raise ValueError("A tie-rod diagram requires the estimated 3D effort direction.")

    vw, vh = x1 - x0, y1 - y0
    span = min(vw, vh)
    aspect = vw / max(vh, 1.0)
    fig_w = 7.6
    fig_h = max(4.4, min(7.6, fig_w / max(aspect, 0.65)))
    details = []
    if review_zoom and photo_arr is not None and mechanism == "sled" and "plates" in pose:
        details = [("Plates hub zoom", pose["plates"]), ("Contact", pose["grip"]),
                   ("Rail low", low), ("Rail high", high)]
        if "secondary_plates" in pose:
            details.insert(1, ("Second stack", pose["secondary_plates"]))
    if review_zoom and photo_arr is not None and mechanism in ROTARY:
        details = [("Plates hub zoom" if first_loaded else "Empty sleeve", plates_vis), ("Pivot", pivot)]
        if "secondary_plates" in pose:
            details.insert(1, (second_label, pose["secondary_plates"]))
        elif mechanism == "belt_cam":
            details.append(("Cam pivot", axis))
            if "arm_pad" in pose:
                details.append(("Arm pad", pose["arm_pad"]))
        elif mechanism == "tie_rod":
            details.append(("Rod eye", axis))
        elif mechanism == "linked_lever":
            details.extend([("Load pivot", plate_pivot), ("Upper pin", pose["rod_upper"]),
                            ("Lower pin", pose["rod_lower"])])
        elif mechanism == "coupled_crank":
            details.extend([("Crank", pose["crank"]), ("Roller", pose["roller"])])
        is_mount = "pull_toward" in pose or (pose_meta or {}).get("mount_only")
        contact = "Grip" if mechanism == "coupled_crank" else "Bar" if "arm_pad" in pose else "Contact"
        details.append(("Mount" if is_mount else contact, grip))
        if "pull_toward" in pose and len(details) < 4:
            details.append(("Pull line", pose["pull_toward"]))
    width = fig_w + (2.2 if details else 0)
    fig = Figure(figsize=(width, fig_h), dpi=125)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, fig_w / width, 1])

    if photo_arr is not None:
        ax.imshow(photo_arr, extent=(0, 1000, 1000, 0))
    else:
        ax.set_facecolor("#f3f6f5")
        for g in range(-500, 1600, 100):
            ax.axhline(g, color="#dce4e1", lw=0.7, zorder=0)
            ax.axvline(g, color="#dce4e1", lw=0.7, zorder=0)

    for path, color in paths:
        ax.plot(*path.T, color=color, lw=1.6, ls=":", zorder=2)
        ax.scatter(*path.T, facecolors="white", edgecolors=color, linewidths=1.3, s=22, zorder=3)
        segments.extend(zip(path, path[1:]))

    arrow_len = span * (0.12 if viewport is not None else 0.155)

    if mechanism == "sled":
        low, high = pose["rail_low"], pose["rail_high"]
        corner = (high[0], low[1])
        ax.plot([low[0], corner[0]], [low[1], corner[1]],
                color=C_LOAD, ls="--", lw=2.0, alpha=0.9, zorder=3, path_effects=HALO_THIN)
        ax.plot([corner[0], high[0]], [corner[1], high[1]],
                color=C_LOAD, ls="--", lw=2.0, alpha=0.9, zorder=3, path_effects=HALO_THIN)
        _arrow(ax, low, high, C_OUT, lw=3.2, ms=18, zorder=5)
        mid = ((low[0] + high[0]) / 2.0, (low[1] + high[1]) / 2.0)
        load, contact = pose.get("plates", mid), pose.get("grip", mid)
        if "plates" in pose:
            markers = [(load, "Plates", C_LOAD), (contact, "Contact", C_OUT)]
            if "secondary_plates" in pose:
                other = pose["secondary_plates"]
                markers.append((other, "Second stack", C_LOAD))
                end = (other[0], other[1] + arrow_len * 1.15)
                _arrow(ax, other, end, C_LOAD, lw=3.0, ms=16, zorder=6)
                labels.append({"point": end, "text": "m₂g", "color": C_LOAD_TXT})
                segments.append((other, end))
                dots.extend([other, end])
            for point, caption, color in markers:
                ax.scatter(*point, color=color, edgecolor="white", linewidth=1.5, s=80, zorder=8)
                labels.append({"point": point, "text": caption, "color": color})
        g_end = (load[0], load[1] + arrow_len * 1.15)
        _arrow(ax, load, g_end, C_LOAD, lw=3.0, ms=16, zorder=6)
        ux, uy = _unit(high[0] - low[0], high[1] - low[1])
        f_end = (contact[0] + ux * arrow_len * 1.15, contact[1] + uy * arrow_len * 1.15)
        _arrow(ax, contact, f_end, C_OUT, lw=3.2, ms=17, zorder=7)
        ax.scatter([low[0], high[0]], [low[1], high[1]],
                   color=C_PIVOT, edgecolor="white", linewidth=1.8, s=75, zorder=8)
        rise = low[1] - high[1]
        run = abs(high[0] - low[0])
        ang = degrees(atan2(rise, run)) if run or rise else 0.0
        angle_label = f"θ = {ang:.1f}°"
        if pose_meta and "projected_rail_inclination_deg" in pose_meta:
            angle_label = f"Rail {pose_meta['rail_inclination_deg']:.1f}° · View {ang:.1f}°"
        segments.extend([(low, high), (low, corner), (corner, high), (load, g_end), (contact, f_end)])
        dots.extend([low, high, load, contact, g_end, f_end])
        labels.extend([
            {"point": low, "text": "Rail low", "color": C_PIVOT_TXT},
            {"point": high, "text": "Rail high", "color": C_PIVOT_TXT},
            {"point": g_end, "text": "m₁g" if "secondary_plates" in pose else "Mg",
             "color": C_LOAD_TXT, "prefer": (0.2, 1.0)},
            {"point": f_end, "text": "F = Mg sin θ", "color": C_OUT_TXT, "prefer": (-0.6, -0.8)},
            {"point": (corner[0], (low[1] + high[1]) / 2.0), "text": angle_label, "color": C_LOAD_TXT, "prefer": (1.0, 0.0)},
        ])

    elif mechanism in ROTARY:
        # Optional shaft line when visible plate plane is offset laterally from grip plane
        offset_plane = (mechanism == "lever" and "observed_plate_center" in pose
                        and dist(pivot, plate_pivot) > 8)
        if offset_plane:
            ax.plot([pivot[0], plate_pivot[0]], [pivot[1], plate_pivot[1]],
                    color=C_PIVOT, ls="--", lw=2.2, zorder=3.5, path_effects=HALO_THIN)
            segments.append((pivot, plate_pivot))

        # Horizontal gravity moment arm from plate pivot to plate plumb line
        plumb_pt = (plates_vis[0], plate_pivot[1])
        if first_loaded:
            ax.plot([plate_pivot[0], plumb_pt[0]], [plate_pivot[1], plumb_pt[1]],
                    color=C_LOAD, ls="--", lw=2.0, alpha=0.92, zorder=3, path_effects=HALO_THIN)
            ax.plot([plates_vis[0], plumb_pt[0]], [plates_vis[1], plumb_pt[1]],
                    color=C_LOAD, ls=":", lw=1.8, alpha=0.8, zorder=3)
        # Load lever arm
        ax.plot([plate_pivot[0], plates_vis[0]], [plate_pivot[1], plates_vis[1]],
                color=C_LOAD, lw=3.2, zorder=4, path_effects=HALO)
        # Gravity vector downward at plates
        g_end = (plates_vis[0], plates_vis[1] + arrow_len)
        if first_loaded:
            _arrow(ax, plates_vis, g_end, C_LOAD, lw=3.0, ms=16, zorder=6)
            segments.extend([(plate_pivot, plumb_pt), (plates_vis, g_end)])
            dots.append(g_end)

        # Output arm (axis -> grip)
        ax.plot([axis[0], grip[0]], [axis[1], grip[1]],
                color=C_OUT, lw=3.2, zorder=4, path_effects=HALO)

        # Exact physics direction for lifter's tangential contact force opposing gravity
        rx, ry = grip[0] - axis[0], grip[1] - axis[1]
        tx, ty = _unit(-ry, rx)  # clockwise unit tangent in y-down coords
        effort_length = arrow_len
        if "pull_toward" in pose:
            pull = pose["pull_toward"]
            tx, ty = _unit(pull[0] - grip[0], pull[1] - grip[1])
            lift_sign = 1.0
            effort_length = min(arrow_len, 0.75 * dist(grip, pull))
            pull_color = C_OUT if mechanism == "belt_cam" else C_BELT
            ax.plot([grip[0], pull[0]], [grip[1], pull[1]], color=pull_color, ls="--",
                    lw=2.2, zorder=5, path_effects=HALO_THIN)
            segments.append((grip, pull))
            ax.scatter(*pull, facecolors="none", edgecolors=pull_color, linewidth=1.8, s=92, zorder=9)
            dots.append(pull)
            if mechanism == "belt_cam":
                p_cam_proj = _project_on_line(axis, grip, pull)
                ax.plot([axis[0], p_cam_proj[0]], [axis[1], p_cam_proj[1]], color=C_OUT, ls=":",
                        lw=1.8, alpha=0.9, zorder=4, path_effects=HALO_THIN)
                segments.append((axis, p_cam_proj))
        elif mechanism == "tie_rod":
            # Draw the side projection of the 3D tangent. The hand also
            # moves across the machine as the swivel turns.
            tx, up, _ = pose_meta["effort_direction"]
            ty = -up
            lift_sign = 1.0
            for start, end, color in [(pose["rod_fixed"], axis, C_BELT),
                                      (pose["swivel_start"], pose["swivel_end"], C_PIVOT)]:
                ax.plot(*zip(start, end), color=color, lw=2.6, zorder=5, path_effects=HALO_THIN)
                ax.scatter(*zip(start, end), color=color, edgecolors="white", s=41, zorder=7)
                segments.append((start, end))
                dots.extend([start, end])
            labels.append({"point": axis, "text": "Tie rod", "color": C_BELT})
        elif mechanism == "linked_lever":
            upper, lower = pose["rod_upper"], pose["rod_lower"]
            # A crossed linkage can reverse the sense of the input moment.
            speed = moment_arm(pivot, upper, lower) / moment_arm(plate_pivot, upper, lower)
            lift_sign = -1.0 if (plates_math[0] - plate_pivot[0]) * speed >= 0 else 1.0
            for a, b, color in [(pivot, upper, C_OUT), (upper, lower, C_BELT),
                                (plate_pivot, lower, C_LOAD)]:
                ax.plot(*zip(a, b), color=color, lw=2.6, zorder=5, path_effects=HALO_THIN)
                segments.append((a, b))
            ax.scatter(*zip(upper, lower), color=C_BELT, edgecolor="white", s=58, zorder=8)
            dots.extend([upper, lower])
            labels.extend([{"point": np.mean([upper, lower], axis=0), "text": "Rod", "color": C_BELT},
                           {"point": plate_pivot, "text": "Load pivot", "color": C_PIVOT_TXT}])
        elif mechanism in ("lever", "coupled_crank"):
            gravity_arm = (pose_meta or {}).get("gravity_arm_px", plates_math[0] - pivot[0])
            grav_sign = 1.0 if gravity_arm >= 0 else -1.0
            lift_sign = -grav_sign
        else:
            # Belt tension pulls the cam from belt_cam toward belt_load (opposite belt_load -> belt_cam),
            # so opposing belt tension requires torque with the SAME sign as moment_arm(axis, belt_load, belt_cam).
            cam_arm = moment_arm(axis, pose["belt_load"], pose["belt_cam"])
            lift_sign = 1.0 if cam_arm >= 0 else -1.0
        fx, fy = tx * lift_sign, ty * lift_sign
        f_end = (grip[0] + fx * effort_length, grip[1] + fy * effort_length)
        _arrow(ax, grip, f_end, C_OUT, lw=3.0, ms=16, zorder=6)

        segments.extend([
            (plate_pivot, plates_vis),
            (axis, grip), (grip, f_end),
        ])

        if mechanism == "belt_cam":
            bl, bc = pose["belt_load"], pose["belt_cam"]
            ax.plot([bl[0], bc[0]], [bl[1], bc[1]],
                    color=C_BELT, lw=3.2, zorder=5, path_effects=HALO)
            bmid = ((bl[0] + bc[0]) / 2.0, (bl[1] + bc[1]) / 2.0)
            bux, buy = _unit(bc[0] - bl[0], bc[1] - bl[1])
            _arrow(ax, (bmid[0] - bux * span * 0.04, bmid[1] - buy * span * 0.04),
                   (bmid[0] + bux * span * 0.04, bmid[1] + buy * span * 0.04),
                   C_BELT, lw=3.0, ms=15, zorder=7)
            p_proj = _project_on_line(pivot, bl, bc)
            c_proj = _project_on_line(axis, bl, bc)
            ax.plot([pivot[0], p_proj[0]], [pivot[1], p_proj[1]],
                    color=C_BELT, ls="--", lw=1.9, alpha=0.9, zorder=4, path_effects=HALO_THIN)
            ax.plot([axis[0], c_proj[0]], [axis[1], c_proj[1]],
                    color=C_BELT, ls="--", lw=1.9, alpha=0.9, zorder=4, path_effects=HALO_THIN)
            ax.scatter([bl[0], bc[0]], [bl[1], bc[1]],
                       color=C_BELT, edgecolor="white", linewidth=1.4, s=55, zorder=8)
            segments.extend([(bl, bc), (pivot, p_proj), (axis, c_proj)])
            dots.extend([bl, bc, bmid])
            labels.append({"point": bmid, "text": "Belt T", "color": C_BELT})
        elif mechanism == "coupled_crank":
            for start, end in _crank_links(pose):
                ax.plot(*zip(start, end), color=C_BELT, lw=2.6, zorder=5, path_effects=HALO_THIN)
                ax.scatter(*zip(start, end), color=C_BELT, edgecolors="white", s=32, zorder=7)
                segments.append((start, end))
                dots.extend([start, end])
            ax.scatter(*pose["crank"], color=C_PIVOT, edgecolors="white", s=70, zorder=8)
            roller = pose["roller"]
            ax.plot(*zip(pivot, roller), color=C_OUT, lw=2.6, zorder=4, path_effects=HALO_THIN)
            ax.scatter(*roller, color=C_OUT, edgecolors="white", s=66, zorder=7)
            # Equivalent force pair with equal, opposing moments at the common shaft.
            tangent = _unit(roller[1] - pivot[1], pivot[0] - roller[0])
            length = arrow_len * dist(pivot, grip) / dist(pivot, roller)
            end = np.add(roller, np.multiply(tangent, lift_sign * length))
            _arrow(ax, roller, end, C_OUT, lw=3, ms=16, zorder=6)
            segments.extend([(pivot, roller), (roller, end)])
            dots.extend([roller, end])
            labels.extend([{"point": pose["crank"], "text": "Crank", "color": C_PIVOT_TXT},
                           {"point": roller, "text": "Roller", "color": C_OUT_TXT},
                           {"point": end, "text": "M / r₂", "color": C_OUT_TXT}])

        # Landmark dots
        ax.scatter([pivot[0]], [pivot[1]], color=C_PIVOT, edgecolor="white", linewidth=1.8, s=86, zorder=9)
        if offset_plane or mechanism == "linked_lever":
            ax.scatter([plate_pivot[0]], [plate_pivot[1]], color=C_PIVOT, edgecolor="white", linewidth=1.5, s=62, zorder=9)
            dots.append(plate_pivot)
        if mechanism == "belt_cam":
            ax.scatter([axis[0]], [axis[1]], color=C_PIVOT, edgecolor="white", linewidth=1.8, s=86, zorder=9)
            dots.append(axis)
        ax.scatter([plates_vis[0]], [plates_vis[1]], color=C_LOAD, edgecolor="white", linewidth=1.7, s=74, zorder=9)
        ax.scatter([grip[0]], [grip[1]], color=C_OUT, edgecolor="white", linewidth=1.7, s=74, zorder=9)

        dots.extend([pivot, plates_vis, grip, f_end])
        contact_label = "Mount" if (pose_meta or {}).get("mount_only") else "Contact"
        if mechanism == "coupled_crank":
            contact_label = "Grip"
        if "arm_pad" in pose:
            contact_label = "Bar"
            pad = pose["arm_pad"]
            ax.plot(*zip(axis, pad), color=C_OUT, ls="--", lw=1.8, zorder=4, path_effects=HALO_THIN)
            ax.scatter(*pad, color=C_OUT, edgecolors="white", s=58, zorder=7)
            segments.append((axis, pad))
            dots.append(pad)
            labels.append({"point": pad, "text": "Arm pad", "color": C_OUT_TXT})
        if "pull_toward" in pose:
            contact_label = "Handle mount" if mechanism == "belt_cam" else "Mount"
        gravity_label = "m₁g" if "secondary_plates" in pose else "Mg"
        projection = " cos α" if (pose_meta or {}).get("axle_inclination_deg") else ""
        force_label = {"tie_rod": "F (side view)", "coupled_crank": "M / r₁"}.get(mechanism, "F")
        if "pull_projection" in (pose_meta or {}):
            force_label = "F (side view)"
        labels.extend([
            {"point": pivot, "text": "Load pivot" if mechanism in ("belt_cam", "tie_rod") else "Pivot", "color": C_PIVOT_TXT},
            {"point": plates_vis, "text": "Plates" if first_loaded else "Empty sleeve", "color": C_LOAD_TXT},
            {"point": grip, "text": contact_label, "color": C_OUT_TXT},
            {"point": f_end, "text": force_label,
             "color": C_OUT_TXT, "prefer": (fx, fy)},
        ])
        if first_loaded:
            labels.append({"point": g_end, "text": gravity_label + projection,
                           "color": C_LOAD_TXT, "prefer": (0.2, 1.0)})
        if mechanism == "belt_cam":
            labels.append({"point": axis, "text": "Cam pivot", "color": C_PIVOT_TXT})
        if "secondary_plates" in pose:
            secondary = pose["secondary_plates"]
            end = (secondary[0], secondary[1] + arrow_len)
            ax.plot([pivot[0], secondary[0]], [pivot[1], secondary[1]],
                    color=C_LOAD, lw=2.3, zorder=4, path_effects=HALO_THIN)
            ax.scatter(*secondary, color=C_LOAD, edgecolor="white", linewidth=1.7, s=74, zorder=9)
            segments.append((pivot, secondary))
            dots.append(secondary)
            labels.append({"point": secondary, "text": second_label, "color": C_LOAD_TXT})
            if second_loaded:
                _arrow(ax, secondary, end, C_LOAD, lw=3.0, ms=16, zorder=6)
                segments.append((secondary, end))
                dots.append(end)
                labels.append({"point": end, "text": "m₂g" + projection, "color": C_LOAD_TXT})

    # Optional anatomical segments (clean emerald dash-dot, no cluttered purple bar over the limb)
    if all(k in pose for k in ("joint", "proximal", "distal")):
        j, pr, di = pose["joint"], pose["proximal"], pose["distal"]
        ax.plot([pr[0], j[0], di[0]], [pr[1], j[1], di[1]],
                color=C_ANAT, lw=2.5, ls="-.", alpha=0.92, zorder=5, path_effects=HALO_THIN)
        ax.scatter([j[0], pr[0], di[0]], [j[1], pr[1], di[1]],
                   color=C_ANAT, edgecolor="white", linewidth=1.4, s=50, zorder=8)
        segments.extend([(pr, j), (j, di)])
        dots.extend([j, pr, di])
        labels.append({"point": j, "text": "Joint", "color": C_ANAT_TXT})

    # Draw scale bar only if it is physically distinct from the anatomical forearm segment
    scale_badge = None
    if all(k in pose for k in ("scale_start", "scale_end")):
        s0, s1 = pose["scale_start"], pose["scale_end"]
        sm = pose.get("scale_m")
        if sm:
            scale_badge = f"Scale ref: {sm:.2f} m"
        coincides_with_limb = (
            "joint" in pose and "distal" in pose
            and (
                (dist(s0, pose["joint"]) < 12 and dist(s1, pose["distal"]) < 12)
                or (dist(s1, pose["joint"]) < 12 and dist(s0, pose["distal"]) < 12)
            )
        )
        if not coincides_with_limb:
            ax.plot([s0[0], s1[0]], [s0[1], s1[1]],
                    color=C_SCALE, lw=2.2, ls=":", alpha=0.9, zorder=5.5, path_effects=HALO_THIN)
            ax.scatter([s0[0], s1[0]], [s0[1], s1[1]],
                       color=C_SCALE, edgecolor="white", linewidth=1.1, s=34, zorder=7)
            segments.append((s0, s1))

    # Pad the viewport around the actual vectors. Clamping their components
    # separately would rotate a tangent or even point gravity upward near an edge.
    if viewport is not None:
        if any(not (x0 <= x <= x1 and y0 <= y <= y1) for x, y in active + dots):
            raise ValueError("Fixed viewport clips a diagram landmark or force vector.")
    elif dots:
        left, top = np.min(active + dots, axis=0)
        right, bottom = np.max(active + dots, axis=0)
        x0, x1 = min(x0, left - vw * .05), max(x1, right + vw * .05)
        y1 = max(y1, bottom + vh * (.14 if scale_badge else .06))
        y0 = min(y0, top - (y1 - min(top, y0)) * .15)
        vw, vh = x1 - x0, y1 - y0
        fig.set_figheight(max(4.4, min(7.6, fig_w * vh / vw)))
    ax.set_aspect("equal")

    # Top-left HUD badge & optional bottom-right scale badge (reserved as obstacle boxes!)
    hud_boxes = []
    parts = []
    if pose_index is not None:
        parts.append(f"Pose {pose_index}")
    if pose.get("unoccupied"):
        parts.append("Unoccupied")
    elif pose.get("setup_only"):
        parts.append("Setup only")
    if pose_meta:
        if "travel_pct" in pose_meta:
            pct = 0.0 if abs(pose_meta["travel_pct"]) < 0.05 else pose_meta["travel_pct"]
            parts.append(f"{pct:.0f}% travel")
        if "force_ratio" in pose_meta:
            prefix = "Bar " if "arm_pad" in pose else ""
            parts.append(f"{prefix}{pose_meta['force_ratio']:.2f} kgf/kg")
        if "angle_deg" in pose_meta:
            parts.append(f"Joint {pose_meta['angle_deg']:.0f}°")
        if "axle_inclination_deg" in pose_meta:
            parts.append(f"Axle α = {pose_meta['axle_inclination_deg']:.1f}°")
        if "pull_projection" in pose_meta:
            parts.append(f"In-plane pull {pose_meta['pull_projection']:.1%}")
        if "closure_deg" in pose_meta:
            parts.append(f"Closure {pose_meta['closure_deg']:.1f}°")
    if parts:
        hud_text = "  ·  ".join(parts)
        ax.text(
            x0 + vw * 0.022, y0 + vh * 0.028, hud_text,
            fontsize=9.5, fontweight="bold", color="#f8fafc",
            va="top", ha="left", zorder=12,
            bbox={"facecolor": "#0f172a", "alpha": 0.86, "edgecolor": "#334155",
                  "linewidth": 1.0, "boxstyle": "round,pad=0.38"},
        )
        hud_w = min(vw * 0.78, len(hud_text) * vw * 0.012 + vw * 0.05)
        hud_boxes.append((x0, y0, x0 + hud_w + vw * 0.03, y0 + vh * 0.11))

    if scale_badge:
        ax.text(
            x1 - vw * 0.022, y1 - vh * 0.028, scale_badge,
            fontsize=8.2, fontweight="bold", color="#f5f3ff",
            va="bottom", ha="right", zorder=12,
            bbox={"facecolor": "#4c1d95", "alpha": 0.85, "edgecolor": C_SCALE,
                  "linewidth": 1.0, "boxstyle": "round,pad=0.3"},
        )
        sb_w = len(scale_badge) * vw * 0.011 + vw * 0.05
        hud_boxes.append((x1 - sb_w - vw * 0.03, y1 - vh * 0.095, x1, y1))

    _place_labels(ax, labels, segments, dots, (x0, x1, y0, y1), hud_boxes)

    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.axis("off")

    if details:
        _review_details(fig, photo_arr, details, max(55.0, span * 0.085))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        tmp = out_path.with_suffix(".tmp.png")
        fig.savefig(tmp, dpi=125)
        with Image.open(tmp) as img:
            img.convert("RGB").save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
        tmp.unlink(missing_ok=True)
    else:
        fig.savefig(out_path, dpi=125)


def draw_rail_check(poses, views, out_path):
    """Superimpose the stroke endpoints after registering both fixed rail supports."""
    if len(views) < 2 or len(views) != len(poses) or "plates" not in poses[0]:
        return
    with Image.open(views[0]) as first, Image.open(views[-1]) as last:
        # Pillow samples the source (finish) in the output (start) coordinate system.
        origin, right, bottom = [register_rail(poses[0], poses[-1], point) * last.size / 1000
                                 for point in [(0, 0), (1000, 0), (0, 1000)]]
        affine = np.column_stack(((right - origin) / first.width, (bottom - origin) / first.height, origin))
        finish = last.convert("RGB").transform(first.size, Image.Transform.AFFINE,
                                               affine.ravel(), resample=Image.Resampling.BILINEAR)
        ghost = np.asarray(Image.blend(first.convert("RGB"), finish, 0.5))
    anchor = np.array(poses[0]["rail_low"])
    fig = Figure(figsize=(7.2, 6.4), dpi=125)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(ghost, extent=(0, 1000, 1000, 0))
    high = np.array(poses[0]["rail_high"])
    ax.plot(*np.array([anchor, high]).T, "--", color=C_PIVOT, lw=2, path_effects=HALO_THIN)
    active = [anchor, high]
    for points, color in _stroke_paths(poses, poses[0]):
        ax.plot(*points.T, "o-", color=color, lw=2.5, path_effects=HALO_THIN)
        active.extend(points)
    x0, x1, y0, y1 = _detect_viewport(ghost, active)
    ax.text(0.02, 0.97, "Start + finish  ·  Rail (red)  ·  Plates (blue)  ·  Contact (orange)",
            transform=ax.transAxes, ha="left", va="top", fontsize=9, color="white",
            bbox={"facecolor": "#0f172a", "alpha": 0.86, "boxstyle": "round,pad=0.35"})
    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.axis("off")
    fig.savefig(out_path, dpi=125)


def draw_pivot_check(observation, result, views, out_path):
    """Render a 50/50 start+finish ghost overlay comparing the marked pivot against the kinematic center."""
    mechanism = result.get("mechanism")
    poses = observation.get("poses") or []
    if mechanism not in ROTARY or len(poses) < 2 or len(views) < len(poses):
        return
    p0, pN = Path(views[0]), Path(views[len(poses) - 1])
    if not (p0.is_file() and pN.is_file()):
        return
    with Image.open(p0) as a, Image.open(pN) as b:
        im0 = np.asarray(a.convert("RGB"), dtype=float)
        imN = np.asarray(b.convert("RGB"), dtype=float)
    piv0 = np.asarray(poses[0]["pivot"], dtype=float)
    pivN = np.asarray(poses[-1]["pivot"], dtype=float)
    dx = int(round((piv0[0] - pivN[0]) * im0.shape[1] / 1000.0))
    dy = int(round((piv0[1] - pivN[1]) * im0.shape[0] / 1000.0))
    imN_aligned = np.roll(np.roll(imN, dx, axis=1), dy, axis=0)
    ghost = np.clip(0.5 * im0 + 0.5 * imN_aligned, 0, 255).astype(np.uint8)

    pivs = np.array([q["pivot"] for q in poses], dtype=float)
    shifts = pivs - piv0
    grips = np.array([q["grip"] for q in poses], dtype=float) - shifts
    plts = np.array([q["plates"] for q in poses], dtype=float) - shifts
    # Each radius must be measured from its own bearing.
    axis_key = "rod_arm" if mechanism == "tie_rod" else "cam_pivot"
    axes = np.array([q.get(axis_key, q["pivot"]) for q in poses], dtype=float) - shifts
    rg = np.linalg.norm(grips - axes, axis=1)
    load_axes = np.array([q.get("lever_pivot", q["pivot"]) for q in poses]) - shifts
    rp = np.linalg.norm(plts - load_axes, axis=1)
    rg_ratio = float(rg.max() / max(1e-6, rg.min()))
    rp_ratio = float(rp.max() / max(1e-6, rp.min()))

    # For levers with >= 3 poses, estimate concentric-circle kinematic center via Gauss-Newton / Nelder-Mead
    opt_c = None
    if mechanism in ("lever", "tie_rod", "coupled_crank") and len(poses) >= 3:
        # Swivel bearings ride on the cradle. The converging grips do not.
        markers = (np.array([q["swivel_start"] for q in poses]) - shifts
                   if mechanism == "tie_rod" else grips)
        angs = np.unwrap([atan2(g[1] - piv0[1], g[0] - piv0[0]) for g in markers])
        if abs(degrees(angs[-1] - angs[0])) >= 15.0:
            try:
                from scipy.optimize import minimize
                stations = [plts]
                if "secondary_plates" in poses[0]:
                    stations.append(np.array([q["secondary_plates"] for q in poses]) - shifts)

                def rms_fn(c):
                    rg_ = np.hypot(markers[:, 0] - c[0], markers[:, 1] - c[1])
                    ag = np.arctan2(markers[:, 1] - c[1], markers[:, 0] - c[0])
                    errors = [rg_ - rg_.mean()]
                    for station in stations:
                        rp_ = np.linalg.norm(station - c, axis=1)
                        ap = np.arctan2(station[:, 1] - c[1], station[:, 0] - c[0])
                        off = np.unwrap(ap - ag)
                        errors.extend((rp_ - rp_.mean(), (off - off.mean()) * rp_.mean()))
                    return float(np.sqrt(np.mean(np.square(errors))))
                res = minimize(rms_fn, piv0, method="Nelder-Mead", options={"xatol": 0.2, "maxiter": 1000})
                if 0 <= res.x[0] <= 1000 and 0 <= res.x[1] <= 1000:
                    opt_c = res.x
            except Exception:
                pass

    # Photometric rigid-rotation axis verification (cyan circle, stable cameras only)
    photo_c = None
    piv_drift = float(np.max(np.hypot(pivs[:, 0] - piv0[0], pivs[:, 1] - piv0[1])))
    # Rendered pixels are generated from the same model as the landmarks.
    # Only a source photo can independently confirm the axis.
    if not observation.get("model_source") and piv_drift <= 5.0 and mechanism in ("lever", "belt_cam"):
        try:
            from .photometric import refine_pivot_photometric
            pres = refine_pivot_photometric(observation, views[:len(poses)], search_radius=55)
            if pres.get("reliable"):
                photo_c = np.asarray(pres["pivot"], dtype=float)
        except Exception:
            photo_c = None

    active = [piv0]
    arms = []
    for i, out_color, load_color in ((0, C_OUT, C_LOAD), (-1, "#d97706", "#0284c7")):
        pose = poses[i]
        plate_axis, hub = np.asarray(_visible_load_arm(pose)) - shifts[i]
        arms.append((axes[i], grips[i], out_color, "-"))
        arms.append((plate_axis, hub, load_color, "-"))
        if mechanism == "linked_lever":
            upper = pose["rod_upper"] - shifts[i]
            lower = pose["rod_lower"] - shifts[i]
            arms.extend([(piv0, upper, out_color, "-"), (upper, lower, C_BELT, "-"),
                         (plate_axis, lower, load_color, "-")])
        elif dist(plate_axis, piv0) > 8:
            arms.append((piv0, plate_axis, C_PIVOT, "--"))
        if "secondary_plates" in pose:
            arms.append((piv0, pose["secondary_plates"] - shifts[i], load_color, "--"))
        if "pull_toward" in pose:
            arms.append((grips[i], pose["pull_toward"] - shifts[i], out_color, "--"))
        if mechanism == "belt_cam":
            arms.append((pose["belt_load"] - shifts[i], pose["belt_cam"] - shifts[i], C_BELT, "-"))
            if "arm_pad" in pose:
                arms.append((axes[i], pose["arm_pad"] - shifts[i], out_color, "--"))
        if mechanism == "tie_rod":
            arms.append((pose["rod_fixed"] - shifts[i], axes[i], C_BELT, "-"))
            arms.append((pose["swivel_start"] - shifts[i], pose["swivel_end"] - shifts[i], C_PIVOT, "--"))
        if mechanism == "coupled_crank":
            arms.append((piv0, pose["roller"] - shifts[i], out_color, "-"))
            for start, end in _crank_links(pose):
                arms.append((start - shifts[i], end - shifts[i], C_BELT, "-"))
    for start, end, _, _ in arms:
        active.extend((start, end))
    if opt_c is not None:
        active.append(opt_c)
    if photo_c is not None:
        active.append(photo_c)
    x0, x1, y0, y1 = _detect_viewport(ghost, active)
    # Reserve room for the title even if the stretched bar touches the image edge.
    top = min(p[1] for p in active)
    y0 = min(y0, top - .13 * max(y1 - top, y1 - y0))
    fig = Figure(figsize=(7.2, 6.4), dpi=125)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(ghost, extent=(0, 1000, 1000, 0))
    for start, end, color, style in arms:
        ax.plot(*zip(start, end), color=color, ls=style, lw=2.2, path_effects=HALO_THIN)
    if mechanism == "belt_cam":
        ax.scatter(axes[[0, -1], 0], axes[[0, -1], 1], facecolors="none",
                   edgecolors=C_PIVOT, linewidth=2.6, s=160, zorder=8)
    if mechanism == "coupled_crank":
        ax.scatter(*poses[0]["crank"], facecolors="none", edgecolors=C_PIVOT, linewidth=2.6, s=160, zorder=8)
    if mechanism == "linked_lever":
        ax.scatter(*load_axes[0], facecolors="none", edgecolors=C_PIVOT, linewidth=2.6, s=160, zorder=8)
    ax.scatter([piv0[0]], [piv0[1]], facecolors="none", edgecolors=C_PIVOT, linewidth=2.6, s=160, zorder=8)
    title = f"Start+Finish ghost · rg={rg_ratio:.3f} · rp={rp_ratio:.3f}"
    if mechanism == "tie_rod":
        title = f"Start+Finish ghost · 3D hand path · plate radius ratio {rp_ratio:.3f}"
    if observation.get("model_source"):
        title = "Model · " + title
    if opt_c is not None:
        shift = hypot(opt_c[0] - piv0[0], opt_c[1] - piv0[1])
        ax.scatter([opt_c[0]], [opt_c[1]], facecolors="none", edgecolors="#22c55e", linewidth=2.2, s=160, zorder=9)
        title += f" · circle Δ={shift:.0f}px(G)"
    if photo_c is not None:
        pshift = hypot(photo_c[0] - piv0[0], photo_c[1] - piv0[1])
        ax.scatter([photo_c[0]], [photo_c[1]], facecolors="none", edgecolors="#06b6d4", linewidth=2.4, s=190, zorder=10)
        title += f" · photo Δ={pshift:.0f}px(C)"
    ax.text(x0 + (x1 - x0) * 0.02, y0 + (y1 - y0) * 0.03, title,
            fontsize=8.8, fontweight="bold", color="#f8fafc", va="top", ha="left", zorder=12,
            bbox={"facecolor": "#0f172a", "alpha": 0.88, "edgecolor": "#334155", "boxstyle": "round,pad=0.35"})
    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.axis("off")
    fig.savefig(out_path, dpi=125)


def draw_report(result, observation, views, folder):
    samples = result["samples"]
    scaled = result["plate_kg"] is not None
    field = "force_kgf" if scaled else "newtons_per_kg"
    fig = Figure(figsize=(7, 4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    curve = result.get("resistance_curve")
    if curve:
        xs = [i for i in range(101)]
        scale = result["plate_kg"] if scaled else 9.80665
        ys = [evaluate_curve(curve, i / 100) * scale for i in xs]
        ax.plot(xs, ys, color="#0b7a75", linewidth=2.5)
        ax.fill_between(xs, ys, color="#0b7a75", alpha=0.12)
    if result["mechanism"] in ("belt_cam", "tie_rod", "coupled_crank"):
        ax.scatter([s["travel_pct"] for s in samples], [s[field] for s in samples],
                   color="#0b7a75", edgecolor="white", linewidth=1.4, s=42, zorder=5)
    elif not curve:
        ax.plot([s["travel_pct"] for s in samples], [s[field] for s in samples],
                color="#0b7a75", linewidth=2.5)
    force = "Mount force" if observation.get("mount_only") else "Contact force"
    if result["mechanism"] == "coupled_crank":
        force = "Equivalent force"
    if "arm_pad" in observation["poses"][0]:
        force = "Equivalent bar force"
    ax.set(xlim=(-3, 103), xlabel="Travel from first to last pose (%)",
           ylabel=force + (" (kgf)" if scaled else " per kg of plates (N/kg)"),
           title="Resistance from added plates")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", alpha=.25)
    fig.savefig(folder / "profile.png", dpi=150)

    poses_meta = result.get("poses", [])
    for i, (pose, path) in enumerate(zip(observation["poses"], views), 1):
        meta = poses_meta[i - 1] if i - 1 < len(poses_meta) else None
        draw_force_diagram(
            pose, result["mechanism"], path, folder / f"landmarks-{i:03}.png",
            pose_index=i, pose_meta=meta, review_zoom=True,
        )
    if result["mechanism"] == "sled":
        draw_rail_check(observation["poses"], views, folder / "rail-check.png")
    else:
        draw_pivot_check(observation, result, views, folder / "pivot-check.png")
