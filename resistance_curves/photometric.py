"""Photometric rigid-rotation optimization for finding accurate machine pivot axes."""

import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates, sobel
from scipy.optimize import least_squares


def estimate_camera_shifts(raws, moving_mask, max_shift=45.0):
    """Estimate sub-pixel camera translation (dx, dy) of each frame relative to frame 0."""
    sm0_coarse = gaussian_filter(raws[0], 10.0)
    sm0 = gaussian_filter(raws[0], 2.0)
    gmag = np.hypot(sobel(sm0, axis=1), sobel(sm0, axis=0))
    valid = (~moving_mask) & (raws[0] < 0.96)
    if int(valid.sum()) < 400:
        valid = raws[0] < 0.96
    if int(valid.sum()) < 400:
        return np.zeros((len(raws), 2), dtype=float)
    bg = valid & (gmag > np.percentile(gmag[valid], 70))
    ys, xs = np.where(bg)
    if len(xs) < 100:
        return np.zeros((len(raws), 2), dtype=float)
    if len(xs) > 1500:
        idx = np.linspace(0, len(xs) - 1, 1500, dtype=int)
        xs, ys = xs[idx], ys[idx]
    xs, ys = xs.astype(float), ys.astype(float)
    ref_c = sm0_coarse[ys.astype(int), xs.astype(int)]
    ref = sm0[ys.astype(int), xs.astype(int)]

    shifts = [np.array([0.0, 0.0])]
    for k in range(1, len(raws)):
        smk_c = gaussian_filter(raws[k], 10.0)
        smk = gaussian_filter(raws[k], 2.0)
        t0 = np.array([0.0, 0.0])
        for img_k, r0, fsc in ((smk_c, ref_c, 0.04), (smk, ref, 0.03)):
            def res(t, _im=img_k, _r=r0):
                return map_coordinates(_im, [ys + t[1], xs + t[0]], order=1, mode="nearest") - _r

            sol = least_squares(
                res,
                t0,
                loss="cauchy",
                f_scale=fsc,
                bounds=([-max_shift, -max_shift], [max_shift, max_shift]),
                max_nfev=30,
            )
            t0 = sol.x
        shifts.append(t0)
    return np.array(shifts, dtype=float)


def _build_pyramid(raws, sigmas=(5.0, 2.0, 1.0)):
    pyr = {}
    for sig in sigmas:
        lvl = []
        for im in raws:
            sm = gaussian_filter(im, sig)
            gx, gy = sobel(sm, axis=1), sobel(sm, axis=0)
            scale = float(np.percentile(np.hypot(gx, gy), 98)) + 1e-6
            lvl.append((sm, gx / scale, gy / scale))
        pyr[sig] = lvl
    return pyr


def _sample_rigid_arm(raws, pyr1, init_pivot, pl0, gr0, shifts, max_samples=3000):
    """Sample high-gradient moving pixels on the rigid plates and lever arm segments."""
    H, W = raws[0].shape
    yy, xx = np.mgrid[0:H, 0:W]

    diff_max = np.zeros_like(raws[0])
    for k in range(1, len(raws)):
        sx, sy = shifts[k]
        imk = map_coordinates(raws[k], [yy + sy, xx + sx], order=1, mode="nearest")
        diff_max = np.maximum(diff_max, np.abs(imk - raws[0]))

    r_p = math.hypot(pl0[0] - init_pivot[0], pl0[1] - init_pivot[1])
    d_plate = np.hypot(xx - pl0[0], yy - pl0[1])

    vx, vy = pl0[0] - init_pivot[0], pl0[1] - init_pivot[1]
    tp = np.clip(((xx - init_pivot[0]) * vx + (yy - init_pivot[1]) * vy) / (vx * vx + vy * vy + 1e-6), 0.12, 1.05)
    d_pbar = np.hypot(xx - (init_pivot[0] + tp * vx), yy - (init_pivot[1] + tp * vy))

    roi = (d_plate <= min(120.0, max(45.0, 0.70 * r_p))) | (d_pbar <= 34.0)
    if gr0 is not None:
        gx_v, gy_v = gr0 - init_pivot
        tg = np.clip(((xx - init_pivot[0]) * gx_v + (yy - init_pivot[1]) * gy_v) /
                     (gx_v * gx_v + gy_v * gy_v + 1e-6), 0.12, 0.72)
        d_gbar = np.hypot(xx - (init_pivot[0] + tg * gx_v), yy - (init_pivot[1] + tg * gy_v))
        roi |= d_gbar <= 26.0
    gmag0 = np.hypot(pyr1[0][1], pyr1[0][2])
    if not np.any(roi):
        raise ValueError("Empty rigid-arm ROI for photometric pivot refinement.")
    thresh = float(np.percentile(gmag0[roi], 35))
    mask = roi & (diff_max > 0.035) & (gmag0 > thresh)
    if int(mask.sum()) < 80:
        mask = roi & (diff_max > 0.015) & (gmag0 > float(np.percentile(gmag0[roi], 20)))
    ys, xs = np.where(mask)
    if len(xs) < 40:
        raise ValueError("Too few moving rigid-arm pixels to refine pivot photometrically.")
    if len(xs) > max_samples:
        idx = np.linspace(0, len(xs) - 1, max_samples, dtype=int)
        xs, ys = xs[idx], ys[idx]
    return xs.astype(float), ys.astype(float)


def refine_pivot_photometric(observation, views, *, search_radius=60, stabilize_camera=True):
    """Find the rigid 2D rotation axis (pivot) minimizing Cauchy photometric + oriented-gradient loss.

    Models the moving plates and steel workarm in frames 1..N-1 as pure 2D rigid rotations
    around a single pivot (x_p, y_p) (with optional per-frame background camera-pan compensation).
    """
    result = _fit_rotation(observation, views, search_radius, stabilize_camera, use_grip=True)
    if observation["mechanism"] == "lever" and not result["radii_consistent"]:
        # A limb across the workarm can dominate the gradients. Independently
        # track the steel and plates, then validate against BOTH marked radii.
        try:
            load = _fit_rotation(observation, views, search_radius, stabilize_camera, use_grip=False)
        except ValueError:
            return result
        if load["radii_consistent"]:
            load["rejected_pivot"] = result["pivot"]
            load["rejected_radius_ratio"] = result["radius_ratio_after"]
            return load
    return result


def _fit_rotation(observation, views, search_radius, stabilize_camera, *, use_grip):
    mechanism = observation.get("mechanism")
    poses = observation.get("poses") or []
    if mechanism not in ("lever", "belt_cam") or len(poses) < 2:
        raise ValueError("Photometric pivot refinement requires a multi-pose lever or belt_cam observation.")
    if len(views) < len(poses):
        raise ValueError("Supply one prepared 1000x1000 view per observation pose.")

    raws = []
    for p in views[:len(poses)]:
        with Image.open(p) as im:
            gray = im.convert("L")
            if gray.size != (1000, 1000):
                gray = gray.resize((1000, 1000), Image.Resampling.BILINEAR)
            raws.append(np.asarray(gray, dtype=np.float32) / 255.0)

    init_pivot = np.asarray(poses[0]["pivot"], dtype=float)
    pl0 = np.asarray(poses[0]["plates"], dtype=float)
    # A belt cam's handle rotates about another axle. Sample only the load arm
    # when fitting its bearing, even if the cam and handle are also moving.
    gr0 = np.asarray(poses[0]["grip"], dtype=float) if mechanism == "lever" and use_grip else None

    if stabilize_camera:
        diff_raw = np.max([np.abs(r - raws[0]) for r in raws[1:]], axis=0)
        shifts = estimate_camera_shifts(raws, diff_raw > 0.06)
    else:
        pivs = np.array([q["pivot"] for q in poses], dtype=float)
        shifts = pivs - pivs[0]

    pyr = _build_pyramid(raws, sigmas=(5.0, 2.0, 1.0))
    xs, ys = _sample_rigid_arm(raws, pyr[1.0], init_pivot, pl0, gr0, shifts)

    def angles_for_pivot(xp, yp):
        a_p0 = math.atan2(pl0[1] - yp, pl0[0] - xp)
        if gr0 is not None:
            a_g0 = math.atan2(gr0[1] - yp, gr0[0] - xp)
        ths = []
        for k in range(1, len(poses)):
            plk = np.asarray(poses[k]["plates"], dtype=float) - shifts[k]
            dp = math.remainder(math.atan2(plk[1] - yp, plk[0] - xp) - a_p0, 2 * math.pi)
            if gr0 is not None:
                grk = np.asarray(poses[k]["grip"], dtype=float) - shifts[k]
                dg = math.remainder(math.atan2(grk[1] - yp, grk[0] - xp) - a_g0, 2 * math.pi)
                ths.append(0.5 * (dp + dg))
            else:
                ths.append(dp)
        return ths

    # Stage 1: Coarse 2D grid warm-start so local gradients cannot trap the optimizer
    lvl_c = pyr[5.0]
    step = max(8, int(round(search_radius / 6)))
    sub = slice(None, None, 4) if len(xs) > 800 else slice(None)
    xs_c, ys_c = xs[sub], ys[sub]
    i0_c, gx0_c, gy0_c = [arr[ys_c.astype(int), xs_c.astype(int)] for arr in lvl_c[0]]

    def coarse_loss(xp, yp):
        ths = angles_for_pivot(xp, yp)
        dx, dy = xs_c - xp, ys_c - yp
        loss = 0.0
        for k, th in enumerate(ths, 1):
            c, s = math.cos(th), math.sin(th)
            nx = xp + c * dx - s * dy + shifts[k][0]
            ny = yp + s * dx + c * dy + shifts[k][1]
            ik = map_coordinates(lvl_c[k][0], [ny, nx], order=1, mode="nearest")
            gxk = map_coordinates(lvl_c[k][1], [ny, nx], order=1, mode="nearest")
            gyk = map_coordinates(lvl_c[k][2], [ny, nx], order=1, mode="nearest")
            rgx, rgy = c * gxk + s * gyk, -s * gxk + c * gyk
            loss += float(
                np.mean(np.log1p(((ik - i0_c) / 0.05) ** 2))
                + 0.6 * np.mean(np.log1p(((rgx - gx0_c) ** 2 + (rgy - gy0_c) ** 2) / 0.04))
            )
        return loss

    best_xy = (float(init_pivot[0]), float(init_pivot[1]))
    best_loss = coarse_loss(*best_xy)
    r_grid = int(search_radius)
    for ddx in range(-r_grid, r_grid + 1, step):
        for ddy in range(-r_grid, r_grid + 1, step):
            xp, yp = float(init_pivot[0] + ddx), float(init_pivot[1] + ddy)
            if not (0 <= xp <= 1000 and 0 <= yp <= 1000):
                continue
            val = coarse_loss(xp, yp)
            if val < best_loss:
                best_loss = val
                best_xy = (xp, yp)

    # Stage 2: Fine Cauchy least-squares on intensity + rotated oriented gradients
    def make_res_fn(lvl):
        i0, gx0, gy0 = [arr[ys.astype(int), xs.astype(int)] for arr in lvl[0]]

        def res_fn(p):
            xp, yp = p[0], p[1]
            dx, dy = xs - xp, ys - yp
            out = []
            for k in range(1, len(lvl)):
                th = p[1 + k]
                c, s = math.cos(th), math.sin(th)
                nx = xp + c * dx - s * dy + shifts[k][0]
                ny = yp + s * dx + c * dy + shifts[k][1]
                ik = map_coordinates(lvl[k][0], [ny, nx], order=1, mode="nearest")
                gxk = map_coordinates(lvl[k][1], [ny, nx], order=1, mode="nearest")
                gyk = map_coordinates(lvl[k][2], [ny, nx], order=1, mode="nearest")
                rgx, rgy = c * gxk + s * gyk, -s * gxk + c * gyk
                out.extend([ik - i0, 0.55 * (rgx - gx0), 0.55 * (rgy - gy0)])
            return np.concatenate(out)

        return res_fn

    fine_res = make_res_fn(pyr[1.0])
    init_params = np.array([init_pivot[0], init_pivot[1], *angles_for_pivot(init_pivot[0], init_pivot[1])], dtype=float)
    init_err = fine_res(init_params)
    init_cauchy = float(np.mean(np.log1p((init_err / 0.04) ** 2)))

    params = np.array([best_xy[0], best_xy[1], *angles_for_pivot(*best_xy)], dtype=float)
    margin = max(35.0, float(search_radius) * 0.7)
    lo = [max(0.0, best_xy[0] - margin), max(0.0, best_xy[1] - margin), *([-math.pi] * (len(poses) - 1))]
    hi = [min(1000.0, best_xy[0] + margin), min(1000.0, best_xy[1] + margin), *([math.pi] * (len(poses) - 1))]

    for sig in (2.0, 1.0):
        sol = least_squares(
            make_res_fn(pyr[sig]),
            params,
            loss="cauchy",
            f_scale=0.04,
            bounds=(lo, hi),
            max_nfev=45,
        )
        params = sol.x

    final_err = fine_res(params)
    final_cauchy = float(np.mean(np.log1p((final_err / 0.04) ** 2)))
    improvement = 100.0 * (init_cauchy - final_cauchy) / max(init_cauchy, 1e-9)

    piv0 = [round(float(params[0]), 2), round(float(params[1]), 2)]
    per_pose_pivots = [[round(float(params[0] + sx), 2), round(float(params[1] + sy), 2)] for sx, sy in shifts]
    max_cam_shift = float(np.max([math.hypot(sx, sy) for sx, sy in shifts]))
    marked_pivs = np.array([q["pivot"] for q in poses], dtype=float)
    marked_drift = float(np.max(np.hypot(marked_pivs[:, 0] - marked_pivs[0, 0], marked_pivs[:, 1] - marked_pivs[0, 1])))
    angles_deg = [0.0, *[round(math.degrees(float(t)), 2) for t in params[2:]]]
    sweep_deg = round(max(abs(a) for a in angles_deg), 2)
    camera_stable = bool(max_cam_shift <= 5.0 and marked_drift <= 5.0)
    offset_plane = any("observed_plate_center" in q for q in poses)

    def _max_radius_ratio(piv_list):
        rp = [math.hypot(q["plates"][0] - p[0], q["plates"][1] - p[1]) for q, p in zip(poses, piv_list)]
        ratios = [max(rp) / max(1e-6, min(rp))]
        if mechanism == "lever":
            rg = [math.hypot(q["grip"][0] - p[0], q["grip"][1] - p[1]) for q, p in zip(poses, piv_list)]
            ratios.append(max(rg) / max(1e-6, min(rg)))
        return round(max(ratios), 4)

    before = _max_radius_ratio([q["pivot"] for q in poses])
    after = _max_radius_ratio(per_pose_pivots)
    limit = 1.18 if mechanism == "lever" else 1.15
    consistent = after <= limit and after <= before + 0.05
    return {
        "pivot": piv0,
        "pivots": per_pose_pivots,
        "angles_deg": angles_deg,
        "sweep_deg": sweep_deg,
        "camera_shifts": [[round(float(sx), 2), round(float(sy), 2)] for sx, sy in shifts],
        "max_camera_shift_px": round(max_cam_shift, 2),
        "camera_stable": camera_stable,
        "reliable": bool(camera_stable and sweep_deg >= 14.0 and not offset_plane and consistent),
        "tracked_grip": gr0 is not None,
        "radii_consistent": consistent,
        "radius_ratio_before": before,
        "radius_ratio_after": after,
        "shift_px": round(math.hypot(params[0] - init_pivot[0], params[1] - init_pivot[1]), 2),
        "initial_loss": round(init_cauchy, 5),
        "final_loss": round(final_cauchy, 5),
        "improvement_pct": round(improvement, 1),
        "samples": int(len(xs)),
    }
