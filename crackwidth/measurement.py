"""Width from grayscale intensities or a binary mask at a known site, with a local uncertainty budget."""

import math
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import t as student_t
from skimage.morphology import skeletonize

CALIBRATION_SQUARE_MM = 150.0
PROVISIONAL_SQ_HALF_TOL_MM = 0.50
PROVISIONAL_CROP_HALF_TOL_PX = 10.0


def compute_scale_and_uncertainty(width_px: int, height_px: int) -> dict[str, Any]:
    """
    Derive per-image mm/px scale from the cropped 150 mm x 150 mm calibration square
    and first-order scale uncertainty u(s). The half-tolerances are assumptions.
    For a different target supply your own scale and uncertainty to measure_mask.
    """
    if any(not math.isfinite(v) or v <= 0 for v in (width_px, height_px)):
        raise ValueError("Square dimensions must be finite and positive")
    n_edge = 0.5 * (float(width_px) + float(height_px))
    aniso_px = abs(float(width_px) - float(height_px))

    u_l_sq = PROVISIONAL_SQ_HALF_TOL_MM / math.sqrt(3.0)
    u_n_aniso = (aniso_px / 2.0) / math.sqrt(3.0)
    u_n_crop = PROVISIONAL_CROP_HALF_TOL_PX / math.sqrt(3.0)
    u_n_edge = math.hypot(u_n_aniso, u_n_crop)

    s_mm_px = CALIBRATION_SQUARE_MM / n_edge
    sens_l = 1.0 / n_edge
    sens_n = CALIBRATION_SQUARE_MM / (n_edge**2)
    u_s = math.hypot(sens_l * u_l_sq, sens_n * u_n_edge)

    return {
        "status": "PROVISIONAL_TYPE_B_NO_CERT",
        "width_px": int(width_px),
        "height_px": int(height_px),
        "n_edge_mean_px": n_edge,
        "aspect_diff_px": aniso_px,
        "s_mm_px": s_mm_px,
        "px_per_mm": 1.0 / s_mm_px,
        "u_l_sq_mm": u_l_sq,
        "u_n_aniso_px": u_n_aniso,
        "u_n_crop_px": u_n_crop,
        "u_n_edge_px": u_n_edge,
        "sens_s_wrt_l": sens_l,
        "sens_s_wrt_n": sens_n,
        "u_s_mm_px": u_s,
        "rel_u_s_pct": 100.0 * u_s / s_mm_px,
    }


def _find_contiguous_run_near_zero(
    u_vals: np.ndarray, mask_vals: np.ndarray
) -> tuple[float, float] | None:
    idx_fg = np.where(mask_vals >= 0.5)[0]
    if len(idx_fg) == 0:
        return None
    # Group contiguous runs
    splits = np.where(np.diff(idx_fg) > 1)[0] + 1
    runs = np.split(idx_fg, splits)
    # Pick run whose interval is closest to u=0 (or contains u=0)
    best_run = None
    best_dist = float("inf")
    for run in runs:
        u0, u1 = float(u_vals[run[0]]), float(u_vals[run[-1]])
        if u0 <= 0.0 <= u1:
            dist = 0.0
        else:
            dist = min(abs(u0), abs(u1))
        if dist < best_dist:
            best_dist = dist
            best_run = run
    if best_run is None or best_dist > max(8.0, 0.25 * len(u_vals)):
        return None
    step = float(u_vals[1] - u_vals[0])
    i_start = int(best_run[0])
    i_end = int(best_run[-1])
    if i_start == 0 or i_end == len(u_vals) - 1:
        return None  # Touches profile border
    u_left = float(u_vals[i_start]) - 0.5 * step
    u_right = float(u_vals[i_end]) + 0.5 * step
    return u_left, u_right


def _measure_fwhm_on_profile(
    u_vals: np.ndarray,
    intensity: np.ndarray,
    core_mask: np.ndarray,
    s_mm_px: float,
) -> dict[str, Any] | None:
    run_bounds = _find_contiguous_run_near_zero(u_vals, core_mask)
    if run_bounds is None:
        return None
    u_core_l, u_core_r = run_bounds

    pad_out = max(12.0, 1.0 / s_mm_px)
    pad_in = max(2.0, 0.08 / s_mm_px)

    left_win = (u_vals >= u_core_l - pad_out) & (u_vals <= u_core_l - pad_in)
    right_win = (u_vals >= u_core_r + pad_in) & (u_vals <= u_core_r + pad_out)
    if left_win.sum() < 4 or right_win.sum() < 4:
        return None

    i_bg_l = float(np.percentile(intensity[left_win], 75))
    i_bg_r = float(np.percentile(intensity[right_win], 75))
    i_bg = 0.5 * (i_bg_l + i_bg_r)

    core_win = (u_vals >= u_core_l - 1.5) & (u_vals <= u_core_r + 1.5)
    if core_win.sum() < 2:
        return None
    i_floor = float(np.percentile(intensity[core_win], 10))
    contrast = i_bg - i_floor
    if contrast < 10.0:
        return None

    i_half = i_floor + 0.5 * contrast
    core_mid = 0.5 * (u_core_l + u_core_r)

    # Search left crossing outward from crack core center
    left_side = np.where((u_vals <= core_mid) & (u_vals >= u_core_l - pad_out * 0.6))[0]
    u_edge_l = None
    for idx in reversed(left_side[1:]):
        v_cur = float(intensity[idx])
        v_prev = float(intensity[idx - 1])
        if v_cur <= i_half <= v_prev:
            denom = v_prev - v_cur
            frac = 0.5 if abs(denom) < 1e-9 else (i_half - v_cur) / denom
            u_edge_l = float(u_vals[idx]) - frac * float(u_vals[idx] - u_vals[idx - 1])
            break

    # Search right crossing outward from crack core center
    right_side = np.where((u_vals >= core_mid) & (u_vals <= u_core_r + pad_out * 0.6))[0]
    u_edge_r = None
    for idx in right_side[:-1]:
        v_cur = float(intensity[idx])
        v_next = float(intensity[idx + 1])
        if v_cur <= i_half <= v_next:
            denom = v_next - v_cur
            frac = 0.5 if abs(denom) < 1e-9 else (i_half - v_cur) / denom
            u_edge_r = float(u_vals[idx]) + frac * float(u_vals[idx + 1] - u_vals[idx])
            break

    if u_edge_l is None or u_edge_r is None or u_edge_r <= u_edge_l:
        return None

    return {
        "width_px": float(u_edge_r - u_edge_l),
        "u_edge_l": float(u_edge_l),
        "u_edge_r": float(u_edge_r),
        "i_bg": i_bg,
        "i_floor": i_floor,
        "i_half": i_half,
        "u_core_l": u_core_l,
        "u_core_r": u_core_r,
    }


def otsu_mask(gray: np.ndarray, s: float) -> np.ndarray:
    """Estimate a foreground mask from a native 8-bit image and scale (mm/px)."""
    if gray.ndim != 2 or gray.dtype != np.uint8 or not gray.size or not 0 < s < math.inf:
        raise ValueError("Expected a grayscale uint8 image and a positive scale")
    patch = gray.astype(np.float64)
    # Classical background estimation & Otsu darkness thresholding
    close_rad = int(np.clip(round(2.8 / s), 21, 95))
    k_bg = 2 * close_rad + 1
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_bg, k_bg))
    bg = cv2.morphologyEx(patch.astype(np.uint8), cv2.MORPH_CLOSE, kernel_bg).astype(np.float64)
    darkness = np.clip(bg - patch, 0.0, 255.0)

    otsu_thresh, _ = cv2.threshold(
        darkness.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    eff_thresh = max(float(otsu_thresh), 10.0)
    bin_mask = (darkness >= eff_thresh).astype(np.uint8)

    # Bridge tiny 1-2 px grain gaps in narrow cracks & remove isolated dust specks
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(bin_mask, cv2.MORPH_CLOSE, k_small)


def measure_fwhm(gray: np.ndarray, x: int, y: int, scale_info: dict[str, Any]) -> dict[str, Any]:
    """Locate a dark component by Otsu thresholding and sample intensity profiles.

    Width is measured at half depth between the local background and the
    profile floor. Site and returned anchor coordinates are native pixels.
    """
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a grayscale uint8 image")
    h, w = gray.shape
    if not (0 <= x < w and 0 <= y < h and 0 < scale_info["s_mm_px"] < math.inf):
        raise ValueError("Check image coordinates and scale")
    radius = int(np.clip(round(4.5 / scale_info["s_mm_px"]), 50, 175))
    left, top = max(0, x - radius), max(0, y - radius)
    patch = gray[top : y + radius + 1, left : x + radius + 1]
    mask = otsu_mask(patch, scale_info["s_mm_px"])
    result = _measure(mask, x - left, y - top, scale_info, patch.astype(np.float64), radius)
    if result["measurable"]:
        ax, ay = result["anchor_xy"]
        result["anchor_xy"] = (ax + left, ay + top)
    return result


def measure_mask(
    pred_bin_patch: np.ndarray, cx: float, cy: float, scale_info: dict[str, Any]
) -> dict[str, Any]:
    """Measure a positive-foreground 2-D mask in native pixels at (column, row).

    Supply s_mm_px and its standard uncertainty u_s_mm_px. An unsuccessful
    measurement returns a reason and a missing width. At least three of the
    nine transects must yield a valid run. The uncertainty describes local
    geometry and scale only and is distinct from the calibrated lower bound.
    """
    return _measure(pred_bin_patch, cx, cy, scale_info)


def _measure(pred_bin_patch, cx, cy, scale_info, intensity=None, radius=None):
    if pred_bin_patch.ndim != 2 or not np.isfinite(pred_bin_patch).all():
        raise ValueError("Expected a finite 2-D mask")
    h, w = pred_bin_patch.shape
    if not (0 <= cx < w and 0 <= cy < h):
        raise ValueError("The site must lie inside the mask")
    if not (0 < scale_info["s_mm_px"] < math.inf and 0 <= scale_info["u_s_mm_px"] < math.inf):
        raise ValueError("Invalid scale or scale uncertainty")
    s = float(scale_info["s_mm_px"])
    u_s = float(scale_info["u_s_mm_px"])
    h_p, w_p = pred_bin_patch.shape[:2]

    bin_mask = (pred_bin_patch > 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
    min_area = max(12, int(round(0.35 / (s * s) * 0.08)))
    snap_radius = max(16.0, 0.85 / s)

    if intensity is not None:
        min_area = max(15, round(0.4 / (s * s) * 0.08))
        snap_radius = max(14.0, 0.80 / s)
    best_lbl = None
    best_score = float("inf")
    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys_l, xs_l = np.where(labels == lbl)
        min_d = float(np.hypot(xs_l - cx, ys_l - cy).min())
        if min_d <= snap_radius:
            score = min_d - 0.0005 * min(area, 5000)
            if score < best_score:
                best_score = score
                best_lbl = lbl

    base_record = {"s_mm_px": s, "u_s_mm_px": u_s}

    if best_lbl is None:
        return {
            **base_record,
            "detected": False,
            "measurable": False,
            "failure_reason": "no_crack_component_at_roi",
            "w_hat_mm": None,
        }

    comp_mask = (labels == best_lbl).astype(np.uint8)
    skel = skeletonize(comp_mask > 0)
    sy, sx = np.where(skel)
    if len(sx) < 3:
        return {
            **base_record,
            "detected": True,
            "measurable": False,
            "failure_reason": "skeleton_too_short",
            "w_hat_mm": None,
        }

    anchor_idx = int(np.argmin(np.hypot(sx - cx, sy - cy)))
    ax = float(sx[anchor_idx])
    ay = float(sy[anchor_idx])

    pca_r = max(12.0, 0.80 / s)
    local_idx = np.where(np.hypot(sx - ax, sy - ay) <= pca_r)[0]
    if len(local_idx) < 4:
        local_idx = np.where(np.hypot(sx - ax, sy - ay) <= 2.0 * pca_r)[0]
    if len(local_idx) < 3:
        return {
            **base_record,
            "detected": True,
            "measurable": False,
            "failure_reason": "insufficient_skeleton_points_for_tangent",
            "w_hat_mm": None,
        }

    pts = np.column_stack([sx[local_idx], sy[local_idx]]).astype(np.float64)
    pts_centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts_centered, full_matrices=False)
    t_vec = vt[0] / np.linalg.norm(vt[0])
    n_vec = np.array([-t_vec[1], t_vec[0]], dtype=np.float64)

    span_px = min(14.0 if intensity is None else 12.0, max(5.0, 0.30 / s))
    tangent_offsets = np.linspace(-span_px, span_px, 9)
    max_half_box = max(24.0, min(ax, ay, w_p - 1 - ax, h_p - 1 - ay) - 2.0)
    if intensity is not None:
        max_half_box = radius - 4
    r_prof = min(max_half_box, max(40.0, 3.2 / s))
    u_step = 0.25
    u_vals = np.arange(-r_prof, r_prof + 0.5 * u_step, u_step)

    pred_widths: list[float] = []
    comp_f = comp_mask.astype(np.float64)

    for d_t in tangent_offsets:
        px_c = ax + d_t * t_vec[0]
        py_c = ay + d_t * t_vec[1]
        xs_line = px_c + u_vals * n_vec[0]
        ys_line = py_c + u_vals * n_vec[1]

        prof_pred = map_coordinates(comp_f, [ys_line, xs_line], order=0, mode="nearest")
        if intensity is not None:
            profile = map_coordinates(intensity, [ys_line, xs_line], order=1, mode="nearest")
            edges = _measure_fwhm_on_profile(u_vals, profile, prof_pred, s)
            if edges is not None:
                pred_widths.append(edges["width_px"])
            continue
        p_bounds = _find_contiguous_run_near_zero(u_vals, prof_pred)
        if p_bounds is not None:
            pred_widths.append(float(p_bounds[1] - p_bounds[0]))

    if len(pred_widths) < 3:
        return {
            **base_record,
            "detected": True,
            "measurable": False,
            "failure_reason": f"insufficient_valid_normal_profiles ({len(pred_widths)}/9)",
            "w_hat_mm": None,
        }

    p_hat = float(np.median(pred_widths))
    m_valid = len(pred_widths)
    u_p_a = float(np.std(pred_widths, ddof=1) / math.sqrt(m_valid)) if m_valid > 1 else 0.5
    nu_a = max(1, m_valid - 1)
    u_p_b = 0.5 / math.sqrt(3.0)
    u_p = math.hypot(u_p_a, u_p_b)

    w_hat = s * p_hat
    c_s = p_hat
    c_p = s
    var_s_term = (c_s * u_s) ** 2
    var_pa_term = (c_p * u_p_a) ** 2
    var_pb_term = (c_p * u_p_b) ** 2
    u_c = math.sqrt(var_s_term + var_pa_term + var_pb_term)
    if var_pa_term > 1e-18:
        nu_eff = (u_c**4) / ((var_pa_term**2) / float(nu_a))
    else:
        nu_eff = float("inf")
    k_95 = (
        1.96
        if not math.isfinite(nu_eff) or nu_eff > 1000.0
        else float(student_t.ppf(0.975, df=nu_eff))
    )
    u_95 = k_95 * u_c

    return {
        **base_record,
        "detected": True,
        "measurable": True,
        "failure_reason": None,
        "valid_transects": m_valid,
        "p_pred_px": round(p_hat, 3),
        "u_p_A_px": round(u_p_a, 4),
        "u_p_B_px": round(u_p_b, 4),
        "u_p_px": round(u_p, 4),
        "w_hat_mm": round(w_hat, 4),
        "u_c_mm": round(u_c, 4),
        "nu_eff": round(nu_eff, 2) if math.isfinite(nu_eff) else "inf",
        "k_95": round(k_95, 4),
        "U95_mm": round(u_95, 4),
        "profile_widths_px": tuple(pred_widths),
        "anchor_xy": (ax, ay),
        "normal_xy": tuple(float(x) for x in n_vec),
    }
