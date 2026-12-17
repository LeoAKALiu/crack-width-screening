"""Simulation in pixel units. The model is a horizontal slit on a supplied background."""

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.special import erf

OVERSAMPLE = 16
PATCH_H, PATCH_W = 64, 28


def blur_background(
    bg_patch: np.ndarray,
    sigma_psf_px: float,
    motion_blur_px: float,
) -> np.ndarray:
    """Gaussian optical PSF + motion blur + 16x downsample of concrete background patch."""
    hi_h = PATCH_H * OVERSAMPLE
    hi_w = PATCH_W * OVERSAMPLE
    bg_hi = cv2.resize(bg_patch, (hi_w, hi_h), interpolation=cv2.INTER_CUBIC)
    if sigma_psf_px > 0:
        bg_hi = gaussian_filter(bg_hi, sigma=sigma_psf_px * OVERSAMPLE, mode="nearest")
    if motion_blur_px > 0.05:
        k_len = max(1, int(round(motion_blur_px * OVERSAMPLE)))
        if k_len % 2 == 0:
            k_len += 1
        kernel = np.ones((k_len, 1), dtype=np.float64) / float(k_len)
        bg_hi = cv2.filter2D(bg_hi, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return bg_hi.reshape(PATCH_H, OVERSAMPLE, PATCH_W, OVERSAMPLE).mean(axis=(1, 3))


def render_degraded_crack_patch(
    bg_native_blurred: np.ndarray,
    w_true_px: float,
    phase_px: float,
    contrast_delta: float,
    sigma_psf_px: float,
    motion_blur_px: float,
    noise_sigma: float,
    jpeg_quality: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Render horizontal crack strip via linear decomposition at 16x sub-pixel grid."""
    hi_h = PATCH_H * OVERSAMPLE
    y_center_hi = (PATCH_H * 0.5 + phase_px) * OVERSAMPLE
    half_w_hi = 0.5 * w_true_px * OVERSAMPLE
    y_coords = np.arange(hi_h, dtype=np.float64) + 0.5
    crack_1d = (np.abs(y_coords - y_center_hi) <= half_w_hi).astype(np.float64)

    if sigma_psf_px > 0:
        from scipy.ndimage import gaussian_filter1d

        crack_1d = gaussian_filter1d(crack_1d, sigma=sigma_psf_px * OVERSAMPLE, mode="nearest")
    if motion_blur_px > 0.05:
        k_len = max(1, int(round(motion_blur_px * OVERSAMPLE)))
        if k_len % 2 == 0:
            k_len += 1
        crack_1d = np.convolve(
            crack_1d, np.ones(k_len, dtype=np.float64) / float(k_len), mode="same"
        )

    crack_native_1d = crack_1d.reshape(PATCH_H, OVERSAMPLE).mean(axis=1)
    native = bg_native_blurred - contrast_delta * crack_native_1d[:, None]

    # Sensor read + shot noise
    if noise_sigma > 0:
        shot_scale = np.sqrt(np.clip(native, 10.0, 255.0) / 160.0)
        native = native + rng.normal(0.0, noise_sigma, size=native.shape) * shot_scale

    native_u8 = np.clip(np.round(native), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", native_u8, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    decoded = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return decoded.astype(np.float64)


def measure_binary_otsu_width(img: np.ndarray, scale_factor: float = 1.0) -> float | None:
    """Measure binary chord width along central columns via local-bg subtraction + Otsu."""
    h, w = img.shape
    # Outer flank background (free of central crack up to 20*scale_factor px)
    flank = max(4, int(round(8 * scale_factor)))
    bg_est = 0.5 * (np.median(img[:flank, :], axis=0) + np.median(img[-flank:, :], axis=0))
    darkness = np.clip(bg_est[None, :] - img, 0.0, 255.0)
    otsu_t, _ = cv2.threshold(
        darkness.astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    eff_t = max(float(otsu_t), 12.0)
    mask = darkness >= eff_t

    mid_y = h // 2
    col_start = max(0, w // 2 - int(round(3 * scale_factor)))
    col_end = min(w, w // 2 + int(round(3 * scale_factor)) + 1)
    widths: list[float] = []
    for col in range(col_start, col_end):
        fg = np.where(mask[:, col])[0]
        if len(fg) == 0:
            continue
        splits = np.where(np.diff(fg) > 1)[0] + 1
        runs = np.split(fg, splits)
        best = min(
            runs,
            key=lambda r: (
                0.0 if (r[0] <= mid_y <= r[-1]) else min(abs(r[0] - mid_y), abs(r[-1] - mid_y))
            ),
        )
        dist = (
            0.0
            if (best[0] <= mid_y <= best[-1])
            else min(abs(best[0] - mid_y), abs(best[-1] - mid_y))
        )
        if dist <= 4.0 * scale_factor and best[0] > 1 and best[-1] < h - 2:
            widths.append(float(len(best)) / scale_factor)
    return float(np.median(widths)) if len(widths) >= 2 else None


def measure_fwhm_subpixel_width(img: np.ndarray, scale_factor: float = 1.0) -> float | None:
    """Measure sub-pixel 50%-depth FWHM width along central normal columns."""
    h, w = img.shape
    flank = max(4, int(round(8 * scale_factor)))
    col_start = max(0, w // 2 - int(round(3 * scale_factor)))
    col_end = min(w, w // 2 + int(round(3 * scale_factor)) + 1)

    widths: list[float] = []
    y_coords = np.arange(h, dtype=np.float64)
    center_search = (y_coords >= h * 0.5 - 6.0 * scale_factor) & (
        y_coords <= h * 0.5 + 6.0 * scale_factor
    )

    for col in range(col_start, col_end):
        prof = img[:, col]
        i_bg = float(np.percentile(np.concatenate([prof[:flank], prof[-flank:]]), 65))
        idx_min = int(np.where(center_search)[0][np.argmin(prof[center_search])])
        i_min = float(prof[idx_min])
        contrast = i_bg - i_min
        if contrast < 14.0:
            continue
        i_half = i_min + 0.5 * contrast

        # Left crossing moving upward from idx_min
        y_l = None
        for i in range(idx_min, 1, -1):
            if prof[i] <= i_half <= prof[i - 1]:
                denom = prof[i - 1] - prof[i]
                frac = 0.5 if abs(denom) < 1e-9 else (i_half - prof[i]) / denom
                y_l = float(i) - frac
                break
        # Right crossing moving downward from idx_min
        y_r = None
        for i in range(idx_min, h - 2):
            if prof[i] <= i_half <= prof[i + 1]:
                denom = prof[i + 1] - prof[i]
                frac = 0.5 if abs(denom) < 1e-9 else (i_half - prof[i]) / denom
                y_r = float(i) + frac
                break
        if y_l is not None and y_r is not None and y_r > y_l:
            widths.append((y_r - y_l) / scale_factor)

    return float(np.median(widths)) if len(widths) >= 2 else None


def analytic_blurred_slit_fwhm(w_px: float, sigma_px: float) -> float:
    """
    Exact continuous FWHM of a top-hat slit of width w_px convolved with a 1D Gaussian
    PSF of standard deviation sigma_px (zero pixel box integration).
    Peak depth occurs at u = 0: erf(w / (2*sqrt(2)*sigma)).
    Half depth occurs where erf((u + w/2)/(sqrt(2)*sigma)) - erf((u - w/2)/(sqrt(2)*sigma))
      = erf(w / (2*sqrt(2)*sigma)).
    """
    if sigma_px <= 1e-12:
        return w_px
    s2 = math.sqrt(2.0) * sigma_px
    target = erf(w_px / (2.0 * s2))

    def f(u: float) -> float:
        return (erf((u + 0.5 * w_px) / s2) - erf((u - 0.5 * w_px) / s2)) - target

    u_half = brentq(f, 0.0, max(10.0, 2.0 * w_px + 12.0 * sigma_px))
    return 2.0 * float(u_half)


def analytic_slit_with_pixel_box(w_px: float, sigma_px: float) -> float:
    """
    Continuous blurred slit further convolved with a 1-px pixel-aperture box filter
    evaluated symmetrically at u = 0 phase.
    """
    if sigma_px <= 1e-12 and w_px <= 1.0:
        return max(1.0, w_px)
    xs = np.linspace(-30.0, 30.0, 6001)  # 0.01 px grid
    dx = xs[1] - xs[0]
    if sigma_px > 1e-12:
        s2 = math.sqrt(2.0) * sigma_px
        raw = 0.5 * (erf((xs + 0.5 * w_px) / s2) - erf((xs - 0.5 * w_px) / s2))
    else:
        raw = (np.abs(xs) <= 0.5 * w_px).astype(float)
    box_k = np.ones(101, dtype=float) / 101.0  # 1.0 px box average
    conv = np.convolve(raw, box_k, mode="same")
    # Center peak at xs == 0
    peak = float(conv[len(xs) // 2])
    half = 0.5 * peak
    right_idx = np.where((xs >= 0.0) & (conv <= half))[0][0]
    u_r = (
        float(xs[right_idx])
        - (conv[right_idx] - half) / (conv[right_idx] - conv[right_idx - 1] - 1e-12) * dx
    )
    return 2.0 * u_r
