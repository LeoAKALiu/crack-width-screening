"""One-sided calibration for repeated views of a crack. Widths are in mm."""

import math
from collections.abc import Hashable, Iterable, Mapping
from decimal import Decimal
from typing import NamedTuple


class Observation(NamedTuple):
    crack: Hashable
    site: Hashable
    distance_m: float
    reference_mm: float
    estimate_mm: float | None


class Calibration(NamedTuple):
    count: int
    rank: int
    offset_mm: float


def fit_offset(calibration: Iterable[Observation], coverage: float = 0.90) -> Calibration:
    """Retain one maximum positive error per measurable calibration crack."""
    if not 0 < coverage < 1:
        raise ValueError("coverage must lie strictly between 0 and 1")
    scores = {}
    for crack, _, _, ref, estimate in calibration:
        if estimate is None:
            continue
        if not (math.isfinite(ref) and math.isfinite(estimate) and min(ref, estimate) >= 0):
            raise ValueError("Widths must be finite and nonnegative")
        scores[crack] = max(scores.get(crack, 0.0), round(estimate - ref, 7))
    n = len(scores)
    k = math.ceil(Decimal(str(coverage)) * (n + 1))
    q = sorted(scores.values())[k - 1] if k <= n else math.inf
    return Calibration(n, k, q)


def screen(
    observations: Iterable[Observation],
    folds: Mapping[Hashable, Hashable],
    *,
    limit_mm: float = 0.30,
    calibration_m: float = 0.50,
    coverage: float = 0.90,
    calibration_keys: set | None = None,
    calibration_shift: Mapping | None = None,
) -> list[dict]:
    """Evaluate every view once, withholding whole folds from calibration.

    Optional keys restrict calibration only. Optional site shifts perturb the
    reference used to fit the offset, leaving evaluation references intact.
    """
    if not math.isfinite(limit_mm) or limit_mm < 0:
        raise ValueError("limit_mm must be finite and nonnegative")
    if not math.isfinite(calibration_m) or calibration_m <= 0:
        raise ValueError("calibration_m must be finite and positive")
    obs = [Observation(*row) for row in observations]
    seen = set()
    for c, j, d, r, e in obs:
        if c not in folds or c in ("", None) or j in ("", None) or folds[c] in ("", None):
            raise ValueError("Every observation needs a crack, site and fold")
        if (c, j, d) in seen:
            raise ValueError(f"Duplicate crack, site and distance: {(c, j, d)}")
        seen.add((c, j, d))
        if not math.isfinite(d) or d <= 0 or not math.isfinite(r) or r < 0:
            raise ValueError("Invalid distance or reference width")
        if e is not None and (not math.isfinite(e) or e < 0):
            raise ValueError("Invalid estimate. Use None for measurement failures")
    active = {folds[row.crack] for row in obs}
    if len(active) < 2:
        raise ValueError("At least two nonempty folds are required")
    shifts = calibration_shift or {}
    result = []
    for f in sorted(active, key=str):
        calibration = (
            Observation(c, j, d, r + shifts.get((c, j), 0.0), e)
            for c, j, d, r, e in obs
            if folds[c] != f
            and d == calibration_m
            and (calibration_keys is None or (c, j, d) in calibration_keys)
        )
        n, k, q = fit_offset(calibration, coverage)
        for c, j, d, r, e in obs:
            if folds[c] != f:
                continue
            lower = max(0.0, round(e - q, 7)) if e is not None else None
            alert = lower is not None and lower > limit_mm
            result.append(
                dict(
                    crack=c,
                    site=j,
                    distance_m=d,
                    fold=f,
                    calibration_cracks=n,
                    rank=k,
                    offset_mm=q,
                    reference_mm=r,
                    estimate_mm=e,
                    lower_mm=lower,
                    measured=int(e is not None),
                    covered=int(lower is not None and lower <= r),
                    alert=int(alert),
                    refer=int(not alert),
                )
            )
    return result
