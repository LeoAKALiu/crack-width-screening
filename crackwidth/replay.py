"""Reconstruct the fixed analysis from a compatible local bundle of CSV files.

The bundle layout and protocol are intentionally fixed. Use crackwidth.screen
for new datasets. No script supplied with the input is executed.
"""

import argparse
import csv
import hashlib
import io
import math
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from statistics import mean, median

from .screening import screen

INPUTS = ("folds", "estimates", "profiles", "manual", "ensemble_pairs", "screening")


def load_tables(root: Path):
    """Check each required input before parsing it. Only fixed paths are read."""
    manifest = {}
    for line in (root / "SHA256SUMS.txt").read_text("utf-8-sig").splitlines():
        checksum, name = line.split("  ", 1)
        if name in manifest:
            raise ValueError(f"Duplicate manifest entry: {name}")
        manifest[name] = checksum
    tables = {}
    for stem in INPUTS:
        name = f"data/{stem}.csv"
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError(f"Input outside archive: {name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest.get(name):
            raise ValueError(f"Missing or incorrect checksum: {name}")
        tables[stem + ".csv"] = list(
            csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""))
        )
    return tables


def key(a):
    return int(a["crack"]), int(a["site"]), float(a["distance_m"])


def decisions(records, fold, site=None, change=0.0, evaluate=False, omit=None, calset=None):
    """Reproduce site deletions, calibration restrictions and reference shifts."""
    shifts = {}
    if omit:
        calset = {
            (c, j, d)
            for c, j, d, r, e in records
            if not ((omit == "single" and (c, j) == (11, 4)) or (omit == "whole" and c == 11))
        }
    if site is not None:
        if evaluate:
            records = [
                (c, j, d, round(r + change, 7) if (c, j) == site else r, e)
                for c, j, d, r, e in records
            ]
        else:
            shifts[site] = change
    result = screen(records, fold, calibration_keys=calset, calibration_shift=shifts)
    for row in result:
        actions = {k: row.pop(k) for k in ("covered", "alert", "refer")}
        row["near"] = int(0.30 < row["reference_mm"] <= 0.50)
        row.update(actions)
    return result


def summarize(model, case, z):
    near = [r for r in z if r["near"]]
    assert len(near) == 12 and len(z) == 225
    return dict(
        model=model,
        case=case,
        measured=sum(r["measured"] for r in z),
        covered=sum(r["covered"] for r in z),
        alerts=sum(r["alert"] for r in z),
        referrals=sum(r["refer"] for r in z),
        false_alerts=sum(r["alert"] for r in z if r["reference_mm"] <= 0.30),
        near_measured=sum(r["measured"] for r in near),
        near_covered=sum(r["covered"] for r in near),
        near_alerts=sum(r["alert"] for r in near),
        near_both=sum(r["alert"] * r["covered"] for r in near),
        near_zero=sum(r["lower_mm"] == 0 for r in near),
        near_max_lower=max(r["lower_mm"] for r in near if r["measured"]),
        **{"q" + str(f): next(r["offset_mm"] for r in z if r["fold"] == f) for f in range(1, 6)},
    )


def num(r, k):
    return float(r[k])


def is_valid(r):
    return r["measurable"] == "1"


def score_scale(r, eps):
    return math.sqrt(sum(num(r, k) ** 2 for k in ("u_c_mm", "u_ens_seed_mm", "u_tta_mm")) + eps**2)


def ensemble_replay(rows, mode, fold):
    results = []
    for d in (0.50, 0.75, 1.0):
        for f in range(1, 6):
            cal = [
                r
                for r in rows
                if is_valid(r)
                and fold[key(r)[0]] != f
                and (mode == "Pooled" or key(r)[2] == (0.5 if mode == "0.50 m" else d))
            ]
            eps = max(0.01, median(num(r, "u_c_mm") for r in cal))
            normalized, ordinary = {}, {}
            for r in cal:
                c = key(r)[0]
                val = max(0.0, num(r, "estimate_mm") - num(r, "reference_mm"))
                normalized[c] = max(normalized.get(c, 0.0), val / score_scale(r, eps))
                ordinary[c] = max(ordinary.get(c, 0.0), val)
            assert len(ordinary) == len(normalized) == 12
            q = max(normalized.values())
            for r in rows:
                c, j, dist = key(r)
                if fold[c] != f or d != dist:
                    continue
                w = num(r, "reference_mm")
                lo = plain = None
                if is_valid(r):
                    lo = max(0.0, num(r, "estimate_mm") - q * score_scale(r, eps))
                    plain = max(0.0, num(r, "estimate_mm") - max(ordinary.values()))
                n = lo is not None and lo > 0.30
                o = plain is not None and plain > 0.30
                if mode == "0.50 m":
                    assert (o, n) == (r["ordinary"] == "flag", r["normalized"] == "flag"), (c, j, d)
                results.append((d, w, o, n, lo is not None and lo <= w + 1e-10, lo is not None))
    assert len(results) == 225
    return results


def single_methods(models, fold, grid, read, save):
    """Compare point decisions, one-sided bounds and transect subsets."""
    headline = []
    allrows = []
    perturb = []
    central = []
    point = []
    for model, records in models.items():
        z = decisions(records, fold)
        h = summarize(model, "original", z)
        allrows.extend(dict(method=model, **r) for r in z)
        headline.append(h)
        if model not in ["EoMT", "YOLO26m"]:
            continue
        for g, select in [
            ("all", lambda r: True),
            ("below", lambda r: r <= 0.30),
            ("above", lambda r: r > 0.30),
            ("near", lambda r: 0.30 < r <= 0.50),
        ]:
            a = [(r, e) for c, j, d, r, e in records if select(r)]
            point.append(
                dict(
                    method=model,
                    group=g,
                    count=len(a),
                    alert=sum(e is not None and e > 0.30 for r, e in a),
                    refer=sum(e is None for r, e in a),
                    release=sum(e is not None and e <= 0.30 for r, e in a),
                    erroneous_release=sum(e is not None and e <= 0.30 < r for r, e in a),
                )
            )
        perturb.append(h)
        if model == "EoMT":
            for opt in ["single", "whole"]:
                perturb.append(summarize(model, "omit " + opt, decisions(records, fold, omit=opt)))
        sites = (
            [(11, 4, 0.0663), (7, 4, 0.0663)]
            if model == "EoMT"
            else [(4, 1, 0.0346), (2, 5, 0.0346)]
        )
        for c, j, step in sites:
            for delta in [-step, step]:
                for ev in [True, False]:
                    label = f"{c}.{j} {delta:+.4f} " + ("all views" if ev else "calibration only")
                    perturb.append(
                        summarize(model, label, decisions(records, fold, (c, j), delta, ev))
                    )
        pr = {key(a): a for a in read("profiles.csv") if a["method"] == model}
        assert set(pr) == grid
        for k in [9, 5]:
            new = []
            for c, j, d, r, e in records:
                a = pr[c, j, d]
                values = [a[f"p{i}_px"] for i in range(5 - k // 2, 6 + k // 2)]
                px = [float(t) for t in values if t]
                w = round(median(px) * float(a["scale_mm_px"]), 4) if len(px) >= 3 else None
                if k == 9:
                    assert w == e, (model, c, j, d, w, e)
                new.append((c, j, d, r, w))
            central.append(summarize(model, str(k) + " profiles", decisions(new, fold)))
    save("all_decisions.csv", allrows)
    save("joint_coverage.csv", headline)
    save("point_release.csv", point)
    save("sensitivity.csv", perturb)
    save("profiles.csv", central)


def ensembles(fold, grid, read, save):
    """Refit ordinary and normalized scores under three distance protocols."""
    ensrows = defaultdict(list)
    for r in read("ensemble_pairs.csv"):
        ensrows[r["method"]].append(r)
    assert len(ensrows) == 5
    ens = []
    distance_rows = []
    for m, rows in ensrows.items():
        assert len(rows) == 225 and {key(r) for r in rows} == grid
        for mode in ("0.50 m", "Matched", "Pooled"):
            xs = ensemble_replay(rows, mode, fold)
            if mode == "0.50 m":
                for d in [0.5, 0.75, 1.0]:
                    rs = [r for r in xs if r[0] == d]
                    a = [r[2] for r in rs]
                    b = [r[3] for r in rs]
                    assert len(rs) == 75
                    ens.append(
                        dict(
                            method=m,
                            distance_m=d,
                            ordinary_referrals=75 - sum(a),
                            normalized_referrals=75 - sum(b),
                            new_alerts=sum(y and not x for x, y in zip(a, b, strict=True)),
                            returned=sum(x and not y for x, y in zip(a, b, strict=True)),
                            near_normalized=sum(y and 0.30 < w <= 0.50 for _, w, _, y, _, _ in rs),
                            false_normalized=sum(y and w <= 0.30 for _, w, _, y, _, _ in rs),
                        )
                    )
            alerts = sum(r[3] for r in xs)

            distance_rows.append(
                dict(
                    method=m,
                    calibration=mode,
                    alerts=alerts,
                    referrals=225 - alerts,
                    near=sum(y and 0.30 < w <= 0.50 for _, w, _, y, _, _ in xs),
                    false=sum(y and w <= 0.30 for _, w, _, y, _, _ in xs),
                    covered=sum(r[4] for r in xs),
                    measured=sum(r[5] for r in xs),
                )
            )
    save("ensemble_actions.csv", ens)
    save("ensemble_recalibration.csv", distance_rows)


def intervals(models, read, save):
    """Evaluate the two endpoints of the local interval separately."""
    # Upper and lower misses of the same local interval.
    extra = read("estimates.csv")
    local = []
    for m in ["EoMT", "YOLO26m"]:
        z = [r for r in extra if r["method"] == m and r["estimate_mm"]]
        err = [round(num(r, "estimate_mm") - num(r, "reference_mm"), 7) for r in z]
        lo = sum(e > num(r, "U95_mm") for e, r in zip(err, z, strict=True))
        hi = sum(e < -num(r, "U95_mm") for e, r in zip(err, z, strict=True))
        local.append(
            dict(
                method=m,
                measured=len(z),
                both_ends=len(z) - lo - hi,
                above_upper=hi,
                below_lower=lo,
                lower_only=len(z) - lo,
            )
        )
    save("local_endpoints.csv", local)

    def bin_counts(m, ws):
        return dict(
            method=m,
            below=sum(v < 0.3 for v in ws),
            band=sum(0.3 < v < 1.0 for v in ws),
            middle=sum(1.0 <= v < 2.0 for v in ws),
            wide=sum(v >= 2.0 for v in ws),
            total=len(ws),
        )

    bands = [bin_counts(m, [r for _, _, _, r, e in z if e is not None]) for m, z in models.items()]
    for m, col in [("Manual (EoMT normals)", "manual_mm"), ("Unified FWHM", "unified_mm")]:
        bands.append(
            bin_counts(
                m, [num(r, "reference_mm") for r in extra if r["method"] == "EoMT" and r[col]]
            )
        )
    save("width_counts.csv", bands)


def geometry(models, fold, read, save):
    """Compare common calibration sets and changes in profile orientation."""
    # Preserve evaluation rows under the common-calibration restriction.
    common = set.intersection(
        *(
            {(c, j, d) for c, j, d, r, e in models[m] if d == 0.5 and e is not None}
            for m in ["EoMT", "YOLO26m"]
        )
    )
    assert common
    diagnostics = []
    for m in ["EoMT", "YOLO26m"]:
        records = models[m]
        pr = {key(r): r for r in read("profiles.csv") if r["method"] == m}
        for label, prefix in [
            ("Original", "p"),
            ("Common", "p"),
            ("Reversed", "rev"),
            ("Manual direction", "rot"),
        ]:
            revised = []
            for c, j, d, r, e in records:
                a = pr[c, j, d]
                px = [
                    float(a[prefix + str(i) + "_px"])
                    for i in range(1, 10)
                    if a[prefix + str(i) + "_px"]
                ]
                w = round(median(px) * num(a, "scale_mm_px"), 4) if len(px) >= 3 else None
                if prefix == "p":
                    assert e == w
                revised.append((c, j, d, r, w))
            calset = common if label == "Common" else None
            y = decisions(revised, fold, calset=calset)
            h = summarize(m, label, y)
            h["min_alert_mm"] = min(z["reference_mm"] for z in y if z["alert"])
            h["changed"] = sum(x[-1] != z[-1] for x, z in zip(records, revised, strict=True))
            for f in range(1, 6):
                candidates = [
                    (round(e - r, 7), c, j)
                    for c, j, d, r, e in revised
                    if fold[c] != f
                    and d == 0.5
                    and e is not None
                    and (calset is None or (c, j, d) in calset)
                ]
                val, c, j = max(candidates)
                assert h["q" + str(f)] == val
                h["source" + str(f)] = str(c) + "." + str(j)
            diagnostics.append(h)
    save("geometry.csv", diagnostics)


def fold_pairs(models, save):
    """Enumerate all test triples containing the largest calibration error."""
    # For the fixed one-sided score, only the fold containing the unique
    # maximum can use an offset different from that maximum.
    smax = {}
    for c, _j, d, r, e in models["YOLO26m"]:
        if d == 0.5 and e is not None:
            smax[c] = max(smax.get(c, 0.0), round(e - r, 7))
    top = max(smax, key=smax.get)
    assert len(smax) == 15 and list(smax.values()).count(smax[top]) == 1
    counts = Counter()
    for pair in combinations(sorted(set(smax) - {top}), 2):
        test = {top, *pair}
        offset = max(smax[c] for c in smax if c not in test)
        alerts = [
            r
            for c, j, d, r, e in models["YOLO26m"]
            if e is not None and round(e - (offset if c in test else smax[top]), 7) > 0.30
        ]
        counts[sum(0.3 < r <= 0.5 for r in alerts), sum(r <= 0.3 for r in alerts)] += 1
    assert sum(counts.values()) == 91
    save(
        "fold_pairs.csv",
        [dict(near_alerts=x, false_alerts=y, triples=n) for (x, y), n in sorted(counts.items())],
    )


def literature(read, save):
    """Tabulate coded optical studies."""
    s = read("screening.csv")
    op = [r for r in s if r["final_ft_code"] == "FT_INC_OPTICAL_METROLOGY"]
    counts = Counter(r["uncertainty_method"] for r in op)
    save("screening_summary.csv", [dict(code=k, studies=n) for k, n in sorted(counts.items())])
    cells = Counter()
    for r in op:
        x = {
            "sfm_or_tls_external_control": "control",
            "onboard_rangefinder_or_lidar": "control",
            "camera_intrinsics_plus_standoff": "camera",
            "coplanar_uncertified_marker": "marker",
            "nominal_dataset_gsd": "marker",
            "none": "unclear",
            "unclear": "unclear",
        }[r["scale_source"]]
        cells[x, r["uncertainty_method"]] += 1
    assert sum(cells.values()) == len(op)
    save(
        "optical_matrix.csv",
        [
            dict(
                scale=x,
                **{
                    j: cells[x, j]
                    for j in (
                        "gum_or_budget",
                        "empirical_tolerance_cal",
                        "error_metrics_only",
                        "none",
                    )
                },
            )
            for x in ["control", "camera", "marker", "unclear"]
        ],
    )


def manual_rules(models, fold, manual, save):
    """Use the same calibration and evaluation rules for supplied manual masks."""
    summaries = []
    manual_decisions = []

    def add_summary(name, z):
        row = summarize(name, "frozen", z)
        row["band"] = sum(v["alert"] for v in z if 0.3 < v["reference_mm"] < 1.0)
        row["measured_wide"] = sum(v["measured"] for v in z if v["reference_mm"] >= 2)
        row["within_010"] = sum(
            v["measured"] and abs(v["estimate_mm"] - v["reference_mm"]) <= 0.10000001 for v in z
        )
        row["within_030"] = sum(
            v["measured"] and abs(v["estimate_mm"] - v["reference_mm"]) <= 0.30000001 for v in z
        )
        row["zero"] = sum(v["lower_mm"] == 0 for v in z)
        for i in range(1, 6):
            row["threshold" + str(i)] = round(row["q" + str(i)] + 0.30, 6)
        summaries.append(row)

    for name in models:
        add_summary(name, decisions(models[name], fold))
    for col, name in [("own_mm", "Manual own"), ("eomt_normals_mm", "Manual aligned")]:
        z = decisions(
            [
                (*key(r), float(r["reference_mm"]), float(r[col]) if r[col] else None)
                for r in manual
            ],
            fold,
        )
        add_summary(name, z)
        manual_decisions.extend([dict(method=name, **v) for v in z])
    save("rule_summary.csv", summaries)
    save("manual_decisions.csv", manual_decisions)
    return manual_decisions


def operating_points(models, fold, manual_decisions, save):
    """Evaluate threshold sweeps, pairwise ranks and joint reference shifts."""
    audit = []
    levels = []
    op_pts = []
    scan = []
    shifts = []

    # Full sweep of distinct binary classifications among the 24 selected views.
    # Missing measurements never count as an alert. Aggregate recorded widths by site
    # only within this subset. For rank comparisons count ties as half successes.
    def sweep(name, unit, pairs):
        hi = [a for a, g in pairs if g and a is not None]
        lo = [a for a, g in pairs if not g and a is not None]
        for t in sorted(set([0.0, 0.30] + hi + lo)):
            levels.append(
                dict(
                    model=name,
                    unit=unit,
                    threshold_mm=t,
                    higher_alerts=sum(a > t for a in hi),
                    false_alerts=sum(a > t for a in lo),
                    higher_measured=len(hi),
                    below_measured=len(lo),
                )
            )
        audit.append(
            dict(
                model=name,
                unit=unit,
                above=len(hi),
                below=len(lo),
                concordance=round(mean((a > b) + 0.5 * (a == b) for a, b in product(hi, lo)), 6),
            )
        )

    for name in ("EoMT", "YOLO26m", "Manual own", "Manual aligned"):
        z = (
            decisions(models[name], fold)
            if name in models
            else [v for v in manual_decisions if v["method"] == name]
        )
        sl = [v for v in z if v["reference_mm"] <= 0.50]
        assert len(sl) == 24 and min(v["estimate_mm"] for v in sl if v["measured"]) > 0
        sweep(name, "view", [(v["estimate_mm"], v["near"]) for v in sl])
        for d in (0.5, 0.75, 1.0):
            sweep(
                name,
                str(d) + " m",
                [(v["estimate_mm"], v["near"]) for v in sl if v["distance_m"] == d],
            )
        groups = defaultdict(list)
        for v in sl:
            groups[v["crack"], v["site"], v["near"]].append(v["estimate_mm"])
        assert len(groups) == 8 and all(len(q) == 3 for q in groups.values())
        sweep(
            name,
            "site",
            [
                (
                    round(mean(x for x in xs if x is not None), 10)
                    if any(x is not None for x in xs)
                    else None,
                    g,
                )
                for (c, j, g), xs in groups.items()
            ],
        )
        for omit in sorted({k[0] for k in groups}):
            sweep(
                name,
                "omit crack " + str(omit),
                [
                    (
                        round(mean(x for x in xs if x is not None), 10)
                        if any(x is not None for x in xs)
                        else None,
                        g,
                    )
                    for (c, j, g), xs in groups.items()
                    if c != omit
                ],
            )
        if name not in models:
            continue
        # Change the action limit only. Bounds do not use this limit in fitting.
        for t in (0.30, 1.0, 1.25, 1.50, 1.75, 2.0):
            for label, a, b in [("0-25%", 0, 0.25), ("25-50%", 0.25, 0.50), ("50-100%", 0.5, 1.0)]:
                band = [
                    v
                    for v in z
                    if round(t * (1 + a), 7) < v["reference_mm"] <= round(t * (1 + b), 7)
                ]
                alert = [v for v in band if v["measured"] and v["lower_mm"] > t]
                n = len(set(v["crack"] for v in band))
                pos = len(set(v["crack"] for v in alert))
                scan.append(
                    dict(
                        model=name,
                        limit=t,
                        margin=label,
                        views=len(band),
                        measurable=sum(v["measured"] for v in band),
                        alerts=len(alert),
                        cracks=n,
                        cracks_alerted=pos,
                        crack_fraction=round(pos / n, 5) if n else "",
                    )
                )
        # Shift all readings, refit on the shifted calibration readings and reclassify
        # every test reading. These are stress tests, not a probability model.
        for step in (0.03, 0.05):
            for direction in (-1, 0, 1):
                shifted = []
                for c, j, d, w, e in models[name]:
                    R = 0.030 if w < 2 else (0.064 if w <= 4 else 0.119)
                    h = round(2 * math.sqrt((R / 2) ** 2 + step**2 / 12), 4)
                    shifted.append((c, j, d, round(w + direction * h, 6), e))
                checked = decisions(shifted, fold)
                shifts.append(
                    dict(
                        model=name,
                        step=step,
                        sign=direction,
                        below=sum(v["reference_mm"] <= 0.30 for v in checked),
                        higher=sum(v["near"] for v in checked),
                        higher_alerts=sum(v["near"] * v["alert"] for v in checked),
                        original_group_alerts=sum(
                            v["alert"] for v, r in zip(checked, z, strict=True) if r["near"]
                        ),
                        false_alerts=sum(v["alert"] for v in checked if v["reference_mm"] <= 0.3),
                        covered=sum(v["covered"] for v in checked),
                        alerts=sum(v["alert"] for v in checked),
                    )
                )
        for rule in ["point", "all", "lower"]:
            active = [
                v
                for v in sl
                if v["measured"]
                and (rule == "all" or (v["alert"] if rule == "lower" else v["estimate_mm"] > 0.3))
            ]
            op_pts.append(
                dict(
                    model=name,
                    rule=rule,
                    higher_alerts=sum(v["near"] for v in active),
                    false_alerts=sum(1 - v["near"] for v in active),
                )
            )
    save("operating_points.csv", op_pts)
    save("threshold_grid.csv", levels)
    save("paired_ranks.csv", audit)
    save("limit_scan.csv", scan)
    save("joint_shifts.csv", shifts)


def reference_checks(read, save):
    """Compare local intervals with expanded reference uncertainty."""
    checks = []
    for model in ["FWHM", "EoMT", "YOLO26m"]:
        zz = [r for r in read("estimates.csv") if r["method"] == model and r["estimate_mm"]]

        def check(r):
            w = float(r["reference_mm"])
            err = abs(float(r["estimate_mm"]) - w)
            u = float(r["U95_mm"])
            h = 0.0346 if w < 2 else (0.0663 if w <= 4 else 0.1203)
            return err <= u + 1e-10, err <= math.hypot(u, h) + 1e-10

        flags = [check(r) for r in zz]
        checks.append(
            dict(
                model=model,
                n=len(zz),
                local=sum(a for a, b in flags),
                combined=sum(b for a, b in flags),
                changed=sum(a != b for a, b in flags),
            )
        )
    save("reference_checks.csv", checks)


def offset_sites(models, fold, manual, read, save):
    """Identify the profiles that determine each fold offset."""
    # At each observation setting a frozen fold offset, compare directions while
    # holding the estimated mask and the predicted anchor fixed.
    support = []
    for model in ("EoMT", "YOLO26m"):
        used = decisions(models[model], fold)
        for r in read("profiles.csv"):
            if r["method"] != model or key(r)[2] != 0.50:
                continue
            c, j, d = key(r)
            v = next(w for w in used if (w["crack"], w["site"], w["distance_m"]) == (c, j, d))
            if not v["measured"]:
                continue
            gap = round(v["estimate_mm"] - v["reference_mm"], 4)
            which = sorted(
                {
                    w["fold"]
                    for w in used
                    if w["fold"] != v["fold"] and abs(gap - w["offset_mm"]) < 1e-7
                }
            )
            if not which:
                continue

            def get_width(prefix, r=r):
                px = [
                    float(r[prefix + str(i) + "_px"])
                    for i in range(1, 10)
                    if r[prefix + str(i) + "_px"]
                ]
                assert len(px) >= 3
                return round(median(px) * float(r["scale_mm_px"]), 4)

            assert get_width("p") == v["estimate_mm"]
            man = next(x for x in manual if key(x) == (c, j, d))
            support.append(
                dict(
                    model=model,
                    crack=c,
                    site=j,
                    folds=" ".join(map(str, which)),
                    reference_mm=v["reference_mm"],
                    estimate_mm=v["estimate_mm"],
                    angle_deg=r["angle_deg"],
                    rotated_mm=get_width("rot"),
                    manual_own_mm=man["own_mm"],
                    manual_eomt_normals_mm=man["eomt_normals_mm"],
                )
            )
    assert support
    save("offset_sites.csv", support)


def replay(root: Path, output: Path):
    """Build a new set of output tables without modifying the inputs."""
    if not __debug__:
        raise RuntimeError("Run without -O to enable protocol checks")
    tables = load_tables(root)
    read = tables.__getitem__
    results = {}

    def save(name, rows):
        if name in results or not rows:
            raise ValueError(f"Empty or repeated table: {name}")
        results[name] = rows

    models = defaultdict(list)
    fold = {int(i["crack"]): int(i["fold"]) for i in read("folds.csv")}
    assert len(fold) == 15 and sorted(Counter(fold.values()).values()) == [3] * 5
    for a in read("estimates.csv"):
        c, j, d = key(a)
        models[a["method"]].append(
            (
                c,
                j,
                d,
                float(a["reference_mm"]),
                float(a["estimate_mm"]) if a["estimate_mm"] else None,
            )
        )
    assert len(models) == 9
    grid = {(c, j, d) for c in range(1, 16) for j in range(1, 6) for d in [0.5, 0.75, 1.0]}
    assert all(len(x) == 225 and {a[:3] for a in x} == grid for x in models.values())
    manual = read("manual.csv")
    assert len(manual) == 225 and set(map(key, manual)) == grid
    for r in manual:
        k = key(r)
        assert float(r["reference_mm"]) == next(
            w for c, j, d, w, e in models["EoMT"] if (c, j, d) == k
        )

    single_methods(models, fold, grid, read, save)
    ensembles(fold, grid, read, save)
    intervals(models, read, save)
    geometry(models, fold, read, save)
    fold_pairs(models, save)
    literature(read, save)
    manual_decisions = manual_rules(models, fold, manual, save)
    operating_points(models, fold, manual_decisions, save)
    reference_checks(read, save)
    offset_sites(models, fold, manual, read, save)
    assert len(results) == 22
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in results.items():
        with (output / name).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    return len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "bundle", type=Path, help="Extracted directory with SHA256SUMS.txt and data/"
    )
    parser.add_argument("output", type=Path, help="New directory for regenerated CSV files")
    args = parser.parse_args()
    try:
        count = replay(args.bundle, args.output)
    except (ValueError, OSError, KeyError, AssertionError, csv.Error) as exc:
        parser.error(f"Check the fixed protocol, bundle and output path. {exc}")
    print(f"Wrote {count} tables to {args.output}")


if __name__ == "__main__":
    main()
