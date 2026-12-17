"""Generate artificial inputs for the fixed replay protocol. No study records."""

import argparse
import csv
import hashlib
from collections import defaultdict
from itertools import product
from pathlib import Path


def generate(root: Path):
    data = root / "data"
    data.mkdir(parents=True, exist_ok=False)
    files = defaultdict(list)
    models = ["EoMT", "YOLO26m", "FWHM"] + [f"mock-{i}" for i in range(6)]
    for c in range(1, 16):
        files["folds"].append(dict(crack=c, fold=1 + (c - 1) % 5))
        for site, d in product(range(1, 6), (0.5, 0.75, 1.0)):
            # Fabricate eight sites around the limit, with ties across views.
            ref = (0.2 if c <= 4 else 0.42) if site == 1 and c <= 8 else 0.8 * site
            key = dict(crack=c, site=site, distance_m=d)
            files["manual"].append(dict(**key, reference_mm=ref, own_mm=ref, eomt_normals_mm=ref))
            for i, model in enumerate(models):
                estimate = round(ref + (c + site + i) / 100 + 0.02 * (d - 0.5), 4)
                files["estimates"].append(
                    dict(
                        **key,
                        method=model,
                        reference_mm=ref,
                        estimate_mm=estimate,
                        U95_mm=0.12,
                        manual_mm=ref,
                        unified_mm=ref,
                    )
                )
                if i < 2:
                    profiles = {
                        f"{kind}{j}_px": estimate * 20
                        for kind in ("p", "rot", "rev")
                        for j in range(1, 10)
                    }
                    files["profiles"].append(
                        dict(**key, method=model, angle_deg=0, scale_mm_px=0.05, **profiles)
                    )
                if i < 5:
                    # Exact estimates give zero offsets in both ensemble modes.
                    action = "flag" if ref > 0.30 else "refer"
                    files["ensemble_pairs"].append(
                        dict(
                            **key,
                            method=f"toy-{i}",
                            measurable=1,
                            reference_mm=ref,
                            estimate_mm=ref,
                            u_c_mm=0.03,
                            u_ens_seed_mm=0.01,
                            u_tta_mm=0.01,
                            ordinary=action,
                            normalized=action,
                        )
                    )
    files["screening"].append(
        dict(
            final_ft_code="FT_INC_OPTICAL_METROLOGY",
            uncertainty_method="none",
            scale_source="unclear",
        )
    )
    manifest = []
    for stem, rows in files.items():
        path = data / (stem + ".csv")
        with path.open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        manifest.append(hashlib.sha256(path.read_bytes()).hexdigest() + "  data/" + path.name)
    (root / "SHA256SUMS.txt").write_text("\n".join(manifest) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    folder.mkdir(parents=True, exist_ok=False)
    generate(folder)
    print(f"Artificial test inputs written to {folder}")
