"""Reference solution for Task 03: Directional Coupler Sweep QA & 3 dB Screening."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator


def load_and_normalize_csv(csv_path: Path, axis_type: str, c_nm_thz: float) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Load sweep CSV, convert axis to nm, sort ascending, and merge duplicates."""
    raw_x, raw_b, raw_c = [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _header = next(reader)
        for row in reader:
            if not row:
                continue
            raw_x.append(float(row[0]))
            raw_b.append(float(row[1]))
            raw_c.append(float(row[2]))

    num_raw = len(raw_x)
    x = np.array(raw_x, dtype=np.float64)
    t_bar = np.array(raw_b, dtype=np.float64)
    t_cross = np.array(raw_c, dtype=np.float64)

    if axis_type == "wavelength_nm":
        lam = x
    elif axis_type == "wavelength_um":
        lam = x * 1000.0
    elif axis_type == "frequency_THz":
        lam = c_nm_thz / x
    else:
        raise ValueError(f"Unsupported axis_type: {axis_type}")

    order = np.argsort(lam, kind="mergesort")
    lam = lam[order]
    t_bar = t_bar[order]
    t_cross = t_cross[order]

    # Merge duplicates within 1e-6 nm
    dedup_l, dedup_b, dedup_c = [], [], []
    i = 0
    n = lam.size
    while i < n:
        j = i + 1
        while j < n and abs(lam[j] - lam[i]) <= 1e-6:
            j += 1
        dedup_l.append(float(np.mean(lam[i:j])))
        dedup_b.append(float(np.mean(t_bar[i:j])))
        dedup_c.append(float(np.mean(t_cross[i:j])))
        i = j

    return num_raw, np.array(dedup_l), np.array(dedup_b), np.array(dedup_c)


def solve(data_dir: Path, output_dir: Path) -> dict:
    manifest = json.loads((data_dir / "sweep_manifest.json").read_text(encoding="utf-8"))
    c_nm_thz = float(manifest["c_nm_thz"])
    tgrid = manifest["target_grid"]
    target_lam = np.linspace(tgrid["start_nm"], tgrid["stop_nm"], tgrid["num_points"])
    spec = manifest["spec"]
    rules = manifest["audit_rules"]

    couplers_report: dict[str, dict] = {}
    resampled_arrays: dict[str, np.ndarray] = {"wavelengths_nm": target_lam}
    invalid_ids: list[str] = []
    passing_candidates: list[tuple[float, float, str]] = []

    for entry in manifest["sweeps"]:
        cid = entry["coupler_id"]
        csv_path = data_dir / entry["file"]
        num_raw, lam, tb, tc = load_and_normalize_csv(csv_path, entry["axis_type"], c_nm_thz)

        flags: list[str] = []
        if float(np.min(tb)) < rules["min_power"] or float(np.min(tc)) < rules["min_power"]:
            flags.append("negative_power")
        if float(np.max(tb + tc)) > rules["max_total_power"]:
            flags.append("passivity_violation")
        if float(lam[0]) > tgrid["start_nm"] + 1e-6 or float(lam[-1]) < tgrid["stop_nm"] - 1e-6:
            flags.append("insufficient_band_coverage")

        if flags:
            invalid_ids.append(cid)
            couplers_report[cid] = {
                "valid": False,
                "audit_flags": flags,
                "num_raw_rows": num_raw,
                "num_dedup_points": int(lam.size),
                "max_excess_loss_db": None,
                "mean_splitting_ratio": None,
                "splitting_ratio_std": None,
                "max_imbalance_db": None,
                "pass_3db_spec": False,
            }
            continue

        tb_i = PchipInterpolator(lam, tb)(target_lam)
        tc_i = PchipInterpolator(lam, tc)(target_lam)
        resampled_arrays[f"{cid}__T_bar"] = tb_i
        resampled_arrays[f"{cid}__T_cross"] = tc_i

        t_tot = tb_i + tc_i
        ratio = tc_i / t_tot
        max_el = float(np.max(-10.0 * np.log10(t_tot)))
        mean_r = float(np.mean(ratio))
        std_r = float(np.std(ratio, ddof=0))
        max_imb = float(np.max(np.abs(10.0 * np.log10(tc_i / tb_i))))
        passed = bool(max_el <= spec["max_excess_loss_db"] and max_imb <= spec["max_imbalance_db"])

        if passed:
            passing_candidates.append((max_imb, max_el, cid))

        couplers_report[cid] = {
            "valid": True,
            "audit_flags": [],
            "num_raw_rows": num_raw,
            "num_dedup_points": int(lam.size),
            "max_excess_loss_db": round(max_el, 8),
            "mean_splitting_ratio": round(mean_r, 8),
            "splitting_ratio_std": round(std_r, 8),
            "max_imbalance_db": round(max_imb, 8),
            "pass_3db_spec": passed,
        }

    passing_candidates.sort(key=lambda t: (t[0], t[1], t[2]))
    passing_ids = [t[2] for t in passing_candidates]
    best_id = passing_ids[0] if passing_ids else None

    report = {
        "total_sweeps": len(manifest["sweeps"]),
        "valid_count": len(manifest["sweeps"]) - len(invalid_ids),
        "invalid_coupler_ids": sorted(invalid_ids),
        "passing_coupler_ids": passing_ids,
        "best_coupler_id": best_id,
        "couplers": couplers_report,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "coupler_qa_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    np.savez_compressed(output_dir / "resampled_spectra.npz", **resampled_arrays)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 03 Reference Solution")
    parser.add_argument("--data-dir", type=Path, default=Path("/workspace/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/output"))
    args = parser.parse_args()
    rep = solve(args.data_dir, args.output_dir)
    print(
        f"Valid: {rep['valid_count']}/{rep['total_sweeps']} | "
        f"Invalid: {rep['invalid_coupler_ids']} | "
        f"Passing 3dB spec ({len(rep['passing_coupler_ids'])}): {rep['passing_coupler_ids']}"
    )


if __name__ == "__main__":
    main()
