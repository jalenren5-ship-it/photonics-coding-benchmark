"""Generate 20 synthetic silicon directional coupler sweep CSVs with realistic CAD export quirks."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np

C_NM_THZ = 299792.458  # exact speed of light: c = 299,792,458 m/s => nm * THz


def _coupler_response(
    lam_nm: np.ndarray,
    gap_nm: float,
    length_um: float,
    loss_db_base: float,
    dispersion_slope: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic dispersive silicon directional coupler bar/cross power transmission."""
    # Coupling length scales exponentially with gap
    l_pi = 18.0 * np.exp((gap_nm - 200.0) / 85.0)
    theta = (np.pi / 2.0) * (length_um / l_pi) + dispersion_slope * (lam_nm - 1547.5)
    kappa = np.sin(theta) ** 2
    # Mild wavelength-dependent excess loss
    loss_db = loss_db_base + 0.0012 * ((lam_nm - 1547.5) / 10.0) ** 2
    total_t = 10.0 ** (-loss_db / 10.0)
    t_cross = total_t * kappa
    t_bar = total_t * (1.0 - kappa)
    return t_bar, t_cross


def generate_task03_data(task_dir: Path) -> None:
    rng = np.random.default_rng(20260403)
    data_dir = task_dir / "data"
    sweeps_dir = data_dir / "sweeps"
    sweeps_dir.mkdir(parents=True, exist_ok=True)

    # Remove old csvs if regenerating
    for old in sweeps_dir.glob("*.csv"):
        old.unlink()

    # 20 candidate designs (gap_nm, length_um, loss_db_base, dispersion_slope, axis_type, quirk)
    designs = [
        (200, 9.0, 0.18, 0.0020, "wavelength_nm", "clean"),         # coupler_01: strong 3dB pass
        (200, 10.5, 0.22, 0.0035, "frequency_THz", "clean"),        # coupler_02: imbalanced
        (200, 8.9, 0.16, 0.0018, "frequency_THz", "dup_row"),       # coupler_03: strong 3dB pass + dup
        (210, 10.1, 0.20, 0.0022, "wavelength_um", "unsorted"),     # coupler_04: strong 3dB pass
        (210, 12.8, 0.25, 0.0040, "wavelength_nm", "clean"),        # coupler_05: over-coupled
        (220, 11.4, 0.19, 0.0016, "frequency_THz", "clean"),        # coupler_06: strong 3dB pass
        (220, 11.5, 0.15, 0.0020, "wavelength_nm", "passivity_bad"),# coupler_07: INVALID passivity > 1.02
        (220, 9.5, 0.24, 0.0030, "wavelength_um", "clean"),         # coupler_08: under-coupled
        (190, 8.0, 0.21, 0.0025, "frequency_THz", "unsorted"),      # coupler_09: close to 3dB
        (190, 7.2, 0.30, 0.0045, "wavelength_nm", "clean"),         # coupler_10: under-coupled
        (230, 12.8, 0.17, 0.0014, "frequency_THz", "dup_row"),      # coupler_11: best 3dB pass
        (230, 15.0, 0.22, 0.0032, "wavelength_nm", "clean"),        # coupler_12: over-coupled
        (240, 14.4, 0.62, 0.0018, "wavelength_um", "clean"),        # coupler_13: fails excess loss > 0.50 dB
        (240, 14.4, 0.28, 0.0020, "frequency_THz", "clean"),        # coupler_14: strong 3dB pass
        (215, 10.7, 0.18, 0.0020, "wavelength_nm", "short_band"),   # coupler_15: INVALID coverage [1535,1560]
        (205, 9.55, 0.23, 0.0065, "frequency_THz", "clean"),        # coupler_16: high dispersion fails imbalance
        (225, 12.1, 0.21, 0.0021, "wavelength_um", "dup_row"),      # coupler_17: strong 3dB pass
        (195, 8.5, 0.55, 0.0020, "wavelength_nm", "clean"),         # coupler_18: fails excess loss > 0.50 dB
        (235, 13.6, 0.26, 0.0058, "frequency_THz", "unsorted"),     # coupler_19: fails imbalance
        (215, 10.75, 0.19, 0.0019, "wavelength_nm", "clean"),       # coupler_20: strong 3dB pass
    ]

    manifest_entries = []
    for idx, (gap, length, loss_db, slope, axis_type, quirk) in enumerate(designs, start=1):
        cid = f"coupler_{idx:02d}"
        filename = f"{cid}.csv"
        if quirk == "short_band":
            lam_grid = np.linspace(1535.0, 1560.0, 121)
        else:
            lam_grid = np.linspace(1520.0, 1575.0, 221)

        t_bar, t_cross = _coupler_response(lam_grid, gap, length, loss_db, slope)
        # Tiny deterministic numerical solver jitter (kept passive)
        t_bar = np.clip(t_bar + rng.normal(0.0, 3e-4, size=t_bar.shape), 1e-4, 0.999)
        t_cross = np.clip(t_cross + rng.normal(0.0, 3e-4, size=t_cross.shape), 1e-4, 0.999)

        if quirk == "passivity_bad":
            # Simulate unconverged FDTD monitor spike exceeding 1.02 total power
            spike = 0.08 * np.exp(-0.5 * ((lam_grid - 1548.0) / 1.5) ** 2)
            t_bar = t_bar + spike

        # Build axis values in declared export format
        if axis_type == "frequency_THz":
            # Ascending frequency => descending wavelength!
            axis_col = "frequency_THz"
            axis_vals = (C_NM_THZ / lam_grid)[::-1]
            t_bar = t_bar[::-1]
            t_cross = t_cross[::-1]
        elif axis_type == "wavelength_um":
            axis_col = "wavelength_um"
            axis_vals = lam_grid * 1e-3
        else:
            axis_col = "wavelength_nm"
            axis_vals = lam_grid

        rows = list(zip(axis_vals.tolist(), t_bar.tolist(), t_cross.tolist()))

        if quirk == "dup_row":
            # Insert a duplicate sample point with tiny solver difference
            mid = len(rows) // 2
            x0, b0, c0 = rows[mid]
            rows.insert(mid + 1, (x0, b0 + 2e-4, c0 - 2e-4))
        elif quirk == "unsorted":
            perm = rng.permutation(len(rows))
            rows = [rows[p] for p in perm]

        csv_path = sweeps_dir / filename
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([axis_col, "T_bar", "T_cross"])
            for x_val, b_val, c_val in rows:
                writer.writerow([f"{x_val:.9f}", f"{b_val:.8f}", f"{c_val:.8f}"])

        manifest_entries.append(
            {
                "coupler_id": cid,
                "file": f"sweeps/{filename}",
                "gap_nm": gap,
                "coupling_length_um": length,
                "axis_type": axis_type,
            }
        )

    manifest = {
        "schema_version": "1.0",
        "c_nm_thz": C_NM_THZ,
        "target_grid": {"start_nm": 1530.0, "stop_nm": 1565.0, "num_points": 351},
        "spec": {"max_excess_loss_db": 0.50, "max_imbalance_db": 1.00},
        "audit_rules": {"min_power": -1e-4, "max_total_power": 1.02},
        "sweeps": manifest_entries,
    }
    (data_dir / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_task03_data(root)
    print(f"Generated 20 synthetic directional coupler sweeps under {root / 'data'}")
