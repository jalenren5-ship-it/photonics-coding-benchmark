"""Generate deterministic synthetic 81-state transmission matrix and noisy measurements for Task 2.

Writes:
  - data/transmission_matrix.npz (public input)
  - data/measurements.json (public input)
  - tests/ground_truth.npz (hidden grader reference)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def _gaussian(lam: np.ndarray, center: float, sigma: float, amp: float = 1.0) -> np.ndarray:
    return amp * np.exp(-0.5 * ((lam - center) / sigma) ** 2)


def generate_task02_data(task_dir: Path) -> None:
    rng = np.random.default_rng(20260402)
    wavelengths = np.linspace(1548.0, 1552.0, 401)  # 0.01 nm step
    n_states = 81
    n_wl = wavelengths.size

    # Synthesize physically realistic 81-state dispersive speckle transmission matrix
    # Superposition of 24 optical interference paths with n_g = 4.2 and OPL differences up to ~40 mm
    n_paths = 24
    lam0 = 1550.0
    n_g = 4.2
    path_lengths_um = rng.uniform(2000.0, 42000.0, size=(n_states, n_paths))
    path_phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_states, n_paths))
    path_amps = rng.uniform(0.5, 1.0, size=(n_states, n_paths))

    T = np.empty((n_states, n_wl), dtype=np.float64)
    dlam = wavelengths - lam0
    for s in range(n_states):
        # Phase(lam) = phi_0 - 2*pi * n_g * L / lam0^2 * (lam - lam0)
        # L in um, lam0 in um (=1.55), dlam in um (= dlam_nm * 1e-3)
        phase = path_phases[s][:, None] - (
            2.0 * np.pi * n_g * path_lengths_um[s][:, None] / (1.55 ** 2)
        ) * (dlam[None, :] * 1e-3)
        field = np.sum(path_amps[s][:, None] * np.exp(1j * phase), axis=0)
        intensity = np.abs(field) ** 2
        # Normalize each channel to realistic on-chip transmission [0.04, 0.78]
        intensity = 0.04 + 0.74 * (intensity - intensity.min()) / (intensity.max() - intensity.min())
        T[s] = intensity

    # Ground-truth spectra
    gt_doublet = _gaussian(wavelengths, 1549.95, 0.012, 1.0) + _gaussian(wavelengths, 1550.05, 0.012, 0.88)
    gt_broadband = (
        _gaussian(wavelengths, 1549.20, 0.35, 0.85)
        + _gaussian(wavelengths, 1550.65, 0.42, 1.00)
        + _gaussian(wavelengths, 1551.25, 0.18, 0.45)
    )

    cases_spec = [
        ("doublet_0p10nm_run1", "narrowband_doublet", gt_doublet, 30.0, [1549.95, 1550.05]),
        ("doublet_0p10nm_run2", "narrowband_doublet", gt_doublet, 26.0, [1549.95, 1550.05]),
        ("doublet_0p10nm_run3", "narrowband_doublet", gt_doublet, 24.0, [1549.95, 1550.05]),
        ("broadband_envelope", "broadband", gt_broadband, 30.0, []),
    ]

    measurements = {
        "schema_version": "1.0",
        "wavelength_range_nm": [float(wavelengths[0]), float(wavelengths[-1])],
        "num_wavelengths": int(n_wl),
        "num_channels": int(n_states),
        "cases": [],
    }
    gt_arrays: dict[str, np.ndarray] = {"wavelengths_nm": wavelengths}

    for case_id, regime, x_true, snr_db, true_peaks in cases_spec:
        y_clean = T @ x_true
        sig_power = float(np.mean(y_clean ** 2))
        noise_std = float(np.sqrt(sig_power / (10.0 ** (snr_db / 10.0))))
        y_noisy = y_clean + rng.normal(0.0, noise_std, size=y_clean.shape)
        measurements["cases"].append(
            {
                "case_id": case_id,
                "regime": regime,
                "snr_db": snr_db,
                "noise_std": round(noise_std, 8),
                "expected_num_peaks": len(true_peaks) if true_peaks else None,
                "y": [round(float(v), 8) for v in y_noisy],
            }
        )
        gt_arrays[case_id] = x_true
        if true_peaks:
            gt_arrays[f"{case_id}__peaks"] = np.array(true_peaks, dtype=np.float64)

    data_dir = task_dir / "data"
    tests_dir = task_dir / "tests"
    data_dir.mkdir(parents=True, exist_ok=True)
    tests_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(data_dir / "transmission_matrix.npz", wavelengths_nm=wavelengths, T=T)
    (data_dir / "measurements.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")
    np.savez_compressed(tests_dir / "ground_truth.npz", **gt_arrays)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    generate_task02_data(root)
    print(f"Generated Task 02 synthetic dataset and hidden ground truth under {root}")
