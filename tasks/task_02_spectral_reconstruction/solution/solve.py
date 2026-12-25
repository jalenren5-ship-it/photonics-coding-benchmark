"""Reference solution for Task 02: Non-Negative Regularized Spectral Reconstruction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear, minimize
from scipy.signal import find_peaks


def reconstruct_narrowband(
    T: np.ndarray,
    y: np.ndarray,
    noise_std: float,
) -> np.ndarray:
    """Non-negative L1 + weak smoothness regularized reconstruction via L-BFGS-B.

    Minimizes 0.5 * ||T x - y||_2^2 + lam1 * sum(x) + 0.5 * lam2 * ||D1 x||_2^2
    subject to x >= 0.
    """
    m, n = T.shape
    # Scale regularization proportionally to channel noise level and matrix norm
    t_col_norm = float(np.mean(np.linalg.norm(T, axis=0)))
    lam1 = 0.45 * noise_std * np.sqrt(m) * t_col_norm
    lam2 = 0.08 * (noise_std ** 2) * m * (t_col_norm ** 2)

    TtT = T.T @ T
    Tty = T.T @ y

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        r = T @ x - y
        dx = np.diff(x)
        val = 0.5 * float(np.dot(r, r)) + lam1 * float(np.sum(x)) + 0.5 * lam2 * float(np.dot(dx, dx))
        grad = TtT @ x - Tty + lam1
        if lam2 > 0.0:
            grad[:-1] -= lam2 * dx
            grad[1:] += lam2 * dx
        return val, grad

    x0 = np.zeros(n, dtype=np.float64)
    res = minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=[(0.0, None)] * n,
        options={"ftol": 1e-13, "gtol": 1e-10, "maxiter": 2000},
    )
    x_hat = np.maximum(res.x, 0.0)

    # Debias on active support via bounded non-negative least squares with tiny smoothness
    active = x_hat > 0.04 * np.max(x_hat)
    if np.count_nonzero(active) >= 4:
        # Include 1-pixel neighborhood to preserve line shape
        idx = np.where(active)[0]
        expanded = np.zeros(n, dtype=bool)
        for i in idx:
            expanded[max(0, i - 1) : min(n, i + 2)] = True
        T_sub = T[:, expanded]
        n_sub = T_sub.shape[1]
        reg = np.sqrt(0.02 * (noise_std ** 2) * m) * np.eye(n_sub)
        A = np.vstack([T_sub, reg])
        b = np.concatenate([y, np.zeros(n_sub)])
        sol = lsq_linear(A, b, bounds=(0.0, np.inf))
        x_debiased = np.zeros(n, dtype=np.float64)
        x_debiased[expanded] = sol.x
        return x_debiased
    return x_hat


def reconstruct_broadband(
    T: np.ndarray,
    y: np.ndarray,
    noise_std: float,
) -> np.ndarray:
    """Non-negative 2nd-order Tikhonov (smoothness) bounded least squares."""
    m, n = T.shape
    D2 = np.zeros((n - 2, n), dtype=np.float64)
    idx = np.arange(n - 2)
    D2[idx, idx] = 1.0
    D2[idx, idx + 1] = -2.0
    D2[idx, idx + 2] = 1.0

    # Choose regularization strength via Morozov discrepancy principle (tau = 1.12)
    target_res = 1.12 * np.sqrt(m) * noise_std
    best_x = None
    best_gap = np.inf
    for alpha in np.geomspace(1e3, 1e7, 25):
        A = np.vstack([T, np.sqrt(alpha) * D2])
        b = np.concatenate([y, np.zeros(n - 2)])
        sol = lsq_linear(A, b, bounds=(0.0, np.inf))
        res_norm = float(np.linalg.norm(T @ sol.x - y))
        gap = abs(res_norm - target_res)
        if gap < best_gap:
            best_gap = gap
            best_x = sol.x
    assert best_x is not None
    return np.maximum(best_x, 0.0)


def detect_peaks_subgrid(wavelengths: np.ndarray, spectrum: np.ndarray, num_peaks: int) -> list[float]:
    """Detect top `num_peaks` distinct peaks with parabolic sub-grid refinement."""
    step = float(wavelengths[1] - wavelengths[0])
    min_dist = max(1, int(round(0.05 / step)))
    peaks, props = find_peaks(spectrum, distance=min_dist, prominence=0.15 * float(np.max(spectrum)))
    if peaks.size < num_peaks:
        peaks, props = find_peaks(spectrum, distance=max(1, min_dist // 2))
    # Sort by peak height descending and take top num_peaks
    order = np.argsort(spectrum[peaks])[::-1][:num_peaks]
    selected = sorted(peaks[order].tolist())

    refined = []
    for p in selected:
        if 0 < p < spectrum.size - 1:
            y0, y1, y2 = spectrum[p - 1], spectrum[p], spectrum[p + 1]
            denom = y0 - 2.0 * y1 + y2
            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            refined.append(round(float(wavelengths[p] + delta * step), 6))
        else:
            refined.append(round(float(wavelengths[p]), 6))
    return refined


def solve(data_dir: Path, output_dir: Path) -> dict:
    tm = np.load(data_dir / "transmission_matrix.npz")
    wavelengths = tm["wavelengths_nm"]
    T = tm["T"]
    meas = json.loads((data_dir / "measurements.json").read_text(encoding="utf-8"))

    reconstructed: dict[str, np.ndarray] = {"wavelengths_nm": wavelengths}
    summary_cases: dict[str, dict] = {}

    for rec in meas["cases"]:
        cid = rec["case_id"]
        regime = rec["regime"]
        y = np.array(rec["y"], dtype=np.float64)
        noise_std = float(rec["noise_std"])

        if regime == "narrowband_doublet":
            x_hat = reconstruct_narrowband(T, y, noise_std)
            peaks = detect_peaks_subgrid(wavelengths, x_hat, int(rec["expected_num_peaks"]))
            sep = round(peaks[1] - peaks[0], 6) if len(peaks) >= 2 else None
        else:
            x_hat = reconstruct_broadband(T, y, noise_std)
            peaks = []
            sep = None

        rel_res = float(np.linalg.norm(T @ x_hat - y) / np.linalg.norm(y))
        reconstructed[cid] = x_hat
        summary_cases[cid] = {
            "regime": regime,
            "relative_residual": round(rel_res, 8),
            "min_value": round(float(np.min(x_hat)), 10),
            "detected_peaks_nm": peaks,
            "peak_separation_nm": sep,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_dir / "reconstructed_spectra.npz", **reconstructed)
    summary = {"num_cases": len(summary_cases), "cases": summary_cases}
    (output_dir / "reconstruction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 02 Reference Solution")
    parser.add_argument("--data-dir", type=Path, default=Path("/workspace/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/workspace/output"))
    args = parser.parse_args()
    summary = solve(args.data_dir, args.output_dir)
    for cid, info in summary["cases"].items():
        print(f"{cid}: residual={info['relative_residual']:.4f}, peaks={info['detected_peaks_nm']}")


if __name__ == "__main__":
    main()
