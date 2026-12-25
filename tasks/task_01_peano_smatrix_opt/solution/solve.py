"""Reference solution for Task 01: Silicon Waveguide Network S-Matrix Screening."""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import numpy as np


def build_coupler_matrices(couplers: list[dict], wavelengths_nm: np.ndarray, lambda0_nm: float) -> np.ndarray:
    """Return array of shape (K+1, N, 2, 2) complex128 transfer matrices."""
    num_c = len(couplers)
    n_wl = wavelengths_nm.size
    mats = np.empty((num_c, n_wl, 2, 2), dtype=np.complex128)
    dlam = wavelengths_nm - lambda0_nm
    for k, c in enumerate(couplers):
        theta = c["theta0_rad"] + c["dispersion_rad_per_nm"] * dlam
        kappa = np.sin(theta) ** 2
        t_amp = 10.0 ** (-c["insertion_loss_db"] / 20.0)
        sq_bar = np.sqrt(1.0 - kappa)
        sq_cross = 1j * np.sqrt(kappa)
        mats[k, :, 0, 0] = t_amp * sq_bar
        mats[k, :, 0, 1] = t_amp * sq_cross
        mats[k, :, 1, 0] = t_amp * sq_cross
        mats[k, :, 1, 1] = t_amp * sq_bar
    return mats


def build_stage_propagators(
    stages: list[dict],
    waveguide: dict,
    wavelengths_nm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return base (zero-phase-shift) upper and lower propagation arrays of shape (K, N)."""
    lam0 = waveguide["lambda0_nm"]
    n_eff = waveguide["n_eff0"] - (waveguide["n_g"] - waveguide["n_eff0"]) * (wavelengths_nm - lam0) / lam0
    alpha = waveguide["loss_db_per_cm"]
    lam_um = wavelengths_nm * 1e-3

    num_s = len(stages)
    n_wl = wavelengths_nm.size
    prop_u = np.empty((num_s, n_wl), dtype=np.complex128)
    prop_l = np.empty((num_s, n_wl), dtype=np.complex128)

    for k, st in enumerate(stages):
        lu = st["upper_length_um"]
        ll = st["lower_length_um"]
        att_u = 10.0 ** (-(alpha * lu * 1e-4) / 20.0)
        att_l = 10.0 ** (-(alpha * ll * 1e-4) / 20.0)
        prop_u[k] = att_u * np.exp(1j * (2.0 * np.pi * n_eff * lu / lam_um))
        prop_l[k] = att_l * np.exp(1j * (2.0 * np.pi * n_eff * ll / lam_um))
    return prop_u, prop_l


def simulate_layout(
    layout: tuple[int, ...],
    phase_levels: np.ndarray,
    coupler_mats: np.ndarray,
    prop_u: np.ndarray,
    prop_l: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Simulate all (len(phase_levels) ** len(layout)) states for a layout.

    Returns:
        spectra: shape (S, N) real power transmission |E_out,1|^2
        max_total_power: max(|E_out,1|^2 + |E_out,2|^2) across states and wavelengths
    """
    num_stages = prop_u.shape[0]
    n_wl = prop_u.shape[1]
    state_combos = np.array(list(itertools.product(phase_levels, repeat=len(layout))), dtype=np.float64)
    n_states = state_combos.shape[0]
    layout_map = {stage_idx: col for col, stage_idx in enumerate(layout)}

    # Initial field after coupler 0 with input [1, 0]^T
    e0 = np.broadcast_to(coupler_mats[0, :, 0, 0], (n_states, n_wl)).copy()
    e1 = np.broadcast_to(coupler_mats[0, :, 1, 0], (n_states, n_wl)).copy()

    for k in range(num_stages):
        if k in layout_map:
            col = layout_map[k]
            phase_factor = np.exp(1j * state_combos[:, col])[:, None]
            e0 *= prop_u[k][None, :] * phase_factor
        else:
            e0 *= prop_u[k][None, :]
        e1 *= prop_l[k][None, :]

        # Apply coupler k+1
        c = coupler_mats[k + 1]
        ne0 = c[:, 0, 0][None, :] * e0 + c[:, 0, 1][None, :] * e1
        ne1 = c[:, 1, 0][None, :] * e0 + c[:, 1, 1][None, :] * e1
        e0, e1 = ne0, ne1

    p0 = (e0.real ** 2 + e0.imag ** 2)
    p1 = (e1.real ** 2 + e1.imag ** 2)
    max_total_power = float(np.max(p0 + p1))
    return p0, max_total_power


def compute_correlation_metrics(
    spectra: np.ndarray,
    step_nm: float,
    max_lag_nm: float,
) -> tuple[float, float]:
    """Compute (mean_abs_xcorr_peak, mean_autocorr_hwhm_nm)."""
    n_states, n_wl = spectra.shape
    centered = spectra - spectra.mean(axis=1, keepdims=True)
    stds = np.sqrt(np.mean(centered ** 2, axis=1, keepdims=True))
    z = centered / stds

    max_lag = int(np.floor(max_lag_nm / step_nm + 1e-9))
    peak_mat = np.zeros((n_states, n_states), dtype=np.float64)
    autocorr = np.empty((n_states, max_lag + 1), dtype=np.float64)

    for m in range(max_lag + 1):
        c_m = (z[:, : n_wl - m] @ z[:, m:].T) / (n_wl - m)
        autocorr[:, m] = np.diag(c_m)
        sym_abs = np.maximum(np.abs(c_m), np.abs(c_m.T))
        np.maximum(peak_mat, sym_abs, out=peak_mat)

    iu = np.triu_indices(n_states, k=1)
    mean_abs_xcorr_peak = float(np.mean(peak_mat[iu]))

    hwhms = np.empty(n_states, dtype=np.float64)
    for s in range(n_states):
        curve = autocorr[s]
        below = np.where(curve[1:] <= 0.5)[0]
        if below.size == 0:
            hwhms[s] = max_lag * step_nm
        else:
            m_idx = int(below[0]) + 1
            y0, y1 = curve[m_idx - 1], curve[m_idx]
            frac = (y0 - 0.5) / (y0 - y1) if y0 != y1 else 0.0
            hwhms[s] = ((m_idx - 1) + frac) * step_nm
    mean_hwhm = float(np.mean(hwhms))
    return mean_abs_xcorr_peak, mean_hwhm


def solve(config_path: Path, output_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    wg_grid = config["wavelength_grid"]
    wavelengths = np.linspace(wg_grid["start_nm"], wg_grid["stop_nm"], wg_grid["num_points"])
    step_nm = float((wg_grid["stop_nm"] - wg_grid["start_nm"]) / (wg_grid["num_points"] - 1))
    max_lag_nm = float(config["max_lag_nm"])
    phase_levels = np.array(config["phase_levels_rad"], dtype=np.float64)

    coupler_mats = build_coupler_matrices(config["couplers"], wavelengths, config["waveguide"]["lambda0_nm"])
    prop_u, prop_l = build_stage_propagators(config["stages"], config["waveguide"], wavelengths)

    # Baseline 3-electrode layout
    base_layout = tuple(config["baseline_3electrode_layout"])
    base_spectra, _ = simulate_layout(base_layout, phase_levels, coupler_mats, prop_u, prop_l)
    base_xcorr, base_hwhm = compute_correlation_metrics(base_spectra, step_nm, max_lag_nm)

    # Screen all C(K, 4) layouts
    num_stages = len(config["stages"])
    num_active = int(config["num_active_electrodes"])
    results = []
    for layout in itertools.combinations(range(num_stages), num_active):
        spectra, max_p = simulate_layout(layout, phase_levels, coupler_mats, prop_u, prop_l)
        xcorr, hwhm = compute_correlation_metrics(spectra, step_nm, max_lag_nm)
        results.append((xcorr, hwhm, list(layout), max_p))

    results.sort(key=lambda r: (r[0], r[1], r[2]))
    best_xcorr, best_hwhm, best_layout, best_max_p = results[0]
    reduction_pct = ((base_xcorr - best_xcorr) / base_xcorr) * 100.0

    output = {
        "num_layouts_evaluated": len(results),
        "num_states_per_4e_layout": int(len(phase_levels) ** num_active),
        "wavelength_step_nm": round(step_nm, 8),
        "max_lag_nm": max_lag_nm,
        "baseline_3electrode": {
            "layout": list(base_layout),
            "num_states": int(len(phase_levels) ** len(base_layout)),
            "mean_abs_xcorr_peak": round(base_xcorr, 8),
            "mean_autocorr_hwhm_nm": round(base_hwhm, 8),
        },
        "best_4electrode": {
            "layout": best_layout,
            "num_states": int(len(phase_levels) ** num_active),
            "mean_abs_xcorr_peak": round(best_xcorr, 8),
            "mean_autocorr_hwhm_nm": round(best_hwhm, 8),
        },
        "xcorr_reduction_percent": round(reduction_pct, 6),
        "top5_layouts": [
            {
                "rank": idx + 1,
                "layout": r[2],
                "mean_abs_xcorr_peak": round(r[0], 8),
                "mean_autocorr_hwhm_nm": round(r[1], 8),
            }
            for idx, r in enumerate(results[:5])
        ],
        "passivity_max_total_power": round(best_max_p, 8),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Task 01 Reference Solution")
    parser.add_argument("--config", type=Path, default=Path("/workspace/data/network_config.json"))
    parser.add_argument("--output", type=Path, default=Path("/workspace/output/screening_result.json"))
    args = parser.parse_args()
    res = solve(args.config, args.output)
    print(
        f"Best 4-electrode layout: {res['best_4electrode']['layout']} | "
        f"xcorr={res['best_4electrode']['mean_abs_xcorr_peak']:.5f} "
        f"(vs 3e baseline {res['baseline_3electrode']['mean_abs_xcorr_peak']:.5f}, "
        f"-{res['xcorr_reduction_percent']:.2f}%)"
    )


if __name__ == "__main__":
    main()
