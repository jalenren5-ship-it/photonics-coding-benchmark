"""Automated verification tests for Task 01."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import numpy as np
import pytest


TASK_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_CFG = Path("/workspace/data/network_config.json")
CONFIG_PATH = Path(
    os.environ.get("TASK01_CONFIG", _DEFAULT_CFG if _DEFAULT_CFG.exists() else TASK_DIR / "data" / "network_config.json")
)
OUTPUT_PATH = Path(os.environ.get("TASK01_OUTPUT", "/workspace/output/screening_result.json"))


def _independent_eval_layout(config: dict, layout: list[int]) -> tuple[float, float, float]:
    """Independent reference evaluator for a single electrode layout."""
    wg = config["waveguide"]
    grid = config["wavelength_grid"]
    lam = np.linspace(grid["start_nm"], grid["stop_nm"], grid["num_points"])
    step = (grid["stop_nm"] - grid["start_nm"]) / (grid["num_points"] - 1)
    n_eff = wg["n_eff0"] - (wg["n_g"] - wg["n_eff0"]) * (lam - wg["lambda0_nm"]) / wg["lambda0_nm"]
    alpha = wg["loss_db_per_cm"]

    phases = config["phase_levels_rad"]
    combos = list(itertools.product(phases, repeat=len(layout)))
    n_states = len(combos)
    spectra = np.empty((n_states, lam.size), dtype=np.float64)
    max_power = 0.0

    # Precompute couplers
    c_list = []
    for c in config["couplers"]:
        k = np.sin(c["theta0_rad"] + c["dispersion_rad_per_nm"] * (lam - wg["lambda0_nm"])) ** 2
        amp = 10.0 ** (-c["insertion_loss_db"] / 20.0)
        c_list.append((amp * np.sqrt(1.0 - k), 1j * amp * np.sqrt(k)))

    pos = {st: idx for idx, st in enumerate(layout)}
    for s_idx, ph_tuple in enumerate(combos):
        e0, e1 = c_list[0][0].copy(), c_list[0][1].copy()
        for k, st in enumerate(config["stages"]):
            dphi = ph_tuple[pos[k]] if k in pos else 0.0
            lu, ll = st["upper_length_um"], st["lower_length_um"]
            au = (10.0 ** (-(alpha * lu * 1e-4) / 20.0)) * np.exp(
                1j * (2.0 * np.pi * n_eff * lu / (lam * 1e-3) + dphi)
            )
            al = (10.0 ** (-(alpha * ll * 1e-4) / 20.0)) * np.exp(
                1j * (2.0 * np.pi * n_eff * ll / (lam * 1e-3))
            )
            e0 = e0 * au
            e1 = e1 * al
            b, x = c_list[k + 1]
            e0, e1 = b * e0 + x * e1, x * e0 + b * e1
        p0 = np.abs(e0) ** 2
        p1 = np.abs(e1) ** 2
        spectra[s_idx] = p0
        max_power = max(max_power, float(np.max(p0 + p1)))

    # Correlation metrics
    z = spectra - spectra.mean(axis=1, keepdims=True)
    z = z / np.sqrt(np.mean(z ** 2, axis=1, keepdims=True))
    m_max = int(np.floor(config["max_lag_nm"] / step + 1e-9))
    peaks = np.zeros((n_states, n_states))
    ac = np.zeros((n_states, m_max + 1))
    n = lam.size
    for m in range(m_max + 1):
        cm = (z[:, : n - m] @ z[:, m:].T) / (n - m)
        ac[:, m] = np.diag(cm)
        peaks = np.maximum(peaks, np.maximum(np.abs(cm), np.abs(cm.T)))
    iu = np.triu_indices(n_states, k=1)
    mean_xcorr = float(np.mean(peaks[iu]))

    hwhms = []
    for s in range(n_states):
        idx = int(np.where(ac[s, 1:] <= 0.5)[0][0]) + 1
        y0, y1 = ac[s, idx - 1], ac[s, idx]
        hwhms.append(((idx - 1) + (y0 - 0.5) / (y0 - y1)) * step)
    return mean_xcorr, float(np.mean(hwhms)), max_power


@pytest.fixture(scope="module")
def result() -> dict:
    assert OUTPUT_PATH.exists(), f"Missing output file: {OUTPUT_PATH}"
    return json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_schema_and_counts(result: dict) -> None:
    required_keys = {
        "num_layouts_evaluated",
        "num_states_per_4e_layout",
        "wavelength_step_nm",
        "max_lag_nm",
        "baseline_3electrode",
        "best_4electrode",
        "xcorr_reduction_percent",
        "top5_layouts",
        "passivity_max_total_power",
    }
    assert required_keys.issubset(result.keys())
    assert result["num_layouts_evaluated"] == 210
    assert result["num_states_per_4e_layout"] == 81
    assert abs(result["wavelength_step_nm"] - 0.1) < 1e-9
    assert len(result["top5_layouts"]) == 5


def test_passivity_conservation(result: dict) -> None:
    p = result["passivity_max_total_power"]
    assert 0.0 < p <= 1.0 + 1e-9, f"Unphysical total optical power: {p}"


def test_baseline_and_best_independent_physics(result: dict, config: dict) -> None:
    base = result["baseline_3electrode"]
    assert base["layout"] == config["baseline_3electrode_layout"]
    assert base["num_states"] == 27
    ref_bx, ref_bh, _ = _independent_eval_layout(config, base["layout"])
    assert abs(base["mean_abs_xcorr_peak"] - ref_bx) < 1e-5
    assert abs(base["mean_autocorr_hwhm_nm"] - ref_bh) < 1e-5

    best = result["best_4electrode"]
    assert len(best["layout"]) == 4
    assert len(set(best["layout"])) == 4
    assert best["num_states"] == 81
    ref_x, ref_h, ref_p = _independent_eval_layout(config, best["layout"])
    assert abs(best["mean_abs_xcorr_peak"] - ref_x) < 1e-5
    assert abs(best["mean_autocorr_hwhm_nm"] - ref_h) < 1e-5
    assert abs(result["passivity_max_total_power"] - ref_p) < 1e-5


def test_top5_ordering_and_optimality(result: dict, config: dict) -> None:
    top5 = result["top5_layouts"]
    assert [entry["rank"] for entry in top5] == [1, 2, 3, 4, 5]
    assert top5[0]["layout"] == result["best_4electrode"]["layout"]

    xvals = [entry["mean_abs_xcorr_peak"] for entry in top5]
    assert xvals == sorted(xvals), "top5_layouts must be sorted ascending by mean_abs_xcorr_peak"

    # Verify reported top-5 entries against independent evaluator and spot-check non-top layouts
    for entry in top5:
        rx, rh, _ = _independent_eval_layout(config, entry["layout"])
        assert abs(entry["mean_abs_xcorr_peak"] - rx) < 1e-5
        assert abs(entry["mean_autocorr_hwhm_nm"] - rh) < 1e-5

    # Verify xcorr_reduction_percent formula and positive improvement over 3-electrode baseline
    expected_red = (
        (result["baseline_3electrode"]["mean_abs_xcorr_peak"] - result["best_4electrode"]["mean_abs_xcorr_peak"])
        / result["baseline_3electrode"]["mean_abs_xcorr_peak"]
        * 100.0
    )
    assert abs(result["xcorr_reduction_percent"] - expected_red) < 1e-4
    assert result["xcorr_reduction_percent"] > 0.0, "4-electrode optimum should improve upon 3-electrode baseline"

    # Spot-check 5 diverse layouts to ensure best_4electrode beats them
    best_val = result["best_4electrode"]["mean_abs_xcorr_peak"]
    for probe in ([0, 1, 2, 3], [6, 7, 8, 9], [0, 3, 6, 9], [1, 2, 5, 8], [2, 4, 6, 8]):
        px, _, _ = _independent_eval_layout(config, probe)
        assert best_val <= px + 1e-6, f"Reported best layout beaten by {probe}: {px} < {best_val}"
