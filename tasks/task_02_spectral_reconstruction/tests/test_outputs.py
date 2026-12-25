"""Automated verification tests for Task 02 against hidden ground truth."""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
import pytest


TASK_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_DATA = Path("/workspace/data")
DATA_DIR = Path(
    os.environ.get("TASK02_DATA_DIR", _DEFAULT_DATA if (_DEFAULT_DATA / "measurements.json").exists() else TASK_DIR / "data")
)
OUTPUT_DIR = Path(os.environ.get("TASK02_OUTPUT_DIR", "/workspace/output"))
GT_PATH = Path(__file__).resolve().parent / "ground_truth.npz"


@pytest.fixture(scope="module")
def artifacts() -> tuple[dict, np.lib.npyio.NpzFile, np.lib.npyio.NpzFile, np.ndarray, dict]:
    summary_path = OUTPUT_DIR / "reconstruction_summary.json"
    npz_path = OUTPUT_DIR / "reconstructed_spectra.npz"
    assert summary_path.exists(), f"Missing {summary_path}"
    assert npz_path.exists(), f"Missing {npz_path}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rec_npz = np.load(npz_path)
    gt_npz = np.load(GT_PATH)
    tm = np.load(DATA_DIR / "transmission_matrix.npz")["T"]
    meas = json.loads((DATA_DIR / "measurements.json").read_text(encoding="utf-8"))
    return summary, rec_npz, gt_npz, tm, meas


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def test_schema_and_nonnegativity(artifacts) -> None:
    summary, rec_npz, gt_npz, T, meas = artifacts
    assert summary["num_cases"] == 4
    assert np.allclose(rec_npz["wavelengths_nm"], gt_npz["wavelengths_nm"], atol=1e-9)

    for rec in meas["cases"]:
        cid = rec["case_id"]
        assert cid in summary["cases"], f"Missing {cid} in summary"
        assert cid in rec_npz, f"Missing {cid} in reconstructed_spectra.npz"
        x_hat = rec_npz[cid]
        assert x_hat.shape == (401,)
        assert np.all(np.isfinite(x_hat)), f"Non-finite values in {cid}"
        assert float(np.min(x_hat)) >= -1e-9, f"Negative spectrum values in {cid}"

        y = np.array(rec["y"], dtype=np.float64)
        rel_res = float(np.linalg.norm(T @ x_hat - y) / np.linalg.norm(y))
        assert abs(rel_res - summary["cases"][cid]["relative_residual"]) < 1e-4
        assert rel_res <= 0.12, f"Forward residual too high for {cid}: {rel_res:.4f}"


def test_doublet_resolution_across_three_runs(artifacts) -> None:
    summary, rec_npz, gt_npz, _, _ = artifacts
    for cid in ("doublet_0p10nm_run1", "doublet_0p10nm_run2", "doublet_0p10nm_run3"):
        info = summary["cases"][cid]
        peaks = info["detected_peaks_nm"]
        true_peaks = gt_npz[f"{cid}__peaks"]
        assert len(peaks) == 2, f"{cid}: expected 2 peaks, got {peaks}"
        assert peaks[0] < peaks[1], f"{cid}: peaks must be sorted ascending"

        err0 = abs(peaks[0] - float(true_peaks[0]))
        err1 = abs(peaks[1] - float(true_peaks[1]))
        assert err0 <= 0.02, f"{cid}: peak 1 error {err0:.4f} nm > 0.02 nm (got {peaks[0]})"
        assert err1 <= 0.02, f"{cid}: peak 2 error {err1:.4f} nm > 0.02 nm (got {peaks[1]})"

        sep_err = abs(info["peak_separation_nm"] - float(true_peaks[1] - true_peaks[0]))
        assert sep_err <= 0.025, f"{cid}: separation error {sep_err:.4f} nm > 0.025 nm"

        corr = _pearson(rec_npz[cid], gt_npz[cid])
        assert corr >= 0.90, f"{cid}: Pearson correlation {corr:.4f} < 0.90"


def test_broadband_envelope_fidelity(artifacts) -> None:
    summary, rec_npz, gt_npz, _, _ = artifacts
    cid = "broadband_envelope"
    info = summary["cases"][cid]
    assert info["detected_peaks_nm"] == []
    assert info["peak_separation_nm"] is None

    x_hat = rec_npz[cid]
    x_true = gt_npz[cid]
    corr = _pearson(x_hat, x_true)
    rel_l2 = float(np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true))
    assert corr >= 0.96, f"Broadband correlation {corr:.4f} < 0.96"
    assert rel_l2 <= 0.18, f"Broadband relative L2 error {rel_l2:.4f} > 0.18"
