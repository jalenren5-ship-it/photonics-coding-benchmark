"""Automated verification tests for Task 03."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator


TASK_DIR = Path(__file__).resolve().parent.parent
_DEFAULT_DATA = Path("/workspace/data")
DATA_DIR = Path(
    os.environ.get("TASK03_DATA_DIR", _DEFAULT_DATA if (_DEFAULT_DATA / "sweep_manifest.json").exists() else TASK_DIR / "data")
)
OUTPUT_DIR = Path(os.environ.get("TASK03_OUTPUT_DIR", "/workspace/output"))


def _ref_metrics(data_dir: Path, manifest: dict) -> tuple[dict, dict]:
    c_val = float(manifest["c_nm_thz"])
    tg = manifest["target_grid"]
    grid = np.linspace(tg["start_nm"], tg["stop_nm"], tg["num_points"])
    ref_info = {}
    ref_arrays = {}

    for entry in manifest["sweeps"]:
        cid = entry["coupler_id"]
        with (data_dir / entry["file"]).open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))[1:]
        arr = np.array([[float(c) for c in r] for r in rows if r], dtype=np.float64)
        x, tb, tc = arr[:, 0], arr[:, 1], arr[:, 2]
        at = entry["axis_type"]
        lam = x if at == "wavelength_nm" else (x * 1000.0 if at == "wavelength_um" else c_val / x)
        idx = np.argsort(lam, kind="mergesort")
        lam, tb, tc = lam[idx], tb[idx], tc[idx]

        # Dedup
        ul, ub, uc = [], [], []
        i = 0
        while i < lam.size:
            j = i + 1
            while j < lam.size and abs(lam[j] - lam[i]) <= 1e-6:
                j += 1
            ul.append(np.mean(lam[i:j]))
            ub.append(np.mean(tb[i:j]))
            uc.append(np.mean(tc[i:j]))
            i = j
        lam, tb, tc = np.array(ul), np.array(ub), np.array(uc)

        flags = []
        if tb.min() < manifest["audit_rules"]["min_power"] or tc.min() < manifest["audit_rules"]["min_power"]:
            flags.append("negative_power")
        if (tb + tc).max() > manifest["audit_rules"]["max_total_power"]:
            flags.append("passivity_violation")
        if lam[0] > tg["start_nm"] + 1e-6 or lam[-1] < tg["stop_nm"] - 1e-6:
            flags.append("insufficient_band_coverage")

        if flags:
            ref_info[cid] = {"valid": False, "audit_flags": flags, "num_dedup": lam.size}
        else:
            tbi = PchipInterpolator(lam, tb)(grid)
            tci = PchipInterpolator(lam, tc)(grid)
            ref_arrays[f"{cid}__T_bar"] = tbi
            ref_arrays[f"{cid}__T_cross"] = tci
            tot = tbi + tci
            r = tci / tot
            max_el = float(np.max(-10.0 * np.log10(tot)))
            max_imb = float(np.max(np.abs(10.0 * np.log10(tci / tbi))))
            ref_info[cid] = {
                "valid": True,
                "audit_flags": [],
                "num_dedup": lam.size,
                "max_excess_loss_db": max_el,
                "mean_splitting_ratio": float(np.mean(r)),
                "splitting_ratio_std": float(np.std(r, ddof=0)),
                "max_imbalance_db": max_imb,
                "pass_3db_spec": (
                    max_el <= manifest["spec"]["max_excess_loss_db"]
                    and max_imb <= manifest["spec"]["max_imbalance_db"]
                ),
            }
    return ref_info, ref_arrays


@pytest.fixture(scope="module")
def bundle():
    rep_path = OUTPUT_DIR / "coupler_qa_report.json"
    npz_path = OUTPUT_DIR / "resampled_spectra.npz"
    assert rep_path.exists(), f"Missing {rep_path}"
    assert npz_path.exists(), f"Missing {npz_path}"
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    npz = np.load(npz_path)
    manifest = json.loads((DATA_DIR / "sweep_manifest.json").read_text(encoding="utf-8"))
    ref_info, ref_arrays = _ref_metrics(DATA_DIR, manifest)
    return report, npz, manifest, ref_info, ref_arrays


def test_counts_and_invalid_audit(bundle) -> None:
    report, _, manifest, ref_info, _ = bundle
    assert report["total_sweeps"] == 20
    assert report["valid_count"] == 18
    assert report["invalid_coupler_ids"] == ["coupler_07", "coupler_15"]
    assert set(report["couplers"].keys()) == {e["coupler_id"] for e in manifest["sweeps"]}

    assert report["couplers"]["coupler_07"]["valid"] is False
    assert report["couplers"]["coupler_07"]["audit_flags"] == ["passivity_violation"]
    assert report["couplers"]["coupler_15"]["valid"] is False
    assert report["couplers"]["coupler_15"]["audit_flags"] == ["insufficient_band_coverage"]

    # Duplicate rows were merged properly (222 raw -> 221 dedup)
    for dup_cid in ("coupler_03", "coupler_11", "coupler_17"):
        assert report["couplers"][dup_cid]["num_raw_rows"] == 222
        assert report["couplers"][dup_cid]["num_dedup_points"] == 221


def test_resampled_spectra_and_metrics(bundle) -> None:
    report, npz, manifest, ref_info, ref_arrays = bundle
    tg = manifest["target_grid"]
    expected_grid = np.linspace(tg["start_nm"], tg["stop_nm"], tg["num_points"])
    assert np.allclose(npz["wavelengths_nm"], expected_grid, atol=1e-9)

    for cid, ref in ref_info.items():
        got = report["couplers"][cid]
        assert got["valid"] is ref["valid"]
        assert got["audit_flags"] == ref["audit_flags"]
        assert got["num_dedup_points"] == ref["num_dedup"]
        if not ref["valid"]:
            assert got["pass_3db_spec"] is False
            assert got["max_excess_loss_db"] is None
            assert f"{cid}__T_bar" not in npz
        else:
            assert np.allclose(npz[f"{cid}__T_bar"], ref_arrays[f"{cid}__T_bar"], atol=1e-5)
            assert np.allclose(npz[f"{cid}__T_cross"], ref_arrays[f"{cid}__T_cross"], atol=1e-5)
            for key in ("max_excess_loss_db", "mean_splitting_ratio", "splitting_ratio_std", "max_imbalance_db"):
                assert abs(got[key] - ref[key]) < 1e-5, f"{cid}.{key}: got {got[key]}, ref {ref[key]}"
            assert got["pass_3db_spec"] is ref["pass_3db_spec"]


def test_passing_ranking(bundle) -> None:
    report, _, _, ref_info, _ = bundle
    expected_passing = sorted(
        [
            (v["max_imbalance_db"], v["max_excess_loss_db"], cid)
            for cid, v in ref_info.items()
            if v["valid"] and v["pass_3db_spec"]
        ],
        key=lambda t: (t[0], t[1], t[2]),
    )
    expected_ids = [t[2] for t in expected_passing]
    assert len(expected_ids) >= 5, "Expected at least 5 passing 3 dB couplers"
    assert report["passing_coupler_ids"] == expected_ids
    assert report["best_coupler_id"] == expected_ids[0]
