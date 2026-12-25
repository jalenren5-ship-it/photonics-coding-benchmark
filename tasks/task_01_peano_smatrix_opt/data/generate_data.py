"""Generate deterministic synthetic silicon waveguide network configuration for Task 1."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def generate_network_config(output_path: Path) -> dict:
    rng = np.random.default_rng(20260401)
    num_stages = 10

    # Dispersive silicon strip waveguide parameters near 1550 nm (TE0 mode)
    waveguide = {
        "lambda0_nm": 1550.0,
        "n_eff0": 2.45,
        "n_g": 4.20,
        "loss_db_per_cm": 1.8,
    }

    # Wavelength grid: 1525-1575 nm, 501 points (0.1 nm step)
    wavelength_grid = {
        "start_nm": 1525.0,
        "stop_nm": 1575.0,
        "num_points": 501,
    }

    # 11 directional couplers (indices 0..10)
    couplers = []
    for k in range(num_stages + 1):
        couplers.append(
            {
                "index": k,
                "theta0_rad": round(float(rng.uniform(0.55, 1.05)), 6),
                "dispersion_rad_per_nm": round(float(rng.uniform(0.004, 0.011)), 6),
                "insertion_loss_db": round(float(rng.uniform(0.08, 0.18)), 4),
            }
        )

    # 10 waveguide delay stages with distinct asymmetric path lengths (in um)
    # Designed to create rich, low-correlation spectral speckle across C-band
    base_deltas_um = [37.0, 61.0, 103.0, 149.0, 211.0, 283.0, 367.0, 463.0, 577.0, 709.0]
    stages = []
    for k in range(num_stages):
        lower_len = round(float(120.0 + rng.uniform(10.0, 60.0)), 3)
        upper_len = round(float(lower_len + base_deltas_um[k]), 3)
        stages.append(
            {
                "stage_index": k,
                "upper_length_um": upper_len,
                "lower_length_um": lower_len,
            }
        )

    config = {
        "schema_version": "1.0",
        "description": (
            "Synthetic 10-stage cascaded silicon waveguide interferometer network "
            "for thermo-optic computational spectrometer layout optimization."
        ),
        "waveguide": waveguide,
        "wavelength_grid": wavelength_grid,
        "couplers": couplers,
        "stages": stages,
        "phase_levels_rad": [0.0, round(2.0 * np.pi / 3.0, 10), round(4.0 * np.pi / 3.0, 10)],
        "num_active_electrodes": 4,
        "baseline_3electrode_layout": [1, 4, 7],
        "max_lag_nm": 10.0,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "network_config.json"
    generate_network_config(out)
    print(f"Wrote synthetic network config to {out}")
