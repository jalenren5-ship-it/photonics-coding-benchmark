# Task 02: Regularized Spectral Reconstruction & 0.1 nm Doublet Resolution

## Background

An on-chip computational spectrometer maps an unknown incident optical power spectrum $x \in \mathbb{R}_{\ge 0}^{N}$ to $M$ detector channel intensities via a calibrated transmission matrix $T \in \mathbb{R}^{M \times N}$:
$$y = T x + \varepsilon$$
Because $M = 81 < N = 401$, the inverse problem is underdetermined and sensitive to measurement noise $\varepsilon$. Physically valid optical spectra must satisfy non-negativity ($x \ge 0$) and require appropriate regularization (sparsity-promoting for narrowband laser lines / doublets; smoothness-promoting for broadband continuous spectra).

Your goal is to implement a non-negative regularized spectral reconstruction pipeline that recovers both narrowband **0.10 nm doublets** across three noisy measurement runs and a continuous **broadband spectral envelope**, then extracts peak wavelengths for narrowband cases.

---

## Input Specification

Files located in `/workspace/data/` (overridable via `--data-dir`):

1. `transmission_matrix.npz`:
   - `wavelengths_nm`: float64 array of shape `(401,)`, uniform from `1548.0` to `1552.0` nm (step `0.01` nm).
   - `T`: float64 array of shape `(81, 401)`, calibrated non-negative transmission matrix.
2. `measurements.json`:
   - Contains `cases`: a list of 4 measurement records, each with:
     - `case_id`: unique string identifier
     - `regime`: `"narrowband_doublet"` or `"broadband"`
     - `snr_db`: nominal measurement SNR (dB)
     - `noise_std`: detector noise standard deviation
     - `expected_num_peaks`: integer (`2`) for narrowband cases, `null` for broadband
     - `y`: list of `81` measured channel intensities

---

## Algorithmic Requirements

1. **Physical Non-Negativity**: All reconstructed spectra must satisfy $x_i \ge 0$ for every wavelength index $i$ (bounded least squares / constrained convex optimization).
2. **Doublet Resolution**: For each `"narrowband_doublet"` case, reconstruct the spectrum and identify the top-2 distinct spectral peaks (sorted ascending in wavelength, using parabolic/quadratic sub-grid refinement or peak centroiding around local maxima).
3. **Broadband Fidelity**: For `"broadband"` cases, avoid over-sparsification and recover the smooth envelope accurately using smoothness regularization (e.g., 2nd-order finite-difference Tikhonov penalty with non-negativity constraints).
4. **Data Consistency**: Reconstructed spectra must remain consistent with the forward model $Tx \approx y$.

---

## Output Contract

Write two files to `/workspace/output/` (overridable via `--output-dir`):

1. `reconstructed_spectra.npz`:
   - `wavelengths_nm`: shape `(401,)`
   - One float64 array of shape `(401,)` per `case_id` (key name = exact `case_id`).
2. `reconstruction_summary.json`:

```json
{
  "num_cases": 4,
  "cases": {
    "doublet_0p10nm_run1": {
      "regime": "narrowband_doublet",
      "relative_residual": 0.03,
      "min_value": 0.0,
      "detected_peaks_nm": [1549.95, 1550.05],
      "peak_separation_nm": 0.1
    }
  }
}
```

- `relative_residual` $= \|T \hat{x} - y\|_2 / \|y\|_2$.
- `detected_peaks_nm`: ascending list of 2 floats for `"narrowband_doublet"` cases; empty list `[]` for `"broadband"`.
- `peak_separation_nm`: `detected_peaks_nm[1] - detected_peaks_nm[0]` for doublet cases; `null` for broadband.

---

## Acceptance Criteria

Automated tests in `tests/test_outputs.py` grade against hidden ground truth (`ground_truth.npz`):
1. Schema completeness and non-negativity (`min(x_hat) >= -1e-9`) for all 4 cases.
2. For all 3 `"narrowband_doublet"` runs:
   - Exactly 2 distinct peaks detected.
   - Each detected peak within **`0.02 nm`** of the true wavelength (`1549.95 nm` and `1550.05 nm`).
   - Reconstructed peak separation within **`0.025 nm`** of `0.10 nm`.
   - Pearson correlation with ground-truth spectrum $\ge 0.90$.
3. For `"broadband_envelope"`:
   - Pearson correlation with ground truth $\ge 0.96$.
   - Relative L2 error $\|\hat{x} - x_{\text{true}}\|_2 / \|x_{\text{true}}\|_2 \le 0.18$.
4. Relative forward residual consistent with measurement noise level ($\le 0.12$).
