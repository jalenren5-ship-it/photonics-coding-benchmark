# Task 03: Silicon Directional Coupler Parameter-Sweep Axis Audit & 3 dB Screening

## Background

When sweeping silicon directional coupler geometries across heterogeneous photonic solvers (e.g., FDTD frequency monitors vs. circuit-level wavelength sweeps), exported CSV files often mix axis units (`frequency_THz`, `wavelength_um`, `wavelength_nm`), reverse ordering (ascending frequency corresponds to descending wavelength), unsorted rows, duplicate wavelength points, incomplete band coverage, or unconverged monitor artifacts violating energy conservation ($T_{\text{bar}} + T_{\text{cross}} > 1$).

Your goal is to build an automated QA auditing and screening pipeline over 20 coupler sweep datasets, normalize every valid sweep onto a unified C-band wavelength grid, compute exact optical figures of merit, and rank candidates passing a 3 dB splitter specification.

---

## Input Specification

Files located in `/workspace/data/` (overridable via `--data-dir`):

- `sweep_manifest.json`: lists all 20 couplers (`coupler_id`, `file`, `gap_nm`, `coupling_length_um`, `axis_type`), target grid (`1530.0–1565.0 nm`, `351` points via `np.linspace`), 3 dB specification thresholds, and audit rules.
- `sweeps/coupler_01.csv` ... `sweeps/coupler_20.csv`: 3-column CSVs (`<axis_col>,T_bar,T_cross`).

---

## Processing & Audit Rules

For each coupler listed in `sweep_manifest.json`:

1. **Axis Conversion to Vacuum Wavelength (nm)**:
   - `wavelength_nm`: use directly.
   - `wavelength_um`: multiply by `1000.0`.
   - `frequency_THz`: convert via exact SI speed of light $c = 299{,}792{,}458\text{ m/s}$:
     $$\lambda[\text{nm}] = \frac{299792.458}{f[\text{THz}]}$$
2. **Sorting & Deduplication**:
   - Sort samples strictly ascending by wavelength $\lambda$.
   - Merge consecutive samples whose wavelengths differ by $\le 10^{-6}\text{ nm}$ by averaging their $(\lambda, T_{\text{bar}}, T_{\text{cross}})$ values.
3. **Integrity & Physical Audit** (evaluate on the deduplicated raw sweep):
   - Flag `"negative_power"` if $\min(T_{\text{bar}}) < -10^{-4}$ or $\min(T_{\text{cross}}) < -10^{-4}$.
   - Flag `"passivity_violation"` if $\max(T_{\text{bar}} + T_{\text{cross}}) > 1.02$.
   - Flag `"insufficient_band_coverage"` if $\lambda_{\min} > 1530.0 + 10^{-6}$ or $\lambda_{\max} < 1565.0 - 10^{-6}$.
   - A coupler is `valid` iff it has zero audit flags.
4. **Resampling (Valid Couplers Only)**:
   - Interpolate $T_{\text{bar}}(\lambda)$ and $T_{\text{cross}}(\lambda)$ onto the uniform target C-band grid (`np.linspace(1530.0, 1565.0, 351)`) using `scipy.interpolate.PchipInterpolator`.
5. **Optical Figures of Merit (on the 351-point C-band grid)**:
   Let $T_{\text{tot}}(\lambda) = T_{\text{bar}}(\lambda) + T_{\text{cross}}(\lambda)$ and splitting ratio $R(\lambda) = T_{\text{cross}}(\lambda) / T_{\text{tot}}(\lambda)$.
   - `max_excess_loss_db` $= \max_\lambda \left(-10 \log_{10} T_{\text{tot}}(\lambda)\right)$
   - `mean_splitting_ratio` $= \text{mean}_\lambda(R(\lambda))$
   - `splitting_ratio_std` $= \text{std}_\lambda(R(\lambda))$ (population std, `ddof=0`)
   - `max_imbalance_db` $= \max_\lambda \left|10 \log_{10} \frac{T_{\text{cross}}(\lambda)}{T_{\text{bar}}(\lambda)}\right|$
   - `pass_3db_spec`: `true` iff `max_excess_loss_db <= 0.50` AND `max_imbalance_db <= 1.00`.
6. **Ranking**:
   - `passing_coupler_ids`: list of passing `coupler_id`s sorted ascending by `(max_imbalance_db, max_excess_loss_db, coupler_id)`.
   - `best_coupler_id`: first element of `passing_coupler_ids`.

---

## Output Contract

Write two files to `/workspace/output/` (overridable via `--output-dir`):

1. `coupler_qa_report.json`:
```json
{
  "total_sweeps": 20,
  "valid_count": 18,
  "invalid_coupler_ids": ["coupler_07", "coupler_15"],
  "passing_coupler_ids": ["..."],
  "best_coupler_id": "...",
  "couplers": {
    "coupler_01": {
      "valid": true,
      "audit_flags": [],
      "num_raw_rows": 221,
      "num_dedup_points": 221,
      "max_excess_loss_db": 0.18,
      "mean_splitting_ratio": 0.50,
      "splitting_ratio_std": 0.01,
      "max_imbalance_db": 0.30,
      "pass_3db_spec": true
    }
  }
}
```
For invalid couplers, set the 4 numeric metric fields to `null` and `pass_3db_spec` to `false`.

2. `resampled_spectra.npz`:
   - `wavelengths_nm`: shape `(351,)`
   - For every valid coupler `<cid>`, `<cid>__T_bar` and `<cid>__T_cross`, each of shape `(351,)`.

---

## Acceptance Criteria

Automated tests in `tests/test_outputs.py` verify:
1. All 20 sweeps accounted for; invalid sweeps (`coupler_07`, `coupler_15`) accurately identified with exact audit flags.
2. Exact frequency-to-wavelength conversion, sorting, and duplicate merging.
3. Exact PCHIP resampled spectra and optical metrics within `1e-5` tolerance against an independent reference verifier.
4. Exact passing candidate list and optimal 3 dB coupler ranking.
