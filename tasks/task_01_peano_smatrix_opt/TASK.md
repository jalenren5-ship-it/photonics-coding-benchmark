# Task 01: Silicon Waveguide Network Scattering-Matrix Modeling & Thermo-Optic Layout Screening

## Background

In an on-chip thermo-optically reconfigurable computational spectrometer, a single-output silicon waveguide interferometer network is modulated by discrete phase-shifter states to generate a bank of diverse spectral transmission responses $T_s(\lambda)$. Lower inter-state spectral cross-correlation yields better conditioning of the transmission matrix and higher spectral reconstruction accuracy.

Your goal is to implement a vectorized scattering/transfer-matrix simulator for a 10-stage dispersive silicon waveguide network, screen all $\binom{10}{4} = 210$ four-electrode layouts (each yielding $3^4 = 81$ transmission states), compare the optimal 4-electrode layout against a provided 3-electrode baseline ($3^3 = 27$ states), and write the structured optimization results to disk.

---

## Input Specification

Read `/workspace/data/network_config.json` (or the path passed via `--config`, defaulting to `/workspace/data/network_config.json`). Key fields:

- `waveguide`: `lambda0_nm`, `n_eff0`, `n_g`, `loss_db_per_cm`
- `wavelength_grid`: `start_nm`, `stop_nm`, `num_points` (uniform grid via `np.linspace`)
- `couplers`: list of $K+1 = 11$ directional couplers (`theta0_rad`, `dispersion_rad_per_nm`, `insertion_loss_db`)
- `stages`: list of $K = 10$ delay stages (`stage_index`, `upper_length_um`, `lower_length_um`)
- `phase_levels_rad`: 3 discrete thermo-optic phase shifts $[\phi_0, \phi_1, \phi_2]$
- `num_active_electrodes`: `4`
- `baseline_3electrode_layout`: list of 3 stage indices, e.g. `[1, 4, 7]`
- `max_lag_nm`: `10.0`

---

## Physical & Mathematical Model

### 1. Dispersive Silicon Waveguide
Around $\lambda_0$, the effective refractive index is modeled linearly via the group index $n_g$:
$$n_{\text{eff}}(\lambda) = n_{\text{eff},0} - (n_g - n_{\text{eff},0}) \frac{\lambda - \lambda_0}{\lambda_0}$$

For a waveguide arm of length $L$ (in $\mu\text{m}$), propagation loss $\alpha$ (in $\text{dB/cm}$), and applied phase shift $\Delta\phi$ (in radians), the complex field propagation factor is:
$$a(L, \lambda, \Delta\phi) = 10^{-\frac{\alpha \cdot L \cdot 10^{-4}}{20}} \exp\!\left(i \left(\frac{2\pi \, n_{\text{eff}}(\lambda) \, L}{\lambda \cdot 10^{-3}} + \Delta\phi\right)\right)$$
where $\lambda$ is in nm.

### 2. Cascaded Transfer Matrix
Each $2 \times 2$ directional coupler $k \in \{0, \dots, K\}$ has cross-coupling power ratio:
$$\kappa_k(\lambda) = \sin^2\!\left(\theta_{0,k} + s_k (\lambda - \lambda_0)\right)$$
and amplitude transmission $t_{c,k} = 10^{-\text{IL}_k / 20}$, with transfer matrix:
$$M_{\text{DC},k}(\lambda) = t_{c,k} \begin{pmatrix} \sqrt{1 - \kappa_k(\lambda)} & i\sqrt{\kappa_k(\lambda)} \\ i\sqrt{\kappa_k(\lambda)} & \sqrt{1 - \kappa_k(\lambda)} \end{pmatrix}$$

Each delay stage $k \in \{0, \dots, K-1\}$ applies diagonal propagation matrix:
$$D_k(\lambda; \Delta\phi_k) = \operatorname{diag}\!\left(a(L_{k,\text{upper}}, \lambda, \Delta\phi_k),\; a(L_{k,\text{lower}}, \lambda, 0)\right)$$
where $\Delta\phi_k \in \text{phase\_levels\_rad}$ if stage $k$ is selected in the active electrode layout, and $\Delta\phi_k = 0$ otherwise.

With unit input excitation $E_{\text{in}} = [1, 0]^T$, the output field vector is:
$$E_{\text{out}}(\lambda) = M_{\text{DC},K}(\lambda) \left(\prod_{k=K-1}^{0} D_k(\lambda; \Delta\phi_k)\, M_{\text{DC},k}(\lambda)\right) \begin{pmatrix} 1 \\ 0 \end{pmatrix}$$
The single-port output power transmission spectrum is $T_s(\lambda) = |E_{\text{out},1}(\lambda)|^2$.

### 3. Spectral Correlation Metrics
For a layout generating $S$ transmission spectra $T_s[n]$ ($s \in \{0, \dots, S-1\}$, $n \in \{0, \dots, N-1\}$) on uniform grid step $\delta\lambda = (\lambda_{\text{stop}} - \lambda_{\text{start}}) / (N - 1)$:

1. Center and normalize each spectrum:
   $$\tilde{T}_s[n] = T_s[n] - \frac{1}{N}\sum_{r=0}^{N-1} T_s[r], \qquad \sigma_s = \sqrt{\frac{1}{N}\sum_{r=0}^{N-1} \tilde{T}_s[r]^2}, \qquad Z_s[n] = \frac{\tilde{T}_s[n]}{\sigma_s}$$
2. Let $M_{\text{lag}} = \lfloor \text{max\_lag\_nm} / \delta\lambda + 10^{-9} \rfloor$. For each integer lag $m \in \{0, 1, \dots, M_{\text{lag}}\}$, define the overlap-normalized correlation matrix:
   $$C_{ij}[m] = \frac{1}{N - m} \sum_{n=0}^{N-1-m} Z_i[n]\, Z_j[n + m]$$
3. **Mean Absolute Cross-Correlation Peak (`mean_abs_xcorr_peak`)**:
   For each unordered state pair $0 \le i < j < S$, define the symmetric peak correlation within $|\Delta\lambda| \le \text{max\_lag\_nm}$ (including zero lag):
   $$p_{ij} = \max_{0 \le m \le M_{\text{lag}}} \max\!\left(|C_{ij}[m]|,\; |C_{ji}[m]|\right)$$
   Then `mean_abs_xcorr_peak` is the arithmetic mean of $p_{ij}$ over all $\binom{S}{2}$ pairs.
4. **Mean Autocorrelation HWHM (`mean_autocorr_hwhm_nm`)**:
   For each state $s$, consider its autocorrelation curve $A_s[m] = C_{ss}[m]$ for $m = 0, \dots, M_{\text{lag}}$ (with $A_s[0] = 1$). Find the smallest index $m \ge 1$ where $A_s[m] \le 0.5$, and compute HWHM by linear interpolation between $m-1$ and $m$:
   $$\text{HWHM}_s = \left((m - 1) + \frac{A_s[m-1] - 0.5}{A_s[m-1] - A_s[m]}\right) \delta\lambda$$
   `mean_autocorr_hwhm_nm` is the mean of $\text{HWHM}_s$ over all $S$ states.

---

## Output Contract

Write `/workspace/output/screening_result.json` (or `--output` path) with the exact JSON schema:

```json
{
  "num_layouts_evaluated": 210,
  "num_states_per_4e_layout": 81,
  "wavelength_step_nm": 0.1,
  "max_lag_nm": 10.0,
  "baseline_3electrode": {
    "layout": [1, 4, 7],
    "num_states": 27,
    "mean_abs_xcorr_peak": 0.0,
    "mean_autocorr_hwhm_nm": 0.0
  },
  "best_4electrode": {
    "layout": [0, 1, 2, 3],
    "num_states": 81,
    "mean_abs_xcorr_peak": 0.0,
    "mean_autocorr_hwhm_nm": 0.0
  },
  "xcorr_reduction_percent": 0.0,
  "top5_layouts": [
    {
      "rank": 1,
      "layout": [0, 1, 2, 3],
      "mean_abs_xcorr_peak": 0.0,
      "mean_autocorr_hwhm_nm": 0.0
    }
  ],
  "passivity_max_total_power": 0.0
}
```

- `top5_layouts` must be sorted ascending by `mean_abs_xcorr_peak` (tie-breaking by `mean_autocorr_hwhm_nm`, then lexicographical `layout`).
- `xcorr_reduction_percent` $= \frac{\text{baseline} - \text{best}}{\text{baseline}} \times 100$.
- `passivity_max_total_power`: maximum value of $|E_{\text{out},1}(\lambda)|^2 + |E_{\text{out},2}(\lambda)|^2$ observed across all states and wavelengths of the best 4-electrode layout (must satisfy $\le 1.0 + 10^{-9}$ by passivity).

---

## Acceptance Criteria

Automated tests in `tests/test_outputs.py` verify:
1. Valid JSON schema and exact candidate count (`210` layouts, `81` states).
2. Physical passivity check (`passivity_max_total_power <= 1.0`).
3. Exact match of `baseline_3electrode`, `best_4electrode`, `xcorr_reduction_percent`, and `top5_layouts` against an independent reference calculation within tolerance `1e-5`.
4. Strict monotonic ordering of `top5_layouts` and positive cross-correlation reduction relative to the 3-electrode baseline.
