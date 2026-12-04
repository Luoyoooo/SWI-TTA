# Diagnostic verification and selective test-time refinement protocol

This protocol translates our dispersion-misfit decoupling and physics-guardrail diagnostics into an actionable checklist for applying test-time adaptation (TTA) to pretrained deep-learning surface-wave dispersion inversion models (e.g., OpenSWI, DispFormer).

---

## Step 1: Exact Input Alignment with Strict Zero-Leakage Masking

1. **Seal off evaluation periods first**: If held-out periods are reserved for independent quality control, apply the held-out mask **before** any preprocessing or interpolation (`swi_tta.data.alignment.prepare_aligned_input`).
2. **Resample onto the backbone training period grid**: Interpolate each station's kept observed dispersion curves onto the pretrained model's exact training period grid without out-of-band extrapolation (masking out-of-range tokens as `-1.0`).
3. **Establish the Input-Aligned Zero-Shot baseline**: In both shallow urban (LongBeach) and deep lithospheric (CSRM) arrays, alignment alone reduces median held-out dispersion misfit. Always treat **Input-Aligned Zero-Shot**—never raw unaligned zero-shot—as the operational baseline.

---

## Step 2: Verify Exact Forward-Solver Convergence and Calibrate the Domain Noise Floor

1. **Eliminate forward-solver root-skipping**: When using `disba` as an exact forward solver, **do not rely on the default phase-velocity step `dc = 0.005 km/s` for shallow near-surface profiles**. Profiles containing deep low-velocity zones (LVZs) can cause coarse root searches to skip the fundamental mode (Mode 0) and lock onto Mode 1, producing artificial >20% misfit tails (e.g., 63.84% vs 0.65% on a representative shallow LVZ profile).
   - **Recommended converged defaults**: `dc = 2.5e-5 km/s` for shallow profiles (2.76 km model grid); `dc = 5.0e-3 km/s` for deep lithospheric profiles (`z <= 300 km`).
   - Run `scripts/run_root_convergence.py` on a representative sample whenever entering a new velocity regime.
2. **Calibrate the unlabeled domain noise floor ($\hat{\sigma}_D$)**: Run converged classical global inversion (e.g., 3 random starts, 20,000 forward evaluations) on an unlabeled calibration subset (100 synthetic stations or 300 stations per field array) and record the median exact kept-period misfit evaluated at the converged `dc`. Across controlled noise-amplitude scans (`0.5×` to `4.0×`), $\hat{\sigma}_D$ tracks the true data noise floor linearly (`0.929–0.953×` in shallow regimes).

---

## Step 3: Regime-Aware Station Screening by Initial Misfit-to-Noise-Floor Ratio ($r_0$)

Compute each station's exact kept-period misfit under Input-Aligned Zero-Shot, $m_0$, and its operational noise-floor-normalized ratio $r_0 = m_0 / \hat{\sigma}_D$. Because simplified global search tracks the shallow noise floor closely ($\hat{\sigma}_D / \sigma_{\text{GT}} \approx 0.91\text{--}1.02\times$) but overestimates deep lithospheric noise floors by $1.82\text{--}1.92\times$, operational routing bounds are regime-aware (validated strictly on synthetic validation sets without test-set leakage):

| Domain | Refine with internal early stopping | Keep the aligned zero-shot profile |
|---|---|---|
| Shallow | $r_0 \ge 2.0$ | $r_0 < 2.0$ |
| Deep | $1.25 \le r_0 \le 3.0$ | Outside this interval. Flag $r_0>3.0$ for inspection or classical inversion. |

The synthetic diagnostic ratio $r_0^{\mathrm{GT}}$ uses the known velocity profile. For deployment, use the domain estimate and check calibration before transferring the bounds.

---

## Step 4: Unfrozen Output Refinement with Internal Holdout ES and Exact Physics Rollback

Executed programmatically via `swi_tta.adaptation.safe_tta.run_operational_protocol` (CLI: `scripts/run_operational_protocol.py`):

1. **Avoid hard freezing strictly at $z > z_{\text{res}} = \lambda_{\max}/3$**: Fundamental-mode Rayleigh sensitivity kernels peak near $\lambda/3$ but retain substantial weight across $(\lambda_{\max}/3, 2\lambda_{\max}/3]$. Hard-freezing $z > \lambda_{\max}/3$ reduces validation resolvable-depth $V_s$ RMSE gains substantially (Shallow Benchmark validation drops from $-24.80\%$ unfrozen to $-5.96\%$ frozen at $\lambda_{\max}/3$, and Deep Benchmark validation drops from $-2.56\%$ to $-0.55\%$). Accordingly, Step 4 leaves refinement unfrozen by default (`enable_zres_freeze=False`; optional sensitivity-tail freezing at `freeze_depth_factor * z_res` remains configurable in code).
2. **Use Holdout Early Stopping (Holdout ES)**: Split each routed station's kept periods internally (80% optimization / 20% internal stopping, strictly disjoint from any external evaluation holdout) and select the iteration minimizing exact `disba` stopping-split misfit.
3. **Final exact verification & automatic rollback**: Evaluate the adapted profile on all kept periods with the converged exact `disba` forward solver (`dc = 2.5e-5` shallow, `dc = 5e-3` deep) and revert to Input-Aligned Zero-Shot if exact forward dispersion is empty, incomplete, non-finite, or fails to lower kept-period misfit.

## Matched comparison

Full-array early stopping uses the same 80/20 split, 11 snapshots and 50-step limit at every station. Count each protocol screen and final verification when comparing calls. On the shallow test benchmark the protocol reduced mean velocity RMSE by 13.47% relative to full-array stopping and halved deployment calls. The deep benchmark used 76.9% fewer deployment calls at similar error. LongBeach-Matched Shallow used 12.1% more deployment calls with 94.5% of stations selected. See manuscript Table 5 and [Table S3](../tables/tableS3_protocol_and_retrained_audit.md) for complete 14-cohort and checkpoint details.
