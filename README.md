<div align="center">

<h1>SWI-TTA</h1>

<h3>Diagnosing dispersion-misfit decoupling and selective test-time refinement in neural surface-wave inversion</h3>

<p>Companion software and reproducible benchmarks</p>

<p>
  <a href="https://luoyoooo.github.io/SWI-TTA/"><strong>🌐 Project Page</strong></a> &nbsp;|&nbsp;
  <a href="docs/USER_GUIDE.md"><strong>📘 User Guide</strong></a> &nbsp;|&nbsp;
  <a href="tutorials/"><strong>🚀 Tutorials</strong></a> &nbsp;|&nbsp;
  <a href="docs/PROTOCOL.md"><strong>🧭 4-Step Protocol</strong></a> &nbsp;|&nbsp;
  <a href="docs/FIGURE_TABLE_MAP.md"><strong>📊 Figures &amp; Tables</strong></a> &nbsp;|&nbsp;
  <a href="data/DATA_AVAILABILITY.md"><strong>🤗 OpenSWI Data</strong></a>
</p>

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0072B2.svg?style=flat-square" alt="MIT License"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10--3.11-009E73.svg?style=flat-square" alt="Python 3.10-3.11"></a>
  <a href="https://github.com/Luoyoooo/SWI-TTA/actions/workflows/ci.yml"><img src="https://github.com/Luoyoooo/SWI-TTA/actions/workflows/ci.yml/badge.svg?branch=main" alt="CPU CI"></a>
  <a href="docs/FIGURE_TABLE_MAP.md"><img src="https://img.shields.io/badge/Figures%20%26%20Tables-Pure%20CPU%20Reproducible-D55E00.svg?style=flat-square" alt="Pure CPU Reproducible"></a>
</p>

<br>

<img src="figures/graphical_abstract.png" width="100%" alt="SWI-TTA Graphical Abstract">

<p><em><strong>Core diagnostic question:</strong> Without shear-wave velocity (V<sub>s</sub>) ground truth on field arrays, how far can dispersion misfit reduction be trusted?</em></p>

</div>

---

## Diagnostic findings and selective refinement

Lowering held-out Rayleigh-wave dispersion misfit does not reliably indicate improved shear-wave velocity ($V_s$) recovery without ground truth. Two distinct mechanisms drive this decoupling: coarse root search in `disba` can skip Mode 0 in shallow low-velocity zones (reducing one representative profile's held-out misfit from 63.84% to 0.65% by step refinement alone), and even with converged forward scoring, per-station refinement near the observational noise floor can lower held-out misfit while increasing $V_s$ error and collapsing cross-station rank correlation. Common safeguards, including discrepancy stopping, freezing below one-third maximum wavelength, and correlation with co-derived tomographic references, can fail to prevent or detect velocity degradation.

**SWI-TTA** translates these diagnostics into an open-source four-step workflow: it reserves evaluation periods before input alignment, verifies converged `disba` root search, screens stations by initial misfit relative to a calibrated domain noise floor, applies unfrozen internal holdout early stopping, and rolls back updates failing exact verification. The same stopping split, eleven snapshots, and 50-step limit apply to the full-array comparator.

## 30-Second Quick Start (Pure CPU)

No GPU or multi-gigabyte dataset download is required to verify the physics audit, run unit tests, and reproduce every manuscript figure and table.

```bash
git clone https://github.com/Luoyoooo/SWI-TTA.git
cd SWI-TTA
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[dev]"

# 1. Pure-CPU installation check + live shallow LVZ root-skipping demo (< 1 s)
python scripts/verify_install.py

# 2. Full unit, invariant, zero-leakage, and hygiene test suite (~5 s)
pytest -v

# 3. Inspect closed-loop 14-cohort operational protocol summary (< 1 s)
python scripts/run_operational_protocol.py --summary-check

# 4. Reproduce all 15 figures (PDF/PNG/SVG) and 7 summary tables (MD/LaTeX) on CPU (~22 s)
python scripts/reproduce_tables.py
python scripts/reproduce_all_figures.py
```

---

## Minimal Python API

```python
from swi_tta.physics.disba_referee import (
    DEFAULT_SHALLOW_DC_KM_S,
    forward_dispersion_diag,
)
from swi_tta.adaptation.safe_tta import run_operational_protocol

# 1. Verify converged fundamental-mode Rayleigh dispersion on a shallow profile
diag = forward_dispersion_diag(vs_profile, depth_km, periods_s, mode=0, dc=DEFAULT_SHALLOW_DC_KM_S)

# 2. Execute the four-step operational protocol (r_0 routing + unfrozen Holdout ES + rollback)
vs_adapted, info = run_operational_protocol(
    vs_init_aligned, surrogate_ensemble, depth_km,
    periods, phase_vel, group_vel, obs_mask, kept_mask,
    domain="shallow", sigma_hat_d=0.00932, dc_shallow=DEFAULT_SHALLOW_DC_KM_S, disba_workers=4,
)
print(f"Routed: {info['routed_fraction']*100:.1f}% | disba saved: {info['disba_call_savings_vs_unrouted_hes_pct']:+.1f}%")
```

See [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) for complete input/output schemas, CLI flags, and Python API details, and [`tutorials/`](tutorials/) for 3 runnable pure-CPU Jupyter notebooks.

---

## Selective refinement versus full-array early stopping (Table 5 & Table S3)

Synthetic percentages in the middle columns are changes in mean resolvable-depth velocity RMSE from the input-aligned zero-shot prediction (all OpenSWI checkpoints). The last column compares the protocol's solver calls directly with full-array early stopping.

| Test set | Full-array early stopping | Station-selection protocol | Stations selected | Change in calls |
|---|---:|---:|---:|---:|
| Shallow Benchmark | −14.25% | −25.81% | 37.6% | −50.0% |
| Deep Benchmark | −3.29% | −3.30% | 13.0% | −76.9% |
| LongBeach-Matched Shallow | −50.51% | −50.18% | 94.5% | +12.1% |

On Shallow Benchmark, mean RMSE was **13.47% lower than full-array early stopping**. The paired difference on the common zero-shot scale was −11.55 percentage points (95% CI −11.96 to −11.17). The three retrained seeds also favored the protocol (−13.88% versus −1.02% from zero-shot).

On LongBeach Report, the protocol selected 98.1% of stations and used 16.1% more calls. Median held-out misfit fell from 3.75% to 0.82%. On CSRM Report, it selected 21.6% of grid points, used 67.5% fewer calls, and reduced median held-out misfit from 1.23% to 1.10%. Field reference models share dispersion picks with the inversions, so depth-slice correlations measure lateral consistency. [Full cohort results and call counts (Table S3)](tables/tableS3_protocol_and_retrained_audit.md).

---

## Documentation & Tutorials

- **User Guide** ([`docs/USER_GUIDE.md`](docs/USER_GUIDE.md)): Complete specification of data formats, units, CLI flags, Python APIs, and expected behaviors.
- **Interactive Tutorials** ([`tutorials/`](tutorials/)): Three pure-CPU notebooks covering LVZ root-skipping auditing, zero-leakage & operational protocol execution, and figure/table reproduction.
- **Operational Decision Protocol** ([`docs/PROTOCOL.md`](docs/PROTOCOL.md)): Step-by-step deployment guidelines and freeze-depth ablation rationale.
- **Figure & Table Provenance** ([`docs/FIGURE_TABLE_MAP.md`](docs/FIGURE_TABLE_MAP.md)): Exact item-to-generator mapping for all 15 figures and all manuscript/supplementary tables (Tables 1–5 and Tables S1–S4).
- **Data Availability** ([`data/DATA_AVAILABILITY.md`](data/DATA_AVAILABILITY.md)): Upstream OpenSWI CC BY 4.0 access instructions and SHA-256 verification (`scripts/download_data.py`).

---

## Repository Structure

```text
SWI-TTA/
├── README.md                         # Project overview, Quick Start, and C&G code availability
├── LICENSE                           # MIT License
├── CITATION.cff                      # Machine-readable citation metadata (CFF 1.2.0)
├── pyproject.toml                    # Editable package build (import package: swi_tta)
├── environment.yml                   # Conda environment specification
├── requirements.txt / -lock.txt      # Core & pinned Python dependencies
├── src/swi_tta/                      # Core Python package (physics, data, models, adaptation, eval, viz)
├── scripts/                          # 8 CLI entry points (CPU verification, protocol, figures, tables, data)
├── configs/                          # Portable YAML configs (forward solver, calibration, domains, methods)
├── tutorials/                        # 3 pure-CPU Jupyter notebooks for typical workflows
├── docs/                             # USER_GUIDE.md, PROTOCOL.md, FIGURE_TABLE_MAP.md, CODE_AVAILABILITY_BLOCK.md
├── website/                          # Minimalist static project page (auto-deployed via GitHub Pages)
├── data/                             # Deterministic spatial/period split manifests & upstream SHA-256 checksums
├── results_summary/                  # SHA-256-verified compact summary & per-station protocol audit archive
├── figures/                          # Pre-rendered Graphical Abstract, Figs 1-9, Figs S1-S5 (PDF/PNG/SVG)
├── tables/                           # Generated 7 quantitative summary tables supporting Tables 1-5 & S1-S3 (MD & LaTeX)
└── tests/                            # 22 unit, invariant, zero-leakage, reproduction & hygiene pytest checks
```

---

## Computer Code Availability

- **Name of the code/library**: `SWI-TTA` (Python package: `swi_tta`, v1.0.0; MIT License)
- **Software support**: [GitHub issues](https://github.com/Luoyoooo/SWI-TTA/issues).
- **Hardware requirements**: Multi-core CPU with 4 GB RAM reproduces installation checks, the live shallow LVZ root-skipping demo (`< 1 s`), unit tests, tutorials, and all 15 figures and 7 summary tables in `< 30 s`; an NVIDIA GPU (`>= 8 GB` VRAM) is optional for full raw-archive neural adaptation.
- **Program language & dependencies**: Python (`3.10–3.11`) with `numpy`, `scipy`, `torch`, `disba` (`>= 0.7.0`), `numba`, `matplotlib`, `pyyaml`, `pillow`, `requests`, `tqdm`, and `pytest` (pinned in `requirements-lock.txt` and `environment.yml`).
- **Program size**: `0.56 MB` source/scripts/configs/docs/tutorials/website/tests; `14.76 MB` SHA-256-verified summary & per-station protocol archive (`results_summary/`, 11 files); `2.86 MB` split manifests/checksums (`data/`); `25.25 MB` pre-rendered figures and tables (`43.42 MB` total working tree).
- **Source code & project page**: <https://github.com/Luoyoooo/SWI-TTA> | <https://luoyoooo.github.io/SWI-TTA/>

---

## Citation

If you use **SWI-TTA**, its converged `disba` auditing protocol, or benchmark splits in your research, please cite:

```bibtex
@unpublished{mao2026switta,
  title   = {Diagnosing dispersion-misfit decoupling and selective test-time refinement in neural surface-wave inversion},
  author  = {Mao, Rui and Cheng, Jing and Hu, Jiamin and Xie, Dan and Chen, Yongling},
  year    = {2026},
  url     = {https://github.com/Luoyoooo/SWI-TTA},
  note    = {Manuscript and companion software SWI-TTA (v1.0.0)}
}
```

## Acknowledgements

We gratefully acknowledge the authors of **OpenSWI** (Liu et al., 2024, 2026) for open-access surface-wave datasets and baselines, the developers of **DispFormer** (Liu et al., 2025) and **`disba`** (Luu, 2021), and the teams behind the **LongBeach** (Lin et al., 2013; Fu et al., 2022) and **CSRM** (Xiao et al., 2024) reference tomography models.
