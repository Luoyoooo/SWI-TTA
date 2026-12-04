# Computer Code Availability (Computers & Geosciences Standard Block)

Copy the block below directly into the *Computer Code Availability* section of the *Computers & Geosciences* manuscript.

---

**Computer Code Availability**

- **Name of the code/library**: `SWI-TTA` (Python package: `swi_tta`, v1.0.0; MIT License)
- **Software support**: <https://github.com/Luoyoooo/SWI-TTA/issues>
- **Hardware requirements**: A multi-core CPU with 4 GB RAM reproduces installation checks, the live shallow LVZ root-skipping demo (`0.2 s`), unit tests, interactive tutorials, and all 15 figures and 7 quantitative summary tables in `< 30 s`; an NVIDIA GPU (`>= 8 GB` VRAM) is optional for full raw-archive neural adaptation.
- **Program language and dependencies**: Python (`3.10–3.11`) with `numpy`, `scipy`, `torch`, `disba` (`>= 0.7.0`), `numba`, `matplotlib`, `pyyaml`, `pillow`, and `pytest` (English `README.md`, user guide, CPU tutorials, project website, and pinned lockfiles included).
- **Program size**: `0.56 MB` source/scripts/configs/docs/tutorials/website/tests; `14.76 MB` SHA-256-verified summary archive (`results_summary/`, 11 files including per-station protocol audit records); `2.86 MB` split manifests/checksums (`data/`); `25.25 MB` rendered figures/tables (`43.42 MB` total repository).
- **Repository link**: <https://github.com/Luoyoooo/SWI-TTA> (project page: <https://luoyoooo.github.io/SWI-TTA/>)
