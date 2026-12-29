# Gaia DR3 NSS Selection-Gate Circularity & Binary Detection Benchmark (GCNS 100 pc)

Reproducible code, SHA-256 data provenance, derived benchmark tables, and figure-generation pipeline accompanying:

> **Selection-Gate Circularity and Multi-Modal Benchmarking of Machine-Learning Binary Detection in the Gaia Catalogue of Nearby Stars**  
> Anmay Raj (Independent Researcher, Begusarai, Bihar, 851101, India — `anmayraj20@gmail.com`, ORCID: [0009-0002-2678-7967](https://orcid.org/0009-0002-2678-7967))  
> Target journal: *Astronomy and Computing* (Elsevier)

## Key Empirical Findings
- **Exact Upstream Selection Gate:** `100.00%` of `Orbital` (`N=2,669`), `AstroSpectroSB1` (`1,469`), `Acceleration7` (`2,505`), and `Acceleration9` (`2,218`) inside GCNS (`N=331,312`) satisfy `RUWE > 1.4` and `99.93–100.00%` satisfy `ipd_frac_multi_peak <= 2`.
- **Naive Leakage (Protocol 0):** Full-sample `HistGBT` reports `ROC-AUC = 0.9937` (`0.9904` even after removing `ruwe`, `ipd_frac_multi_peak`, and `astrometric_excess_noise`).
- **Within-Gate Benchmark (Protocol A, `N=36,974`):** `HistGBT` improves over `RUWE` alone (`0.6890` / `PR-AUC 0.3552`) to `0.9291` / `0.7531` (`Spatial 6F: 0.9284`, isotonic `ECE = 0.0042`), persisting inside narrow magnitude slices (`G in [12, 14)`: `PR-AUC 0.3247 -> 0.7510` from astrometry, `C*`, and `BP-RP`).
- **Independent & Magnitude-Matched Controls (Protocol B):** `1,745 / 2,276` (`76.67%`) spectroscopic/eclipsing positives are strictly disjoint from `is_astro_nss`. Under exact `1:10` `0.25`-mag matching (`SMD = -0.005`, no mag/S/N features), `HistGBT` lifts `ROC-AUC`/`PR-AUC` from `0.8433`/`0.2860` to `0.9263`/`0.5704` (`0.8130`/`0.2482 -> 0.9041`/`0.4673` on strictly disjoint labels), and boosts `P <= 3 d` recall on `SB1+SB2` from `48.2%` to `80.6%`.
- **Regime Bias Audit:** A single global threshold drifts `3.33x` in realized FPR across `G` (`2.34%–7.81%`), `2.70x` across `BP-RP` (`3.05%–8.22%`), and `2.42x` across distance (`2.35%–5.70%`).

## Repository Structure
- `code/`: `build_dataset.py`, `run_benchmark.py`, `revision_checks.py`, `generate_figures.py`
- `results/`: `dataset_audit.json` (SHA-256 checksums for all raw archives), `results_astrocomp.json`, `revision_checks.json`, `table1_gate_audit.csv`–`table5_bias_audit.csv`
- `figures/`: `fig1`–`fig6` (vector `.pdf` + 300-DPI `.png`)
- `paper/`: `main.tex` (`elsarticle`), `references.bib`

## Reproduction Steps
1. Download the three official ESA Gaia DR3 NSS bulk files (`NssTwoBodyOrbit_1.csv.gz`, `NssAccelerationAstro_1.csv.gz`, `NssNonLinearSpectro_1.csv.gz`) from `https://cdn.gea.esac.esa.int/Gaia/gdr3/Non-single_stars/` into `data/`.
2. Download `gcns.main` (`331,312` rows, `MAXREC=400000`) and `gaia.dr3lite` (`parallax > 10` in five parallax-indexed shells) from `https://dc.g-vo.org/tap/sync` into `data/`.
3. Verify SHA-256 checksums against `results/dataset_audit.json` and run:
   ```bash
   pip install -r requirements.txt
   python code/build_dataset.py
   python code/run_benchmark.py
   python code/revision_checks.py
   python code/generate_figures.py
   ```

## License & Data Attribution
- **Code (`*.py`):** MIT License (`LICENSE`).
- **Derived tables, JSON results, and figures:** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Raw Gaia DR3 / GCNS archives:** Subject to ESA/Gaia/DPAC open data policy (not redistributed verbatim; fetch from official ESA/GAVO URLs above).
