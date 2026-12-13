![sbmr — 3D Spatial Bayesian Meta-Regression](docs/img/sbmr_banner.png)

# 3D Spatial Bayesian Meta-Regression on AlphaFold Structures

**Live Interactive 3D Pocket Atlas & 3Blue1Brown Video Explainer:**
👉 **[https://marivascruz.github.io/spatial-metaregression/](https://marivascruz.github.io/spatial-metaregression/)**

**Short Technical Writeup (PDF with Figures):**
📄 **[spatial_metaregression_technical_writeup.pdf](https://marivascruz.github.io/spatial-metaregression/paper/spatial_metaregression_technical_writeup.pdf)** (`manuscript/spatial_metaregression_technical_writeup.tex`)

---

## Overview

This repository accompanies the study *"Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals"* (Manuel A. Rivas, Department of Biomedical Data Science, Stanford University).

We construct a proteome-wide 13-axis geometric pocket atlas across **21,686 human AlphaFold v6 structures** (`19,282` unique genes; **163,171 geometric cavities**; `92,636` prime druggable pockets $D_k \ge 0.70$; independently achieving **96.6% recall within 6 Å** and **85.2% exact lining recall** on `2,375` curated UniProt active/binding sites) and integrate it into two calibrated, pseudocount-free spatial meta-regression engines focused strictly on **29 genes where 3D spatial evidence exceeds $\log_{10}\mathrm{BF} > 3$ while non-spatial burden testing does not ($\log_{10}\mathrm{BF}_{\mathrm{nonspatial}} \le 3$)** (`28` zero-empty-pocket 3D spotlights exported across all 4 traits):

1. **`sBBMR` (3D Spatial Bayesian Beta-Binomial Meta-Regression)** for binary case–control exomes — strictly 3D-rescued ($\log_{10}\mathrm{BF}_{3\mathrm{D}} > 3$, non-spatial $\le 3$):
   - **Bipolar Disorder (BipEx v2: 64,435 cases / 168,101 controls):** Rescues lysosomal cysteine protease **`CTSS`** (`2,386` potent ChEMBL ligands).
   - **Epilepsy (Epi25: `EPI`, `DEE`, `GGE`, `NAFE`):** Rescues **9 genes** missed by non-spatial models (`CACNA1A` [EPI], `SCN8A` [EPI], `CAPN5`, `MIB2`, white-space prime druggable K48 DUB **`MINDY2`** `Cys266`/`His448`, `ZNF618`, `ZNF700`, `ZBTB4`, `ANKRD1`).
   - **Inflammatory Bowel Disease (`IBD`, `CD`, `UC`):** Rescues **6 genes** (`SEL1L` Paneth-cell ERAD, `WDR81` autophagy, `MUC6`, `VPS37C`, `ADORA1` with `4,964` ChEMBL ligands, and `SF3B1`).
2. **`sBGMR-RE` (Exact Closed-Form Random-Effects 3D Spatial Bayesian Gaussian Meta-Regression)** for quantitative traits:
   - **Standing Height (`N = 826,066` WES; 11.92M LD-pruned coding variants scanned in 50.5 s):** Strictly rescues **13 genes** missed by non-spatial models (`ASH1L` with canonical AlphaFold F9 fragment mapping, `PCSK5`, `LOX`, `KMT2A`, `UHRF1`, `DOT1L`, `NOG`, `USP14`, `ZNF462`, `ZBTB7C`, `GLIS2`, `RBM4`, `KCTD20`).

Across **70,623 permuted protein–trait pairs** under full-exome 3D coordinate permutation (`18,912` Height, `17,869` Bipolar, `16,933` Epilepsy, `16,909` IBD), conditional 3D gain above full non-spatial $M_7$ achieves **`0 / 70,623` (`0.0000` FPR)** at strict $\log_{10}\mathrm{BF} > 3$ with zero empty pockets rendered.

## Repository Layout

- `src/pocket_geometry.py` — Numba-accelerated 13-axis LIGSITE heavy-atom cavity & druggability detector
- `src/variant_3d_mapper.py` — Fast GRCh38-to-AlphaFold v6 3D coordinate & pocket mapper (with canonical multi-fragment `-F<k>-` offset support)
- `src/spatial_metareg.py` — Dual-channel `sBBMR` and exact closed-form `sBGMR-RE` engines (with conditional 3D gain, low-rank 3D GP, BMA multiplicity control, and LOVO)
- `scripts/step1..step8_*.py` — End-to-end reproducible analysis, annotation, 3Blue1Brown video, and publication figure pipelines
- `web/` — React + TypeScript + Tailwind + KaTeX + Canvas3D interactive portal source
- `docs/` — Deployed static GitHub Pages bundle (live at `https://marivascruz.github.io/spatial-metaregression/`)
