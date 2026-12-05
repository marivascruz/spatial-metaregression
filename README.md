![sbmr — 3D Spatial Bayesian Meta-Regression](docs/img/sbmr_banner.png)

# 3D Spatial Bayesian Meta-Regression on AlphaFold Structures

**Live Interactive 3D Pocket Atlas, 3Blue1Brown Video Explainer & Manuscript:**
👉 **[https://marivascruz.github.io/spatial-metaregression/](https://marivascruz.github.io/spatial-metaregression/)**

**Research Manuscript (PDF):**
👉 **[manuscript/spatial_metaregression_manuscript.pdf](manuscript/spatial_metaregression_manuscript.pdf)**

---

## Overview

This repository accompanies the study *"Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals and Druggable Binding Pockets"* (Manuel A. Rivas, Department of Biomedical Data Science, Stanford University).

We construct a proteome-wide 13-axis geometric pocket atlas across **21,686 human AlphaFold v6 structures** (`19,282` unique genes; **163,171 geometric cavities**; `92,636` prime druggable pockets $D_k \ge 0.70$; independently achieving **96.6% recall within 6 Å** and **85.2% exact lining recall** on `2,375` curated UniProt active/binding sites) and integrate it into two calibrated, pseudocount-free spatial meta-regression engines:

1. **`sBBMR` (3D Spatial Bayesian Beta-Binomial Meta-Regression)** for binary case–control exomes — applied to:
   - **Bipolar Disorder (BipEx v2: 64,435 cases / 168,101 controls):** All 6 top exome-wide druggable-pocket × AlphaMissense genes (`AF ≤ 1e-4`) are canonical synaptic/AIS/Ca²⁺/metalloprotease loci, rescuing **`SPTBN4`** (`ANK3` AIS scaffold, `1,400 Å³`), **`ADAM10`** (catalytic Zn²⁺ `@173/384`), and FDA-approved nitisinone target **`HPD`** (`LOVO +2.45`), while resolving **`SHANK1`**'s `1,016 Å³` cavity (`LOVO +2.77`, 191-aa sequence span).
   - **Epilepsy (Epi25: `EPI`, `DEE`, `GGE`, `NAFE`):** Rescues **7 ClinGen Mendelian epilepsy genes** missed by both the public portal and non-spatial models (`GRIN1` `1,496 Å³` Gly688/732 pocket, `IRF2BPL`, `KCNT1`, `SCN8A`, `SCN2A`, `SETD1B`, `RHOBTB2`) and uncovers an unliganded white-space prime druggable pocket in the K48 deubiquitinase **`MINDY2`** (`472 Å³`, $D=0.88$, `0` ChEMBL ligands, hitting catalytic `Cys266`/`His448`).
   - **Inflammatory Bowel Disease (`IBD`, `CD`, `UC`):** Rescues Paneth-cell ERAD **`SEL1L`** (CD, `pSev +3.27`, `LOVO +2.40`), autophagy regulator **`WDR81`** (UC, `cond +2.49`), mucosal **`AGMAT`**, and protective 3D clusters at **`CYP3A5`** heme `Cys441` and **`SF3B1`** (`H3B-8800`), while fine-mapping **`NOD2`** Walker-A ADP (`2,008 Å³`) and **`PLCG1`** (`His335/380`).
2. **`sBGMR` (Exact Closed-Form 3D Spatial Bayesian Gaussian Meta-Regression)** for quantitative traits:
   - **Standing Height (`N = 826,066` WES; 11.92M LD-pruned coding variants scanned in 53.9 s):** Rescues **72 genes** (`42` with `LOVO ≥ 1.5`) led by sildenafil-targeted **`PDE5A`** (`+1.34 → +9.39` cond, `1,072 Å³` Zn²⁺ pocket where LoF increases height), **`PCSK5`** (`LOVO +9.98`), **`PTCH1`**, and Sotos syndrome **`NSD1`**, and maps **45 opposing-polarity pocket architectures** headed by **`FGFR3`** (`+17.20 → +72.72`, `+56.12` conditional 3D gain).

Across **51,711 permuted case–control protein–trait pairs** under full-exome 3D coordinate permutation, conditional 3D gain above full non-spatial $M_7$ achieves a **0.0000 false-positive rate** with **zero giant-gene false positives** (`TTN < 0` in all four cohorts).

## Repository Layout

- `src/pocket_geometry.py` — Numba-accelerated 13-axis LIGSITE heavy-atom cavity & druggability detector
- `src/variant_3d_mapper.py` — Fast GRCh38-to-AlphaFold v6 3D coordinate & pocket mapper
- `src/spatial_metareg.py` — Dual-channel `sBBMR` and exact closed-form `sBGMR` engines (with conditional 3D gain, low-rank 3D GP, BMA multiplicity control, and LOVO)
- `scripts/step1..step8_*.py` — End-to-end reproducible analysis, annotation, 3Blue1Brown video, and publication figure pipelines
- `manuscript/` — LaTeX source, vector PDF figures (`figures/fig1..fig6.pdf`), and compiled 12-page manuscript PDF
- `web/` — React + TypeScript + Tailwind + KaTeX + Canvas3D interactive portal source
- `docs/` — Deployed static GitHub Pages bundle (live at `https://marivascruz.github.io/spatial-metaregression/`)
