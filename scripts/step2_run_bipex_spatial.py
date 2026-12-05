#!/usr/bin/env python3
"""
Step 2: 3D Spatial Bayesian Beta-Binomial Meta-Regression (sBBMR) on Bipolar Disorder (BipEx v2).

Inputs:
  - LD-pruned (|r| <= 0.05) protein-altering coding BipEx v2 variants (AF <= 0.001, 6.66M sites)
  - AlphaFold v6 3D Human Proteome & Pocket Atlas (afv6_human_3d_pocket_atlas.h5)
  - BipEx v2 official gene-burden browser results (BipEx_v2_gene_results.tsv.bgz)

Runs:
  1. Primary exome-wide sBBMR at AF <= 0.001 across ~18,035 autosomal genes
  2. Ultra-rare sensitivity sBBMR at AF <= 0.0001 across ~18,014 genes
  3. Full-exome 3D coordinate-permutation null calibration check (18,035 genes)
  4. Comparison against BipEx v2 portal burden tests AND non-spatial BBMR
     zooming in on missed opportunities and druggable pocket binder targets.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from spatial_metareg import load_pocket_cache, run_spatial_bbmr

BIPEX_PARQUET = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet"
BIPEX_GENE_PORTAL = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/BipEx_v2_gene_results.tsv.bgz"
OUT_DIR = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/results/bipex"
SHM_EXCLUDED = {"IGLL5"}


def load_bipex_portal() -> pd.DataFrame:
    df = pd.read_csv(BIPEX_GENE_PORTAL, sep="\t", compression="gzip")
    df = df[df["group"] == "meta"].copy()
    pcols = ["ptv_p_value", "mis_p_value", "ptv_mis_p_value"]
    for col in pcols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["portal_min_p"] = df[pcols].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "ptv_p_value", "mis_p_value", "ptv_mis_p_value", "portal_min_p", "portal_sig_2_5e6"]]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    print("[BipEx v2] Loading LD-pruned (|r| <= 0.05) protein-altering coding variants...", flush=True)
    df = pd.read_parquet(BIPEX_PARQUET)
    for c in ["gene_id", "gene_name", "consequence", "group", "chr", "ref", "alt"]:
        if c in df.columns and hasattr(df[c], "cat"):
            df[c] = df[c].astype(str)
    # Exclude SHM paralog artifact IGLL5 (matching BipEx BBMR protocol)
    df = df[~df["gene_name"].isin(SHM_EXCLUDED)].copy()
    print(f"[BipEx v2] Loaded {len(df):,} variants across {df['gene_id'].nunique():,} genes", flush=True)

    # Map unique variants to AlphaFold v6 3D coordinates + pocket geometry
    mapped = map_variants_to_af_h5(df)
    mapped = attach_atlas_residue_features(mapped)
    df = df.merge(mapped, on=["chr", "pos", "ref", "alt"], how="left")
    del mapped

    # Preload pocket cache once for all 3 scans
    needed_pdbs = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
    pocket_cache = load_pocket_cache(needed_pdbs=needed_pdbs)

    # 1. Primary AF <= 0.001 sBBMR scan
    print("\n=== [BipEx v2] Running Primary 3D Spatial sBBMR (AF <= 0.001) ===", flush=True)
    genes_001, pockets_001, cal_001 = run_spatial_bbmr(
        df, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False
    )

    portal = load_bipex_portal()
    genes_001 = genes_001.merge(portal, on="gene_id", how="left")
    genes_001["portal_sig_2_5e6"] = genes_001["portal_sig_2_5e6"].astype("boolean").fillna(False).astype(bool)
    genes_001["missed_by_portal"] = ~genes_001["portal_sig_2_5e6"]
    genes_001["missed_by_nonspatial"] = genes_001["log10_BF_nonspatial"] < 2.0
    genes_001["spatial_discovery_rescued"] = (
        genes_001["missed_by_nonspatial"]
        & (
            (genes_001["log10_BF_unified_3D"] >= 2.0)
            | (genes_001["log10_BF_spatial_pocket"] >= 2.0)
            | (genes_001["log10_BF_spatial_cond"] >= 2.0)
            | (genes_001["log10_BF_global_pocket_sev_cond"] >= 2.0)
        )
    )
    genes_001 = genes_001.sort_values("log10_BF_unified_3D", ascending=False)
    genes_001.to_csv(os.path.join(OUT_DIR, "bipex_sbbmr_af001_genes.tsv.gz"), sep="\t", index=False, compression="gzip")
    pockets_001.to_csv(os.path.join(OUT_DIR, "bipex_sbbmr_af001_pockets.tsv.gz"), sep="\t", index=False, compression="gzip")

    # 2. Ultra-rare AF <= 0.0001 sensitivity scan
    print("\n=== [BipEx v2] Running Ultra-Rare Sensitivity 3D Spatial sBBMR (AF <= 0.0001) ===", flush=True)
    df_ur = df[df["af_pooled"] <= 1e-4].copy()
    genes_0001, pockets_0001, cal_0001 = run_spatial_bbmr(
        df_ur, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False
    )
    genes_0001 = genes_0001.merge(portal, on="gene_id", how="left")
    genes_0001["portal_sig_2_5e6"] = genes_0001["portal_sig_2_5e6"].astype("boolean").fillna(False).astype(bool)
    genes_0001["missed_by_portal"] = ~genes_0001["portal_sig_2_5e6"]
    genes_0001["missed_by_nonspatial"] = genes_0001["log10_BF_nonspatial"] < 2.0
    genes_0001["spatial_discovery_rescued"] = (
        genes_0001["missed_by_nonspatial"]
        & (
            (genes_0001["log10_BF_unified_3D"] >= 2.0)
            | (genes_0001["log10_BF_spatial_pocket"] >= 2.0)
            | (genes_0001["log10_BF_spatial_cond"] >= 2.0)
            | (genes_0001["log10_BF_global_pocket_sev_cond"] >= 2.0)
        )
    )
    genes_0001 = genes_0001.sort_values("log10_BF_unified_3D", ascending=False)
    genes_0001.to_csv(os.path.join(OUT_DIR, "bipex_sbbmr_af0001_genes.tsv.gz"), sep="\t", index=False, compression="gzip")
    pockets_0001.to_csv(os.path.join(OUT_DIR, "bipex_sbbmr_af0001_pockets.tsv.gz"), sep="\t", index=False, compression="gzip")
    del df_ur

    # 3. Full-exome 3D coordinate-permutation null audit (AF <= 0.001)
    print("\n=== [BipEx v2] Running Full-Exome 3D Coordinate-Permutation Null Audit ===", flush=True)
    perm_genes, _, cal_perm = run_spatial_bbmr(
        df, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=True, perm_seed=2026
    )
    perm_3d = perm_genes[perm_genes["n_spatial_candidates"] >= 1]
    perm_summary = {
        "n_genes_3d_permuted": int(len(perm_3d)),
        "perm_med_BF_spatial_pocket": round(float(perm_3d["log10_BF_spatial_pocket"].median()), 4),
        "perm_p95_BF_spatial_pocket": round(float(perm_3d["log10_BF_spatial_pocket"].quantile(0.95)), 4),
        "perm_p99_BF_spatial_pocket": round(float(perm_3d["log10_BF_spatial_pocket"].quantile(0.99)), 4),
        "perm_n_spatial_pocket_ge2": int((perm_3d["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "perm_n_spatial_cond_ge2": int((perm_3d["log10_BF_spatial_cond"] >= 2.0).sum()),
        "perm_n_global_pock_sev_cond_ge2": int((perm_3d["log10_BF_global_pocket_sev_cond"] >= 2.0).sum()),
        "perm_n_spatial_GP_ge2": int((perm_3d["log10_BF_spatial_GP"] >= 2.0).sum()),
        "perm_fpr_spatial_pocket_ge2": round(float((perm_3d["log10_BF_spatial_pocket"] >= 2.0).mean()), 6),
        "perm_fpr_spatial_cond_ge2": round(float((perm_3d["log10_BF_spatial_cond"] >= 2.0).mean()), 6),
        "perm_fpr_global_pock_sev_cond_ge2": round(float((perm_3d["log10_BF_global_pocket_sev_cond"] >= 2.0).mean()), 6),
    }
    print(f"[BipEx v2 Perm Null] {json.dumps(perm_summary)}", flush=True)
    perm_genes[[
        "gene_id", "gene_name", "n_variants", "log10_BF_spatial_pocket", "log10_BF_spatial_cond",
        "log10_BF_global_pocket_sev", "log10_BF_global_pocket_sev_cond", "log10_BF_spatial_GP", "log10_BF_unified_3D"
    ]].to_csv(
        os.path.join(OUT_DIR, "bipex_sbbmr_perm_null.tsv.gz"), sep="\t", index=False, compression="gzip"
    )

    summary = {
        "af001": cal_001[0],
        "af0001": cal_0001[0],
        "perm_null": perm_summary,
        "total_elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(OUT_DIR, "bipex_spatial_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Print top discoveries and missed-opportunity spotlights!
    print("\n=== TOP BIPEX v2 UNIFIED 3D DISCOVERIES (AF <= 0.001, log10_BF_unified_3D >= 2.0) ===")
    cols = [
        "gene_name", "log10_BF_nonspatial", "log10_BF_spatial_pocket", "log10_BF_spatial_cond",
        "log10_BF_spatial_GP", "log10_BF_unified_3D", "top_pocket_kind", "top_pocket_druggability",
        "top_pocket_vol_A3", "top_pocket_gamma", "top_pocket_BF_lovo", "top_pocket_max_seq_sep",
        "portal_min_p", "binder_opportunity_tier"
    ]
    top_u = genes_001[genes_001["log10_BF_unified_3D"] >= 2.0]
    print(top_u[cols].to_string(index=False))

    print("\n=== BIPEX v2 SPATIAL POCKET RESCUED / MISSED BY NON-SPATIAL BBMR (AF <= 0.001) ===")
    resc = genes_001[genes_001["spatial_discovery_rescued"] | (genes_001["log10_BF_spatial_cond"] >= 1.8) | (genes_001["log10_BF_spatial_pocket"] >= 1.8)].sort_values("log10_BF_spatial_pocket", ascending=False)
    print(resc[cols + ["top_pocket_variants"]].head(25).to_string(index=False))

    print("\n=== BIPEX v2 ULTRA-RARE (AF <= 0.0001) SPATIAL RESCUED / TOP POCKETS ===")
    resc_ur = genes_0001[genes_0001["spatial_discovery_rescued"] | (genes_0001["log10_BF_spatial_pocket"] >= 1.8) | (genes_0001["log10_BF_spatial_cond"] >= 1.8)].sort_values("log10_BF_spatial_pocket", ascending=False)
    print(resc_ur[cols + ["top_pocket_variants"]].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
