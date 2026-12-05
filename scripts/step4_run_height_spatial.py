#!/usr/bin/env python3
"""
Step 4: Exact Closed-Form 3D Spatial Bayesian Gaussian Meta-Regression (sBGMR)
on Standing Height (Locke et al. 2026, N ~ 825,000 WES, 11.92M LD-pruned coding sites).

Runs:
  1. Primary exome-wide sBGMR at AF <= 0.001 across ~19,009 autosomal genes
  2. Ultra-rare sensitivity sBGMR at AF <= 0.0001
  3. Full-exome 3D coordinate-permutation null audit (19,000+ genes)
  4. Comparison vs Locke 2026 gene-burden tests AND non-spatial BGMR, zooming in on:
     - Missed height genes rescued by 3D AlphaFold pocket enrichment
     - Opposing-polarity 3D pocket genes (height-increasing vs height-decreasing pockets!)
     - Druggable skeletal / endocrine / signaling binder opportunities
"""
from __future__ import annotations

import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from spatial_metareg import load_pocket_cache, run_spatial_bgmr

HEIGHT_PARQUET = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet"
HEIGHT_GENE_PORTAL = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/Locke_2026.sumstats.gene_based.tsv.gz"
OUT_DIR = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/results/height"
SHM_EXCLUDED = {"IGLL5"}


def load_height_portal() -> pd.DataFrame:
    df = pd.read_csv(
        HEIGHT_GENE_PORTAL,
        sep="\t",
        compression="gzip",
        usecols=["Name", "Model", "Pval"],
    )
    # Extract ENSG ID from Name e.g. 'OR4F5(ENSG00000186092).GENE'
    df["gene_id"] = df["Name"].str.extract(r"\((ENSG\d+)\)")
    df["Pval"] = pd.to_numeric(df["Pval"], errors="coerce")
    df = df.dropna(subset=["gene_id", "Pval"])
    agg = df.groupby("gene_id", as_index=False)["Pval"].min().rename(columns={"Pval": "portal_min_p"})
    # Exome-wide threshold in Locke 2026 gene-based scans (~2.5e-6 / 2.6e-6)
    agg["portal_sig_2_5e6"] = agg["portal_min_p"] < 2.5e-6
    return agg


def annotate_flags(gdf: pd.DataFrame, portal: pd.DataFrame) -> pd.DataFrame:
    gdf = gdf.merge(portal, on="gene_id", how="left")
    gdf["portal_sig_2_5e6"] = gdf["portal_sig_2_5e6"].astype("boolean").fillna(False).astype(bool)
    gdf["missed_by_portal"] = ~gdf["portal_sig_2_5e6"]
    gdf["missed_by_nonspatial"] = gdf["log10_BF_nonspatial"] < 2.0
    gdf["spatial_discovery_rescued"] = (
        gdf["missed_by_nonspatial"]
        & (
            (gdf["log10_BF_unified_3D"] >= 2.0)
            | (gdf["log10_BF_spatial_pocket"] >= 2.0)
            | (gdf["log10_BF_spatial_cond"] >= 2.0)
            | (gdf["log10_BF_global_pocket_sev_cond"] >= 2.0)
        )
    )
    return gdf.sort_values("log10_BF_unified_3D", ascending=False)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    print("[Height] Loading LD-pruned (|r| <= 0.05) Standing Height coding variants...", flush=True)
    df = pd.read_parquet(HEIGHT_PARQUET)
    for c in ["gene_id", "gene_name", "consequence", "chr", "ref", "alt"]:
        if c in df.columns and hasattr(df[c], "cat"):
            df[c] = df[c].astype(str)
    df = df[~df["gene_name"].isin(SHM_EXCLUDED)].copy()
    print(f"[Height] Loaded {len(df):,} variants across {df['gene_id'].nunique():,} genes", flush=True)

    # Map unique coding variants to AlphaFold v6 3D coordinates + pocket geometry
    mapped = map_variants_to_af_h5(df)
    mapped = attach_atlas_residue_features(mapped)
    df = df.merge(mapped, on=["chr", "pos", "ref", "alt"], how="left")
    del mapped

    portal = load_height_portal()
    needed = set(df["pdb_filename"].dropna().astype(str).unique()) - {""}
    pocket_cache = load_pocket_cache(needed_pdbs=needed)

    # 1. Primary AF <= 0.001 sBGMR
    print("\n=== [Height] Running Primary Exact Closed-Form 3D Spatial sBGMR (AF <= 0.001) ===", flush=True)
    g001, p001, cal001 = run_spatial_bgmr(df, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    g001 = annotate_flags(g001, portal)
    g001.to_csv(f"{OUT_DIR}/height_sbgmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    p001.to_csv(f"{OUT_DIR}/height_sbgmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")

    # 2. Ultra-rare AF <= 0.0001 sBGMR
    print("\n=== [Height] Running Ultra-Rare Sensitivity sBGMR (AF <= 0.0001) ===", flush=True)
    df_ur = df[df["aaf"] <= 1e-4].copy()
    g0001, p0001, cal0001 = run_spatial_bgmr(df_ur, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    g0001 = annotate_flags(g0001, portal)
    g0001.to_csv(f"{OUT_DIR}/height_sbgmr_af0001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    p0001.to_csv(f"{OUT_DIR}/height_sbgmr_af0001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    del df_ur

    # 3. Full-exome 3D coordinate-permutation null audit
    print("\n=== [Height] Running Full-Exome 3D Coordinate-Permutation Null Audit ===", flush=True)
    g_perm, _, _ = run_spatial_bgmr(df, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=True, perm_seed=5026)
    p3d = g_perm[g_perm["n_spatial_candidates"] >= 1]
    lovo_ok = (p3d["log10_BF_spatial_cond"] >= 2.0) & (p3d["top_pocket_BF_lovo"].fillna(-99.0) >= 1.5)
    perm_sum = {
        "n_genes_3d_permuted": int(len(p3d)),
        "perm_med_BF_spatial_pocket": round(float(p3d["log10_BF_spatial_pocket"].median()), 4),
        "perm_p99_BF_spatial_pocket": round(float(p3d["log10_BF_spatial_pocket"].quantile(0.99)), 4),
        "perm_p99_BF_spatial_cond": round(float(p3d["log10_BF_spatial_cond"].quantile(0.99)), 4),
        "perm_max_BF_spatial_cond": round(float(p3d["log10_BF_spatial_cond"].max()), 4),
        "perm_n_spatial_pocket_ge2": int((p3d["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "perm_n_spatial_cond_ge2": int((p3d["log10_BF_spatial_cond"] >= 2.0).sum()),
        "perm_n_spatial_cond_ge2_lovo15": int(lovo_ok.sum()),
        "perm_n_global_pock_sev_cond_ge2": int((p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).sum()),
        "perm_n_spatial_GP_ge2": int((p3d["log10_BF_spatial_GP"] >= 2.0).sum()),
        "perm_fpr_spatial_pocket_ge2": round(float((p3d["log10_BF_spatial_pocket"] >= 2.0).mean()), 6),
        "perm_fpr_spatial_cond_ge2": round(float((p3d["log10_BF_spatial_cond"] >= 2.0).mean()), 6),
        "perm_fpr_spatial_cond_ge2_lovo15": round(float(lovo_ok.mean()), 6),
        "perm_fpr_global_pock_sev_cond_ge2": round(float((p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).mean()), 6),
    }
    print(f"[Height Perm Null] {json.dumps(perm_sum)}", flush=True)
    g_perm[[
        "gene_id", "gene_name", "n_variants", "tau_re_gene", "log10_BF_nonspatial",
        "log10_BF_spatial_pocket", "log10_BF_spatial_cond", "top_pocket_BF_lovo",
        "log10_BF_global_pocket_sev", "log10_BF_global_pocket_sev_cond", "log10_BF_spatial_GP", "log10_BF_unified_3D"
    ]].to_csv(
        f"{OUT_DIR}/height_sbgmr_perm_null.tsv.gz", sep="\t", index=False, compression="gzip"
    )

    with open(f"{OUT_DIR}/height_spatial_summary.json", "w") as f:
        json.dump(
            {"af001": cal001, "af0001": cal0001, "perm_null": perm_sum, "total_elapsed_sec": round(time.time() - t0, 1)},
            f,
            indent=2,
        )

    cols = [
        "gene_name", "log10_BF_nonspatial", "log10_BF_spatial_pocket", "log10_BF_spatial_cond",
        "log10_BF_spatial_GP", "log10_BF_unified_3D", "top_pocket_kind", "top_pocket_druggability",
        "top_pocket_gamma", "top_pocket_BF_lovo", "has_opposing_pockets", "portal_min_p", "binder_opportunity_tier"
    ]
    print("\n=== HEIGHT RESCUED GENES (MISSED BY NON-SPATIAL BGMR, RESCUED BY 3D SPATIAL) ===")
    resc = g001[g001["spatial_discovery_rescued"]].sort_values("log10_BF_spatial_pocket", ascending=False)
    print(f"Total rescued at AF <= 0.001: {len(resc)}")
    print(resc[cols + ["top_pocket_variants"]].head(25).to_string(index=False))

    print("\n=== HEIGHT OPPOSING-POLARITY 3D POCKET GENES ===")
    opp = g001[g001["has_opposing_pockets"]].sort_values("log10_BF_spatial_GP", ascending=False)
    print(f"Total opposing-polarity pocket genes: {len(opp)}")
    print(opp[cols].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
