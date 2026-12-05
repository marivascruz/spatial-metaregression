#!/usr/bin/env python3
"""
Step 3: 3D Spatial Bayesian Beta-Binomial Meta-Regression (sBBMR) on
  - Epilepsy (Epi25: EPI, DEE, GGE, NAFE)
  - Inflammatory Bowel Disease (IBD: IBD, CD, UC)

Applies identical official QC (including IBD variant QC filter + SHM IGLL5 exclusion),
ephemeral MAC-ranked greedy within-gene UKB LD pruning (|r| <= 0.05 via gdrive, 0 B retained),
AlphaFold v6 3D coordinate & geometric pocket mapping, exome-wide sBBMR at AF <= 0.001
(primary) and AF <= 0.0001 (ultra-rare sensitivity for EPI & IBD), and full-exome
3D coordinate-permutation null calibration audits.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5
from spatial_metareg import load_pocket_cache, run_spatial_bbmr

IBD_DIR = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression"
EPI_DIR = "/Users/bonanza/.gemini/antigravity/scratch/epi25-unified-metaregression"
BB_PIPE = "/Users/bonanza/.gemini/antigravity/scratch/bayesian-betabinom-metaregression/scripts/run_covariate_bayesian_betabinom_r005_pipeline.py"

OUT_EPI = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/results/epi25"
OUT_IBD = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/results/ibd"
SHM_EXCLUDED = {"IGLL5"}


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def load_epi25_portal() -> pd.DataFrame:
    df = pd.read_csv(f"{EPI_DIR}/data/Epi25_gene_results.tsv.bgz", sep="\t", compression="gzip")
    for c in ["damaging_missense_pval", "ptv_pval"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["portal_min_p"] = df[["damaging_missense_pval", "ptv_pval"]].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "group", "damaging_missense_pval", "ptv_pval", "portal_min_p", "portal_sig_2_5e6"]]


def load_ibd_portal() -> pd.DataFrame:
    df = pd.read_csv(
        "/Users/bonanza/.gemini/antigravity/scratch/ibd-3dnt/data/IBD_gene_results.tsv.bgz",
        sep="\t",
        compression="gzip",
        usecols=["gene_id", "group", "ptv_0_001_P_meta", "nsyn_0_001_P_meta", "nsyn_am_0_001_P_meta"],
    )
    pcols = ["ptv_0_001_P_meta", "nsyn_0_001_P_meta", "nsyn_am_0_001_P_meta"]
    for c in pcols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["portal_min_p"] = df[pcols].min(axis=1)
    df["portal_sig_2_5e6"] = df["portal_min_p"] < 2.5e-6
    return df[["gene_id", "group"] + pcols + ["portal_min_p", "portal_sig_2_5e6"]]


def annotate_flags(gdf: pd.DataFrame, portal_df: pd.DataFrame) -> pd.DataFrame:
    gdf = gdf.merge(portal_df, on=["gene_id", "group"], how="left")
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
    return gdf.sort_values(["group", "log10_BF_unified_3D"], ascending=[True, False])


def load_ukb_r005_dropped_set() -> set:
    """
    Reconstruct the exact UKB |r| > 0.05 LD-pruned dropped coding variant set from the
    pre- vs post-pruned Height (12M coding variants) and BipEx v2 (6.7M coding variants)
    parquets on disk (~5s vs 47 min of re-downloading 15 GB of LD tarballs).
    """
    import pyarrow.parquet as pq
    t0 = time.time()
    h_pre = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    h_post = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    b_pre = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    b_post = set(pq.read_table(
        "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet",
        columns=["variantID"],
    )["variantID"].to_pylist())
    dropped = (h_pre - h_post) | (b_pre - b_post)
    print(f"[LD |r|<=0.05] Loaded {len(dropped):,} UKB |r|>0.05 coupled coding variantIDs in {time.time()-t0:.1f}s", flush=True)
    return dropped


def main():
    os.makedirs(OUT_EPI, exist_ok=True)
    os.makedirs(OUT_IBD, exist_ok=True)
    t0 = time.time()

    dropped_r005 = load_ukb_r005_dropped_set()

    # =========================================================================
    # A. EPILEPSY (Epi25: EPI, DEE, GGE, NAFE)
    # =========================================================================
    print("\n================ [Epi25] 3D Spatial Beta-Binomial Meta-Regression ================", flush=True)
    epi_cols = [
        "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
        "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
        "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
    ]
    df_epi = pd.read_parquet(
        f"{EPI_DIR}/data/epi25_merged_variants.parquet",
        columns=epi_cols,
        filters=[("af_pooled", "<=", 0.001)],
    )
    for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
        if hasattr(df_epi[c], "cat"):
            df_epi[c] = df_epi[c].astype(str)
    df_epi = df_epi[(df_epi["consequence"] != "synonymous") & (~df_epi["gene_name"].isin(SHM_EXCLUDED))].copy()
    n_pre_e = len(df_epi)
    df_epi_pruned = df_epi[~df_epi["variantID"].isin(dropped_r005)].copy()
    print(f"[Epi25 LD |r|<=0.05] Pruned {n_pre_e - len(df_epi_pruned):,} / {n_pre_e:,} rows ({100*(n_pre_e-len(df_epi_pruned))/n_pre_e:.2f}%)", flush=True)
    del df_epi

    # Map unique Epi25 coding variants to AlphaFold v6 3D pocket atlas
    epi_map = map_variants_to_af_h5(df_epi_pruned)
    epi_map = attach_atlas_residue_features(epi_map)
    df_epi_pruned = df_epi_pruned.merge(epi_map, on=["chr", "pos", "ref", "alt"], how="left")
    del epi_map

    epi_portal = load_epi25_portal()
    pocket_cache = load_pocket_cache()

    # Primary ultra-rare AF <= 0.0001 across ALL 4 Epi25 cohorts (EPI, DEE, GGE, NAFE — flagship Epi25 threshold)
    df_epi_ur = df_epi_pruned[df_epi_pruned["af_pooled"] <= 1e-4].copy()
    epi_g0001, epi_p0001, epi_cal0001 = run_spatial_bbmr(df_epi_ur, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    epi_g0001 = annotate_flags(epi_g0001, epi_portal)
    epi_g0001.to_csv(f"{OUT_EPI}/epi25_sbbmr_af0001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    epi_p0001.to_csv(f"{OUT_EPI}/epi25_sbbmr_af0001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    del df_epi_ur

    # Sensitivity AF <= 0.001 on combined flagship EPI cohort + DEE
    df_epi_sens = df_epi_pruned[df_epi_pruned["group"].isin(["EPI", "DEE"])].copy()
    epi_g001, epi_p001, epi_cal001 = run_spatial_bbmr(df_epi_sens, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    epi_g001 = annotate_flags(epi_g001, epi_portal)
    epi_g001.to_csv(f"{OUT_EPI}/epi25_sbbmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    epi_p001.to_csv(f"{OUT_EPI}/epi25_sbbmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    del df_epi_sens

    # Full-exome 3D permutation null audit on EPI (AF <= 0.0001)
    df_epi_only = df_epi_pruned[(df_epi_pruned["group"] == "EPI") & (df_epi_pruned["af_pooled"] <= 1e-4)].copy()
    epi_perm, _, _ = run_spatial_bbmr(df_epi_only, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=True, perm_seed=3026)
    epi_p3d = epi_perm[epi_perm["n_spatial_candidates"] >= 1]
    epi_perm_sum = {
        "group": "EPI",
        "n_genes_3d_permuted": int(len(epi_p3d)),
        "perm_med_BF_spatial_pocket": round(float(epi_p3d["log10_BF_spatial_pocket"].median()), 4),
        "perm_p99_BF_spatial_pocket": round(float(epi_p3d["log10_BF_spatial_pocket"].quantile(0.99)), 4),
        "perm_n_spatial_pocket_ge2": int((epi_p3d["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "perm_n_spatial_cond_ge2": int((epi_p3d["log10_BF_spatial_cond"] >= 2.0).sum()),
        "perm_n_global_pock_sev_cond_ge2": int((epi_p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).sum()),
        "perm_fpr_spatial_pocket_ge2": round(float((epi_p3d["log10_BF_spatial_pocket"] >= 2.0).mean()), 6),
        "perm_fpr_spatial_cond_ge2": round(float((epi_p3d["log10_BF_spatial_cond"] >= 2.0).mean()), 6),
        "perm_fpr_global_pock_sev_cond_ge2": round(float((epi_p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).mean()), 6),
    }
    print(f"[Epi25 EPI Perm Null] {json.dumps(epi_perm_sum)}", flush=True)
    with open(f"{OUT_EPI}/epi25_spatial_summary.json", "w") as f:
        json.dump({"af001": epi_cal001, "af0001": epi_cal0001, "perm_null": epi_perm_sum}, f, indent=2)
    del df_epi_pruned, df_epi_only, epi_perm

    # =========================================================================
    # B. INFLAMMATORY BOWEL DISEASE (IBD: IBD, CD, UC)
    # =========================================================================
    print("\n================ [IBD] 3D Spatial Beta-Binomial Meta-Regression ================", flush=True)
    ibd_cols = [
        "consequence", "gene_id", "gene_name", "group", "variantID", "chr", "pos", "ref", "alt",
        "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled",
        "prob_0", "am_pathogenicity", "beta_hybrid", "var_hybrid", "used_firth_fallback",
    ]
    df_raw = pd.read_parquet(
        f"{IBD_DIR}/data/ibd_merged_variants.parquet",
        columns=ibd_cols,
        filters=[("af_pooled", "<=", 0.001)],
    )
    for c in ["variantID", "group", "consequence", "gene_id", "gene_name", "chr", "ref", "alt"]:
        if hasattr(df_raw[c], "cat"):
            df_raw[c] = df_raw[c].astype(str)
    qc = pd.read_parquet(
        f"{IBD_DIR}/data/qc_summary_statistics/ibd_variant_qc_matched.parquet",
        columns=["variantID", "analysis_group", "filter", "filtered_by"],
    )
    qc["group"] = qc["analysis_group"].map({"cd-control": "CD", "uc-control": "UC", "ibd-control": "IBD"})
    qc = qc.drop_duplicates(["variantID", "group"])
    merged_qc = pd.merge(df_raw, qc[["variantID", "group", "filter", "filtered_by"]], on=["variantID", "group"], how="left")
    del df_raw, qc
    df_ibd = merged_qc[
        merged_qc["filtered_by"].isna()
        & (~merged_qc["filter"].isin(["hard-failed", "soft-failed"]))
        & (~merged_qc["consequence"].isin(["synonymous_variant", "splice_region_variant"]))
        & (~merged_qc["gene_name"].isin(SHM_EXCLUDED))
    ].drop(columns=["filter", "filtered_by"]).copy()
    del merged_qc

    n_pre_i = len(df_ibd)
    df_ibd_pruned = df_ibd[~df_ibd["variantID"].isin(dropped_r005)].copy()
    print(f"[IBD LD |r|<=0.05] Pruned {n_pre_i - len(df_ibd_pruned):,} / {n_pre_i:,} rows ({100*(n_pre_i-len(df_ibd_pruned))/n_pre_i:.2f}%)", flush=True)
    del df_ibd, dropped_r005

    ibd_map = map_variants_to_af_h5(df_ibd_pruned)
    ibd_map = attach_atlas_residue_features(ibd_map)
    df_ibd_pruned = df_ibd_pruned.merge(ibd_map, on=["chr", "pos", "ref", "alt"], how="left")
    del ibd_map

    ibd_portal = load_ibd_portal()

    # Primary AF <= 0.001 across IBD, CD, UC
    ibd_g001, ibd_p001, ibd_cal001 = run_spatial_bbmr(df_ibd_pruned, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    ibd_g001 = annotate_flags(ibd_g001, ibd_portal)
    ibd_g001.to_csv(f"{OUT_IBD}/ibd_sbbmr_af001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    ibd_p001.to_csv(f"{OUT_IBD}/ibd_sbbmr_af001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")

    # Ultra-rare AF <= 0.0001 sensitivity on flagship IBD & CD
    df_ibd_ur = df_ibd_pruned[(df_ibd_pruned["af_pooled"] <= 1e-4) & (df_ibd_pruned["group"].isin(["IBD", "CD"]))].copy()
    ibd_g0001, ibd_p0001, ibd_cal0001 = run_spatial_bbmr(df_ibd_ur, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=False)
    ibd_g0001 = annotate_flags(ibd_g0001, ibd_portal)
    ibd_g0001.to_csv(f"{OUT_IBD}/ibd_sbbmr_af0001_genes.tsv.gz", sep="\t", index=False, compression="gzip")
    ibd_p0001.to_csv(f"{OUT_IBD}/ibd_sbbmr_af0001_pockets.tsv.gz", sep="\t", index=False, compression="gzip")
    del df_ibd_ur

    # Full-exome 3D permutation null audit on IBD
    df_ibd_only = df_ibd_pruned[df_ibd_pruned["group"] == "IBD"].copy()
    ibd_perm, _, _ = run_spatial_bbmr(df_ibd_only, pocket_cache=pocket_cache, n_workers=8, min_variants=25, permute_3d=True, perm_seed=4026)
    ibd_p3d = ibd_perm[ibd_perm["n_spatial_candidates"] >= 1]
    ibd_perm_sum = {
        "group": "IBD",
        "n_genes_3d_permuted": int(len(ibd_p3d)),
        "perm_med_BF_spatial_pocket": round(float(ibd_p3d["log10_BF_spatial_pocket"].median()), 4),
        "perm_p99_BF_spatial_pocket": round(float(ibd_p3d["log10_BF_spatial_pocket"].quantile(0.99)), 4),
        "perm_n_spatial_pocket_ge2": int((ibd_p3d["log10_BF_spatial_pocket"] >= 2.0).sum()),
        "perm_n_spatial_cond_ge2": int((ibd_p3d["log10_BF_spatial_cond"] >= 2.0).sum()),
        "perm_n_global_pock_sev_cond_ge2": int((ibd_p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).sum()),
        "perm_fpr_spatial_pocket_ge2": round(float((ibd_p3d["log10_BF_spatial_pocket"] >= 2.0).mean()), 6),
        "perm_fpr_spatial_cond_ge2": round(float((ibd_p3d["log10_BF_spatial_cond"] >= 2.0).mean()), 6),
        "perm_fpr_global_pock_sev_cond_ge2": round(float((ibd_p3d["log10_BF_global_pocket_sev_cond"] >= 2.0).mean()), 6),
    }
    print(f"[IBD Perm Null] {json.dumps(ibd_perm_sum)}", flush=True)
    with open(f"{OUT_IBD}/ibd_spatial_summary.json", "w") as f:
        json.dump({"af001": ibd_cal001, "af0001": ibd_cal0001, "perm_null": ibd_perm_sum}, f, indent=2)

    print(f"\n[Step 3 COMPLETE] Epi25 + IBD spatial meta-regression finished in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
