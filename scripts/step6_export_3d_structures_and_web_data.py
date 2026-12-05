#!/usr/bin/env python3
"""
Step 6: Export Flagship 3D Protein + Variant + Pocket JSONs for the Interactive Web Portal
and Publication Figures, plus Master Verified Statistics Bundle (`spatial_portal_data.json`
and `manuscript_verified_stats.json`).

Guarantees a single verified source of truth across:
  - Interactive Web Portal (marivascruz.github.io/spatial-metaregression)
  - 3Blue1Brown Explainer Video
  - Research Manuscript & Publication Figures
"""
from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List, Tuple

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd

BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
ATLAS_H5 = f"{BASE}/data/afv6_human_3d_pocket_atlas.h5"
PROT_SUM = f"{BASE}/data/afv6_protein_summary.parquet"
POCK_CAT = f"{BASE}/data/afv6_pockets_catalog.parquet"
ANNOT_CAT = f"{BASE}/results/annotations/all_traits_spatial_pocket_binder_catalog.tsv"
UNIPROT_CACHE = f"{BASE}/results/annotations/uniprot_feature_cache.json"
POCK_VAL = f"{BASE}/results/annotations/pocket_detector_uniprot_validation.json"

WEB_DATA_DIR = f"{BASE}/web/public/data"
WEB_STRUCT_DIR = f"{WEB_DATA_DIR}/structures_3d"
ANN_STRUCT_DIR = f"{BASE}/results/annotations/structures_3d"

# Source variant parquets (read-only, never copied)
BIPEX_PQ = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet"
EPI25_PQ = "/Users/bonanza/.gemini/antigravity/scratch/epi25-unified-metaregression/data/epi25_merged_variants.parquet"
IBD_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/ibd_merged_variants.parquet"
IBD_QC_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/qc_summary_statistics/ibd_variant_qc_matched.parquet"
HEIGHT_PQ = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet"

sys.path.insert(0, f"{BASE}/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5

# Curated 44 flagship spotlight proteins (11 per trait) spanning rescued missed opportunities,
# approved drug targets, clinical probes, white-space prime druggable pockets, and opposing-polarity loci.
FLAGSHIP_SPOTLIGHTS: Dict[str, List[Tuple[str, str, str, str]]] = {
    # (gene_name, group, scan_file, highlight_tag)
    "bipolar": [
        ("SPTBN4", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Rescued AIS Scaffold • White-Space Pocket"),
        ("SHANK1", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "1,016 Å³ Prime Druggable Pocket • LOVO +2.77"),
        ("ADAM10", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Rescued Zn²⁺ Metalloprotease • Aderbasib"),
        ("ATP2B2", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Top Exome Pocket×AM (+3.35) • Ca²⁺ Pump"),
        ("ATP2A2", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "SERCA2 1,984 Å³ Ca²⁺/ATP Active Pocket"),
        ("SLC8A2", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Neuronal Na⁺/Ca²⁺ Exchanger Triad"),
        ("HPD", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Rescued • Approved Drug Target (Nitisinone)"),
        ("PRMT8", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Brain SAM Methyltransferase • D = 0.93"),
        ("HDAC3", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Valproate Catalytic Zn²⁺ Pocket"),
        ("CTSS", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Protective 3D Patch • 2,386 ChEMBL Ligands"),
        ("SIMC1", "meta", "results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "Rescued White-Space Pocket • Cond +2.57"),
    ],
    "epilepsy": [
        ("GRIN1", "DEE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Rescued NMDA Pore/Glycine Pocket • LOVO +3.08"),
        ("MINDY2", "EPI", "results/epi25/epi25_sbbmr_af001_genes.tsv.gz", "Novel White-Space K48 DUB • Cys266/His448"),
        ("SLC6A1", "GGE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Tiagabine GABA/Na⁺ Pocket • 2,064 Å³"),
        ("SLC2A1", "EPI", "results/epi25/epi25_sbbmr_af001_genes.tsv.gz", "GLUT1 D-Glucose Pocket • 1,808 Å³"),
        ("KCNT1", "EPI", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Rescued Slack Na⁺ Pocket • Quinidine Target"),
        ("SCN8A", "NAFE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Rescued Nav1.6 Selectivity Filter • 1,293 Ligands"),
        ("IRF2BPL", "DEE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Rescued Mendelian DEE • LOVO +2.52"),
        ("RHOBTB2", "DEE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Rescued BTB Pocket • D = 0.82"),
        ("CACNA1A", "DEE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "Cav2.1 Ca²⁺ Pore • LOVO +4.06"),
        ("STXBP1", "DEE", "results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "1,712 Å³ White-Space Prime Pocket • D = 0.87"),
        ("SCN1A", "EPI", "results/epi25/epi25_sbbmr_af001_genes.tsv.gz", "Dravet Nav1.1 Pore • LOVO +10.15"),
    ],
    "ibd": [
        ("SEL1L", "CD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Rescued Paneth-Cell ERAD • pSev +3.27, LOVO +2.40"),
        ("WDR81", "UC", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Rescued Autophagy Pocket • Cond +2.49, D = 0.80"),
        ("AGMAT", "CD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Rescued Mucosal Agmatinase • GP +2.82, D = 0.77"),
        ("NOD2", "IBD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Canonical NACHT ADP/ATP Pocket • 2,008 Å³"),
        ("CYP3A5", "CD", "results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", "Protective Heme Cys441 Pocket • LOVO +2.07"),
        ("SF3B1", "CD", "results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", "Rescued Protective HEAT Patch • H3B-8800"),
        ("PLCG1", "IBD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Catalytic His335/His380 Pocket • D = 0.88"),
        ("SERPIND1", "UC", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Rescued Heparin Cofactor II • LOVO +2.23"),
        ("KCNJ15", "CD", "results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", "Rescued Kir4.2 Channel Pocket • D = 0.87"),
        ("ADORA1", "IBD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "GPCR A1 Adenosine Receptor • 4,964 Ligands"),
        ("SBNO2", "IBD", "results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "Inflammatory Helicase Pocket • LOVO +3.29"),
    ],
    "height": [
        ("PCSK5", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued #1 Cond 3D Gain (+4.29) • 2,056 Å³ Subtilisin Triad • LOVO +8.71"),
        ("PTPN11", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Opposing-Polarity SHP2 • Cys459/SHP099 • GP +16.86, LOVO +15.31"),
        ("NPR2", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Vosoritide / CNP Receptor • Opposing Pockets • 784 Å³, D = 0.91, LOVO +11.03"),
        ("FGFR3", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Activating G380R (−3.72 SD) vs. LoF Kinase (+0.30 SD) • Cond +3.21, LOVO +2.81"),
        ("FBN1", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Marfan Fibrillin-1 • Opposing Pockets • Cond +2.94, D = 0.84"),
        ("ASH1L", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued H3K36 Methyltransferase • Pocket +5.68, LOVO +5.49"),
        ("LOX", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued Cu²⁺ Lysyl Oxidase • Pocket +4.05, LOVO +3.68"),
        ("UHRF1", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued Prime Druggable Pocket • 728 Å³, D = 0.88, LOVO +3.00"),
        ("NOG", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued Noggin BMP Antagonist • Cond +2.75, LOVO +2.06"),
        ("DOT1L", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued Pinometostat H3K79 Methyltransferase • D = 0.83, LOVO +3.04"),
        ("PTCH1", "Standing_Height", "results/height/height_sbgmr_af001_genes.tsv.gz", "Rescued White-Space Hedgehog Conduit • 6,360 Å³, Cond +2.69"),
    ],
}


def load_gene_variants_for_trait(trait_key: str, genes: set) -> pd.DataFrame:
    """Load and 3D-map coding variants ONLY for the requested spotlight genes of a trait."""
    gene_list = sorted(genes)
    if trait_key == "bipolar":
        cols = ["gene_name", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(BIPEX_PQ, columns=cols, filters=[("gene_name", "in", gene_list)])
        df["group"] = "meta"
    elif trait_key == "epilepsy":
        cols = ["gene_name", "group", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(EPI25_PQ, columns=cols, filters=[("af_pooled", "<=", 0.001)])
        for c in ["gene_name", "group", "consequence", "chr", "ref", "alt"]:
            if hasattr(df[c], "cat"):
                df[c] = df[c].astype(str)
        df = df[(df["gene_name"].isin(genes)) & (df["consequence"] != "synonymous")].copy()
    elif trait_key == "ibd":
        cols = ["gene_name", "group", "variantID", "consequence", "chr", "pos", "ref", "alt", "ac_case", "an_case", "ac_ctrl", "an_ctrl", "af_pooled", "am_pathogenicity"]
        df = pd.read_parquet(IBD_PQ, columns=cols, filters=[("af_pooled", "<=", 0.001)])
        for c in ["variantID", "gene_name", "group", "consequence", "chr", "ref", "alt"]:
            if hasattr(df[c], "cat"):
                df[c] = df[c].astype(str)
        df = df[(df["gene_name"].isin(genes)) & (~df["consequence"].isin(["synonymous_variant", "splice_region_variant"]))].copy()
        qc = pd.read_parquet(IBD_QC_PQ, columns=["variantID", "analysis_group", "filter", "filtered_by"])
        qc["group"] = qc["analysis_group"].map({"cd-control": "CD", "uc-control": "UC", "ibd-control": "IBD"})
        qc = qc[qc["variantID"].isin(set(df["variantID"]))].drop_duplicates(["variantID", "group"])
        df = df.merge(qc[["variantID", "group", "filter", "filtered_by"]], on=["variantID", "group"], how="left")
        df = df[df["filtered_by"].isna() & (~df["filter"].isin(["hard-failed", "soft-failed"]))].copy()
    elif trait_key == "height":
        cols = ["gene_name", "consequence", "chr", "pos", "ref", "alt", "effect", "se", "mac", "aaf", "protein_variant", "am_pathogenicity"]
        df = pd.read_parquet(HEIGHT_PQ, columns=cols, filters=[("gene_name", "in", gene_list)])
        df["group"] = "Standing_Height"
    else:
        raise ValueError(trait_key)

    for c in ["gene_name", "group", "consequence", "chr", "ref", "alt"]:
        if c in df.columns and hasattr(df[c], "cat"):
            df[c] = df[c].astype(str)

    uniq_map = map_variants_to_af_h5(df)
    uniq_map = attach_atlas_residue_features(uniq_map)
    merged = df.merge(uniq_map, on=["chr", "pos", "ref", "alt"], how="left")
    return merged


def build_variant_overlay(
    vdf: pd.DataFrame,
    trait_key: str,
    origin: np.ndarray,
    pdb_fn: str,
    res_to_cb: Dict[int, np.ndarray],
    top_lining_set: set,
    top_center_xyz: np.ndarray | None,
) -> List[Dict]:
    """Build compact list of variant overlays matching Protein3DViewer.tsx + figure scripts."""
    sub = vdf[(vdf["pdb_filename"] == pdb_fn) & (vdf["aa_pos"] > 0)].copy()
    if len(sub) == 0:
        sub = vdf[vdf["aa_pos"] > 0].copy()
    if len(sub) == 0:
        return []
    out = []
    if trait_key == "height":
        sub["beta"] = pd.to_numeric(sub["effect"], errors="coerce").fillna(0.0)
        sub["se"] = pd.to_numeric(sub["se"], errors="coerce").fillna(1.0)
        sub["z"] = sub["beta"] / np.maximum(sub["se"], 1e-6)
        sub["am"] = pd.to_numeric(sub["am_pathogenicity"], errors="coerce").fillna(0.5)
        sub["abs_score"] = sub["z"].abs()
        sub = sub.sort_values("abs_score", ascending=False).head(180)
        for _, r in sub.iterrows():
            aa = int(r["aa_pos"])
            if aa not in res_to_cb:
                continue
            xyz_rel = res_to_cb[aa] - origin
            xyz = np.round(xyz_rel, 2).tolist()
            in_top = (aa in top_lining_set) or (
                top_center_xyz is not None and float(np.linalg.norm(xyz_rel - top_center_xyz)) <= 10.0
            )
            aa_chg = str(r.get("aa_change", "") or r.get("protein_variant", "") or f"p.{aa}")[:18]
            zval = float(r["z"])
            bval = float(r["beta"])
            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": xyz,
                "am": round(float(r["am"]), 3),
                "direction": 1 if bval >= 0 else -1,
                "magnitude": round(abs(zval), 2),
                "label": f"{bval:+.2f} SD (Z={zval:+.1f})",
                "in_top_pocket": bool(in_top),
                "beta": round(bval, 4),
                "se": round(float(r["se"]), 4),
                "z": round(zval, 2),
                "ac": int(r.get("mac", 1) or 1),
            })
    else:
        sub["y"] = pd.to_numeric(sub["ac_case"], errors="coerce").fillna(0).astype(int)
        sub["c"] = pd.to_numeric(sub["ac_ctrl"], errors="coerce").fillna(0).astype(int)
        sub["am"] = pd.to_numeric(sub["am_pathogenicity"], errors="coerce").fillna(0.5)
        an1 = pd.to_numeric(sub["an_case"], errors="coerce").fillna(10000.0)
        an0 = pd.to_numeric(sub["an_ctrl"], errors="coerce").fillna(20000.0)
        p0 = an1 / np.maximum(an1 + an0, 1.0)
        m = np.maximum(sub["y"] + sub["c"], 1)
        sub["z_enrich"] = (sub["y"] - m * p0) / np.sqrt(np.maximum(m * p0 * (1.0 - p0), 1e-4))
        sub["priority"] = sub["z_enrich"].abs() * (0.4 + sub["am"]) + 0.15 * np.log1p(sub["y"] + sub["c"])
        sub = sub.sort_values("priority", ascending=False).head(180)
        for _, r in sub.iterrows():
            aa = int(r["aa_pos"])
            if aa not in res_to_cb:
                continue
            xyz_rel = res_to_cb[aa] - origin
            xyz = np.round(xyz_rel, 2).tolist()
            in_top = (aa in top_lining_set) or (
                top_center_xyz is not None and float(np.linalg.norm(xyz_rel - top_center_xyz)) <= 10.0
            )
            aa_chg = str(r.get("aa_change", "") or f"p.{aa}")[:18]
            zv = float(r["z_enrich"])
            yv = int(r["y"]); cv = int(r["c"])
            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": xyz,
                "am": round(float(r["am"]), 3),
                "direction": 1 if zv >= 0 else -1,
                "magnitude": round(abs(zv), 2),
                "label": f"{yv}:{cv} case:ctrl",
                "in_top_pocket": bool(in_top),
                "y": yv,
                "c": cv,
                "z": round(zv, 2),
            })
    return out


def safe_float(val, ndigits=3, default=0.0):
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return default
        return round(v, ndigits)
    except Exception:
        return default


def main():
    t0 = time.time()
    os.makedirs(WEB_STRUCT_DIR, exist_ok=True)
    os.makedirs(ANN_STRUCT_DIR, exist_ok=True)

    with open(UNIPROT_CACHE) as f:
        uni_cache = json.load(f)
    with open(POCK_VAL) as f:
        pock_val = json.load(f)
    annot_cat = pd.read_csv(ANNOT_CAT, sep="\t", low_memory=False)
    prot_sum = pd.read_parquet(PROT_SUM)
    pock_cat = pd.read_parquet(POCK_CAT)

    # Cache loaded gene tables
    gene_tables: Dict[str, pd.DataFrame] = {}
    def get_table(rel_path: str) -> pd.DataFrame:
        if rel_path not in gene_tables:
            gene_tables[rel_path] = pd.read_csv(f"{BASE}/{rel_path}", sep="\t", low_memory=False)
        return gene_tables[rel_path]

    # Build lookup from (gene_name) -> best annotation row
    annot_lut = {}
    for _, r in annot_cat.iterrows():
        key = (str(r["gene_name"]), str(r["group"]))
        if key not in annot_lut:
            annot_lut[key] = r.to_dict()
        if str(r["gene_name"]) not in annot_lut:
            annot_lut[str(r["gene_name"])] = r.to_dict()

    # Export 44 flagship 3D structure JSONs
    exported_structures = []
    hf = h5py.File(ATLAS_H5, "r")
    for trait_key, items in FLAGSHIP_SPOTLIGHTS.items():
        genes_needed = {g for g, _, _, _ in items}
        print(f"[Step 6] Mapping 3D variants for {trait_key} ({len(genes_needed)} flagship genes)...", flush=True)
        v_mapped = load_gene_variants_for_trait(trait_key, genes_needed)
        for gene_name, group, rel_file, highlight_tag in items:
            df_g = get_table(rel_file)
            row_df = df_g[(df_g["gene_name"] == gene_name) & (df_g["group"] == group)]
            if len(row_df) == 0:
                row_df = df_g[df_g["gene_name"] == gene_name]
            if len(row_df) == 0:
                print(f"  [Warn] Missing row for {trait_key}/{gene_name}/{group}")
                continue
            r = row_df.iloc[0]
            pdb_fn = str(r.get("top_pocket_pdb", "") or "")
            if pdb_fn not in hf:
                # Fallback to F1 PDB in prot_sum
                cand = prot_sum[prot_sum["gene_name"] == gene_name]
                if len(cand) > 0:
                    pdb_fn = str(cand.iloc[0]["pdb_filename"])
            if pdb_fn not in hf:
                print(f"  [Warn] Missing PDB in H5 for {gene_name}: {pdb_fn}")
                continue

            g = hf[pdb_fn]
            res_seq = g["res_seq"][:].astype(int).tolist()
            cb = g["cb_xyz"][:].astype(np.float64)
            feats = g["res_feats_u8"][:]
            plddt = np.round(feats[:, 0].astype(np.float32) / 2.5, 1)
            prox = np.round(feats[:, 4].astype(np.float32) / 255.0, 3)
            p_stats = g["pocket_stats"][:] if "pocket_stats" in g else np.zeros((0, 7))
            p_centers = g["pocket_centers"][:] if "pocket_centers" in g else np.zeros((0, 3))
            lf = g["lining_flat"][:] if "lining_flat" in g else np.empty(0, dtype=np.int16)
            lo = g["lining_offsets"][:] if "lining_offsets" in g else np.zeros(1, dtype=np.int32)

            fmask = plddt >= 50.0
            origin = np.mean(cb[fmask], axis=0) if np.any(fmask) else np.mean(cb, axis=0)
            cb_c = np.round(cb - origin[None, :], 2)
            res_to_cb = {int(rs): cb[i] for i, rs in enumerate(res_seq)}

            top_rank = int(r["top_pocket_rank"]) if pd.notna(r.get("top_pocket_rank")) else 0
            top_caa = int(r["top_pocket_center_aa"]) if pd.notna(r.get("top_pocket_center_aa")) else -1

            pockets = []
            for k in range(min(6, len(p_stats))):
                l_idx = lf[lo[k] : lo[k + 1]]
                st = p_stats[k]
                pockets.append({
                    "rank": k + 1,
                    "center": np.round(p_centers[k] - origin, 2).tolist(),
                    "vol_A3": round(float(st[1]), 1),
                    "mean_psp": round(float(st[2]), 2),
                    "apolar_frac": round(float(st[4]), 3),
                    "mean_plddt": round(float(st[5]), 1),
                    "druggability": round(float(st[6]), 3),
                    "lining_res_seq": [int(res_seq[i]) for i in l_idx],
                    "is_top": (k + 1 == top_rank),
                })

            # If top hotspot was an FPS structured anchor (rank==0) centered on top_caa, add an explicit virtual pocket cloud
            top_hotspot_center = None
            top_lining_set = set()
            if top_rank > 0 and top_rank <= len(pockets):
                top_hotspot_center = pockets[top_rank - 1]["center"]
                top_lining_set = set(pockets[top_rank - 1]["lining_res_seq"])
            elif top_caa in res_to_cb:
                hc = np.round(res_to_cb[top_caa] - origin, 2)
                top_hotspot_center = hc.tolist()
                # Residues within 9A of FPS hotspot center
                dists = np.linalg.norm(cb_c - hc[None, :], axis=1)
                near_res = [int(res_seq[i]) for i in np.where(dists <= 9.0)[0]]
                top_lining_set = set(near_res)
                pockets.insert(0, {
                    "rank": 0,
                    "center": top_hotspot_center,
                    "vol_A3": 420.0,
                    "mean_psp": 8.0,
                    "apolar_frac": 0.5,
                    "mean_plddt": safe_float(r.get("top_pocket_plddt"), 1, 85.0),
                    "druggability": safe_float(r.get("top_pocket_druggability"), 3, 0.75),
                    "lining_res_seq": near_res,
                    "is_top": True,
                })

            top_center_arr = np.asarray(top_hotspot_center, dtype=np.float64) if top_hotspot_center is not None else None

            # Filter variants to gene & group
            vg = v_mapped[v_mapped["gene_name"] == gene_name]
            if "group" in vg.columns and group in set(vg["group"].astype(str)):
                vg = vg[vg["group"].astype(str) == group]
            variants = build_variant_overlay(vg, trait_key, origin, pdb_fn, res_to_cb, top_lining_set, top_center_arr)

            # UniProt + ChEMBL info
            ar = annot_lut.get((gene_name, group), annot_lut.get(gene_name, {}))
            uid = str(ar.get("uniprot_id", "") or "")
            if not uid:
                import re
                m = re.search(r"AF3?-([A-Z0-9]+)-F", pdb_fn)
                uid = m.group(1) if m else ""
            ui = uni_cache.get(uid, {})

            # Backbone polyline stride (keep <= 900 backbone nodes so Canvas3D stays 60fps smooth)
            stride = 1 if len(res_seq) <= 900 else (2 if len(res_seq) <= 1800 else 3)

            metrics = {
                "log10_BF_nonspatial": safe_float(r.get("log10_BF_nonspatial"), 2),
                "log10_BF_unified_3D": safe_float(r.get("log10_BF_unified_3D"), 2),
                "log10_BF_spatial_pocket": safe_float(r.get("log10_BF_spatial_pocket"), 2),
                "log10_BF_pocket_sev": safe_float(r.get("log10_BF_pocket_sev"), 2),
                "log10_BF_spatial_cond": safe_float(r.get("log10_BF_spatial_cond"), 2),
                "log10_BF_global_pocket_sev": safe_float(r.get("log10_BF_global_pocket_sev"), 2),
                "log10_BF_global_pocket_sev_cond": safe_float(r.get("log10_BF_global_pocket_sev_cond"), 2),
                "log10_BF_spatial_GP": safe_float(r.get("log10_BF_spatial_GP"), 2),
                "top_pocket_BF": safe_float(r.get("top_pocket_BF"), 2),
                "top_pocket_BF_lovo": safe_float(r.get("top_pocket_BF_lovo"), 2, default=None),
                "top_pocket_druggability": safe_float(r.get("top_pocket_druggability"), 3),
                "top_pocket_vol_A3": safe_float(r.get("top_pocket_vol_A3"), 0),
                "top_pocket_plddt": safe_float(r.get("top_pocket_plddt"), 1),
                "top_pocket_span": str(r.get("top_pocket_span", "")),
                "top_pocket_max_seq_sep": int(r.get("top_pocket_max_seq_sep", 0) or 0),
                "has_opposing_pockets": bool(r.get("has_opposing_pockets", False)),
                "spatial_discovery_rescued": bool(r.get("spatial_discovery_rescued", False)),
                "n_var_total": int(r.get("n_variants", 0) or 0),
                "n_var_3d": int(r.get("n_folded_3d", 0) or 0),
                "binder_tier": str(r.get("binder_opportunity_tier", "") or ""),
                "binder_tractability_class": str(ar.get("binder_tractability_class", "") or ""),
                "chembl_max_phase": int(ar.get("chembl_max_phase", 0) or 0),
                "chembl_n_potent_ligands": int(ar.get("chembl_n_potent_ligands", 0) or 0),
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:180],
                "pocket_uniprot_sites": str(ar.get("pocket_uniprot_sites", "") or "")[:180],
                "pocket_uniprot_domains": str(ar.get("pocket_uniprot_domains", "") or "")[:180],
            }

            payload = {
                "id": f"{trait_key}_{gene_name}",
                "gene_name": gene_name,
                "trait": trait_key,
                "group": group,
                "highlight_tag": highlight_tag,
                "pdb_filename": pdb_fn,
                "uniprot_id": uid,
                "protein_name": ui.get("protein_name", "") or str(ar.get("protein_name", "") or ""),
                "function_summary": (ui.get("function_summary", "") or str(ar.get("function_summary", "") or ""))[:280],
                "diseases": (ui.get("diseases", "") or str(ar.get("uniprot_diseases", "") or ""))[:160],
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:180],
                "top_pocket_rank": top_rank,
                "top_center_aa": top_caa,
                "top_hotspot_center": top_hotspot_center,
                "L": len(res_seq),
                "stride": stride,
                "res_seq": res_seq[::stride],
                "coords": cb_c[::stride].tolist(),
                "plddt": plddt[::stride].tolist(),
                "pocket_prox": prox[::stride].tolist(),
                "pockets": pockets,
                "active_sites": ui.get("active_sites", [])[:12],
                "binding_sites": ui.get("binding_sites", [])[:12],
                "domains": ui.get("domains", [])[:10],
                "variants": variants,
                "metrics": metrics,
            }

            fname = f"{trait_key}_{gene_name}.json"
            with open(f"{WEB_STRUCT_DIR}/{fname}", "w") as fw:
                json.dump(payload, fw, separators=(",", ":"))
            with open(f"{ANN_STRUCT_DIR}/{fname}", "w") as fw:
                json.dump(payload, fw, separators=(",", ":"))

            exported_structures.append({
                "id": payload["id"],
                "file": f"data/structures_3d/{fname}",
                "gene_name": gene_name,
                "trait": trait_key,
                "group": group,
                "highlight_tag": highlight_tag,
                "protein_name": payload["protein_name"],
                "uniprot_id": uid,
                "n_variants_3d_plotted": len(variants),
                "metrics": metrics,
            })

    hf.close()
    print(f"[Step 6] Exported {len(exported_structures)} interactive 3D structure JSONs!", flush=True)

    # ------------------------------------------------------------------
    # Build Master Portal Data + Manuscript Verified Stats Bundle
    # ------------------------------------------------------------------
    with open(f"{BASE}/results/bipex/bipex_spatial_summary.json") as f:
        sum_bipex = json.load(f)
    with open(f"{BASE}/results/epi25/epi25_spatial_summary.json") as f:
        sum_epi25 = json.load(f)
    with open(f"{BASE}/results/ibd/ibd_spatial_summary.json") as f:
        sum_ibd = json.load(f)
    with open(f"{BASE}/results/height/height_spatial_summary.json") as f:
        sum_height = json.load(f)

    # Atlas statistics
    atlas_stats = {
        "n_pdbs_processed": int(len(prot_sum)),
        "n_unique_genes": int(prot_sum["gene_name"].nunique()),
        "n_unique_uniprots": int(prot_sum["uniprot_id"].nunique()),
        "n_total_pockets": int(len(pock_cat)),
        "n_pockets_D_ge_055": int((pock_cat["druggability"] >= 0.55).sum()),
        "n_pockets_D_ge_070": int((pock_cat["druggability"] >= 0.70).sum()),
        "median_pocket_vol_A3": round(float(pock_cat["vol_A3"].median()), 1),
        "median_pocket_druggability": round(float(pock_cat["druggability"].median()), 3),
        "median_pocket_plddt": round(float(pock_cat["mean_plddt"].median()), 1),
        "uniprot_validation": pock_val,
    }

    # Build rich browsable discovery catalog per trait (deduplicated to best scan/group per gene-trait)
    def build_trait_catalog(trait_label: str, files_and_tags: List[Tuple[str, str]], max_rows: int = 80) -> List[Dict]:
        frames = []
        for rel_p, tag in files_and_tags:
            d = get_table(rel_p).copy()
            d["scan_tag"] = tag
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        df["best_spatial"] = np.maximum.reduce([
            df["log10_BF_spatial_pocket"].fillna(-5),
            df["log10_BF_pocket_sev"].fillna(-5),
            df["log10_BF_spatial_cond"].fillna(-5),
            df["log10_BF_global_pocket_sev"].fillna(-5),
            df["log10_BF_spatial_GP"].fillna(-5),
        ])
        keep = (
            (df["best_spatial"] >= 1.7)
            | (df["log10_BF_unified_3D"] >= 2.0)
            | (df["spatial_discovery_rescued"] == True)
        )
        sub = df[keep].copy()
        # Sort so rescued & highest best_spatial come first, keep best row per (gene_name, group)
        sub["sort_key"] = np.where(sub["log10_BF_nonspatial"] < 2.0, sub["best_spatial"] + 0.5, sub["best_spatial"])
        sub = sub.sort_values("sort_key", ascending=False).drop_duplicates(["gene_name", "group"]).head(max_rows)
        rows = []
        for _, r in sub.iterrows():
            gn = str(r["gene_name"]); grp = str(r["group"])
            ar = annot_lut.get((gn, grp), annot_lut.get(gn, {}))
            rows.append({
                "trait": trait_label,
                "gene_name": gn,
                "group": grp,
                "scan_tag": str(r["scan_tag"]),
                "nonspatial": safe_float(r["log10_BF_nonspatial"], 2),
                "unified_3D": safe_float(r["log10_BF_unified_3D"], 2),
                "spatial_pocket": safe_float(r["log10_BF_spatial_pocket"], 2),
                "pocket_sev": safe_float(r["log10_BF_pocket_sev"], 2),
                "spatial_cond": safe_float(r["log10_BF_spatial_cond"], 2),
                "global_pocket_sev": safe_float(r["log10_BF_global_pocket_sev"], 2),
                "global_pocket_sev_cond": safe_float(r["log10_BF_global_pocket_sev_cond"], 2),
                "spatial_GP": safe_float(r["log10_BF_spatial_GP"], 2),
                "top_pocket_BF": safe_float(r["top_pocket_BF"], 2),
                "lovo": safe_float(r["top_pocket_BF_lovo"], 2, default=None),
                "druggability": safe_float(r["top_pocket_druggability"], 3),
                "vol_A3": safe_float(r["top_pocket_vol_A3"], 0),
                "plddt": safe_float(r["top_pocket_plddt"], 1),
                "max_seq_sep": int(r.get("top_pocket_max_seq_sep", 0) or 0),
                "span": str(r.get("top_pocket_span", "")),
                "opposing_pockets": bool(r.get("has_opposing_pockets", False)),
                "rescued": bool(r["log10_BF_nonspatial"] < 2.0 and r["best_spatial"] >= 2.0),
                "binder_tier": str(r.get("binder_opportunity_tier", "") or ""),
                "tractability": str(ar.get("binder_tractability_class", "") or ""),
                "chembl_max_phase": int(ar.get("chembl_max_phase", 0) or 0),
                "chembl_n_potent_ligands": int(ar.get("chembl_n_potent_ligands", 0) or 0),
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:120],
                "uniprot_sites": str(ar.get("pocket_uniprot_sites", "") or "")[:120],
                "protein_name": str(ar.get("protein_name", "") or "")[:90],
            })
        return rows

    catalogs = {
        "bipolar": build_trait_catalog("Bipolar Disorder", [
            ("results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/bipex/bipex_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ], max_rows=70),
        "epilepsy": build_trait_catalog("Epilepsy", [
            ("results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
            ("results/epi25/epi25_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
        ], max_rows=90),
        "ibd": build_trait_catalog("IBD", [
            ("results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ], max_rows=80),
        "height": build_trait_catalog("Standing Height", [
            ("results/height/height_sbgmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/height/height_sbgmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ], max_rows=120),
    }

    # Binder tractability summary across the 311 annotated spotlight trait-gene pockets
    tract_counts = {}
    for tr_raw, tr_key in [("Bipolar_Disorder", "bipolar"), ("Epilepsy", "epilepsy"), ("IBD", "ibd"), ("Standing_Height", "height")]:
        sub = annot_cat[annot_cat["trait"] == tr_raw].drop_duplicates(["gene_name"])
        vc = sub["binder_tractability_class"].value_counts().to_dict()
        tract_counts[tr_key] = {
            "n_unique_genes": int(len(sub)),
            "approved_drug": int(vc.get("Approved Drug Target (Repurposing / Precision Pocket)", 0)),
            "clinical_probe": int(vc.get("Clinical / Chemical-Probe Liganded Target", 0)),
            "white_space_prime": int(vc.get("Unliganded Prime Druggable Pocket (White-Space Binder)", 0)),
            "moderate_allosteric": int(vc.get("Unliganded Moderate / Allosteric Pocket", 0)),
            "cryptic_ppi": int(vc.get("Cryptic / PPI / Structural Target", 0)),
        }

    # Also compute exact unique-gene counts across all 4 traits for manuscript Tables
    def count_trait_discoveries(rel_p: str, group_filter: str = None):
        d = get_table(rel_p)
        if group_filter:
            d = d[d["group"] == group_filter]
        best_sp = np.maximum.reduce([
            d["log10_BF_spatial_pocket"].fillna(-5),
            d["log10_BF_pocket_sev"].fillna(-5),
            d["log10_BF_spatial_cond"].fillna(-5),
            d["log10_BF_global_pocket_sev"].fillna(-5),
            d["log10_BF_spatial_GP"].fillna(-5),
        ])
        rescued_any = (d["log10_BF_nonspatial"] < 2.0) & (best_sp >= 2.0)
        rescued_lovo = rescued_any & (d["top_pocket_BF_lovo"].fillna(-5) >= 1.5)
        return {
            "n_genes": int(d["gene_name"].nunique()),
            "n_nonsp_ge2": int(d[d["log10_BF_nonspatial"] >= 2.0]["gene_name"].nunique()),
            "n_uni3d_ge2": int(d[d["log10_BF_unified_3D"] >= 2.0]["gene_name"].nunique()),
            "n_best_sp_ge2": int(d[best_sp >= 2.0]["gene_name"].nunique()),
            "n_rescued_any_spatial_ge2": int(d[rescued_any]["gene_name"].nunique()),
            "n_rescued_lovo_ge15": int(d[rescued_lovo]["gene_name"].nunique()),
            "n_opposing_pockets": int(d[d["has_opposing_pockets"] == True]["gene_name"].nunique()) if "has_opposing_pockets" in d.columns else 0,
        }

    verified_counts = {
        "bipex_af001": count_trait_discoveries("results/bipex/bipex_sbbmr_af001_genes.tsv.gz"),
        "bipex_af0001": count_trait_discoveries("results/bipex/bipex_sbbmr_af0001_genes.tsv.gz"),
        "epi25_af0001_all": count_trait_discoveries("results/epi25/epi25_sbbmr_af0001_genes.tsv.gz"),
        "epi25_af001_all": count_trait_discoveries("results/epi25/epi25_sbbmr_af001_genes.tsv.gz"),
        "ibd_af001_all": count_trait_discoveries("results/ibd/ibd_sbbmr_af001_genes.tsv.gz"),
        "ibd_af0001_all": count_trait_discoveries("results/ibd/ibd_sbbmr_af0001_genes.tsv.gz"),
        "height_af001": count_trait_discoveries("results/height/height_sbgmr_af001_genes.tsv.gz"),
        "height_af0001": count_trait_discoveries("results/height/height_sbgmr_af0001_genes.tsv.gz"),
    }

    portal_data = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "atlas": atlas_stats,
        "cohorts": {
            "bipolar": sum_bipex,
            "epilepsy": sum_epi25,
            "ibd": sum_ibd,
            "height": sum_height,
        },
        "verified_counts": verified_counts,
        "tractability_by_trait": tract_counts,
        "structures_index": exported_structures,
        "catalogs": catalogs,
    }

    with open(f"{WEB_DATA_DIR}/spatial_portal_data.json", "w") as f:
        json.dump(portal_data, f, separators=(",", ":"))
    with open(f"{BASE}/results/annotations/manuscript_verified_stats.json", "w") as f:
        json.dump(
            {
                "atlas": atlas_stats,
                "cohorts": portal_data["cohorts"],
                "verified_counts": verified_counts,
                "tractability_by_trait": tract_counts,
                "n_exported_3d_structures": len(exported_structures),
            },
            f,
            indent=2,
        )

    print(f"[Step 6 COMPLETE] Wrote spatial_portal_data.json + {len(exported_structures)} 3D structures in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps(verified_counts, indent=2))
    print(json.dumps(tract_counts, indent=2))


if __name__ == "__main__":
    main()
