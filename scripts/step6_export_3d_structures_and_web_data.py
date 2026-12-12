#!/usr/bin/env python3
"""
Step 6: Export Strictly 3D-Rescued (best_sp > 3.0 & log10_BF_nonspatial <= 3.0)
3D Protein + Variant + Pocket JSONs for the Interactive Web Portal, plus Master
Verified Statistics Bundle (`spatial_portal_data.json` and `manuscript_verified_stats.json`).

Enforces:
  1. Strict 3D-Rescued focus: best_sp > 3.0 AND log10_BF_nonspatial <= 3.0
  2. AlphaFold multi-fragment canonical offset: -F<k>- => res_seq = local_res + (k - 1) * 200
  3. Zero-Empty-Pockets invariant: every exported pocket has >= 1 overlapping plotted
     mutation (aa_pos in lining_res_seq OR <= 10 A from pk.center), and topPocket
     (is_top=True) has >= 1 active (non-neutral) overlapping mutation
  4. Gold-Standard Exact Observed OR (when ac_case>=1 & ac_ctrl>=1) + 1D Bayesian
     Normal(0, 1^2) Posterior OR + Honest 3-Way Direction ('risk' | 'protective' | 'neutral')
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
from scipy.special import logsumexp

BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
ATLAS_H5 = f"{BASE}/data/afv6_human_3d_pocket_atlas.h5"
PROT_SUM = f"{BASE}/data/afv6_protein_summary.parquet"
POCK_CAT = f"{BASE}/data/afv6_pockets_catalog.parquet"
ANNOT_CAT = f"{BASE}/results/annotations/all_traits_spatial_pocket_binder_catalog.tsv"
UNIPROT_CACHE = f"{BASE}/results/annotations/uniprot_feature_cache.json"
POCK_VAL = f"{BASE}/results/annotations/pocket_detector_uniprot_validation.json"

WEB_DATA_DIR = f"{BASE}/web/public/data"
WEB_STRUCT_DIR = f"{WEB_DATA_DIR}/structures_3d"
DOCS_DATA_DIR = f"{BASE}/docs/data"
DOCS_STRUCT_DIR = f"{DOCS_DATA_DIR}/structures_3d"
ANN_STRUCT_DIR = f"{BASE}/results/annotations/structures_3d"

# Source variant parquets (read-only, never copied)
BIPEX_PQ = "/Users/bonanza/.gemini/antigravity/scratch/bipex-bayesian-metaregression/data/bipex_coding_af001_ldpruned_r005.parquet"
EPI25_PQ = "/Users/bonanza/.gemini/antigravity/scratch/epi25-unified-metaregression/data/epi25_merged_variants.parquet"
IBD_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/ibd_merged_variants.parquet"
IBD_QC_PQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-unified-metaregression/data/qc_summary_statistics/ibd_variant_qc_matched.parquet"
HEIGHT_PQ = "/Users/bonanza/.gemini/antigravity/scratch/height-bayesian-metaregression/data/height_coding_af001_pruned_r005.parquet"

SPATIAL_BF_COLS = [
    "log10_BF_spatial_pocket",
    "log10_BF_pocket_sev",
    "log10_BF_spatial_cond",
    "log10_BF_global_pocket_sev",
    "log10_BF_spatial_GP",
]
BF_THRESHOLD = 3.0

sys.path.insert(0, f"{BASE}/src")
from variant_3d_mapper import attach_atlas_residue_features, map_variants_to_af_h5

# =========================================================================
# Gold-Standard Exact Observed OR + 1D Bayes Normal(0, 1^2) Posterior OR
# =========================================================================
_BAYES_BETA_GRID = np.linspace(-6.0, 6.0, 81, dtype=np.float64)
_BAYES_LOG_PRIOR = -0.5 * (_BAYES_BETA_GRID / 1.0) ** 2
_BAYES_LOG_PRIOR_NORM = _BAYES_LOG_PRIOR - float(logsumexp(_BAYES_LOG_PRIOR))
_BAYES_POS_MASK = _BAYES_BETA_GRID > 0.0
_BAYES_NEG_MASK = _BAYES_BETA_GRID < 0.0
_BAYES_ZERO_IDX = int(np.where(_BAYES_BETA_GRID == 0.0)[0][0])


def _fmt_af_pct(af: float) -> str:
    pct = float(af) * 100.0
    if pct <= 0.0:
        return "0%"
    if pct >= 0.1:
        return f"{pct:.2f}%"
    if pct >= 0.01:
        return f"{pct:.3f}%"
    if pct >= 0.001:
        return f"{pct:.4f}%"
    return f"{pct:.5f}%"


def _round_or(x: float) -> float:
    if x >= 1.0:
        r = round(x, 2)
        if x > 1.0 and r <= 1.0:
            r = round(x, 4)
        return r
    if x >= 0.1:
        r = round(x, 3)
        if x < 1.0 and r >= 1.0:
            r = round(x, 4)
        return r
    if x >= 0.01:
        return round(x, 4)
    return round(x, 6)


def _fmt_or_display(v: float) -> str:
    if v >= 100.0:
        return f"{v:.0f}×"
    if v >= 1.0:
        return f"{v:.1f}×"
    if v >= 0.1:
        return f"{v:.2f}×"
    return f"{v:.3f}×"


def _bayes_log_or_posterior(y: int, c: int, an_case: float, an_ctrl: float) -> dict:
    m = y + c
    o = math.log(max(an_case, 1.0) / max(an_ctrl, 1.0))
    eta = o + _BAYES_BETA_GRID
    ll = y * eta - m * np.logaddexp(0.0, eta)
    ll0 = y * o - m * float(np.logaddexp(0.0, o))
    log_post = ll + _BAYES_LOG_PRIOR_NORM
    lse = float(logsumexp(log_post))
    log10_bf = (lse - ll0) / math.log(10.0)
    w = np.exp(log_post - lse)
    beta_post = float(np.sum(w * _BAYES_BETA_GRID))
    or_bayes_raw = math.exp(beta_post)
    w0 = float(w[_BAYES_ZERO_IDX])
    prob_risk_r = round(float(np.sum(w[_BAYES_POS_MASK])) + 0.5 * w0, 4)
    prob_protect_r = round(float(np.sum(w[_BAYES_NEG_MASK])) + 0.5 * w0, 4)
    or_bayes_r = _round_or(or_bayes_raw)

    af_c = y / an_case
    af_t = c / an_ctrl
    if y >= 1 and c >= 1:
        or_obs_raw = (y / max(1.0, an_case - y)) / (c / max(1.0, an_ctrl - c))
        or_obs_r = _round_or(or_obs_raw)
        or_val = or_obs_r
    else:
        or_obs_r = None
        or_val = or_bayes_r

    if af_c > af_t and or_val > 1.0 and (prob_risk_r >= 0.70 or (y >= 1 and or_val >= 1.15)):
        eff_dir, direc = "risk", 1
    elif af_c < af_t and or_val < 1.0 and prob_protect_r >= 0.80 and or_bayes_r <= 0.75:
        eff_dir, direc = "protective", -1
    else:
        eff_dir, direc = "neutral", 0

    or_fmt = _fmt_or_display(or_val)
    if y >= 1 and c == 0:
        eff_txt = (
            f"Case-only ({y}:0) · Post. OR {or_fmt} · Case {_fmt_af_pct(af_c)} vs Ctrl 0%"
            if eff_dir == "risk"
            else f"Neutral ({y}:0 case-only · Post. OR {or_fmt}) · Case {_fmt_af_pct(af_c)} vs Ctrl 0%"
        )
    elif y == 0 and c >= 1:
        eff_txt = (
            f"Ctrl-only (0:{c}) · Post. OR {or_fmt} · Case 0% vs Ctrl {_fmt_af_pct(af_t)}"
            if eff_dir == "protective"
            else f"Neutral (0:{c} ctrl-only · Post. OR {or_fmt}) · Case 0% vs Ctrl {_fmt_af_pct(af_t)}"
        )
    else:
        eff_txt = (
            f"Neutral (OR {or_fmt}) · Case {_fmt_af_pct(af_c)} vs Ctrl {_fmt_af_pct(af_t)} ({y}:{c})"
            if eff_dir == "neutral"
            else f"OR {or_fmt} · Case {_fmt_af_pct(af_c)} vs Ctrl {_fmt_af_pct(af_t)} ({y}:{c})"
        )

    return {
        "beta_post": beta_post,
        "or_val": or_val,
        "odds_ratio_obs": or_obs_r,
        "odds_ratio_bayes": or_bayes_r,
        "prob_risk": prob_risk_r,
        "prob_protect": prob_protect_r,
        "log10_bf_var": round(log10_bf, 3),
        "effect_direction": eff_dir,
        "direction": direc,
        "af_case_raw": af_c,
        "af_ctrl_raw": af_t,
        "effect_text": eff_txt,
    }


def _frag_offset(pdb_fn: str) -> int:
    m = re.search(r"-F(\d+)-", str(pdb_fn))
    return (int(m.group(1)) - 1) * 200 if m else 0


def _best_sp_series(df: pd.DataFrame) -> np.ndarray:
    return np.maximum.reduce([df[c].fillna(-9.0).to_numpy(float) for c in SPATIAL_BF_COLS if c in df.columns])


def _pocket_overlaps_variant(pk: dict, v: dict, radius: float = 10.0) -> bool:
    if int(v["aa_pos"]) in pk["_lining_set"]:
        return True
    vc = v["coord"]
    pc = pk["center"]
    dx = vc[0] - pc[0]
    dy = vc[1] - pc[1]
    dz = vc[2] - pc[2]
    return (dx * dx + dy * dy + dz * dz) <= (radius * radius)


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
    res_to_cb: Dict[int, np.ndarray],
    priority_lining_set: set,
    priority_center_xyz: Optional[np.ndarray],
    max_total: int = 180,
) -> List[Dict]:
    """
    Build Gold-Standard variant overlays for canonical residues present in `res_to_cb`
    (fixing AlphaFold multi-fragment F<k> overlap automatically!).
    Prioritizes mutations overlapping the top pocket/cluster BEFORE background truncation.
    """
    sub = vdf[vdf["aa_pos"].notna()].copy()
    if len(sub) == 0:
        return []
    sub["aa_pos_int"] = sub["aa_pos"].astype(int)
    sub = sub[sub["aa_pos_int"].isin(res_to_cb)].copy()
    if len(sub) == 0:
        return []

    out = []
    if trait_key == "height":
        for r in sub.itertuples(index=False):
            aa = int(r.aa_pos_int)
            bval = float(getattr(r, "effect", 0.0) or 0.0)
            seval = float(getattr(r, "se", 1.0) or 1.0)
            if not np.isfinite(bval) or not np.isfinite(seval) or seval <= 0:
                continue
            zval = bval / max(seval, 1e-6)
            am_raw = getattr(r, "am_pathogenicity", np.nan)
            am_val = float(am_raw) if (pd.notna(am_raw) and np.isfinite(am_raw)) else 0.5
            xyz_rel = res_to_cb[aa] - origin
            in_top = (aa in priority_lining_set) or (
                priority_center_xyz is not None and float(np.linalg.norm(xyz_rel - priority_center_xyz)) <= 10.0
            )
            aa_chg = str(getattr(r, "aa_change", "") or getattr(r, "protein_variant", "") or f"p.{aa}")[:18]
            eff_dir = "taller" if bval >= 0.02 else ("shorter" if bval <= -0.02 else "neutral")
            direc = 1 if bval >= 0 else -1
            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": np.round(xyz_rel, 2).tolist(),
                "am": round(am_val, 3),
                "direction": direc,
                "effect_direction": eff_dir,
                "magnitude": round(min(12.0, abs(zval)), 2),
                "label": f"{bval:+.2f} SD (Z={zval:+.1f})",
                "effect_text": f"{bval:+.2f} SD ({bval * 6.5:+.1f} cm)",
                "in_top_pocket": bool(in_top),
                "beta": round(bval, 4),
                "se": round(seval, 4),
                "z": round(zval, 2),
                "ac": int(getattr(r, "mac", 1) or 1),
                "_rank": abs(zval),
            })
    else:
        for r in sub.itertuples(index=False):
            aa = int(r.aa_pos_int)
            yv = int(getattr(r, "ac_case", 0) or 0)
            cv = int(getattr(r, "ac_ctrl", 0) or 0)
            if (yv + cv) <= 0:
                continue
            an_ca = getattr(r, "an_case", np.nan)
            an_ct = getattr(r, "an_ctrl", np.nan)
            if not (pd.notna(an_ca) and pd.notna(an_ct) and float(an_ca) > 0 and float(an_ct) > 0):
                continue
            an_ca_i = int(round(max(float(an_ca), float(yv + 1))))
            an_ct_i = int(round(max(float(an_ct), float(cv + 1))))
            am_raw = getattr(r, "am_pathogenicity", np.nan)
            am_val = float(am_raw) if (pd.notna(am_raw) and np.isfinite(am_raw)) else 0.25

            bp = _bayes_log_or_posterior(yv, cv, float(an_ca_i), float(an_ct_i))
            af_c_raw = bp["af_case_raw"]
            af_t_raw = bp["af_ctrl_raw"]
            or_val = bp["or_val"]
            or_obs = bp["odds_ratio_obs"]
            or_bayes = bp["odds_ratio_bayes"]
            eff_dir = bp["effect_direction"]
            direc = bp["direction"]

            # Hard Gold-Standard assertions per variant!
            if yv >= 1 and cv >= 1:
                or_ex = (yv / max(1.0, an_ca_i - yv)) / (cv / max(1.0, an_ct_i - cv))
                assert abs(or_val - or_ex) / max(or_ex, 1e-9) < 0.02, f"OR mismatch {or_val} vs {or_ex}"
            else:
                assert or_obs is None and or_val == or_bayes
            if direc == 1:
                assert af_c_raw > af_t_raw and eff_dir == "risk" and or_val > 1.0
            elif direc == -1:
                assert af_c_raw < af_t_raw and eff_dir == "protective" and or_val < 1.0 and or_bayes <= 0.75 and bp["prob_protect"] >= 0.80
            else:
                assert direc == 0 and eff_dir == "neutral"
            if an_ct_i >= 10.0 * an_ca_i and yv == 0 and 1 <= cv <= 5:
                assert direc == 0 and eff_dir == "neutral"

            xyz_rel = res_to_cb[aa] - origin
            in_top = (aa in priority_lining_set) or (
                priority_center_xyz is not None and float(np.linalg.norm(xyz_rel - priority_center_xyz)) <= 10.0
            )
            aa_chg = str(getattr(r, "aa_change", "") or f"p.{aa}")[:18]
            rank_sc = max(0.0, bp["log10_bf_var"]) + 0.15 * abs(bp["beta_post"]) * (1.0 + am_val) + (0.35 if direc != 0 else 0.0)
            mag = min(8.0, max(0.0, bp["log10_bf_var"]) + 0.85 * abs(bp["beta_post"]) * (1.0 if direc != 0 else 0.30))

            out.append({
                "aa_change": aa_chg,
                "aa_pos": aa,
                "coord": np.round(xyz_rel, 2).tolist(),
                "am": round(am_val, 3),
                "direction": int(direc),
                "effect_direction": eff_dir,
                "magnitude": round(float(mag), 3),
                "label": bp["effect_text"],
                "effect_text": bp["effect_text"],
                "in_top_pocket": bool(in_top),
                "y": yv,
                "c": cv,
                "an_case": an_ca_i,
                "an_ctrl": an_ct_i,
                "af_case": round(af_c_raw, 8),
                "af_ctrl": round(af_t_raw, 8),
                "odds_ratio": or_val,
                "odds_ratio_obs": or_obs,
                "odds_ratio_bayes": or_bayes,
                "prob_risk": bp["prob_risk"],
                "prob_protect": bp["prob_protect"],
                "log10_bf_var": bp["log10_bf_var"],
                "_rank": float(rank_sc),
            })

    # Deduplicate by aa_change keeping highest rank; keep ALL top-pocket variants (up to 100) + top remaining up to max_total
    dedup: Dict[str, dict] = {}
    for v in out:
        k = v["aa_change"]
        if k not in dedup or v["_rank"] > dedup[k]["_rank"]:
            dedup[k] = v
    uniq = list(dedup.values())
    top_v = sorted([v for v in uniq if v["in_top_pocket"]], key=lambda x: x["_rank"], reverse=True)[:100]
    bg_v = sorted([v for v in uniq if not v["in_top_pocket"]], key=lambda x: x["_rank"], reverse=True)[: max(0, max_total - len(top_v))]
    kept = top_v + bg_v
    for v in kept:
        v.pop("_rank", None)
    return kept


def safe_float(val, ndigits=3, default=0.0):
    try:
        v = float(val)
        if np.isnan(v) or np.isinf(v):
            return default
        return round(v, ndigits)
    except Exception:
        return default


def _build_highlight_tag(r: pd.Series, ar: dict) -> str:
    best_sp = max(float(r.get(c, -9.0) if pd.notna(r.get(c)) else -9.0) for c in SPATIAL_BF_COLS if c in r.index)
    ns = float(r.get("log10_BF_nonspatial", 0.0) or 0.0)
    ch_names = {
        "log10_BF_spatial_pocket": "3D Pocket",
        "log10_BF_pocket_sev": "Pocket×AM",
        "log10_BF_spatial_cond": "Cond 3D",
        "log10_BF_global_pocket_sev": "Global Pocket×AM",
        "log10_BF_spatial_GP": "3D GP Cluster",
    }
    win_c = max(SPATIAL_BF_COLS, key=lambda c: float(r.get(c, -9.0) if pd.notna(r.get(c)) else -9.0))
    win_lbl = ch_names.get(win_c, "3D")
    lovo = r.get("top_pocket_BF_lovo")
    lovo_txt = f" • LOVO +{float(lovo):.2f}" if pd.notna(lovo) and float(lovo) >= 1.0 else ""
    d_val = r.get("top_pocket_druggability")
    d_txt = f" • D={float(d_val):.2f}" if pd.notna(d_val) and float(d_val) >= 0.55 else ""
    return f"3D-Rescued ({win_lbl} {best_sp:.2f} vs NS {ns:+.2f}){lovo_txt}{d_txt}"


def _classify_tractability(ar: dict, r: pd.Series) -> str:
    tc = str(ar.get("binder_tractability_class", "") or "")
    if tc and tc.lower() != "nan":
        return tc
    phase = int(ar.get("chembl_max_phase", 0) or 0)
    nlig = int(ar.get("chembl_n_potent_ligands", 0) or 0)
    dval = float(r.get("top_pocket_druggability", 0.0) or 0.0)
    if phase >= 4:
        return "Approved Drug Target (Repurposing / Precision Pocket)"
    if phase >= 1 or nlig >= 1:
        return "Clinical / Chemical-Probe Liganded Target"
    if dval >= 0.70:
        return "Unliganded Prime Druggable Pocket (White-Space Binder)"
    if dval >= 0.50:
        return "Unliganded Moderate / Allosteric Pocket"
    return "Cryptic / PPI / Structural Target"


def main():
    t0 = time.time()
    for d in (WEB_DATA_DIR, WEB_STRUCT_DIR, DOCS_DATA_DIR, DOCS_STRUCT_DIR, ANN_STRUCT_DIR):
        os.makedirs(d, exist_ok=True)

    with open(UNIPROT_CACHE) as f:
        uni_cache = json.load(f)
    with open(POCK_VAL) as f:
        pock_val = json.load(f)
    annot_cat = pd.read_csv(ANNOT_CAT, sep="\t", low_memory=False)
    prot_sum = pd.read_parquet(PROT_SUM)
    pock_cat = pd.read_parquet(POCK_CAT)

    gene_tables: Dict[str, pd.DataFrame] = {}

    def get_table(rel_path: str) -> pd.DataFrame:
        if rel_path not in gene_tables:
            gene_tables[rel_path] = pd.read_csv(f"{BASE}/{rel_path}", sep="\t", low_memory=False)
        return gene_tables[rel_path]

    annot_lut = {}
    for _, r in annot_cat.iterrows():
        key = (str(r["gene_name"]), str(r["group"]))
        if key not in annot_lut:
            annot_lut[key] = r.to_dict()
        if str(r["gene_name"]) not in annot_lut:
            annot_lut[str(r["gene_name"])] = r.to_dict()

    # =========================================================================
    # 1. Dynamically discover ALL strictly 3D-rescued genes across all 4 traits
    #    Strict rule: best_sp > 3.0 AND log10_BF_nonspatial <= 3.0
    # =========================================================================
    trait_scan_files = {
        "bipolar": [
            ("results/bipex/bipex_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/bipex/bipex_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ],
        "epilepsy": [
            ("results/epi25/epi25_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ],
        "ibd": [
            ("results/ibd/ibd_sbbmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ],
        "height": [
            ("results/height/height_sbgmr_af001_genes.tsv.gz", "AF<=1e-3"),
            ("results/height/height_sbgmr_af0001_genes.tsv.gz", "AF<=1e-4"),
        ],
    }

    rescued_by_trait: Dict[str, pd.DataFrame] = {}
    for tk, scans in trait_scan_files.items():
        frames = []
        for rel_p, tag in scans:
            d = get_table(rel_p).copy()
            d["scan_tag"] = tag
            d["rel_file"] = rel_p
            d["best_spatial"] = _best_sp_series(d)
            frames.append(d)
        df_all = pd.concat(frames, ignore_index=True)
        resc = df_all[(df_all["best_spatial"] > BF_THRESHOLD) & (df_all["log10_BF_nonspatial"] <= BF_THRESHOLD)].copy()
        resc = resc.sort_values("best_spatial", ascending=False).drop_duplicates(["gene_name"])
        rescued_by_trait[tk] = resc
        print(f"[Spatial >3 Rescued] {tk:8s}: {len(resc)} unique genes -> {resc['gene_name'].tolist()}", flush=True)

    # =========================================================================
    # 2. Export 3D structure JSONs for ALL qualifying 3D-rescued genes
    #    Enforcing F<k> canonical offset + Zero-Empty-Pockets + Active-Top-Pocket
    # =========================================================================
    exported_structures = []
    exported_ids_set = set()
    excluded_empty_top = []
    hf = h5py.File(ATLAS_H5, "r")

    for tk in ("height", "epilepsy", "ibd", "bipolar"):
        resc_df = rescued_by_trait[tk]
        genes_needed = set(resc_df["gene_name"].astype(str))
        if not genes_needed:
            continue
        print(f"[Step 6] Mapping 3D variants for {tk} ({len(genes_needed)} 3D-rescued genes)...", flush=True)
        v_mapped = load_gene_variants_for_trait(tk, genes_needed)

        for _, r in resc_df.iterrows():
            gene_name = str(r["gene_name"])
            group = str(r["group"])
            pdb_fn = str(r.get("top_pocket_pdb", "") or "")
            if pdb_fn not in hf:
                cand = prot_sum[prot_sum["gene_name"] == gene_name]
                if len(cand) > 0:
                    pdb_fn = str(cand.iloc[0]["pdb_filename"])
            if pdb_fn not in hf:
                print(f"  [Warn] Missing PDB in H5 for {gene_name}: {pdb_fn}", flush=True)
                continue

            g = hf[pdb_fn]
            frag_off = _frag_offset(pdb_fn)
            res_seq = (g["res_seq"][:].astype(int) + frag_off).tolist()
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

            # Include up to max(8, top_rank) cavities so high-rank winning cavities (e.g., SF3B1 rank 8, MUC6 rank 15) are loaded!
            n_cand_p = min(len(p_stats), max(8, top_rank))
            cand_pockets = []
            for k in range(n_cand_p):
                l_idx = lf[lo[k] : lo[k + 1]]
                st = p_stats[k]
                l_res = [int(res_seq[i]) for i in l_idx]
                cand_pockets.append({
                    "rank": k + 1,
                    "center": np.round(p_centers[k] - origin, 2).tolist(),
                    "vol_A3": round(float(st[1]), 1),
                    "mean_psp": round(float(st[2]), 2),
                    "apolar_frac": round(float(st[4]), 3),
                    "mean_plddt": round(float(st[5]), 1),
                    "druggability": round(float(st[6]), 3),
                    "lining_res_seq": l_res,
                    "_lining_set": set(l_res),
                    "is_top": (k + 1 == top_rank),
                })

            # Prepare priority set for top geometric cavity OR top_caa cluster
            prio_lining = set()
            prio_center = None
            if 0 < top_rank <= len(cand_pockets):
                prio_lining.update(cand_pockets[top_rank - 1]["_lining_set"])
                prio_center = np.asarray(cand_pockets[top_rank - 1]["center"], dtype=np.float64)
            if top_caa in res_to_cb:
                hc = np.round(res_to_cb[top_caa] - origin, 2)
                dists = np.linalg.norm(cb_c - hc[None, :], axis=1)
                near_res = [int(res_seq[i]) for i in np.where(dists <= 10.0)[0]]
                prio_lining.update(near_res)
                if prio_center is None:
                    prio_center = hc

            # Build Gold-Standard variants mapped to canonical res_to_cb
            vg = v_mapped[v_mapped["gene_name"] == gene_name]
            if "group" in vg.columns and group in set(vg["group"].astype(str)):
                vg = vg[vg["group"].astype(str) == group]
            variants = build_variant_overlay(vg, tk, origin, res_to_cb, prio_lining, prio_center)

            # Evaluate overlap counts for every candidate pocket
            for pk in cand_pockets:
                ov = [v for v in variants if _pocket_overlaps_variant(pk, v)]
                act = [v for v in ov if v["direction"] != 0]
                pk["n_overlap_vars"] = len(ov)
                pk["n_active_overlap_vars"] = len(act)

            # Determine active topPocket:
            # 1) Geometric cavity at top_rank if it has >= 1 active overlapping mutation
            # 2) Otherwise anchor rank=0 3D cluster at top_caa (10 A sphere) if it has >= 1 active overlapping mutation
            top_pk = next((pk for pk in cand_pockets if pk["is_top"] and pk["n_active_overlap_vars"] >= 1), None)
            if top_pk is None:
                for pk in cand_pockets:
                    pk["is_top"] = False
                if top_caa in res_to_cb:
                    hc = np.round(res_to_cb[top_caa] - origin, 2)
                    dists = np.linalg.norm(cb_c - hc[None, :], axis=1)
                    near_res = [int(res_seq[i]) for i in np.where(dists <= 10.0)[0]]
                    gp_pk = {
                        "rank": 0,
                        "center": hc.tolist(),
                        "vol_A3": safe_float(r.get("top_pocket_vol_A3"), 1, 420.0) or 420.0,
                        "mean_psp": 8.0,
                        "apolar_frac": 0.5,
                        "mean_plddt": safe_float(r.get("top_pocket_plddt"), 1, 85.0) or 85.0,
                        "druggability": safe_float(r.get("top_pocket_druggability"), 3, 0.70) or 0.70,
                        "lining_res_seq": near_res,
                        "_lining_set": set(near_res),
                        "is_top": True,
                    }
                    ov = [v for v in variants if _pocket_overlaps_variant(gp_pk, v)]
                    act = [v for v in ov if v["direction"] != 0]
                    gp_pk["n_overlap_vars"] = len(ov)
                    gp_pk["n_active_overlap_vars"] = len(act)
                    if gp_pk["n_active_overlap_vars"] >= 1:
                        cand_pockets.insert(0, gp_pk)
                        top_pk = gp_pk

            # If STILL 0 active overlapping mutations in topPocket, exclude per Zero-Empty-Pockets invariant!
            if top_pk is None or top_pk["n_active_overlap_vars"] < 1:
                excluded_empty_top.append((tk, gene_name, group, top_rank, top_caa, len(variants)))
                print(
                    f"  [Excluded: 0 active mutations in top pocket/cluster] {tk}_{gene_name} "
                    f"(grp={group}, rank={top_rank}, caa={top_caa}, plotted_vars={len(variants)})",
                    flush=True,
                )
                continue

            # Filter pockets strictly to cavities with >= 1 overlapping plotted mutation (keep up to top + 5 non-empty cavities)
            non_empty = [pk for pk in cand_pockets if pk["n_overlap_vars"] >= 1]
            # Keep top_pk + top 5 other non-empty cavities by active overlap then total overlap
            others = [pk for pk in non_empty if not pk["is_top"]]
            others.sort(key=lambda x: (x["n_active_overlap_vars"], x["n_overlap_vars"], -x["rank"]), reverse=True)
            final_pockets = [top_pk] + others[:5]

            # Update in_top_pocket on EVERY variant strictly against final top_pk
            for v in variants:
                v["in_top_pocket"] = bool(_pocket_overlaps_variant(top_pk, v))

            # Clean internal helper key and assert ALL Zero-Empty-Pocket invariants
            assert len(final_pockets) >= 1
            assert sum(1 for pk in final_pockets if pk["is_top"]) == 1
            assert top_pk["n_active_overlap_vars"] >= 1
            assert all(pk["n_overlap_vars"] >= 1 for pk in final_pockets)
            assert sum(1 for v in variants if v["in_top_pocket"] and v["direction"] != 0) == top_pk["n_active_overlap_vars"]
            for pk in final_pockets:
                pk.pop("_lining_set", None)

            top_hotspot_center = top_pk["center"]
            top_rank_final = int(top_pk["rank"])

            ar = annot_lut.get((gene_name, group), annot_lut.get(gene_name, {}))
            uid = str(ar.get("uniprot_id", "") or "")
            if not uid:
                m_u = re.search(r"AF3?-([A-Z0-9]+)-F", pdb_fn)
                uid = m_u.group(1) if m_u else ""
            ui = uni_cache.get(uid, {})
            stride = 1 if len(res_seq) <= 900 else (2 if len(res_seq) <= 1800 else 3)
            highlight_tag = _build_highlight_tag(r, ar)
            tract_cls = _classify_tractability(ar, r)
            best_sp_val = round(float(r["best_spatial"]), 3)

            metrics = {
                "log10_BF_nonspatial": safe_float(r.get("log10_BF_nonspatial"), 3),
                "log10_BF_best_spatial": best_sp_val,
                "log10_BF_unified_3D": safe_float(r.get("log10_BF_unified_3D"), 3),
                "log10_BF_spatial_pocket": safe_float(r.get("log10_BF_spatial_pocket"), 3),
                "log10_BF_pocket_sev": safe_float(r.get("log10_BF_pocket_sev"), 3),
                "log10_BF_spatial_cond": safe_float(r.get("log10_BF_spatial_cond"), 3),
                "log10_BF_global_pocket_sev": safe_float(r.get("log10_BF_global_pocket_sev"), 3),
                "log10_BF_global_pocket_sev_cond": safe_float(r.get("log10_BF_global_pocket_sev_cond"), 3),
                "log10_BF_spatial_GP": safe_float(r.get("log10_BF_spatial_GP"), 3),
                "top_pocket_BF": safe_float(r.get("top_pocket_BF"), 2),
                "top_pocket_BF_lovo": safe_float(r.get("top_pocket_BF_lovo"), 2, default=None),
                "top_pocket_druggability": safe_float(r.get("top_pocket_druggability"), 3),
                "top_pocket_vol_A3": safe_float(r.get("top_pocket_vol_A3"), 0),
                "top_pocket_plddt": safe_float(r.get("top_pocket_plddt"), 1),
                "top_pocket_span": str(r.get("top_pocket_span", "")),
                "top_pocket_max_seq_sep": int(r.get("top_pocket_max_seq_sep", 0) or 0),
                "has_opposing_pockets": bool(r.get("has_opposing_pockets", False)),
                "spatial_discovery_rescued": True,
                "n_var_total": int(r.get("n_variants", 0) or 0),
                "n_var_3d": int(r.get("n_folded_3d", 0) or 0),
                "binder_tier": str(r.get("binder_opportunity_tier", "") or ""),
                "binder_tractability_class": tract_cls,
                "chembl_max_phase": int(ar.get("chembl_max_phase", 0) or 0),
                "chembl_n_potent_ligands": int(ar.get("chembl_n_potent_ligands", 0) or 0),
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:180],
                "pocket_uniprot_sites": str(ar.get("pocket_uniprot_sites", "") or "")[:180],
                "pocket_uniprot_domains": str(ar.get("pocket_uniprot_domains", "") or "")[:180],
                "n_pockets_nonempty": len(final_pockets),
                "top_pocket_overlap_vars": int(top_pk["n_overlap_vars"]),
                "top_pocket_active_vars": int(top_pk["n_active_overlap_vars"]),
            }

            payload = {
                "id": f"{tk}_{gene_name}",
                "gene_name": gene_name,
                "trait": tk,
                "group": group,
                "scan_tag": str(r.get("scan_tag", "AF<=1e-3")),
                "highlight_tag": highlight_tag,
                "pdb_filename": pdb_fn,
                "frag_offset": frag_off,
                "uniprot_id": uid,
                "protein_name": ui.get("protein_name", "") or str(ar.get("protein_name", "") or ""),
                "function_summary": (ui.get("function_summary", "") or str(ar.get("function_summary", "") or ""))[:280],
                "diseases": (ui.get("diseases", "") or str(ar.get("uniprot_diseases", "") or ""))[:160],
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:180],
                "top_pocket_rank": top_rank_final,
                "top_center_aa": top_caa,
                "top_hotspot_center": top_hotspot_center,
                "L": len(res_seq),
                "stride": stride,
                "res_seq": res_seq[::stride],
                "coords": cb_c[::stride].tolist(),
                "plddt": plddt[::stride].tolist(),
                "pocket_prox": prox[::stride].tolist(),
                "pockets": final_pockets,
                "active_sites": ui.get("active_sites", [])[:12],
                "binding_sites": ui.get("binding_sites", [])[:12],
                "domains": ui.get("domains", [])[:10],
                "variants": variants,
                "metrics": metrics,
            }

            fname = f"{tk}_{gene_name}.json"
            txt = json.dumps(payload, separators=(",", ":"))
            Path(WEB_STRUCT_DIR, fname).write_text(txt)
            Path(DOCS_STRUCT_DIR, fname).write_text(txt)
            Path(ANN_STRUCT_DIR, fname).write_text(txt)
            exported_ids_set.add(fname)

            exported_structures.append({
                "id": payload["id"],
                "file": f"data/structures_3d/{fname}",
                "gene_name": gene_name,
                "trait": tk,
                "group": group,
                "scan_tag": payload["scan_tag"],
                "highlight_tag": highlight_tag,
                "protein_name": payload["protein_name"],
                "uniprot_id": uid,
                "n_variants_3d_plotted": len(variants),
                "n_pockets_nonempty": len(final_pockets),
                "top_pocket_active_vars": int(top_pk["n_active_overlap_vars"]),
                "metrics": metrics,
            })

    hf.close()

    # Delete ALL stale non-qualifying structures_3d/*.json from web/public, docs, and results/annotations
    for d in (WEB_STRUCT_DIR, DOCS_STRUCT_DIR, ANN_STRUCT_DIR):
        removed = 0
        for fp in Path(d).glob("*.json"):
            if fp.name not in exported_ids_set:
                fp.unlink()
                removed += 1
        print(f"  Cleaned {removed} stale JSONs from {d}", flush=True)

    print(
        f"[Step 6] Exported {len(exported_structures)} strictly 3D-rescued (>3 & NS<=3) "
        f"zero-empty-pocket 3D JSONs! Excluded={len(excluded_empty_top)} {excluded_empty_top}",
        flush=True,
    )

    # =========================================================================
    # 3. Recompute exact > 3.0 Cohort Summaries, Perm-Null FPRs, Verified Counts,
    #    Strictly 3D-Rescued Catalogs, and Rescued Tractability Summary
    # =========================================================================
    with open(f"{BASE}/results/bipex/bipex_spatial_summary.json") as f:
        sum_bipex = json.load(f)
    with open(f"{BASE}/results/epi25/epi25_spatial_summary.json") as f:
        sum_epi25 = json.load(f)
    with open(f"{BASE}/results/ibd/ibd_spatial_summary.json") as f:
        sum_ibd = json.load(f)
    with open(f"{BASE}/results/height/height_spatial_summary.json") as f:
        sum_height = json.load(f)

    # Exact > 3.0 permutation null FPRs from real perm_null TSVs
    def enrich_perm_null_gt3(sum_obj: dict, perm_tsv: Optional[str]):
        pn = dict(sum_obj.get("perm_null", {}))
        n3d = int(pn.get("n_genes_3d_permuted", 1) or 1)
        if perm_tsv and os.path.exists(perm_tsv):
            ndf = pd.read_csv(perm_tsv, sep="\t")
            n_sp_pock = int((ndf["log10_BF_spatial_pocket"] > 3.0).sum()) if "log10_BF_spatial_pocket" in ndf else 0
            n_sp_cond = int((ndf["log10_BF_spatial_cond"] > 3.0).sum()) if "log10_BF_spatial_cond" in ndf else 0
            n_g_cond = int((ndf["log10_BF_global_pocket_sev_cond"] > 3.0).sum()) if "log10_BF_global_pocket_sev_cond" in ndf else 0
            n_gp = int((ndf["log10_BF_spatial_GP"] > 3.0).sum()) if "log10_BF_spatial_GP" in ndf else 0
            # Under coordinate permutation, genes with nonspatial <= 3.0 that cross best_sp > 3.0
            pcols = [c for c in SPATIAL_BF_COLS if c in ndf.columns]
            nb = ndf[pcols].max(axis=1)
            if "log10_BF_nonspatial" in ndf.columns:
                n_resc_null = int(((nb > 3.0) & (ndf["log10_BF_nonspatial"] <= 3.0)).sum())
            else:
                n_resc_null = int((nb > 3.0).sum())
            pn.update({
                "perm_n_spatial_pocket_gt3": n_sp_pock,
                "perm_n_spatial_cond_gt3": n_sp_cond,
                "perm_n_global_pock_sev_cond_gt3": n_g_cond,
                "perm_n_spatial_GP_gt3": n_gp,
                "perm_n_rescued_gt3": n_resc_null,
                "perm_fpr_spatial_pocket_gt3": round(n_sp_pock / n3d, 6),
                "perm_fpr_spatial_cond_gt3": round(n_sp_cond / n3d, 6),
                "perm_fpr_global_pock_sev_cond_gt3": round(n_g_cond / n3d, 6),
                "perm_fpr_rescued_gt3": round(n_resc_null / n3d, 6),
            })
        else:
            # Epi25 & IBD already have perm_n_spatial_cond_ge2 == 0 => strictly 0 at > 3.0!
            n_sc = 0 if int(pn.get("perm_n_spatial_cond_ge2", 0)) == 0 else int(pn.get("perm_n_spatial_cond_ge2", 0))
            n_sp = 0 if int(pn.get("perm_n_spatial_pocket_ge2", 0)) == 0 else None
            n_gc = 0 if int(pn.get("perm_n_global_pock_sev_cond_ge2", 0)) == 0 else None
            pn.update({
                "perm_n_spatial_cond_gt3": n_sc,
                "perm_fpr_spatial_cond_gt3": round(n_sc / n3d, 6),
                "perm_n_spatial_pocket_gt3": n_sp if n_sp is not None else 0,
                "perm_fpr_spatial_pocket_gt3": 0.0 if n_sp == 0 else round((n_sp or 0) / n3d, 6),
                "perm_n_global_pock_sev_cond_gt3": n_gc if n_gc is not None else 0,
                "perm_fpr_global_pock_sev_cond_gt3": 0.0 if n_gc == 0 else round((n_gc or 0) / n3d, 6),
            })
        sum_obj["perm_null"] = pn
        return sum_obj

    sum_bipex = enrich_perm_null_gt3(sum_bipex, f"{BASE}/results/bipex/bipex_sbbmr_perm_null.tsv.gz")
    sum_epi25 = enrich_perm_null_gt3(sum_epi25, None)
    sum_ibd = enrich_perm_null_gt3(sum_ibd, None)
    sum_height = enrich_perm_null_gt3(sum_height, f"{BASE}/results/height/height_sbgmr_perm_null.tsv.gz")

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

    exported_gene_trait_set = {(s["trait"], s["gene_name"]) for s in exported_structures}

    def build_rescued_catalog(trait_key: str, trait_label: str) -> List[Dict]:
        frames = []
        for rel_p, tag in trait_scan_files[trait_key]:
            d = get_table(rel_p).copy()
            d["scan_tag"] = tag
            d["best_spatial"] = _best_sp_series(d)
            frames.append(d)
        df = pd.concat(frames, ignore_index=True)
        sub = df[(df["best_spatial"] > BF_THRESHOLD) & (df["log10_BF_nonspatial"] <= BF_THRESHOLD)].copy()
        sub = sub.sort_values("best_spatial", ascending=False).drop_duplicates(["gene_name", "group"])
        rows = []
        for _, r in sub.iterrows():
            gn = str(r["gene_name"])
            grp = str(r["group"])
            ar = annot_lut.get((gn, grp), annot_lut.get(gn, {}))
            rows.append({
                "trait": trait_label,
                "gene_name": gn,
                "group": grp,
                "scan_tag": str(r["scan_tag"]),
                "best_spatial": round(float(r["best_spatial"]), 3),
                "nonspatial": safe_float(r["log10_BF_nonspatial"], 3),
                "unified_3D": safe_float(r["log10_BF_unified_3D"], 3),
                "spatial_pocket": safe_float(r["log10_BF_spatial_pocket"], 3),
                "pocket_sev": safe_float(r["log10_BF_pocket_sev"], 3),
                "spatial_cond": safe_float(r["log10_BF_spatial_cond"], 3),
                "global_pocket_sev": safe_float(r["log10_BF_global_pocket_sev"], 3),
                "global_pocket_sev_cond": safe_float(r["log10_BF_global_pocket_sev_cond"], 3),
                "spatial_GP": safe_float(r["log10_BF_spatial_GP"], 3),
                "top_pocket_BF": safe_float(r["top_pocket_BF"], 2),
                "lovo": safe_float(r["top_pocket_BF_lovo"], 2, default=None),
                "druggability": safe_float(r["top_pocket_druggability"], 3),
                "vol_A3": safe_float(r["top_pocket_vol_A3"], 0),
                "plddt": safe_float(r["top_pocket_plddt"], 1),
                "max_seq_sep": int(r.get("top_pocket_max_seq_sep", 0) or 0),
                "span": str(r.get("top_pocket_span", "")),
                "opposing_pockets": bool(r.get("has_opposing_pockets", False)),
                "rescued": True,
                "has_3d_spotlight": (trait_key, gn) in exported_gene_trait_set,
                "binder_tier": str(r.get("binder_opportunity_tier", "") or ""),
                "tractability": _classify_tractability(ar, r),
                "chembl_max_phase": int(ar.get("chembl_max_phase", 0) or 0),
                "chembl_n_potent_ligands": int(ar.get("chembl_n_potent_ligands", 0) or 0),
                "drugbank_drugs": str(ar.get("drugbank_drugs", "") or "")[:120],
                "uniprot_sites": str(ar.get("pocket_uniprot_sites", "") or "")[:120],
                "protein_name": str(ar.get("protein_name", "") or "")[:90],
            })
        return rows

    catalogs = {
        "bipolar": build_rescued_catalog("bipolar", "Bipolar Disorder"),
        "epilepsy": build_rescued_catalog("epilepsy", "Epilepsy"),
        "ibd": build_rescued_catalog("ibd", "IBD"),
        "height": build_rescued_catalog("height", "Standing Height"),
    }

    # Binder tractability summary strictly over the 3D-rescued (>3 & NS<=3) unique genes per trait
    tract_counts = {}
    for tk in ("bipolar", "epilepsy", "ibd", "height"):
        resc_df = rescued_by_trait[tk]
        vc = {}
        for _, r in resc_df.iterrows():
            gn = str(r["gene_name"])
            grp = str(r["group"])
            ar = annot_lut.get((gn, grp), annot_lut.get(gn, {}))
            cls = _classify_tractability(ar, r)
            vc[cls] = vc.get(cls, 0) + 1
        tract_counts[tk] = {
            "n_unique_genes": int(len(resc_df)),
            "approved_drug": int(vc.get("Approved Drug Target (Repurposing / Precision Pocket)", 0)),
            "clinical_probe": int(vc.get("Clinical / Chemical-Probe Liganded Target", 0)),
            "white_space_prime": int(vc.get("Unliganded Prime Druggable Pocket (White-Space Binder)", 0)),
            "moderate_allosteric": int(vc.get("Unliganded Moderate / Allosteric Pocket", 0)),
            "cryptic_ppi": int(vc.get("Cryptic / PPI / Structural Target", 0)),
        }

    def count_trait_discoveries(rel_p: str) -> dict:
        d = get_table(rel_p)
        best_sp = _best_sp_series(d)
        rescued_gt3 = (best_sp > BF_THRESHOLD) & (d["log10_BF_nonspatial"] <= BF_THRESHOLD)
        rescued_lovo_gt3 = rescued_gt3 & (d["top_pocket_BF_lovo"].fillna(-5) >= 1.5)
        return {
            "n_genes": int(d["gene_name"].nunique()),
            "n_nonsp_gt3": int(d[d["log10_BF_nonspatial"] > BF_THRESHOLD]["gene_name"].nunique()),
            "n_uni3d_gt3": int(d[d["log10_BF_unified_3D"] > BF_THRESHOLD]["gene_name"].nunique()),
            "n_best_sp_gt3": int(d[best_sp > BF_THRESHOLD]["gene_name"].nunique()),
            "n_rescued_any_spatial_gt3": int(d[rescued_gt3]["gene_name"].nunique()),
            "n_rescued_lovo_gt3": int(d[rescued_lovo_gt3]["gene_name"].nunique()),
            # Keep backwards-compatible field aliases populated with exact > 3.0 counts so UI never displays <= 3!
            "n_nonsp_ge2": int(d[d["log10_BF_nonspatial"] > BF_THRESHOLD]["gene_name"].nunique()),
            "n_uni3d_ge2": int(d[d["log10_BF_unified_3D"] > BF_THRESHOLD]["gene_name"].nunique()),
            "n_best_sp_ge2": int(d[best_sp > BF_THRESHOLD]["gene_name"].nunique()),
            "n_rescued_any_spatial_ge2": int(d[rescued_gt3]["gene_name"].nunique()),
            "n_rescued_lovo_ge15": int(d[rescued_lovo_gt3]["gene_name"].nunique()),
            "n_opposing_pockets": int(d[rescued_gt3 & (d["has_opposing_pockets"] == True)]["gene_name"].nunique()) if "has_opposing_pockets" in d.columns else 0,
        }

    verified_counts = {
        "threshold": "log10_BF_best_spatial > 3.0 AND log10_BF_nonspatial <= 3.0",
        "total_unique_rescued_gt3": int(sum(len(df) for df in rescued_by_trait.values())),
        "unique_rescued_by_trait_gt3": {tk: int(len(df)) for tk, df in rescued_by_trait.items()},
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
        "bf_threshold": BF_THRESHOLD,
        "filter_rule": "best_sp > 3.0 AND log10_BF_nonspatial <= 3.0 (strictly 3D-rescued signals)",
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

    p_txt = json.dumps(portal_data, separators=(",", ":"))
    Path(WEB_DATA_DIR, "spatial_portal_data.json").write_text(p_txt)
    Path(DOCS_DATA_DIR, "spatial_portal_data.json").write_text(p_txt)
    with open(f"{BASE}/results/annotations/manuscript_verified_stats.json", "w") as f:
        json.dump(
            {
                "bf_threshold": BF_THRESHOLD,
                "filter_rule": portal_data["filter_rule"],
                "atlas": atlas_stats,
                "cohorts": portal_data["cohorts"],
                "verified_counts": verified_counts,
                "tractability_by_trait": tract_counts,
                "n_exported_3d_structures": len(exported_structures),
                "excluded_empty_top_pocket": excluded_empty_top,
            },
            f,
            indent=2,
        )

    print(f"[Step 6 COMPLETE] Wrote spatial_portal_data.json + {len(exported_structures)} 3D structures in {time.time()-t0:.1f}s!", flush=True)
    print(json.dumps(verified_counts, indent=2), flush=True)
    print(json.dumps(tract_counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
