#!/usr/bin/env python3
"""
Step 5: Deep Structural, UniProt Functional/Active-Site, and ChEMBL/PDB Ligandability
Annotation for Top 3D Spatial Meta-Regression Discoveries Across All 4 Traits:
  1. Bipolar Disorder (BipEx v2)
  2. Epilepsy (Epi25: EPI, DEE, GGE, NAFE)
  3. Inflammatory Bowel Disease (IBD, CD, UC)
  4. Standing Height (Locke 2026 — Bayesian Gaussian sBGMR)

Also runs an independent proteome-wide validation of the AlphaFold v6 13-axis geometric
pocket detector against curated UniProt Binding Site & Active Site annotations (250 proteins)
and exports compact 3D structural JSONs for interactive WebGL/Canvas3D pocket exploration.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import requests

BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
ATLAS_H5 = f"{BASE}/data/afv6_human_3d_pocket_atlas.h5"
PROT_SUM = f"{BASE}/data/afv6_protein_summary.parquet"
POCK_CAT = f"{BASE}/data/afv6_pockets_catalog.parquet"
GUIDE_SEQ = "/Users/bonanza/.gemini/antigravity/scratch/ibd-3dnt/sir-reference-data/protein_sequence_guide.tsv"
OUT_DIR = f"{BASE}/results/annotations"
WEB_STRUCT_DIR = f"{OUT_DIR}/structures_3d"


def fetch_uniprot_features(uniprot_id: str) -> Dict[str, object]:
    """Query UniProt REST API for curated binding/active sites, domains, diseases, and ChEMBL/DrugBank/PDB links."""
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=15)
            if r.status_code != 200:
                time.sleep(0.4)
                continue
            d = r.json()
            feats = d.get("features", [])
            binding_sites = []
            active_sites = []
            domains = []
            tm_regions = []
            for ft in feats:
                t = ft.get("type", "")
                loc = ft.get("location", {})
                st = loc.get("start", {}).get("value")
                en = loc.get("end", {}).get("value")
                if st is None or en is None:
                    continue
                desc = ft.get("description", "")
                lig = ft.get("ligand", {}).get("name", "") if isinstance(ft.get("ligand"), dict) else ""
                lbl = f"{desc} ({lig})" if lig and lig not in desc else (desc or lig)
                if t == "Binding site":
                    binding_sites.append({"start": int(st), "end": int(en), "label": lbl})
                elif t == "Active site":
                    active_sites.append({"start": int(st), "end": int(en), "label": lbl})
                elif t in ("Domain", "Region", "Repeat", "Zinc finger", "Motif"):
                    domains.append({"type": t, "start": int(st), "end": int(en), "label": lbl})
                elif t in ("Transmembrane", "Intramembrane", "Topological domain"):
                    tm_regions.append({"type": t, "start": int(st), "end": int(en), "label": lbl})

            xrefs = d.get("uniProtKBCrossReferences", [])
            chembl_ids = [x["id"] for x in xrefs if x.get("database") == "ChEMBL"]
            drugbank_ids = [
                f"{x['id']}:{next((p['value'] for p in x.get('properties', []) if p.get('key') == 'GenericName'), '')}"
                for x in xrefs if x.get("database") == "DrugBank"
            ]
            pdb_ids = [x["id"] for x in xrefs if x.get("database") == "PDB"]

            func_text = ""
            diseases = []
            for cm in d.get("comments", []):
                ct = cm.get("commentType", "")
                if ct == "FUNCTION" and not func_text:
                    txts = cm.get("texts", [])
                    if txts:
                        func_text = txts[0].get("value", "")[:350]
                elif ct == "DISEASE":
                    dis = cm.get("disease", {})
                    if dis.get("diseaseId"):
                        diseases.append(dis["diseaseId"])

            prot_name = (
                d.get("proteinDescription", {})
                .get("recommendedName", {})
                .get("fullName", {})
                .get("value", "")
            )
            return {
                "uniprot_id": uniprot_id,
                "protein_name": prot_name,
                "function_summary": func_text,
                "diseases": "; ".join(diseases[:4]),
                "n_pdb_structures": len(pdb_ids),
                "sample_pdbs": ",".join(pdb_ids[:5]),
                "chembl_ids": ",".join(chembl_ids[:3]),
                "n_drugbank": len(drugbank_ids),
                "drugbank_drugs": "; ".join(drugbank_ids[:6]),
                "binding_sites": binding_sites,
                "active_sites": active_sites,
                "domains": domains,
                "tm_regions": tm_regions,
            }
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return {"uniprot_id": uniprot_id, "error": True}


def fetch_chembl_tractability(chembl_target_id: str) -> Dict[str, object]:
    """Check ChEMBL clinical drug mechanisms and potent bioactivity count for a target."""
    if not chembl_target_id:
        return {"chembl_n_drugs": 0, "chembl_max_phase": 0, "chembl_drug_names": "", "chembl_n_potent_ligands": 0}
    tid = chembl_target_id.split(",")[0].strip()
    out = {"chembl_n_drugs": 0, "chembl_max_phase": 0, "chembl_drug_names": "", "chembl_n_potent_ligands": 0}
    try:
        r = requests.get(
            f"https://www.ebi.ac.uk/chembl/api/data/mechanism.json?target_chembl_id={tid}&limit=25",
            timeout=12,
        )
        if r.status_code == 200:
            mechs = r.json().get("mechanisms", [])
            mols = list({m.get("molecule_chembl_id", ""): m.get("mechanism_of_action", "") for m in mechs}.items())
            out["chembl_n_drugs"] = len(mols)
            if mechs:
                out["chembl_max_phase"] = max(int(m.get("max_phase") or 0) for m in mechs)
                out["chembl_drug_names"] = "; ".join(
                    sorted({f"{m.get('action_type','')}: {m.get('mechanism_of_action','')}" for m in mechs})[:4]
                )
        r2 = requests.get(
            f"https://www.ebi.ac.uk/chembl/api/data/activity.json?target_chembl_id={tid}&pchembl_value__gte=6&limit=1",
            timeout=12,
        )
        if r2.status_code == 200:
            out["chembl_n_potent_ligands"] = int(r2.json().get("page_meta", {}).get("total_count", 0))
    except Exception:
        pass
    return out


def validate_pocket_detector_benchmark(n_sample: int = 200) -> Dict[str, object]:
    """
    Independent proteome-wide validation of our 13-axis LIGSITE AlphaFold v6 pocket detector
    against curated UniProt Active Site and Binding Site residues across ~200 enzyme/receptor proteins.
    """
    t0 = time.time()
    # Query UniProt for reviewed human proteins with curated active/binding sites
    q_url = (
        "https://rest.uniprot.org/uniprotkb/search?"
        "query=(organism_id:9606)+AND+(reviewed:true)+AND+(ft_act_site:*+OR+ft_binding:*)"
        "&fields=accession,gene_primary,ft_act_site,ft_binding&format=json&size=250"
    )
    r = requests.get(q_url, timeout=30)
    entries = r.json().get("results", []) if r.status_code == 200 else []
    prot_df = pd.read_parquet(PROT_SUM)
    uni_to_pdb = (
        prot_df[prot_df["pdb_filename"].str.contains("-F1-")]
        .drop_duplicates("uniprot_id")
        .set_index("uniprot_id")["pdb_filename"]
        .to_dict()
    )

    n_prots = 0
    n_sites_total = 0
    n_sites_exact_lining = 0
    n_sites_within_6A = 0
    n_sites_top3_pock = 0
    site_prox_vals = []
    bg_prox_vals = []
    site_psp_vals = []
    bg_psp_vals = []

    with h5py.File(ATLAS_H5, "r") as hf:
        for ent in entries:
            acc = ent.get("primaryAccession", "")
            pdb_fn = uni_to_pdb.get(acc)
            if not pdb_fn or pdb_fn not in hf:
                continue
            grp = hf[pdb_fn]
            if "pocket_stats" not in grp:
                continue
            res_seq = grp["res_seq"][:]
            cb = grp["cb_xyz"][:].astype(np.float64)
            feats = grp["res_feats_u8"][:]
            plddt = feats[:, 0].astype(np.float32) / 2.5
            prox = feats[:, 4].astype(np.float32) / 255.0
            psp = feats[:, 5].astype(np.float32)
            pid = grp["res_pid"][:]
            lf = grp["lining_flat"][:]
            lo = grp["lining_offsets"][:]

            site_pos = set()
            for ft in ent.get("features", []):
                if ft.get("type") in ("Active site", "Binding site"):
                    st = ft.get("location", {}).get("start", {}).get("value")
                    en = ft.get("location", {}).get("end", {}).get("value")
                    if st is not None and en is not None and (int(en) - int(st) <= 12):
                        for p in range(int(st), int(en) + 1):
                            site_pos.add(p)
            if not site_pos:
                continue

            # Evaluate folded residues (pLDDT >= 70)
            res_map = {int(rs): idx for idx, rs in enumerate(res_seq)}
            valid_sites = [res_map[p] for p in site_pos if p in res_map and plddt[res_map[p]] >= 70.0]
            if not valid_sites:
                continue
            n_prots += 1

            # Lining coords of all pockets and top-3 pockets
            all_l_idx = np.unique(lf)
            top3_end = lo[min(3, len(lo) - 1)]
            top3_l_idx = np.unique(lf[:top3_end]) if top3_end > 0 else np.empty(0, dtype=np.int16)

            folded_mask = plddt >= 70.0
            site_mask = np.zeros(len(res_seq), dtype=bool)
            site_mask[valid_sites] = True
            bg_mask = folded_mask & (~site_mask)

            site_prox_vals.extend(prox[site_mask].tolist())
            bg_prox_vals.extend(prox[bg_mask].tolist())
            site_psp_vals.extend(psp[site_mask].tolist())
            bg_psp_vals.extend(psp[bg_mask].tolist())

            # Protein-level recall: does ANY curated site residue hit a detected pocket?
            for si in valid_sites:
                n_sites_total += 1
                if pid[si] >= 0:
                    n_sites_exact_lining += 1
                if len(all_l_idx) > 0:
                    dmin = float(np.min(np.linalg.norm(cb[all_l_idx] - cb[si], axis=1)))
                    if dmin <= 6.0:
                        n_sites_within_6A += 1
                if len(top3_l_idx) > 0:
                    dmin3 = float(np.min(np.linalg.norm(cb[top3_l_idx] - cb[si], axis=1)))
                    if dmin3 <= 6.0:
                        n_sites_top3_pock += 1
            if n_prots >= n_sample:
                break

    # Compute exact residue-level AUROC of pocket_prox for identifying curated active/binding sites
    from sklearn.metrics import roc_auc_score
    y_true = np.concatenate([np.ones(len(site_prox_vals)), np.zeros(len(bg_prox_vals))])
    y_score = np.concatenate([site_prox_vals, bg_prox_vals])
    auroc_prox = float(roc_auc_score(y_true, y_score)) if len(site_prox_vals) > 10 else float("nan")
    fold_enrich = float(np.mean(np.array(site_prox_vals) >= 0.55) / max(1e-6, np.mean(np.array(bg_prox_vals) >= 0.55)))

    res = {
        "n_uniprot_benchmark_proteins": n_prots,
        "n_curated_site_residues": n_sites_total,
        "recall_exact_pocket_lining": round(n_sites_exact_lining / max(1, n_sites_total), 4),
        "recall_within_6A_of_pocket": round(n_sites_within_6A / max(1, n_sites_total), 4),
        "recall_within_6A_of_top3_pockets": round(n_sites_top3_pock / max(1, n_sites_total), 4),
        "mean_pocket_prox_active_sites": round(float(np.mean(site_prox_vals)), 4),
        "mean_pocket_prox_background": round(float(np.mean(bg_prox_vals)), 4),
        "fold_enrichment_druggable_pocket": round(fold_enrich, 2),
        "residue_auroc_pocket_prox": round(auroc_prox, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[Pocket Validation Benchmark] {json.dumps(res, indent=2)}", flush=True)
    return res


def export_3d_structure_json(
    gene_name: str,
    trait: str,
    pdb_fn: str,
    top_pocket_rank: int,
    top_center_aa: int,
    variant_rows: List[Dict[str, object]],
    uniprot_info: Dict[str, object],
    out_path: str,
):
    """Export compact 3D C-beta trace + top pocket lining + variant overlays for web/figures."""
    with h5py.File(ATLAS_H5, "r") as hf:
        if pdb_fn not in hf:
            return
        g = hf[pdb_fn]
        res_seq = g["res_seq"][:].tolist()
        cb = np.round(g["cb_xyz"][:], 2)
        feats = g["res_feats_u8"][:]
        plddt = np.round(feats[:, 0].astype(np.float32) / 2.5, 1).tolist()
        prox = np.round(feats[:, 4].astype(np.float32) / 255.0, 3).tolist()
        p_stats = g["pocket_stats"][:] if "pocket_stats" in g else np.zeros((0, 7))
        p_centers = g["pocket_centers"][:] if "pocket_centers" in g else np.zeros((0, 3))
        lf = g["lining_flat"][:] if "lining_flat" in g else np.empty(0, dtype=np.int16)
        lo = g["lining_offsets"][:] if "lining_offsets" in g else np.zeros(1, dtype=np.int32)

        # Center coordinates around folded median for smooth 3D orbital camera
        pld_arr = np.asarray(plddt)
        fmask = pld_arr >= 50.0
        origin = np.mean(cb[fmask], axis=0) if np.any(fmask) else np.mean(cb, axis=0)
        cb_c = np.round(cb - origin[None, :], 2)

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
                "druggability": round(float(st[6]), 4),
                "lining_res_seq": [int(res_seq[i]) for i in l_idx],
                "is_top": (k + 1 == top_pocket_rank),
            })

        # Downsample very long chains slightly ONLY for backbone polyline (>1500 aa -> stride 2)
        stride = 2 if len(res_seq) > 1500 else 1
        payload = {
            "gene_name": gene_name,
            "trait": trait,
            "pdb_filename": pdb_fn,
            "uniprot_id": uniprot_info.get("uniprot_id", ""),
            "protein_name": uniprot_info.get("protein_name", ""),
            "function_summary": uniprot_info.get("function_summary", ""),
            "diseases": uniprot_info.get("diseases", ""),
            "drugbank_drugs": uniprot_info.get("drugbank_drugs", ""),
            "top_pocket_rank": int(top_pocket_rank),
            "top_center_aa": int(top_center_aa),
            "L": len(res_seq),
            "stride": stride,
            "res_seq": res_seq[::stride],
            "coords": cb_c[::stride].tolist(),
            "plddt": plddt[::stride],
            "pocket_prox": prox[::stride],
            "pockets": pockets,
            "active_sites": uniprot_info.get("active_sites", []),
            "binding_sites": uniprot_info.get("binding_sites", []),
            "domains": uniprot_info.get("domains", [])[:12],
            "variants": variant_rows,
        }
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(WEB_STRUCT_DIR, exist_ok=True)
    t0 = time.time()

    # 1. Independent UniProt Active/Binding Site Validation Benchmark
    bench = validate_pocket_detector_benchmark(n_sample=200)
    with open(f"{OUT_DIR}/pocket_detector_uniprot_validation.json", "w") as f:
        json.dump(bench, f, indent=2)

    # 2. Load top spatial discoveries across all 4 traits
    seq_guide = pd.read_csv(GUIDE_SEQ, sep="\t")[["gene_name", "uniprot_id", "ensg"]].drop_duplicates("gene_name")
    gene_to_uni = dict(zip(seq_guide["gene_name"], seq_guide["uniprot_id"]))

    cohorts = [
        ("Bipolar_Disorder", "BipEx_v2_AF001", f"{BASE}/results/bipex/bipex_sbbmr_af001_genes.tsv.gz"),
        ("Bipolar_Disorder", "BipEx_v2_AF0001", f"{BASE}/results/bipex/bipex_sbbmr_af0001_genes.tsv.gz"),
        ("Epilepsy", "Epi25_AF0001", f"{BASE}/results/epi25/epi25_sbbmr_af0001_genes.tsv.gz"),
        ("Epilepsy", "Epi25_AF001", f"{BASE}/results/epi25/epi25_sbbmr_af001_genes.tsv.gz"),
        ("IBD", "IBD_AF001", f"{BASE}/results/ibd/ibd_sbbmr_af001_genes.tsv.gz"),
        ("IBD", "IBD_AF0001", f"{BASE}/results/ibd/ibd_sbbmr_af0001_genes.tsv.gz"),
        ("Standing_Height", "Height_AF001", f"{BASE}/results/height/height_sbgmr_af001_genes.tsv.gz"),
        ("Standing_Height", "Height_AF0001", f"{BASE}/results/height/height_sbgmr_af0001_genes.tsv.gz"),
    ]

    spotlight_rows = []
    for trait, scan_tag, path in cohorts:
        if not os.path.exists(path):
            print(f"[Warn] Missing {path}, skipping", flush=True)
            continue
        df = pd.read_csv(path, sep="\t", low_memory=False)
        # Select top discoveries: rescued missed opportunities, high spatial pocket/cond/GP/global_pocket_sev, or top unified
        is_sig_spatial = (
            (df["log10_BF_spatial_pocket"] >= 1.5)
            | (df["log10_BF_spatial_cond"] >= 1.5)
            | (df["log10_BF_pocket_sev"] >= 1.5)
            | (df["log10_BF_global_pocket_sev"] >= 2.0)
            | (df["log10_BF_global_pocket_sev_cond"] >= 1.8)
            | (df["log10_BF_spatial_GP"] >= 2.0)
            | (df["spatial_discovery_rescued"] == True)
        )
        sub = df[is_sig_spatial].copy()
        # Keep top 45 per scan (prioritizing rescued & strongest spatial gain)
        sub["rank_metric"] = (
            np.maximum.reduce([
                sub["log10_BF_spatial_pocket"].fillna(0),
                sub["log10_BF_spatial_cond"].fillna(0),
                sub["log10_BF_global_pocket_sev_cond"].fillna(0),
                sub["log10_BF_pocket_sev"].fillna(0),
                0.7 * sub["log10_BF_global_pocket_sev"].fillna(0),
                0.7 * sub["log10_BF_spatial_GP"].fillna(0),
            ])
        )
        sub = sub.sort_values("rank_metric", ascending=False).head(45)
        sub["trait"] = trait
        sub["scan_tag"] = scan_tag
        spotlight_rows.append(sub)

    if not spotlight_rows:
        print("[Error] No cohort result files found!")
        return

    all_spot = pd.concat(spotlight_rows, ignore_index=True)
    all_spot["uniprot_id"] = all_spot["gene_name"].map(gene_to_uni).fillna("")
    # Also extract uniprot from top_pocket_pdb if gene_name mismatch
    missing_u = all_spot["uniprot_id"] == ""
    all_spot.loc[missing_u, "uniprot_id"] = (
        all_spot.loc[missing_u, "top_pocket_pdb"].fillna("").astype(str).str.extract(r"AF3?-([A-Z0-9]+)-F")[0].fillna("")
    )

    uniq_unis = sorted(set(all_spot["uniprot_id"]) - {""})
    print(f"[Step 5] Querying UniProt + ChEMBL for {len(uniq_unis):,} unique spotlight proteins...", flush=True)

    uni_cache: Dict[str, Dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(fetch_uniprot_features, uniq_unis):
            uni_cache[res["uniprot_id"]] = res

    # Query ChEMBL for targets with ChEMBL IDs (top 140 unique)
    chembl_tasks = [(u, uni_cache[u].get("chembl_ids", "")) for u in uniq_unis if uni_cache.get(u, {}).get("chembl_ids")]
    chembl_cache: Dict[str, Dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(fetch_chembl_tractability, cid): u for u, cid in chembl_tasks}
        for fut in concurrent.futures.as_completed(futs):
            u = futs[fut]
            chembl_cache[u] = fut.result()

    # Overlap top pocket span/center with curated UniProt Binding/Active sites & Domains
    annot_cols = []
    for _, row in all_spot.iterrows():
        u = row["uniprot_id"]
        ui = uni_cache.get(u, {})
        ci = chembl_cache.get(u, {"chembl_n_drugs": 0, "chembl_max_phase": 0, "chembl_drug_names": "", "chembl_n_potent_ligands": 0})
        caa = int(row["top_pocket_center_aa"]) if pd.notna(row["top_pocket_center_aa"]) else -1
        span = str(row.get("top_pocket_span", ""))
        sp_lo, sp_hi = caa - 20, caa + 20
        if "-" in span:
            try:
                p1, p2 = span.split("-")
                sp_lo, sp_hi = int(p1), int(p2)
            except Exception:
                pass

        ov_sites = []
        for s in ui.get("active_sites", []) + ui.get("binding_sites", []):
            if (s["start"] <= sp_hi + 8) and (s["end"] >= sp_lo - 8):
                ov_sites.append(f"{s['label']}@{s['start']}-{s['end']}")
        ov_doms = []
        for dm in ui.get("domains", []) + ui.get("tm_regions", []):
            if (dm["start"] <= caa <= dm["end"]) or ((dm["start"] <= sp_hi) and (dm["end"] >= sp_lo)):
                ov_doms.append(f"{dm['type']}:{dm['label']}({dm['start']}-{dm['end']})")

        n_drugs = int(ci.get("chembl_n_drugs", 0))
        max_ph = int(ci.get("chembl_max_phase", 0))
        n_ligs = int(ci.get("chembl_n_potent_ligands", 0))
        drug_val = float(row.get("top_pocket_druggability", 0.0) or 0.0)
        plddt_val = float(row.get("top_pocket_plddt", 0.0) or 0.0)

        if max_ph >= 4:
            tract_class = "Approved Drug Target (Repurposing / Precision Pocket)"
        elif max_ph >= 1 or n_ligs >= 5:
            tract_class = "Clinical / Chemical-Probe Liganded Target"
        elif drug_val >= 0.70 and plddt_val >= 75.0:
            tract_class = "Unliganded Prime Druggable Pocket (White-Space Binder)"
        elif drug_val >= 0.50:
            tract_class = "Unliganded Moderate / Allosteric Pocket"
        else:
            tract_class = "Cryptic / PPI / Structural Target"

        annot_cols.append({
            "protein_name": ui.get("protein_name", ""),
            "function_summary": ui.get("function_summary", ""),
            "uniprot_diseases": ui.get("diseases", ""),
            "n_pdb_structures": ui.get("n_pdb_structures", 0),
            "chembl_id": ui.get("chembl_ids", ""),
            "chembl_max_phase": max_ph,
            "chembl_n_drugs": n_drugs,
            "chembl_n_potent_ligands": n_ligs,
            "chembl_drug_moa": ci.get("chembl_drug_names", ""),
            "drugbank_drugs": ui.get("drugbank_drugs", ""),
            "pocket_uniprot_sites": "; ".join(ov_sites[:5]),
            "pocket_uniprot_domains": "; ".join(ov_doms[:4]),
            "binder_tractability_class": tract_class,
        })

    annot_df = pd.concat([all_spot.reset_index(drop=True), pd.DataFrame(annot_cols)], axis=1)
    annot_df.to_csv(f"{OUT_DIR}/all_traits_spatial_pocket_binder_catalog.tsv", sep="\t", index=False)
    with open(f"{OUT_DIR}/uniprot_feature_cache.json", "w") as f:
        json.dump(uni_cache, f)

    print(
        f"[Step 5 COMPLETE] Annotated {len(annot_df):,} spotlight trait-gene pockets "
        f"({annot_df['gene_name'].nunique():,} unique genes) in {time.time()-t0:.1f}s!",
        flush=True,
    )
    print("\n=== BINDER TRACTABILITY BREAKDOWN BY TRAIT ===")
    print(pd.crosstab(annot_df["trait"], annot_df["binder_tractability_class"]).to_string())


if __name__ == "__main__":
    main()
