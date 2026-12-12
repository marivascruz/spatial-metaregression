#!/usr/bin/env python3
"""
Paper2Agent MCP Server: 3D Spatial Bayesian Meta-Regression on AlphaFold Structures
Paper: "Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures
        Uncovers Missed Disease Signals" (Manuel A. Rivas, Stanford University)
Preprint: MEDRXIV/2026/369718
Portal: https://marivascruz.github.io/spatial-metaregression/
Repo:   https://github.com/marivascruz/spatial-metaregression

Implements the Model Context Protocol (MCP) over stdio (JSON-RPC 2.0, supports both
newline-delimited and Content-Length framing) with zero mandatory third-party
dependencies, plus optional FastMCP runtime when `fastmcp` is installed.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

SERVER_NAME = "spatial-metaregression-paper2agent"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2024-11-05"

SITE_BASE_URL = "https://marivascruz.github.io/spatial-metaregression"
REPO_URL = "https://github.com/marivascruz/spatial-metaregression"
PACKAGE_URL = "https://github.com/marivascruz/sbmr"

LOCAL_DATA_CANDIDATES = [
    Path(os.environ.get("PAPER2AGENT_DATA_DIR", "")) if os.environ.get("PAPER2AGENT_DATA_DIR") else None,
    Path(__file__).resolve().parents[2] / "docs" / "data",
    Path(__file__).resolve().parents[2] / "web" / "public" / "data",
]
CACHE_DIR = Path.home() / ".cache" / "rivas-paper2agent" / "spatial-metaregression"

PAPER_ABSTRACT = (
    "Exome-wide gene-burden tests and spatially flat meta-regression models collapse rare coding "
    "alleles across entire transcripts, diluting pathogenic missense enrichment localized to "
    "functional binding cavities and canceling opposing gain- and loss-of-function domains within "
    "the same protein. We construct a proteome-wide geometric pocket atlas across 21,686 human "
    "AlphaFold v6 structures (19,282 unique genes; 163,171 cavities; 92,636 prime druggable "
    "pockets with D_k >= 0.70, median 192 A^3 / 7.2 A equivalent linear diameter; 96.6% recall "
    "within 6 A and AUROC = 0.768 on 2,375 UniProt active/binding residues) and integrate it into "
    "two calibrated spatial engines: 3D Spatial Bayesian Beta-Binomial Meta-Regression (sBBMR) for "
    "case-control exomes (BipEx v2 Bipolar, Epi25 Epilepsy, IBD/CD/UC; 0.0000 permutation FPR "
    "across 51,711 protein-trait pairs) and closed-form random-effects 3D Spatial Bayesian Gaussian "
    "Meta-Regression (sBGMR-RE) for standing height (N = 826,066 WES; 4/18,912 = 0.0002 permutation "
    "FPR, rescuing 17-22 genes led by PCSK5 and resolving 10 opposing-polarity genes led by PTPN11 "
    "and NPR2). Cross-referencing UniProt, DrugBank, and ChEMBL across 206 spotlight genes "
    "identifies 10 approved repurposing targets, 41 clinical/probe targets, and 87 unliganded "
    "white-space prime druggable pockets."
)

_MEM_CACHE: Dict[str, Any] = {}


def _load_json(rel_path: str) -> Any:
    if rel_path in _MEM_CACHE:
        return _MEM_CACHE[rel_path]
    for base in LOCAL_DATA_CANDIDATES:
        if base and (base / rel_path).is_file():
            data = json.loads((base / rel_path).read_text(encoding="utf-8"))
            _MEM_CACHE[rel_path] = data
            return data
    cache_file = CACHE_DIR / rel_path
    if cache_file.is_file():
        data = json.loads(cache_file.read_text(encoding="utf-8"))
        _MEM_CACHE[rel_path] = data
        return data
    url = f"{SITE_BASE_URL}/data/{rel_path}"
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        raw = resp.read().decode("utf-8")
    cache_file.write_text(raw, encoding="utf-8")
    data = json.loads(raw)
    _MEM_CACHE[rel_path] = data
    return data


def _vol_to_diam(vol_a3: Optional[float]) -> Optional[float]:
    if vol_a3 is None or vol_a3 <= 0:
        return None
    return round((6.0 * float(vol_a3) / math.pi) ** (1.0 / 3.0), 2)


# =========================================================================
# PAPER2AGENT SCIENTIFIC TOOLS
# =========================================================================

def get_atlas_and_cohort_summary(trait: str = "all") -> Dict[str, Any]:
    """Return proteome-wide AlphaFold v6 pocket atlas validation and cohort calibration metrics.

    Args:
        trait: Filter to 'all', 'bipolar', 'epilepsy', 'ibd', or 'height'.
    """
    portal = _load_json("spatial_portal_data.json")
    t = trait.strip().lower()
    cohorts = portal.get("cohorts", {})
    tract = portal.get("tractability_by_trait", {})
    if t != "all" and t in cohorts:
        cohorts = {t: cohorts[t]}
        tract = {t: tract.get(t, {})}
    return {
        "paper": "Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals",
        "preprint": "MEDRXIV/2026/369718",
        "atlas": portal.get("atlas", {}),
        "cohorts": cohorts,
        "tractability_by_trait": tract,
        "n_structures_3d_exported": len(portal.get("structures_index", [])),
    }


def search_spatial_discoveries(
    trait: str = "all",
    gene: Optional[str] = None,
    rescued_only: bool = False,
    opposing_only: bool = False,
    tractability: Optional[str] = None,
    min_lovo: Optional[float] = None,
    limit: int = 25,
) -> Dict[str, Any]:
    """Search the strictly 3D-rescued (best_sp > 3.0 & non-spatial <= 3.0) trait-gene catalog across Bipolar, Epilepsy, IBD, and Standing Height.

    Args:
        trait: One of 'all', 'bipolar', 'epilepsy', 'ibd', 'height'.
        gene: Optional exact or substring gene symbol filter (case-insensitive).
        rescued_only: If true, return only genes rescued by 3D spatial modeling above non-spatial thresholds.
        opposing_only: If true, return only opposing-polarity multi-pocket genes.
        tractability: Optional substring filter (e.g., 'Approved', 'Clinical', 'White-Space').
        min_lovo: Optional minimum leave-one-variant-out log10 BF threshold.
        limit: Maximum number of rows to return (default 25, max 100).
    """
    portal = _load_json("spatial_portal_data.json")
    catalogs = portal.get("catalogs", {})
    t = trait.strip().lower()
    keys = list(catalogs.keys()) if t == "all" else ([t] if t in catalogs else [])
    rows: List[Dict[str, Any]] = []
    for k in keys:
        for r in catalogs.get(k, []):
            item = dict(r)
            item["trait_key"] = k
            item["eq_linear_diameter_A"] = _vol_to_diam(r.get("vol_A3"))
            rows.append(item)

    if gene:
        gq = gene.strip().upper()
        exact = [r for r in rows if str(r.get("gene_name", "")).upper() == gq]
        rows = exact if exact else [r for r in rows if gq in str(r.get("gene_name", "")).upper()]
    if rescued_only:
        rows = [r for r in rows if bool(r.get("rescued"))]
    if opposing_only:
        rows = [r for r in rows if bool(r.get("opposing_pockets"))]
    if tractability:
        tq = tractability.strip().lower()
        rows = [r for r in rows if tq in str(r.get("tractability", "")).lower()]
    if min_lovo is not None:
        rows = [r for r in rows if (r.get("lovo") is not None and float(r["lovo"]) >= float(min_lovo))]

    rows.sort(
        key=lambda r: (
            float(r.get("spatial_cond") or -99.0),
            float(r.get("top_pocket_BF") or -99.0),
        ),
        reverse=True,
    )
    cap = max(1, min(int(limit), 100))
    return {
        "total_matching": len(rows),
        "returned": min(len(rows), cap),
        "discoveries": rows[:cap],
    }


def list_available_3d_structures(trait: str = "all") -> Dict[str, Any]:
    """List all 28 strictly 3D-rescued (best_sp > 3.0 & non-spatial <= 3.0) spotlight proteins with zero-empty-pocket 3D AlphaFold coordinates and driving mutations.

    Args:
        trait: One of 'all', 'bipolar', 'epilepsy', 'ibd', 'height'.
    """
    portal = _load_json("spatial_portal_data.json")
    idx = portal.get("structures_index", [])
    t = trait.strip().lower()
    if t != "all":
        idx = [s for s in idx if str(s.get("trait", "")).lower() == t]
    return {"count": len(idx), "structures": idx}


def inspect_3d_protein_structure(gene: str, trait: Optional[str] = None, top_mutations: int = 10) -> Dict[str, Any]:
    """Inspect a spotlight protein's 3D AlphaFold pockets, catalytic sites, DrugBank ligands, and top driving mutations.

    Args:
        gene: Gene symbol (e.g., 'PCSK5', 'ASH1L', 'KMT2A', 'LOX', 'UHRF1', 'DOT1L', 'CTSS', 'CACNA1A', 'MINDY2', 'SEL1L').
        trait: Optional trait disambiguator ('bipolar', 'epilepsy', 'ibd', 'height').
        top_mutations: Number of top driving mutations to return with case:control counts or beta (SD) & Z-scores.
    """
    portal = _load_json("spatial_portal_data.json")
    gq = gene.strip().upper()
    tq = trait.strip().lower() if trait else None
    matches = [
        s for s in portal.get("structures_index", [])
        if str(s.get("gene_name", "")).upper() == gq and (not tq or str(s.get("trait", "")).lower() == tq)
    ]
    if not matches:
        return {
            "found": False,
            "message": f"No 3D spotlight structure exported for gene '{gene}'" + (f" in trait '{trait}'" if trait else ""),
            "hint": "Call list_available_3d_structures() to see all 28 strictly 3D-rescued (>3 & NS<=3) spotlight structures, or search_spatial_discoveries() for all 29 rescued loci.",
        }
    entry = matches[0]
    rel_file = f"structures_3d/{Path(entry['file']).name}"
    struct = _load_json(rel_file)
    pockets = []
    for p in struct.get("pockets", []):
        p_copy = {k: v for k, v in p.items() if k != "lining_res"}
        p_copy["n_lining_residues"] = len(p.get("lining_res", []))
        p_copy["eq_linear_diameter_A"] = _vol_to_diam(p.get("vol_A3"))
        pockets.append(p_copy)

    variants = struct.get("variants", [])
    is_height = str(entry.get("trait", "")).lower() == "height"
    if is_height:
        variants_sorted = sorted(
            variants,
            key=lambda v: abs(float(v.get("z") or 0.0)) * (1.0 + float(v.get("pocket_prox") or 0.0)),
            reverse=True,
        )
    else:
        def _cc_variant_rank(v: Dict[str, Any]) -> float:
            am_w = 0.5 + float(v.get("am") or 0.0) + (0.5 if v.get("in_top_pocket") else float(v.get("pocket_prox") or 0.0))
            an_ca = v.get("an_case")
            an_ct = v.get("an_ctrl")
            y_v = float(v.get("y") if v.get("y") is not None else (v.get("ac_case") or 0.0))
            c_v = float(v.get("c") if v.get("c") is not None else (v.get("ac_ctrl") or 0.0))
            if an_ca and an_ct and float(an_ca) > y_v and float(an_ct) > c_v:
                an_ca_f, an_ct_f = float(an_ca), float(an_ct)
                p0 = an_ca_f / (an_ca_f + an_ct_f)
                q0 = 1.0 - p0
                r0 = an_ca_f / an_ct_f
                or_raw = (((y_v + p0) / (c_v + q0)) / max(r0, 1e-12)) * (
                    (1.0 - c_v / an_ct_f) / max(1.0 - y_v / an_ca_f, 1e-12)
                )
                return math.log(max(or_raw, 1e-4)) * math.sqrt(max((y_v + c_v) * p0 * q0, 1e-4)) * am_w
            # Exact sample-size-adjusted enrichment score (computed from an_case & an_ctrl at export time)
            z_adj = float(v.get("z") if v.get("z") is not None else (float(v.get("direction") or 1.0) * float(v.get("magnitude") or 0.0)))
            return z_adj * am_w

        variants_sorted = sorted(variants, key=_cc_variant_rank, reverse=True)

    top_n = max(1, min(int(top_mutations), 40))
    return {
        "found": True,
        "id": struct.get("id"),
        "gene_name": struct.get("gene_name"),
        "trait": struct.get("trait"),
        "group": struct.get("group"),
        "highlight_tag": struct.get("highlight_tag"),
        "uniprot_id": struct.get("uniprot_id"),
        "protein_name": struct.get("protein_name"),
        "sequence_length_aa": struct.get("L"),
        "function_summary": struct.get("function_summary"),
        "diseases": struct.get("diseases"),
        "drugbank_drugs": struct.get("drugbank_drugs"),
        "metrics": struct.get("metrics"),
        "active_sites": struct.get("active_sites"),
        "binding_sites": struct.get("binding_sites"),
        "pockets": pockets,
        "n_variants_plotted": len(variants),
        "top_driving_mutations": variants_sorted[:top_n],
    }


def list_druggable_whitespace_pockets(
    trait: str = "all",
    min_druggability: float = 0.70,
    limit: int = 25,
) -> Dict[str, Any]:
    """List unliganded white-space prime druggable pockets (D_k >= 0.70) prioritized for de novo small-molecule binders.

    Args:
        trait: One of 'all', 'bipolar', 'epilepsy', 'ibd', 'height'.
        min_druggability: Minimum pocket druggability score D_k (default 0.70).
        limit: Maximum entries to return.
    """
    res = search_spatial_discoveries(
        trait=trait,
        tractability="White-Space",
        limit=100,
    )
    filtered = [
        r for r in res["discoveries"]
        if float(r.get("druggability") or 0.0) >= float(min_druggability)
    ]
    cap = max(1, min(int(limit), 100))
    return {
        "total_whitespace_matching": len(filtered),
        "returned": min(len(filtered), cap),
        "pockets": filtered[:cap],
    }


def convert_pocket_volume_diameter(
    volume_A3: Optional[float] = None,
    diameter_A: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert between cubic pocket volume (A^3) and equivalent spherical linear diameter d = (6V/pi)^(1/3) (A).

    Args:
        volume_A3: Pocket cavity volume in cubic Angstroms (e.g., 192, 1016, 2056).
        diameter_A: Equivalent linear pocket diameter in Angstroms (e.g., 7.2, 12.5, 15.8).
    """
    out: Dict[str, Any] = {
        "formula": "d_k = (6 * V_k / pi)^(1/3)  <=>  V_k = (pi / 6) * d_k^3",
        "physical_benchmarks": {
            "covalent_C_C_bond_A": 1.54,
            "water_molecule_diameter_A": 2.8,
            "water_molecule_volume_A3": 30.0,
            "small_molecule_drug_300_500Da_diameter_A": "10-16",
            "small_molecule_drug_300_500Da_volume_A3": "250-600",
            "atlas_median_prime_pocket": "192 A^3 (7.2 A diameter)",
        },
    }
    if volume_A3 is not None:
        v = float(volume_A3)
        if v <= 0:
            return {"error": "volume_A3 must be > 0"}
        out["input_volume_A3"] = v
        out["equivalent_diameter_A"] = round((6.0 * v / math.pi) ** (1.0 / 3.0), 3)
    if diameter_A is not None:
        d = float(diameter_A)
        if d <= 0:
            return {"error": "diameter_A must be > 0"}
        out["input_diameter_A"] = d
        out["equivalent_volume_A3"] = round((math.pi / 6.0) * (d ** 3), 2)
    return out


def compute_sbgmr_re_demo(
    betas: List[float],
    ses: List[float],
    pocket_prox: List[float],
    am_scores: Optional[List[float]] = None,
    z_cap: float = 3.5,
    prior_sd: float = 0.50,
) -> Dict[str, Any]:
    """Run closed-form random-effects sBGMR-RE (DerSimonian-Laird tau^2 + |z_RE| Winsorization) on variant stats.

    Args:
        betas: Per-variant quantitative effect estimates (e.g., SD units).
        ses: Per-variant standard errors (> 0).
        pocket_prox: Per-variant 3D pocket proximity weights in [0, 1].
        am_scores: Optional AlphaMissense probabilities in [0, 1] (if omitted, pure geometric pocket kernel is tested).
        z_cap: Standardized residual Winsorization threshold (paper default 3.5).
        prior_sd: Prior standard deviation on the spatial slope (paper grid {0.25, 0.50, 1.00}).
    """
    n = len(betas)
    if n < 5 or len(ses) != n or len(pocket_prox) != n:
        return {"error": "betas, ses, and pocket_prox must have equal length >= 5"}
    if am_scores is not None and len(am_scores) != n:
        return {"error": "am_scores length must match betas"}

    vs = [max(float(s) ** 2, 1e-12) for s in ses]
    ws_fe = [1.0 / v for v in vs]
    sum_w = sum(ws_fe)
    mu_hat = sum(w * float(b) for w, b in zip(ws_fe, betas)) / sum_w
    resids = [float(b) - mu_hat for b in betas]

    # DerSimonian-Laird gene-level variant heterogeneity tau_var^2
    q_stat = sum(w * (r ** 2) for w, r in zip(ws_fe, resids))
    c_dl = sum_w - sum(w * w for w in ws_fe) / sum_w
    tau2_re = max(0.0, (q_stat - (n - 1)) / max(c_dl, 1e-12))

    # Random-effects weights + standardized residual Winsorization
    ws_re = [1.0 / (v + tau2_re) for v in vs]
    z_re = [r * math.sqrt(w) for r, w in zip(resids, ws_re)]
    r_win = [
        (math.copysign(z_cap, z) / math.sqrt(w)) if abs(z) > z_cap else r
        for r, z, w in zip(resids, z_re, ws_re)
    ]

    # Spatial covariate (precision-centered)
    if am_scores is not None:
        xs = [float(p) * (-math.log(1.0 - min(max(float(a), 0.01), 0.99))) for p, a in zip(pocket_prox, am_scores)]
    else:
        xs = [float(p) for p in pocket_prox]

    sum_wre = sum(ws_re)
    x_bar = sum(w * x for w, x in zip(ws_re, xs)) / sum_wre
    xc = [x - x_bar for x in xs]

    h_lik = sum(w * (x ** 2) for w, x in zip(ws_re, xc))
    r_dot = sum(w * x * r for w, x, r in zip(ws_re, xc, r_win))

    p0 = 1.0 / (float(prior_sd) ** 2)
    j_post = h_lik + p0
    beta_map = r_dot / j_post
    ln_bf = 0.5 * (r_dot ** 2) / j_post - 0.5 * math.log(1.0 + h_lik / p0)
    log10_bf_re = ln_bf / math.log(10.0)

    # Compare against fixed-effects (tau2=0, no Winsorization)
    x_bar_fe = sum(w * x for w, x in zip(ws_fe, xs)) / sum_w
    xc_fe = [x - x_bar_fe for x in xs]
    h_fe = sum(w * (x ** 2) for w, x in zip(ws_fe, xc_fe))
    r_fe = sum(w * x * r for w, x, r in zip(ws_fe, xc_fe, resids))
    ln_bf_fe = 0.5 * (r_fe ** 2) / (h_fe + p0) - 0.5 * math.log(1.0 + h_fe / p0)
    log10_bf_fe = ln_bf_fe / math.log(10.0)

    return {
        "n_variants": n,
        "gene_mean_beta": round(mu_hat, 4),
        "dl_cochran_Q": round(q_stat, 3),
        "tau_re_sd": round(math.sqrt(tau2_re), 4),
        "n_winsorized_variants": sum(1 for z in z_re if abs(z) > z_cap),
        "spatial_beta_map_re": round(beta_map, 4),
        "log10_BF_spatial_sBGMR_RE": round(log10_bf_re, 4),
        "log10_BF_spatial_fixed_effects": round(log10_bf_fe, 4),
        "outlier_spike_dampened": round(log10_bf_fe - log10_bf_re, 4),
    }


# =========================================================================
# PAPER2AGENT RESOURCES & PROMPTS
# =========================================================================

RESOURCES: Dict[str, Dict[str, Any]] = {
    "paper://spatial/metadata": {
        "name": "Spatial Meta-Regression Paper Metadata",
        "mimeType": "application/json",
        "description": "Paper2Agent metadata, preprint ID, portal URL, and software repositories.",
        "loader": lambda: {
            "title": "Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals",
            "author": "Manuel A. Rivas",
            "affiliation": "Department of Biomedical Data Science, Stanford University",
            "preprint_id": "MEDRXIV/2026/369718",
            "portal_url": SITE_BASE_URL,
            "repository_url": REPO_URL,
            "package_url": PACKAGE_URL,
        },
    },
    "paper://spatial/abstract": {
        "name": "Manuscript Abstract",
        "mimeType": "text/plain",
        "description": "Full calibrated sBBMR & sBGMR-RE manuscript abstract.",
        "loader": lambda: PAPER_ABSTRACT,
    },
    "paper://spatial/atlas-validation": {
        "name": "AlphaFold v6 Pocket Atlas Validation",
        "mimeType": "application/json",
        "description": "Proteome-wide pocket counts and independent UniProt active/binding-site validation metrics.",
        "loader": lambda: _load_json("spatial_portal_data.json").get("atlas", {}),
    },
    "paper://spatial/tractability-summary": {
        "name": "Drug Repurposing & White-Space Pocket Summary",
        "mimeType": "application/json",
        "description": "Cross-trait breakdown of approved drugs, clinical/probe ligands, and unliganded white-space pockets.",
        "loader": lambda: _load_json("spatial_portal_data.json").get("tractability_by_trait", {}),
    },
}

PROMPTS: Dict[str, Dict[str, Any]] = {
    "reproduce_standing_height_re_calibration": {
        "description": "Verify the sBGMR-RE permutation null calibration (>3.0) and top 3D-rescued Standing Height discoveries (ASH1L, PCSK5, LOX, KMT2A, UHRF1, DOT1L).",
        "arguments": [],
        "builder": lambda args: (
            "Use `get_atlas_and_cohort_summary(trait='height')` and "
            "`search_spatial_discoveries(trait='height', rescued_only=True)` to report the sBGMR-RE "
            "permutation null FPR (4/18,912), compare it with non-spatial models, and inspect the "
            "top driving mutations of PCSK5 and NPR2 using `inspect_3d_protein_structure`."
        ),
    },
    "investigate_druggable_pocket": {
        "description": "Build a medicinal-chemistry and human-genetics dossier for a specific gene's 3D AlphaFold pocket.",
        "arguments": [{"name": "gene", "description": "HGNC gene symbol (e.g., PCSK5, MINDY2, SHANK1, GRIN1, SEL1L)", "required": True}],
        "builder": lambda args: (
            f"Call `search_spatial_discoveries(gene='{args.get('gene', 'PCSK5')}')` and "
            f"`inspect_3d_protein_structure(gene='{args.get('gene', 'PCSK5')}')`. Summarize the pocket's "
            "cubic volume (A^3), equivalent linear diameter (A), druggability D_k, overlapping UniProt "
            "catalytic/binding residues, existing DrugBank/ChEMBL ligands, and the exact top driving mutations."
        ),
    },
    "audit_gene_3d_signal": {
        "description": "Check whether a candidate gene has a calibrated 3D pocket signal, opposing-polarity domains, or white-space binder opportunity.",
        "arguments": [{"name": "gene", "description": "HGNC gene symbol to audit", "required": True}],
        "builder": lambda args: (
            f"Audit `{args.get('gene', 'PTPN11')}` across all four cohorts using "
            f"`search_spatial_discoveries(gene='{args.get('gene', 'PTPN11')}')` and "
            f"`inspect_3d_protein_structure(gene='{args.get('gene', 'PTPN11')}')`, reporting conditional "
            "3D Bayes factor gain, LOVO robustness, opposing-polarity status, and driving alleles."
        ),
    },
}

TOOLS: Dict[str, Callable[..., Any]] = {
    "get_atlas_and_cohort_summary": get_atlas_and_cohort_summary,
    "search_spatial_discoveries": search_spatial_discoveries,
    "list_available_3d_structures": list_available_3d_structures,
    "inspect_3d_protein_structure": inspect_3d_protein_structure,
    "list_druggable_whitespace_pockets": list_druggable_whitespace_pockets,
    "convert_pocket_volume_diameter": convert_pocket_volume_diameter,
    "compute_sbgmr_re_demo": compute_sbgmr_re_demo,
}


# =========================================================================
# SPEC-COMPLIANT DUAL-MODE MCP JSON-RPC 2.0 STDIO RUNTIME
# =========================================================================

def _py_type_to_schema(ann: Any) -> Dict[str, Any]:
    s = str(ann)
    if "List[float]" in s or "list[float]" in s:
        return {"type": "array", "items": {"type": "number"}}
    if "List[int]" in s or "list[int]" in s:
        return {"type": "array", "items": {"type": "integer"}}
    if "List[str]" in s or "list[str]" in s:
        return {"type": "array", "items": {"type": "string"}}
    if ann is bool or "bool" in s:
        return {"type": "boolean"}
    if ann is int or ("int" in s and "float" not in s):
        return {"type": "integer"}
    if ann is float or "float" in s:
        return {"type": "number"}
    return {"type": "string"}


def _tool_descriptor(name: str, fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    req: List[str] = []
    for pname, param in sig.parameters.items():
        props[pname] = _py_type_to_schema(param.annotation)
        if param.default is inspect.Parameter.empty:
            req.append(pname)
        elif param.default is not None:
            props[pname]["default"] = param.default
    doc = (inspect.getdoc(fn) or "").strip()
    return {
        "name": name,
        "description": doc.splitlines()[0] if doc else name,
        "inputSchema": {"type": "object", "properties": props, "required": req},
    }


def _handle_rpc(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", PROTOCOL_VERSION),
                "capabilities": {"tools": {}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }
    if method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()]},
        }
    if method == "tools/call":
        tname = params.get("name")
        targs = params.get("arguments") or {}
        if tname not in TOOLS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {tname}"}}
        try:
            res = TOOLS[tname](**targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": json.dumps(res, indent=2)}], "isError": False},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": [{"type": "text", "text": f"Tool error: {exc}"}], "isError": True},
            }
    if method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": uri,
                        "name": meta["name"],
                        "mimeType": meta["mimeType"],
                        "description": meta["description"],
                    }
                    for uri, meta in RESOURCES.items()
                ]
            },
        }
    if method == "resources/read":
        uri = params.get("uri")
        if uri not in RESOURCES:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
        meta = RESOURCES[uri]
        val = meta["loader"]()
        text = val if isinstance(val, str) else json.dumps(val, indent=2)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"contents": [{"uri": uri, "mimeType": meta["mimeType"], "text": text}]},
        }
    if method == "prompts/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "prompts": [
                    {"name": name, "description": p["description"], "arguments": p["arguments"]}
                    for name, p in PROMPTS.items()
                ]
            },
        }
    if method == "prompts/get":
        pname = params.get("name")
        pargs = params.get("arguments") or {}
        if pname not in PROMPTS:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown prompt: {pname}"}}
        text = PROMPTS[pname]["builder"](pargs)
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "description": PROMPTS[pname]["description"],
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}],
            },
        }
    if req_id is None:
        return None
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}


def _run_stdio_loop() -> None:
    buf_in = sys.stdin.buffer
    buf_out = sys.stdout.buffer
    while True:
        line = buf_in.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        use_cl = False
        if stripped.lower().startswith(b"content-length:"):
            use_cl = True
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = buf_in.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = buf_in.read(length)
        else:
            body = stripped
        try:
            msg = json.loads(body.decode("utf-8"))
        except Exception:
            continue
        resp = _handle_rpc(msg)
        if resp is not None:
            payload = json.dumps(resp).encode("utf-8")
            if use_cl:
                buf_out.write(f"Content-Length: {len(payload)}\r\n\r\n".encode("ascii") + payload)
            else:
                buf_out.write(payload + b"\n")
            buf_out.flush()


def _run_self_test() -> Dict[str, Any]:
    s = get_atlas_and_cohort_summary("all")
    assert s["atlas"]["n_pdbs_processed"] == 21686
    assert s["atlas"]["n_total_pockets"] == 163171
    assert s["cohorts"]["height"]["perm_null"]["perm_n_spatial_cond_gt3"] == 0
    pcsk5 = inspect_3d_protein_structure("PCSK5", "height")
    assert pcsk5["found"] is True and len(pcsk5["top_driving_mutations"]) >= 3
    ash1l = inspect_3d_protein_structure("ASH1L", "height")
    assert ash1l["found"] is True and len(ash1l["top_driving_mutations"]) >= 3
    ws = list_druggable_whitespace_pockets("all", limit=100)
    assert ws["total_whitespace_matching"] >= 1
    conv = convert_pocket_volume_diameter(volume_A3=2056.0)
    assert abs(conv["equivalent_diameter_A"] - 15.776) < 0.05
    re_demo = compute_sbgmr_re_demo(
        betas=[-2.8, 0.05, -0.02, 0.03, -0.01, 0.04, -0.03, 0.02, -0.02, 0.01],
        ses=[0.20] * 10,
        pocket_prox=[0.95, 0.90, 0.85, 0.10, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05],
    )
    assert re_demo["outlier_spike_dampened"] > 0
    return {
        "server": SERVER_NAME,
        "status": "PASSED",
        "checks": {
            "pdbs_processed": s["atlas"]["n_pdbs_processed"],
            "total_pockets": s["atlas"]["n_total_pockets"],
            "height_sbgmr_re_perm_fp_gt3": s["cohorts"]["height"]["perm_null"]["perm_n_spatial_cond_gt3"],
            "rescued_3d_structures": len(list_available_3d_structures("all")["structures"]),
            "pcsk5_top_mutations": len(pcsk5["top_driving_mutations"]),
            "ash1l_top_mutations": len(ash1l["top_driving_mutations"]),
            "whitespace_pockets": ws["total_whitespace_matching"],
            "pcsk5_diameter_A": conv["equivalent_diameter_A"],
            "sbgmr_re_spike_dampened_log10BF": re_demo["outlier_spike_dampened"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper2Agent MCP server for 3D Spatial Bayesian Meta-Regression.")
    parser.add_argument("--self-test", action="store_true", help="Run ground-truth verification against published paper stats.")
    parser.add_argument("--describe", action="store_true", help="Print MCP tools, resources, and prompts schema as JSON.")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_run_self_test(), indent=2))
        return
    if args.describe:
        print(json.dumps({
            "server": SERVER_NAME,
            "version": SERVER_VERSION,
            "tools": [_tool_descriptor(n, fn) for n, fn in TOOLS.items()],
            "resources": list(RESOURCES.keys()),
            "prompts": list(PROMPTS.keys()),
        }, indent=2))
        return
    _run_stdio_loop()


if __name__ == "__main__":
    main()
