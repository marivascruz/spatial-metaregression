#!/usr/bin/env python3
"""
Step 8: Generate 6 Publication-Grade Vector Figures (PDF + 300-DPI PNG)
and Copy PNGs to `web/public/figures/` for the Interactive GitHub Pages Portal.

Figures:
  Fig 1: AlphaFold v6 13-Axis Pocket Atlas & Independent UniProt 200-Protein Validation
  Fig 2: Exome-Wide Calibration, Giant-Gene Invariance & Full-Exome 3D Permutation Null
  Fig 3: Bipolar Disorder (BipEx v2) 3D Spatial Discoveries & Clear Pocket-Zoom Gallery
  Fig 4: Epilepsy (Epi25) & Inflammatory Bowel Disease (IBD) 3D Spatial Rescues
  Fig 5: Standing Height Exact Closed-Form sBGMR — Rescued Pockets & Opposing Polarity
  Fig 6: Cross-Trait Small-Molecule Binder & White-Space Druggable Pocket Atlas
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0F172A",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
FIG_DIR = f"{BASE}/manuscript/figures"
WEB_FIG_DIR = f"{BASE}/web/public/figures"
STRUCT_DIR = f"{BASE}/results/annotations/structures_3d"

# Publication Palette
NAVY    = "#0F2942"
BLUE    = "#0284C7"
TEAL    = "#0D9488"
CORAL   = "#DC2626"
AMBER   = "#D97706"
PURPLE  = "#7C3AED"
GREEN   = "#059669"
SLATE   = "#64748B"
LIGHTBG = "#F8FAFC"


def panel_label(ax, letter: str, x: float = -0.10, y: float = 1.07):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=13.5, fontweight="bold",
            color=NAVY, va="top", ha="left")


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle=":", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)


def _smooth_chain(coords: np.ndarray, res_seq: np.ndarray) -> np.ndarray:
    """Gentle 3-point backbone smoothing across contiguous residues for cartoon-like ribbon clarity."""
    sm = coords.copy()
    n = len(coords)
    for i in range(1, n - 1):
        if (res_seq[i] - res_seq[i - 1] <= 3) and (res_seq[i + 1] - res_seq[i] <= 3):
            sm[i] = 0.22 * coords[i - 1] + 0.56 * coords[i] + 0.22 * coords[i + 1]
    return sm


def _pick_auto_basis(domain_pts: np.ndarray, pocket_center: np.ndarray, yaw_nudge: float = 0.0, pitch_nudge: float = 0.0):
    """Compute an unobstructed 3D orthonormal viewing basis with the domain spread horizontally and pocket forward."""
    if len(domain_pts) >= 5:
        centered = domain_pts - domain_pts.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        u_axis = vt[0]
        v_axis = vt[1]
        w_axis = np.cross(u_axis, v_axis)
        w_axis /= max(np.linalg.norm(w_axis), 1e-8)
        # Ensure pocket faces +Z (toward viewer) relative to domain center
        rel_p = pocket_center - domain_pts.mean(axis=0)
        if np.dot(rel_p, w_axis) < 0:
            w_axis = -w_axis
            v_axis = -v_axis
        R = np.vstack([u_axis, v_axis, w_axis])
    else:
        R = np.eye(3)

    # Apply subtle rotation nudges if desired
    cy, sy = math.cos(yaw_nudge), math.sin(yaw_nudge)
    cp, sp = math.cos(pitch_nudge), math.sin(pitch_nudge)
    Ry = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]])
    Rp = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]])
    return Rp @ Ry @ R


def _eq_diam_ang(vol_a3: float) -> float:
    """Equivalent spherical diameter (in Å) for a 3D pocket volume in Å³."""
    if not vol_a3 or vol_a3 <= 0:
        return 0.0
    return 2.0 * ((3.0 * float(vol_a3)) / (4.0 * math.pi)) ** (1.0 / 3.0)


def _fmt_vol_diam(vol_a3: float) -> str:
    if not vol_a3 or vol_a3 <= 0:
        return "3D Patch"
    return f"{int(round(vol_a3)):,} Å³, {_eq_diam_ang(vol_a3):.1f} Å Ø"


def render_3d_panel_clear(
    ax,
    struct_key: str,
    title: str,
    subtitle: str,
    is_quant: bool = False,
    border_col: str = TEAL,
    compact: bool = False,
    pocket_zoom_radius: float | None = 30.0,
    show_opposing_tall: bool = False,
    yaw_nudge: float = 0.25,
    pitch_nudge: float = 0.15,
    active_site_label: str = "",
    max_var_labels: int = 3,
):
    """
    Publication-grade, crystal-clear 3D AlphaFold pocket panel on a bright studio canvas:
      - Hides messy disordered loops (pLDDT < 55)
      - Zooms cleanly onto the folded pocket domain (with pocket facing camera via PCA)
      - Smooth two-pass cartoon-style ribbon (pale slate folded core, rich emerald-teal pocket lining)
      - Soft translucent 3D cavity surface + dashed contour
      - Bold 3D-shaded variant spheres with specular highlights + gold UniProt active-site stars
      - Crisp non-overlapping callout pills showing exact driving mutations + counts (case:ctrl) or sBGMR beta/Z
      - Two-line bottom card listing top driving mutations roster + pocket volume & equivalent diameter (Å Ø)
    """
    p = f"{STRUCT_DIR}/{struct_key}.json"
    with open(p) as f:
        st = json.load(f)

    # Bright studio pearl-slate background (matches white journal figure aesthetic cleanly!)
    ax.set_facecolor("#F8FAFC")
    ax.set_xlim(-1.12, 1.12)
    ax.set_ylim(-1.26, 1.24)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_name, sp in ax.spines.items():
        sp.set_edgecolor("#CBD5E1")
        sp.set_linewidth(1.1)
    # Crisp colored accent bar along top edge
    ax.plot([-1.12, 1.12], [1.235, 1.235], color=border_col, lw=3.2, solid_capstyle="butt", zorder=12)

    coords_raw = np.asarray(st["coords"], dtype=np.float64)
    plddt = np.asarray(st["plddt"], dtype=np.float64)
    res_seq = np.asarray(st["res_seq"], dtype=np.int32)
    coords = _smooth_chain(coords_raw, res_seq)

    pockets = st.get("pockets", [])
    top_p = next((pk for pk in pockets if pk.get("is_top")), pockets[0] if pockets else None)
    lining_set = set(top_p["lining_res_seq"]) if top_p else set()
    p_center = np.asarray(top_p["center"], dtype=np.float64) if top_p else np.mean(coords, axis=0)

    # Filter out messy disordered tails (pLDDT < 55)
    folded = plddt >= 55.0
    if int(folded.sum()) < 25:
        folded = plddt >= 40.0

    # Determine local pocket domain framing
    dists_to_p = np.linalg.norm(coords - p_center[None, :], axis=1)
    if show_opposing_tall:
        tall_vs = [v for v in st.get("variants", []) if v.get("direction", 0) > 0 and v.get("magnitude", 0) >= 2.0][:6]
        if tall_vs:
            tall_c = np.mean([v["coord"] for v in tall_vs], axis=0)
            frame_center = 0.55 * p_center + 0.45 * tall_c
            d_fc = np.linalg.norm(coords - frame_center[None, :], axis=1)
            in_view = folded & (d_fc <= max(38.0, float(np.linalg.norm(p_center - tall_c)) * 0.95))
        else:
            frame_center = p_center
            in_view = folded
        zoom_badge = "Opposing Domains"
    elif pocket_zoom_radius is not None and len(coords) > 280:
        in_view = folded & (dists_to_p <= pocket_zoom_radius)
        if int(in_view.sum()) < 45:
            in_view = folded & (dists_to_p <= pocket_zoom_radius * 1.6)
        frame_center = p_center
        zoom_badge = f"View ±{int(pocket_zoom_radius)} Å"
    else:
        in_view = folded
        frame_center = 0.55 * p_center + 0.45 * np.mean(coords[folded], axis=0)
        zoom_badge = "Full Fold"

    domain_pts = coords[in_view] if np.any(in_view) else coords
    R = _pick_auto_basis(domain_pts, p_center, yaw_nudge=yaw_nudge, pitch_nudge=pitch_nudge)

    rel_coords = (coords - frame_center[None, :]) @ R.T
    rel_dom = rel_coords[in_view] if np.any(in_view) else rel_coords
    max_xy = max(11.0, float(np.percentile(np.hypot(rel_dom[:, 0], rel_dom[:, 1]), 96)))
    max_z = max(12.0, float(np.percentile(np.abs(rel_dom[:, 2]), 96)))
    fov = 4.2 * max_z
    scale = 0.80 / max_xy

    def proj(pts_raw: np.ndarray):
        rel = (pts_raw - frame_center[None, :]) @ R.T
        persp = fov / (fov - rel[:, 2] + 1e-3)
        sx = rel[:, 0] * scale * persp
        sy = rel[:, 1] * scale * persp - 0.02
        return sx, sy, rel[:, 2], persp

    sx, sy, sz, sp_arr = proj(coords)

    # 1. Cartoon-style two-pass tubular ribbon (ONLY folded in-view residues — zero spaghetti!)
    bg_segs, bg_cols_out, bg_cols_in, bg_lw_out, bg_lw_in = [], [], [], [], []
    pk_segs, pk_cols_out, pk_cols_in = [], [], []
    for i in range(len(coords) - 1):
        if not (in_view[i] and in_view[i + 1]):
            continue
        if res_seq[i + 1] - res_seq[i] > 4:
            continue
        # Skip segments with unrealistic jump after smoothing
        if float(np.linalg.norm(coords[i + 1] - coords[i])) > 12.0:
            continue
        seg = [(sx[i], sy[i]), (sx[i + 1], sy[i + 1])]
        depth_t = max(0.0, min(1.0, 0.50 + sz[i] / (2.4 * max_z)))
        is_pk = (int(res_seq[i]) in lining_set) or (int(res_seq[i + 1]) in lining_set)
        if is_pk:
            pk_segs.append(seg)
            pk_cols_out.append((0.04, 0.42, 0.39, 0.55 + 0.40 * depth_t))
            pk_cols_in.append((0.10, 0.76, 0.69, 0.65 + 0.35 * depth_t))
        else:
            bg_segs.append(seg)
            # Depth-cued clean steel-slate ribbon (brighter in front, softer in back)
            a_seg = 0.24 + 0.52 * depth_t
            bg_cols_out.append((0.32, 0.43, 0.58, a_seg * 0.75))
            bg_cols_in.append((0.68, 0.77, 0.87, a_seg * 0.92))
            bg_lw_out.append(2.4 + 1.1 * depth_t)
            bg_lw_in.append(1.2 + 0.7 * depth_t)

    if bg_segs:
        ax.add_collection(LineCollection(bg_segs, colors=bg_cols_out, linewidths=bg_lw_out, capstyle="round", zorder=2.0))
        ax.add_collection(LineCollection(bg_segs, colors=bg_cols_in, linewidths=bg_lw_in, capstyle="round", zorder=2.2))

    # 2. Translucent 3D Pocket Cavity Cloud (multi-layered soft emerald-teal blob + crisp dashed rim)
    if top_p:
        pc_x, pc_y, _, pc_p = proj(p_center[None, :])
        # Also project lining residues to shape the cavity halo realistically
        l_idx = [i for i, rs in enumerate(res_seq) if int(rs) in lining_set and in_view[i]]
        if l_idx:
            lx, ly = sx[l_idx], sy[l_idx]
            rad_spread = float(np.percentile(np.hypot(lx - pc_x[0], ly - pc_y[0]), 82))
            rad_u = max(0.18, min(0.46, rad_spread * 1.12))
            # Soft atomic cavity puffs at subset of lining coordinates
            for k in range(0, len(l_idx), max(1, len(l_idx) // 14)):
                ax.add_patch(Circle((lx[k], ly[k]), rad_u * 0.46, facecolor="#14B8A6", edgecolor="none", alpha=0.09, zorder=2.5))
        else:
            vol = max(200.0, float(top_p.get("vol_A3", 450.0)))
            rad_u = max(0.18, min(0.44, ((3.0 * vol) / (4.0 * math.pi)) ** (1.0 / 3.0) * 1.1 * scale * pc_p[0]))

        ax.add_patch(Circle((pc_x[0], pc_y[0]), rad_u * 1.12, facecolor="#14B8A6", edgecolor="none", alpha=0.12, zorder=2.6))
        ax.add_patch(Circle((pc_x[0], pc_y[0]), rad_u * 0.82, facecolor="#0D9488", edgecolor="none", alpha=0.17, zorder=2.7))
        ax.add_patch(Circle((pc_x[0], pc_y[0]), rad_u * 1.02, facecolor="none", edgecolor="#0F766E", lw=1.35, ls="--", alpha=0.85, zorder=2.9))

    if pk_segs:
        ax.add_collection(LineCollection(pk_segs, colors=pk_cols_out, linewidths=3.5, capstyle="round", zorder=3.2))
        ax.add_collection(LineCollection(pk_segs, colors=pk_cols_in, linewidths=1.9, capstyle="round", zorder=3.4))

    # 3. Curated UniProt Active / Binding-Site Gold Stars (inside view)
    act_res_set = set()
    for s in st.get("active_sites", []) + st.get("binding_sites", []):
        for pos in range(int(s["start"]), int(s["end"]) + 1):
            act_res_set.add(pos)
    act_indices = [i for i, rs in enumerate(res_seq) if int(rs) in act_res_set and in_view[i]]
    act_anchor_xy = None
    if act_indices:
        ax.scatter(sx[act_indices], sy[act_indices], s=(78 if compact else 98), marker="*",
                   color="#F59E0B", edgecolors="#78350F", linewidths=0.85, zorder=6.8)
        # Anchor for active-site callout (nearest to pocket center)
        best_ai = min(act_indices, key=lambda idx: float(dists_to_p[idx]))
        act_anchor_xy = (float(sx[best_ai]), float(sy[best_ai]))

    # 4. Signal-First Clutter-Free Variant Spheres (with 3D specular glint!)
    vlist = st.get("variants", [])
    in_vars = []
    out_vars = []
    tall_opposing = []
    for v in vlist:
        vc = np.asarray(v["coord"], dtype=np.float64)
        d_fc = float(np.linalg.norm(vc - frame_center))
        if pocket_zoom_radius is not None and len(coords) > 280 and not show_opposing_tall and d_fc > pocket_zoom_radius * 1.15:
            continue
        if v.get("in_top_pocket"):
            # For binary pocket×AM panels, focus hero spheres on pathogenic (AM>=0.45) or strong |Z|>=2.0
            if (not is_quant) and v.get("am", 0.5) < 0.30 and v.get("direction", 1) < 0 and len(in_vars) >= 2:
                out_vars.append(v)
            else:
                in_vars.append(v)
        elif show_opposing_tall and v.get("direction", 0) > 0 and v.get("magnitude", 0) >= 2.0:
            tall_opposing.append(v)
        else:
            out_vars.append(v)

    # Background outside-pocket alleles: tiny, muted dots so contrast is effortless
    out_keep = out_vars[:34]
    if out_keep:
        ox, oy, oz, _ = proj(np.asarray([v["coord"] for v in out_keep], dtype=np.float64))
        for k in np.argsort(oz):
            if -1.04 < ox[k] < 1.04 and -0.96 < oy[k] < 0.84:
                ax.scatter([ox[k]], [oy[k]], s=11, color="#94A3B8", alpha=0.40,
                           edgecolors="#64748B", linewidths=0.35, zorder=4.0)

    # Hero pocket spheres (+ tall opposing spheres for FGFR3)
    hero_vars = in_vars[:12] + tall_opposing[:6]
    labeled_candidates = []
    if hero_vars:
        hx, hy, hz, _ = proj(np.asarray([v["coord"] for v in hero_vars], dtype=np.float64))
        for k in np.argsort(hz):
            v = hero_vars[k]
            if not (-1.04 < hx[k] < 1.04 and -0.96 < hy[k] < 0.84):
                continue
            pos_dir = v.get("direction", 1) >= 0
            mag = min(5.0, float(v.get("magnitude", 1.5)))
            if is_quant:
                col_fill = "#10B981" if pos_dir else "#EF4444"
                col_edge = "#065F46" if pos_dir else "#7F1D1D"
            else:
                col_fill = "#EF4444" if pos_dir else "#2563EB"
                col_edge = "#7F1D1D" if pos_dir else "#1E3A8A"
            sz_s = (46.0 if compact else 64.0) + mag * (7.0 if compact else 9.0)
            # Soft outer halo
            ax.scatter([hx[k]], [hy[k]], s=sz_s * 1.9, color=col_fill, alpha=0.18, edgecolors="none", zorder=5.2)
            # Main 3D sphere
            ax.scatter([hx[k]], [hy[k]], s=sz_s, color=col_fill, edgecolors=col_edge, linewidths=1.1, alpha=0.96, zorder=5.6)
            # Specular highlight glint (upper-left offset) for unmistakable 3D volume
            ax.scatter([hx[k] - 0.018], [hy[k] + 0.018], s=sz_s * 0.14, color="white", edgecolors="none", alpha=0.78, zorder=5.8)
            labeled_candidates.append((v, float(hx[k]), float(hy[k]), col_edge))

    # 5. Clean Non-Overlapping Callout Annotations (Top 2 alleles + Optional Active Site Star)
    # Pick unique aa_change entries with highest magnitude (prioritizing opposing pair for FGFR3)
    chosen = []
    seen_aa = set()
    if show_opposing_tall:
        # Pick #1 short-stature AND #1 tall-stature allele!
        shorts = [c for c in labeled_candidates if c[0].get("direction", 0) < 0]
        talls = [c for c in labeled_candidates if c[0].get("direction", 0) > 0]
        shorts.sort(key=lambda c: float(c[0].get("magnitude", 0)), reverse=True)
        talls.sort(key=lambda c: float(c[0].get("magnitude", 0)), reverse=True)
        if shorts:
            chosen.append(shorts[0])
        if talls:
            chosen.append(talls[0])
    else:
        labeled_candidates.sort(
            key=lambda c: (float(c[0].get("am", 0.5)) >= 0.5, float(c[0].get("magnitude", 0))),
            reverse=True,
        )
        for c in labeled_candidates:
            aa = c[0]["aa_change"]
            if aa not in seen_aa:
                chosen.append(c)
                seen_aa.add(aa)
            if len(chosen) >= max_var_labels:
                break

    # Pre-defined clean perimeter anchor slots so callout pills NEVER collide
    slots = [(-1.00, 0.58, "left"), (1.00, 0.58, "right"), (-1.00, -0.58, "left"), (1.00, -0.58, "right")]
    used_slots = set()
    for v, vx, vy, col_edge in chosen:
        rem_slots = [si for si in range(len(slots)) if si not in used_slots]
        if not rem_slots:
            break
        best_s = min(
            rem_slots,
            key=lambda si: math.hypot(slots[si][0] - vx, slots[si][1] - vy),
        )
        used_slots.add(best_s)
        tx, ty, ha = slots[best_s]
        if is_quant:
            z_s = f"{'+' if v.get('direction', 1) >= 0 else '−'}{float(v.get('magnitude', 0)):.1f}"
            b_val = float(v.get("beta", 0.0))
            b_s = f"{'+' if b_val >= 0 else '−'}{abs(b_val):.2f}"
            short_lbl = f"{v['aa_change']} ({b_s} SD, Z={z_s})" if not compact else f"{v['aa_change']} ({b_s} SD)"
        else:
            short_lbl = f"{v['aa_change']} ({v['y']}c:{v['c']}u)"
        ax.annotate(
            short_lbl,
            xy=(vx, vy), xytext=(tx, ty),
            ha=ha, va="center",
            fontsize=(6.0 if compact else (6.1 if is_quant else 6.7)), fontweight="bold", family="monospace", color=col_edge,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=col_edge, lw=0.88, alpha=0.96),
            arrowprops=dict(arrowstyle="-", color=col_edge, lw=0.85, shrinkA=2, shrinkB=4),
            zorder=8.5,
        )

    # Active-site gold callout pill if present
    if active_site_label and act_anchor_xy is not None:
        rem = [si for si in range(len(slots)) if si not in used_slots]
        if rem:
            ax_x, ax_y = act_anchor_xy
            best_s = min(rem, key=lambda si: math.hypot(slots[si][0] - ax_x, slots[si][1] - ax_y))
            tx, ty, ha = slots[best_s]
            ax.annotate(
                f"★ {active_site_label}",
                xy=(ax_x, ax_y), xytext=(tx, ty),
                ha=ha, va="center",
                fontsize=(6.1 if compact else 6.8), fontweight="bold", color="#92400E",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FEF3C7", edgecolor="#D97706", lw=0.88, alpha=0.96),
                arrowprops=dict(arrowstyle="-", color="#D97706", lw=0.88, shrinkA=2, shrinkB=4),
                zorder=8.6,
            )

    # 6. Clean Header Strip & Two-Line Bottom Driving-Mutations + Telemetry Card (zero overlap!)
    ax.text(-1.05, 1.17, title, color=NAVY, fontsize=(8.1 if compact else 8.9), fontweight="bold", va="top", ha="left", zorder=10)
    ax.text(-1.05, 0.99, subtitle, color=TEAL, fontsize=(6.3 if compact else 7.1), fontweight="bold", family="monospace", va="top", ha="left", zorder=10)
    ax.text(1.05, 1.16, zoom_badge,
            color=SLATE, fontsize=5.8, family="monospace", va="top", ha="right",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#EFF6FF", edgecolor="#CBD5E1", lw=0.6), zorder=10)

    # Build top-3 driving-mutations roster line directly from pocket alleles
    driver_pool = []
    seen_dr = set()
    src_pool = (chosen + [c for c in labeled_candidates if c not in chosen])
    for c_item in src_pool:
        vv = c_item[0]
        aa = vv["aa_change"]
        if aa not in seen_dr:
            seen_dr.add(aa)
            if is_quant:
                bv = float(vv.get("beta", 0.0))
                bs = f"{'+' if bv >= 0 else '−'}{abs(bv):.2f}"
                driver_pool.append(f"{aa} {bs}SD")
            else:
                driver_pool.append(f"{aa} {vv['y']}:{vv['c']}")
        if len(driver_pool) >= (2 if compact else 3):
            break
    prefix = "β(SD): " if is_quant else "c:u: "
    drv_line = (prefix + " · ".join(driver_pool)) if driver_pool else ""

    # Crisp two-line bottom card
    ax.add_patch(FancyBboxPatch((-1.10, -1.25), 2.20, 0.42, boxstyle="square,pad=0",
                                facecolor="#F1F5F9", edgecolor="none", zorder=9))
    ax.plot([-1.12, 1.12], [-0.83, -0.83], color="#CBD5E1", lw=0.75, zorder=9.2)
    m = st.get("metrics", {})
    vol_v = float(m.get("top_pocket_vol_A3", 0) or 0)
    d_v = float(m.get("top_pocket_druggability", 0) or 0)
    geo = f"D={d_v:.2f} ({_fmt_vol_diam(vol_v)})" if vol_v > 0 else (f"D={d_v:.2f} (3D Patch)" if d_v >= 0.25 else "TM/Helix Hotspot")
    lv = m.get("top_pocket_BF_lovo")
    lv_s = f"LOVO {lv:+.2f}" if (lv is not None and np.isfinite(lv)) else f"GP {m.get('log10_BF_spatial_GP', 0):+.2f}"
    if drv_line:
        ax.text(0.0, -0.94, drv_line, color="#0F2942", fontsize=(5.8 if compact else 6.4), fontweight="bold",
                family="monospace", va="center", ha="center", zorder=10)
    if compact:
        vol_s = f"{int(round(vol_v)):,}Å³({_eq_diam_ang(vol_v):.0f}ÅØ)" if vol_v > 0 else f"D={d_v:.2f}"
        foot = f"NS {m.get('log10_BF_nonspatial', 0):+.1f} | {vol_s} | {lv_s}"
        f_fs = 5.8
    else:
        foot = f"Non-sp {m.get('log10_BF_nonspatial', 0):+.2f} | {geo} | {lv_s}"
        f_fs = 6.3
    ax.text(0.0, -1.14, foot, color="#334155", fontsize=f_fs, fontweight="bold", family="monospace",
            va="center", ha="center", zorder=10)


def add_3d_legend_bar(fig, is_quant: bool = False):
    """Add an unmistakable, crystal-clear visual legend directly beneath the 3D structural panels."""
    if is_quant:
        handles = [
            Line2D([0], [0], color="#0D9488", lw=3.2, label="Druggable 3D Pocket Lining & Cavity (Å³ = vol., Ø = eq. diam.)"),
            Line2D([0], [0], color="#64748B", lw=2.2, alpha=0.65, label="Folded AlphaFold Ribbon (pLDDT ≥ 55)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#10B981", markeredgecolor="#065F46", ms=7.5, label="Height-Increasing Allele (+β SD, Z)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#EF4444", markeredgecolor="#7F1D1D", ms=7.5, label="Height-Decreasing Allele (−β SD, Z)"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#F59E0B", markeredgecolor="#78350F", ms=9.5, label="UniProt Active / Binding Site"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", ms=5.0, alpha=0.6, label="Outside-Pocket Alleles"),
        ]
    else:
        handles = [
            Line2D([0], [0], color="#0D9488", lw=3.2, label="Druggable 3D Pocket Lining & Cavity (Å³ = vol., Ø = eq. diam.)"),
            Line2D([0], [0], color="#64748B", lw=2.2, alpha=0.65, label="Folded AlphaFold Ribbon (pLDDT ≥ 55)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#EF4444", markeredgecolor="#7F1D1D", ms=7.5, label="Case-Enriched Allele (c:u = cases:ctrls)"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#2563EB", markeredgecolor="#1E3A8A", ms=7.5, label="Control-Enriched Allele (Protective −)"),
            Line2D([0], [0], marker="*", color="w", markerfacecolor="#F59E0B", markeredgecolor="#78350F", ms=9.5, label="UniProt Active / Binding Site"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", ms=5.0, alpha=0.6, label="Outside-Pocket Alleles"),
        ]
    fig.legend(
        handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=3, fontsize=7.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        columnspacing=1.5, handletextpad=0.6,
    )


def save_fig(fig, name: str):
    pdf_p = f"{FIG_DIR}/{name}.pdf"
    png_p = f"{FIG_DIR}/{name}.png"
    web_p = f"{WEB_FIG_DIR}/{name}.png"
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", facecolor="white")
    shutil.copy2(png_p, web_p)
    plt.close(fig)
    print(f"  [Saved] {name}.pdf + .png", flush=True)


# ======================================================================
# FIG 1: AlphaFold v6 Pocket Atlas & UniProt 200-Protein Validation
# ======================================================================
def make_fig1():
    pock = pd.read_parquet(f"{BASE}/data/afv6_pockets_catalog.parquet")
    with open(f"{BASE}/results/annotations/pocket_detector_uniprot_validation.json") as f:
        val = json.load(f)

    fig = plt.figure(figsize=(13.8, 4.5))
    gs = GridSpec(1, 3, width_ratios=[1.12, 1.15, 1.15], wspace=0.44)

    ax1 = fig.add_subplot(gs[0])
    clean_ax(ax1)
    d = pock["druggability"].to_numpy()
    bins = np.linspace(0.05, 1.0, 38)
    counts, edges = np.histogram(d, bins=bins)
    mids = 0.5 * (edges[:-1] + edges[1:])
    cols = [TEAL if m >= 0.70 else (BLUE if m >= 0.55 else "#94A3B8") for m in mids]
    ax1.bar(mids, counts / 1000.0, width=(edges[1] - edges[0]) * 0.88, color=cols, alpha=0.88, edgecolor="none", zorder=3)
    ax1.axvline(0.55, color=BLUE, ls="--", lw=1.1, zorder=4)
    ax1.axvline(0.70, color=TEAL, ls="--", lw=1.2, zorder=4)
    ax1.set_ylim(0, 14.8)
    ax1.text(0.53, 13.9, "D ≥ 0.55\n138,163", color=BLUE, fontsize=7.6, fontweight="bold", va="top", ha="right")
    ax1.text(0.72, 14.2, "Prime D ≥ 0.70\n92,636 (56.8%)", color=TEAL, fontsize=7.6, fontweight="bold", va="top", ha="left")
    ax1.set_xlabel("Geometric Pocket Druggability Score ($D_k$)", fontsize=9.0, fontweight="bold")
    ax1.set_ylabel("Detected Pockets (×1,000)", fontsize=9.0, fontweight="bold")
    ax1.set_title("AlphaFold v6 Atlas (21,686 PDBs)", fontsize=9.6, fontweight="bold", color=NAVY, pad=9)
    panel_label(ax1, "a", -0.15, 1.10)

    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2)
    sub = pock[(pock["vol_A3"] >= 40) & (pock["vol_A3"] <= 15000)].sample(min(60000, len(pock)), random_state=42)
    hb = ax2.hexbin(np.log10(sub["vol_A3"]), sub["druggability"], gridsize=34, cmap="YlGnBu", mincnt=5, zorder=3)
    ax2.axhline(0.70, color=TEAL, ls="--", lw=1.1, zorder=4)
    cb = fig.colorbar(hb, ax=ax2, pad=0.02, shrink=0.85)
    cb.set_label("Pocket count", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    ax2.set_xlabel(r"$\log_{10}(\mathrm{Pocket\ Volume}\ [\mathrm{\AA}^3])$", fontsize=9.0, fontweight="bold")
    ax2.set_ylabel("Druggability Score ($D_k$)", fontsize=9.0, fontweight="bold")
    # Secondary top axis converting cubic volume (Å³) -> equivalent spherical linear diameter (Å)
    ax2_top = ax2.twiny()
    ax2_top.set_xlim(ax2.get_xlim())
    diam_ticks = [6, 8, 10, 15, 20, 30]
    vol_ticks = [math.log10((math.pi / 6.0) * (dm ** 3)) for dm in diam_ticks]
    lo_x, hi_x = ax2.get_xlim()
    valid_t = [(vt, f"{dm} Å") for vt, dm in zip(vol_ticks, diam_ticks) if lo_x <= vt <= hi_x]
    ax2_top.set_xticks([t[0] for t in valid_t])
    ax2_top.set_xticklabels([t[1] for t in valid_t], fontsize=7.5, color=TEAL, fontweight="bold")
    ax2_top.set_xlabel("Equiv. Linear Diameter (Å)", fontsize=7.8, color=TEAL, fontweight="bold", labelpad=3)
    ax2_top.spines["right"].set_visible(False)
    ax2.set_title("Volume (Å³) & Diameter vs. Druggability", fontsize=9.3, fontweight="bold", color=NAVY, pad=26)
    panel_label(ax2, "b", -0.20, 1.10)

    ax3 = fig.add_subplot(gs[2])
    clean_ax(ax3)
    metrics = [
        ("Within 6 Å\nof Pocket", val["recall_within_6A_of_pocket"] * 100, TEAL),
        ("Within 6 Å\nof Top-3", val["recall_within_6A_of_top3_pockets"] * 100, BLUE),
        ("Exact Lining\nRecall", val["recall_exact_pocket_lining"] * 100, GREEN),
        ("Residue\nAUROC (×100)", val["residue_auroc_pocket_prox"] * 100, AMBER),
    ]
    ys = np.arange(len(metrics))[::-1]
    for y, (lbl, vv, col) in zip(ys, metrics):
        ax3.barh(y, vv, height=0.54, color=col, alpha=0.88, edgecolor="none", zorder=3)
        txt = f"{vv/100:.3f}" if "AUROC" in lbl else f"{vv:.1f}%"
        ax3.text(vv + 1.8, y, txt, va="center", ha="left", fontsize=8.6, fontweight="bold", color=col)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([m[0] for m in metrics], fontsize=8.2, fontweight="bold")
    ax3.set_xlim(0, 118)
    ax3.set_ylim(-0.95, 3.6)
    ax3.set_xlabel("Validation Score (% or AUROC×100)", fontsize=8.8, fontweight="bold")
    ax3.set_title(f"UniProt Benchmark ({val['n_uniprot_benchmark_proteins']} Proteins, {val['n_curated_site_residues']:,} Sites)",
                  fontsize=9.3, fontweight="bold", color=NAVY, pad=9)
    ax3.text(0.50, 0.03, f"Druggable-pocket enrichment: {val['fold_enrichment_druggable_pocket']:.2f}× over folded background",
             transform=ax3.transAxes, ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.30", facecolor=LIGHTBG, edgecolor="#CBD5E1", lw=0.8))
    panel_label(ax3, "c", -0.22, 1.10)

    save_fig(fig, "fig1_atlas_and_validation")


# ======================================================================
# FIG 2: Exome-Wide Calibration & Full-Exome 3D Permutation Null
# ======================================================================
def make_fig2():
    bip = pd.read_csv(f"{BASE}/results/bipex/bipex_sbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    bip_p = pd.read_csv(f"{BASE}/results/bipex/bipex_sbbmr_perm_null.tsv.gz", sep="\t", low_memory=False)
    epi = pd.read_csv(f"{BASE}/results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", sep="\t", low_memory=False)
    epi = epi[epi["group"] == "EPI"]
    ibd = pd.read_csv(f"{BASE}/results/ibd/ibd_sbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    ibd = ibd[ibd["group"] == "IBD"]
    hgt = pd.read_csv(f"{BASE}/results/height/height_sbgmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    hgt_p = pd.read_csv(f"{BASE}/results/height/height_sbgmr_perm_null.tsv.gz", sep="\t", low_memory=False)

    fig = plt.figure(figsize=(13.4, 4.6))
    gs = GridSpec(1, 3, width_ratios=[1.25, 1.15, 1.10], wspace=0.32)

    ax1 = fig.add_subplot(gs[0])
    clean_ax(ax1)
    cohorts = [
        ("Bipolar (BipEx v2)", bip, BLUE),
        ("Epilepsy (Epi25 EPI)", epi, PURPLE),
        ("IBD (Combined)", ibd, CORAL),
        ("Standing Height (sBGMR)", hgt, GREEN),
    ]
    edges = np.geomspace(25, 4000, 12)
    mids = np.sqrt(edges[:-1] * edges[1:])
    for lbl, df, col in cohorts:
        sub = df[df["n_spatial_candidates"] >= 1]
        meds, p95s, xs = [], [], []
        for lo, hi, m in zip(edges[:-1], edges[1:], mids):
            b = sub[(sub["n_variants"] >= lo) & (sub["n_variants"] < hi)]["log10_BF_spatial_cond"]
            if len(b) >= 15:
                xs.append(m); meds.append(float(b.median())); p95s.append(float(b.quantile(0.95)))
        ax1.plot(xs, meds, "-o", ms=3.5, lw=1.8, color=col, label=lbl, zorder=4)
        ax1.plot(xs, p95s, "--", lw=0.9, color=col, alpha=0.45, zorder=3)
    ax1.axhline(0.0, color="#475569", ls=":", lw=0.9)
    ax1.axhline(2.0, color=CORAL, ls="--", lw=1.0, alpha=0.7)
    ax1.text(30, 2.08, "Discovery threshold (log10 BF = 2.0)", color=CORAL, fontsize=7.5, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_ylim(-0.6, 2.4)
    ax1.set_xlabel("LD-Pruned Coding Variants per Gene ($n_g$, log scale)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel(r"Conditional 3D $\log_{10}\mathrm{BF}_{\mathrm{cond}}$ (Median & 95th)", fontsize=8.8, fontweight="bold")
    ax1.set_title("Length-Invariant Calibration (0 Giant FPs)", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="center left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92)
    panel_label(ax1, "a", -0.15, 1.09)

    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2)
    for lbl, obs_df, perm_df, col in [
        ("Bipolar Obs (sBBMR cond)", bip, None, BLUE),
        ("Bipolar 3D-Perm Null", None, bip_p, "#93C5FD"),
        ("Height Obs (sBGMR-RE cond)", hgt, None, GREEN),
        ("Height 3D-Perm Null (RE)", None, hgt_p, "#86EFAC"),
    ]:
        df = obs_df if obs_df is not None else perm_df
        sub_df = df[df["n_spatial_candidates"] >= 1] if "n_spatial_candidates" in df.columns else df
        vals = np.sort(sub_df["log10_BF_spatial_cond"].dropna().to_numpy())[::-1]
        n = len(vals)
        exp_x = -np.log10((np.arange(1, n + 1)) / (n + 1.0))
        ls = "-" if obs_df is not None else "--"
        lw = 1.9 if obs_df is not None else 1.5
        ax2.plot(exp_x, np.clip(vals, -0.8, 5.0), ls, lw=lw, color=col, label=lbl, zorder=4 if obs_df is not None else 3)
    with open(f"{BASE}/results/height/height_spatial_summary.json") as f:
        h_summ = json.load(f)
    h_perm_n = int(h_summ["perm_null"]["perm_n_spatial_cond_ge2"])
    h_perm_tot = int(h_summ["perm_null"]["n_genes_3d_permuted"])
    h_perm_fpr = h_perm_n / max(h_perm_tot, 1)
    ax2.axhline(2.0, color=CORAL, ls="--", lw=1.0, alpha=0.7)
    ax2.set_xlim(0, 4.4)
    ax2.set_ylim(-0.6, 5.1)
    ax2.set_xlabel(r"Expected Tail Rank $-\log_{10}(\mathrm{rank}/N)$", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel(r"Conditional 3D $\log_{10}\mathrm{BF}_{\mathrm{cond}}$", fontsize=8.8, fontweight="bold")
    ax2.set_title("Observed vs. 3D Coordinate-Permutation Null", fontsize=9.6, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(loc="upper left", fontsize=7.0, frameon=True, facecolor="white")
    ax2.text(0.04, 0.62,
             f"Perm Cond FPR (≥2.0):\nBipolar:  0/17,869 (0.0000)\nEpilepsy: 0/16,933 (0.0000)\nIBD:      0/16,909 (0.0000)\nHeight:   {h_perm_n}/{h_perm_tot:,} ({h_perm_fpr:.4f})",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6.9, family="monospace", zorder=6,
             bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#CBD5E1", alpha=0.96))
    panel_label(ax2, "b", -0.19, 1.09)

    ax3 = fig.add_subplot(gs[2])
    clean_ax(ax3)
    cat = pd.read_csv(f"{BASE}/results/annotations/all_traits_spatial_pocket_binder_catalog.tsv", sep="\t", low_memory=False)
    sub = cat.dropna(subset=["top_pocket_BF", "top_pocket_BF_lovo"]).drop_duplicates(["trait", "gene_name"])
    t_cols = {"Bipolar_Disorder": BLUE, "Epilepsy": PURPLE, "IBD": CORAL, "Standing_Height": GREEN}
    t_lbls = {"Bipolar_Disorder": "Bipolar", "Epilepsy": "Epilepsy", "IBD": "IBD", "Standing_Height": "Height"}
    for tr, col in t_cols.items():
        s = sub[sub["trait"] == tr]
        ax3.scatter(np.clip(s["top_pocket_BF"], 0, 15), np.clip(s["top_pocket_BF_lovo"], -1, 15),
                    s=28, color=col, alpha=0.80, edgecolors="white", lw=0.4, label=t_lbls[tr], zorder=4)
    ax3.plot([0, 15], [0, 15], ":", color=SLATE, lw=0.9)
    ax3.axhline(1.5, color=TEAL, ls="--", lw=1.0)
    ax3.text(15.2, 1.78, "Multi-allele LOVO ≥ 1.5", ha="right", color=TEAL, fontsize=7.3, fontweight="bold")
    annot_g = {"SHANK1": (-2.4, 3.0), "GRIN1": (2.5, 1.4), "MINDY2": (3.0, -1.7), "SEL1L": (3.2, -0.3),
               "PCSK5": (-3.0, 1.1), "PTPN11": (-3.6, -0.8), "FGFR3": (-3.5, -1.2)}
    for gn, (dx, dy) in annot_g.items():
        r = sub[sub["gene_name"] == gn]
        if len(r) > 0:
            x0 = min(14.8, float(r.iloc[0]["top_pocket_BF"]))
            y0 = min(14.8, float(r.iloc[0]["top_pocket_BF_lovo"]))
            ax3.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.2, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.6))
    ax3.set_xlim(0, 15.5)
    ax3.set_ylim(-1.2, 15.5)
    ax3.set_xlabel(r"Top Pocket $\log_{10}\mathrm{BF}$ (capped at 15)", fontsize=8.8, fontweight="bold")
    ax3.set_ylabel(r"Leave-One-Variant-Out $\log_{10}\mathrm{BF}_{\mathrm{LOVO}}$", fontsize=8.8, fontweight="bold")
    ax3.set_title("LOVO Multi-Allele 3D Convergence Filter", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax3.legend(loc="upper left", fontsize=7.4, frameon=True, facecolor="white")
    panel_label(ax3, "c", -0.15, 1.09)

    save_fig(fig, "fig2_calibration_and_perm_null")


# ======================================================================
# FIG 3: Bipolar Disorder (BipEx v2) 3D Spatial Discoveries & Clear Pockets
# ======================================================================
def make_fig3():
    b1 = pd.read_csv(f"{BASE}/results/bipex/bipex_sbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    b01 = pd.read_csv(f"{BASE}/results/bipex/bipex_sbbmr_af0001_genes.tsv.gz", sep="\t", low_memory=False)

    fig = plt.figure(figsize=(13.8, 8.2))
    gs = GridSpec(2, 6, height_ratios=[1.02, 1.12], hspace=0.34, wspace=0.44)

    ax1 = fig.add_subplot(gs[0, :3])
    clean_ax(ax1)
    b1["best_3d"] = np.maximum.reduce([
        b1["log10_BF_spatial_pocket"].fillna(-1),
        b1["log10_BF_pocket_sev"].fillna(-1),
        b1["log10_BF_spatial_cond"].fillna(-1),
        b1["log10_BF_global_pocket_sev"].fillna(-1),
        b1["log10_BF_spatial_GP"].fillna(-1),
    ])
    sub = b1[b1["n_spatial_candidates"] >= 1].copy()
    rescued = (sub["log10_BF_nonspatial"] < 2.0) & (sub["best_3d"] >= 2.0)
    both = (sub["log10_BF_nonspatial"] >= 2.0) & (sub["best_3d"] >= 2.0)
    bg = ~(rescued | both)

    ax1.axvspan(-1.6, 2.0, ymin=0.46, ymax=1.0, color="#F0FDFA", alpha=0.85, zorder=1)
    ax1.scatter(np.clip(sub.loc[bg, "log10_BF_nonspatial"], -1.5, 8.5), np.clip(sub.loc[bg, "best_3d"], -0.8, 4.5),
                s=6, color="#CBD5E1", alpha=0.55, edgecolors="none", zorder=2)
    ax1.scatter(np.clip(sub.loc[both, "log10_BF_nonspatial"], -1.5, 8.5), np.clip(sub.loc[both, "best_3d"], -0.8, 4.5),
                s=46, color=BLUE, edgecolors="white", lw=0.6, label="Established + 3D Pocket (≥2)", zorder=4)
    ax1.scatter(np.clip(sub.loc[rescued, "log10_BF_nonspatial"], -1.5, 8.5), np.clip(sub.loc[rescued, "best_3d"], -0.8, 4.5),
                s=58, marker="s", color=TEAL, edgecolors=NAVY, lw=0.7, label="3D Rescued Missed Opportunities (n=18)", zorder=5)
    ax1.axvline(2.0, color=SLATE, ls="--", lw=0.9)
    ax1.axhline(2.0, color=TEAL, ls="--", lw=1.0)
    ax1.text(-1.35, 4.18, "Rescued by 3D Structure\n(Missed by Non-Spatial & Portal)", color=TEAL, fontsize=7.8, fontweight="bold")

    labels = {
        "SPTBN4": (-0.55, 0.50), "CTSS": (0.35, 0.12), "SIMC1": (0.62, 0.40),
        "ADAM10": (0.35, 0.52), "ATP2B2": (0.30, 0.25), "SHANK1": (0.35, 0.35),
        "SLC8A2": (0.30, 0.40), "ATP2A2": (0.35, -0.45), "HDAC3": (0.35, -0.45),
        "HPD": (-0.65, -0.55), "PRMT8": (0.22, -0.55),
    }
    for gn, (dx, dy) in labels.items():
        r = sub[sub["gene_name"] == gn]
        if len(r) > 0:
            x0 = float(r.iloc[0]["log10_BF_nonspatial"])
            y0 = float(r.iloc[0]["best_3d"])
            if gn == "HPD":
                y0 = max(y0, float(r.iloc[0]["log10_BF_spatial_pocket"]))
            ax1.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.4, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6))

    ax1.set_xlim(-1.5, 8.5)
    ax1.set_ylim(-0.6, 4.55)
    ax1.set_xlabel(r"Non-Spatial Meta-Regression $\log_{10}\mathrm{BF}_{\mathrm{joint}}$", fontsize=9.0, fontweight="bold")
    ax1.set_ylabel(r"Best 3D Spatial $\log_{10}\mathrm{BF}$", fontsize=9.0, fontweight="bold")
    ax1.set_title("Bipolar Disorder (BipEx v2: 64.4k Cases / 168.1k Ctrls)", fontsize=9.5, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white")
    panel_label(ax1, "a", -0.12, 1.08)

    ax2 = fig.add_subplot(gs[0, 3:])
    clean_ax(ax2)
    top8 = b01.sort_values("log10_BF_global_pocket_sev", ascending=False).head(8).iloc[::-1]
    ys = np.arange(len(top8))
    bar_cols = [TEAL if r["log10_BF_nonspatial"] < 2.0 else BLUE for _, r in top8.iterrows()]
    ax2.barh(ys, top8["log10_BF_global_pocket_sev"], height=0.62, color=bar_cols, alpha=0.90, zorder=3)
    ax2.axvline(2.0, color=CORAL, ls="--", lw=1.0, zorder=4)
    bio_notes = {
        "ATP2B2": "PMCA2 Ca²⁺ pump",
        "SPTBN4": "AIS spectrin (RESCUED)",
        "SHANK1": "PSD 1,016 Å³ cavity",
        "SLC8A2": "NCX2 Ca²⁺ exchanger",
        "ATP2A2": "SERCA2 1,984 Å³ Ca²⁺",
        "ADAM10": "Zn²⁺ protease (RESCUED)",
    }
    for y, (_, r) in zip(ys, top8.iterrows()):
        gn = str(r["gene_name"])
        v = float(r["log10_BF_global_pocket_sev"])
        note = bio_notes.get(gn, f"D={r['top_pocket_druggability']:.2f}")
        ax2.text(v + 0.07, y, f"+{v:.2f}  ({note})", va="center", ha="left", fontsize=7.6,
                 fontweight=("bold" if gn in bio_notes else "normal"), color=NAVY)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([f"${g}$" for g in top8["gene_name"]], fontsize=8.8, fontweight="bold")
    ax2.set_xlim(0, 5.2)
    ax2.set_xlabel(r"Global Druggable-Pocket × AlphaMissense $\log_{10}\mathrm{BF}$ (AF $\leq 10^{-4}$)", fontsize=8.6, fontweight="bold")
    ax2.set_title("Top 6 Exome Hits Are All Synaptic / Ca²⁺ / Protease Genes", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    panel_label(ax2, "b", -0.16, 1.08)

    # Bottom row (c, d, e): Crystal-clear zoomed 3D pocket views with driving mutations & equivalent diameters
    ax3 = fig.add_subplot(gs[1, 0:2])
    render_3d_panel_clear(
        ax3, "bipolar_SPTBN4", "SPTBN4 (Rescued AIS)",
        "Pocket×AM +2.97 | 1,400 Å³ (13.9 Å Ø)",
        border_col=TEAL, pocket_zoom_radius=28.0, max_var_labels=3, yaw_nudge=0.15,
    )
    panel_label(ax3, "c", -0.05, 1.09)

    ax4 = fig.add_subplot(gs[1, 2:4])
    render_3d_panel_clear(
        ax4, "bipolar_SHANK1", "SHANK1 (191-aa Pocket)",
        "1,016 Å³ (12.5 Å Ø) | D=0.83 | LOVO +2.77",
        border_col=AMBER, pocket_zoom_radius=26.0, max_var_labels=3, yaw_nudge=0.20,
    )
    panel_label(ax4, "d", -0.05, 1.09)

    ax5 = fig.add_subplot(gs[1, 4:6])
    render_3d_panel_clear(
        ax5, "bipolar_ADAM10", "ADAM10 (Rescued Zn²⁺)",
        "Catalytic Zn²⁺ Pocket | Aderbasib",
        border_col=CORAL, pocket_zoom_radius=26.0, active_site_label="Zn²⁺ 173/383/387", max_var_labels=3, yaw_nudge=0.35,
    )
    panel_label(ax5, "e", -0.05, 1.09)

    add_3d_legend_bar(fig, is_quant=False)
    save_fig(fig, "fig3_bipolar_spatial_discoveries")


# ======================================================================
# FIG 4: Epilepsy (Epi25) & Inflammatory Bowel Disease (IBD) Clear Rescues
# ======================================================================
def make_fig4():
    epi = pd.read_csv(f"{BASE}/results/epi25/epi25_sbbmr_af0001_genes.tsv.gz", sep="\t", low_memory=False)
    epi1 = pd.read_csv(f"{BASE}/results/epi25/epi25_sbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    epi_all = pd.concat([epi, epi1], ignore_index=True)
    epi_all["best_3d"] = np.maximum.reduce([
        epi_all["log10_BF_spatial_pocket"].fillna(-1),
        epi_all["log10_BF_pocket_sev"].fillna(-1),
        epi_all["log10_BF_spatial_cond"].fillna(-1),
        epi_all["log10_BF_global_pocket_sev"].fillna(-1),
        epi_all["log10_BF_spatial_GP"].fillna(-1),
    ])
    epi_best = epi_all.sort_values("best_3d", ascending=False).drop_duplicates("gene_name")

    ibd1 = pd.read_csv(f"{BASE}/results/ibd/ibd_sbbmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    ibd01 = pd.read_csv(f"{BASE}/results/ibd/ibd_sbbmr_af0001_genes.tsv.gz", sep="\t", low_memory=False)
    ibd_all = pd.concat([ibd1, ibd01], ignore_index=True)
    ibd_all["best_3d"] = np.maximum.reduce([
        ibd_all["log10_BF_spatial_pocket"].fillna(-1),
        ibd_all["log10_BF_pocket_sev"].fillna(-1),
        ibd_all["log10_BF_spatial_cond"].fillna(-1),
        ibd_all["log10_BF_global_pocket_sev"].fillna(-1),
        ibd_all["log10_BF_spatial_GP"].fillna(-1),
    ])
    ibd_best = ibd_all.sort_values("best_3d", ascending=False).drop_duplicates("gene_name")

    fig = plt.figure(figsize=(13.8, 8.3))
    gs = GridSpec(2, 4, height_ratios=[1.02, 1.12], hspace=0.35, wspace=0.26)

    ax1 = fig.add_subplot(gs[0, :2])
    clean_ax(ax1)
    resc_e = (epi_best["log10_BF_nonspatial"] < 2.0) & (epi_best["best_3d"] >= 2.0)
    both_e = (epi_best["log10_BF_nonspatial"] >= 2.0) & (epi_best["best_3d"] >= 2.0)
    bg_e = ~(resc_e | both_e)
    ax1.axvspan(-1.2, 2.0, ymin=0.33, ymax=1.0, color="#F5F3FF", alpha=0.85, zorder=1)
    ax1.scatter(np.clip(epi_best.loc[bg_e, "log10_BF_nonspatial"], -1.1, 12), np.clip(epi_best.loc[bg_e, "best_3d"], -0.4, 6.8),
                s=5, color="#CBD5E1", alpha=0.5, edgecolors="none", zorder=2)
    ax1.scatter(np.clip(epi_best.loc[both_e, "log10_BF_nonspatial"], -1.1, 12), np.clip(epi_best.loc[both_e, "best_3d"], -0.4, 6.8),
                s=38, color=BLUE, edgecolors="white", lw=0.5, label="Fine-mapped Epilepsy Loci", zorder=4)
    ax1.scatter(np.clip(epi_best.loc[resc_e, "log10_BF_nonspatial"], -1.1, 12), np.clip(epi_best.loc[resc_e, "best_3d"], -0.4, 6.8),
                s=50, marker="s", color=PURPLE, edgecolors=NAVY, lw=0.6, label="3D Rescued (incl. 7 Mendelian + MINDY2)", zorder=5)
    ax1.axvline(2.0, color=SLATE, ls="--", lw=0.9)
    ax1.axhline(2.0, color=PURPLE, ls="--", lw=1.0)
    e_lbls = {"GRIN1": (0.9, 1.55), "MINDY2": (1.2, 0.75), "IRF2BPL": (-1.25, 1.90),
              "KCNT1": (0.9, -0.95), "SCN8A": (1.4, -0.25), "SETD1B": (1.3, 0.15),
              "SLC2A1": (0.3, 0.35), "CACNA1A": (0.3, 0.4), "SLC6A1": (-1.8, 0.55), "SCN1A": (-2.0, -0.6)}
    for gn, (dx, dy) in e_lbls.items():
        r = epi_best[epi_best["gene_name"] == gn]
        if len(r) > 0:
            x0 = min(11.8, float(r.iloc[0]["log10_BF_nonspatial"]))
            y0 = min(6.6, float(r.iloc[0]["best_3d"]))
            ax1.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.2, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55))
    ax1.set_xlim(-1.1, 12.2)
    ax1.set_ylim(-0.4, 7.0)
    ax1.set_xlabel(r"Non-Spatial $\log_{10}\mathrm{BF}_{\mathrm{joint}}$ (capped at 12)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel(r"Best 3D Spatial $\log_{10}\mathrm{BF}$", fontsize=8.8, fontweight="bold")
    ax1.set_title("Epilepsy (Epi25: EPI, DEE, GGE, NAFE)", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")
    panel_label(ax1, "a", -0.12, 1.08)

    ax2 = fig.add_subplot(gs[0, 2:])
    clean_ax(ax2)
    resc_i = (ibd_best["log10_BF_nonspatial"] < 2.0) & (ibd_best["best_3d"] >= 2.0)
    both_i = (ibd_best["log10_BF_nonspatial"] >= 2.0) & (ibd_best["best_3d"] >= 2.0)
    bg_i = ~(resc_i | both_i)
    ax2.axvspan(-1.2, 2.0, ymin=0.47, ymax=1.0, color="#FEF2F2", alpha=0.85, zorder=1)
    ax2.scatter(np.clip(ibd_best.loc[bg_i, "log10_BF_nonspatial"], -1.1, 12), np.clip(ibd_best.loc[bg_i, "best_3d"], -0.5, 4.5),
                s=5, color="#CBD5E1", alpha=0.5, edgecolors="none", zorder=2)
    ax2.scatter(np.clip(ibd_best.loc[both_i, "log10_BF_nonspatial"], -1.1, 12), np.clip(ibd_best.loc[both_i, "best_3d"], -0.5, 4.5),
                s=38, color=BLUE, edgecolors="white", lw=0.5, label="Fine-mapped IBD Targets", zorder=4)
    ax2.scatter(np.clip(ibd_best.loc[resc_i, "log10_BF_nonspatial"], -1.1, 12), np.clip(ibd_best.loc[resc_i, "best_3d"], -0.5, 4.5),
                s=50, marker="s", color=CORAL, edgecolors=NAVY, lw=0.6, label="3D Rescued CD / UC / IBD Pockets", zorder=5)
    ax2.axvline(2.0, color=SLATE, ls="--", lw=0.9)
    ax2.axhline(2.0, color=CORAL, ls="--", lw=1.0)
    i_lbls = {"SEL1L": (1.3, 0.65), "WDR81": (-0.65, 0.90), "SF3B1": (1.4, 0.15), "MUC6": (0.85, 0.60),
              "AGMAT": (-0.65, -0.75), "CYP3A5": (0.90, -0.65), "SERPIND1": (0.25, -0.95),
              "NOD2": (-1.9, 0.35), "SBNO2": (-1.8, -0.50), "PLCG1": (0.45, 0.30)}
    for gn, (dx, dy) in i_lbls.items():
        r = ibd_best[ibd_best["gene_name"] == gn]
        if len(r) > 0:
            x0 = min(11.8, float(r.iloc[0]["log10_BF_nonspatial"]))
            y0 = min(4.35, float(r.iloc[0]["best_3d"]))
            ax2.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.2, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55))
    ax2.set_xlim(-1.1, 12.2)
    ax2.set_ylim(-0.4, 4.55)
    ax2.set_xlabel(r"Non-Spatial $\log_{10}\mathrm{BF}_{\mathrm{joint}}$ (capped at 12)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel(r"Best 3D Spatial $\log_{10}\mathrm{BF}$", fontsize=8.8, fontweight="bold")
    ax2.set_title("Inflammatory Bowel Disease (IBD, CD, UC)", fontsize=9.8, fontweight="bold", color=NAVY, pad=8)
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white")
    panel_label(ax2, "b", -0.12, 1.08)

    # Bottom row (c, d, e, f): Crystal-clear pocket-domain 3D renders with driving mutations & diameters
    specs = [
        ("epilepsy_GRIN1", "GRIN1 (DEE • Rescued)", "1,496 Å³ (14.2 Å Ø) Glycine", PURPLE, "c", 28.0, "Gly688/516", 3),
        ("epilepsy_MINDY2", "MINDY2 (Novel DUB)", "472 Å³ (9.7 Å Ø) White-Space", AMBER, "d", 24.0, "Cys266/His448", 3),
        ("ibd_SEL1L", "SEL1L (CD • Rescued)", "Paneth ERAD | pSev +3.27", CORAL, "e", 25.0, "", 3),
        ("ibd_NOD2", "NOD2 (IBD • ADP Site)", "2,008 Å³ (15.7 Å Ø) Walker-A", TEAL, "f", 28.0, "ADP 239/252", 3),
    ]
    for col_idx, (key, t1, t2, bcol, pl, zrad, asite, mvl) in enumerate(specs):
        axi = fig.add_subplot(gs[1, col_idx])
        render_3d_panel_clear(
            axi, key, t1, t2, border_col=bcol, compact=True,
            pocket_zoom_radius=zrad, active_site_label=asite, max_var_labels=mvl,
        )
        panel_label(axi, pl, -0.06, 1.09)

    add_3d_legend_bar(fig, is_quant=False)
    save_fig(fig, "fig4_epilepsy_and_ibd_spatial")


# ======================================================================
# FIG 5: Standing Height Exact Closed-Form sBGMR-RE & Opposing Polarity
# ======================================================================
def make_fig5():
    h = pd.read_csv(f"{BASE}/results/height/height_sbgmr_af001_genes.tsv.gz", sep="\t", low_memory=False)
    h["best_3d"] = np.maximum.reduce([
        h["log10_BF_spatial_pocket"].fillna(-1),
        h["log10_BF_pocket_sev"].fillna(-1),
        h["log10_BF_spatial_cond"].fillna(-1),
        h["log10_BF_global_pocket_sev"].fillna(-1),
        h["log10_BF_spatial_GP"].fillna(-1),
    ])

    fig = plt.figure(figsize=(13.8, 8.6))
    gs = GridSpec(2, 6, height_ratios=[1.00, 1.18], hspace=0.34, wspace=0.44)

    ax1 = fig.add_subplot(gs[0, :3])
    clean_ax(ax1)
    resc = h["spatial_discovery_rescued"] == True
    n_resc = int(resc.sum())
    n_resc_lovo = int((resc & (h["top_pocket_BF_lovo"].fillna(-99) >= 1.5)).sum())
    opp = h["has_opposing_pockets"] == True
    n_opp = int(opp.sum())
    bg = ~(resc | opp)
    ax1.axvspan(-1.8, 2.0, ymin=0.45, ymax=1.0, color="#ECFDF5", alpha=0.85, zorder=1)
    ax1.scatter(np.clip(h.loc[bg, "log10_BF_nonspatial"], -1.6, 45), np.clip(h.loc[bg, "log10_BF_spatial_cond"], -1.0, 5.0),
                s=5, color="#CBD5E1", alpha=0.5, edgecolors="none", zorder=2)
    ax1.scatter(np.clip(h.loc[resc, "log10_BF_nonspatial"], -1.6, 45), np.clip(h.loc[resc, "log10_BF_spatial_cond"], -1.0, 5.0),
                s=46, marker="s", color=GREEN, edgecolors=NAVY, lw=0.6, label=f"3D Rescued (n={n_resc}; {n_resc_lovo} LOVO≥1.5)", zorder=5)
    ax1.scatter(np.clip(h.loc[opp, "log10_BF_nonspatial"], -1.6, 45), np.clip(h.loc[opp, "log10_BF_spatial_cond"], -1.0, 5.0),
                s=54, marker="D", color=AMBER, edgecolors=NAVY, lw=0.6, label=f"Opposing-Polarity Pockets (n={n_opp})", zorder=6)
    ax1.axvline(2.0, color=SLATE, ls="--", lw=0.9)
    ax1.axhline(2.0, color=GREEN, ls="--", lw=1.0)
    h_lbls = {
        "PCSK5": (2.2, 0.25), "ASH1L": (2.4, 0.55), "NOG": (3.2, 0.10), "PTCH1": (3.0, -0.45),
        "LOX": (2.8, -0.55), "UHRF1": (2.5, -0.80), "GPSM2": (1.6, -0.55),
        "FGFR3": (2.2, 0.35), "FBN1": (2.0, 0.40), "PTPN11": (-8.5, 0.35), "NPR2": (-7.5, -0.45),
        "SHOX": (2.0, -0.35), "TGFB3": (2.0, 0.40),
    }
    for gn, (dx, dy) in h_lbls.items():
        r = h[h["gene_name"] == gn]
        if len(r) > 0:
            x0 = min(44.0, float(r.iloc[0]["log10_BF_nonspatial"]))
            y0 = min(4.8, float(r.iloc[0]["log10_BF_spatial_cond"]))
            ax1.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.2, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.55))
    ax1.set_xlim(-1.6, 46.0)
    ax1.set_ylim(-0.9, 5.1)
    ax1.set_xlabel(r"Non-Spatial Gaussian $\log_{10}\mathrm{BF}_{\mathrm{joint}}$ (capped at 45)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel(r"Conditional 3D Gain $\log_{10}\mathrm{BF}_{\mathrm{cond}}$ (sBGMR-RE)", fontsize=8.8, fontweight="bold")
    ax1.set_title("Standing Height (826k WES • Random-Effects sBGMR-RE)", fontsize=9.4, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)
    panel_label(ax1, "a", -0.12, 1.08)

    ax2 = fig.add_subplot(gs[0, 3:])
    clean_ax(ax2)
    spotlight_genes = ["PCSK5", "PTPN11", "FGFR3", "FBN1", "NPR2", "ASH1L", "NOG", "PTCH1", "KMT2A", "LOX"]
    sub_b = h[h["gene_name"].isin(spotlight_genes)].drop_duplicates("gene_name")
    sub_b = sub_b.set_index("gene_name").loc[spotlight_genes].reset_index().iloc[::-1]
    ys = np.arange(len(sub_b))
    vals = sub_b["log10_BF_spatial_cond"].to_numpy()
    bcols = [GREEN if r["log10_BF_nonspatial"] < 2.0 else (AMBER if r["has_opposing_pockets"] else BLUE) for _, r in sub_b.iterrows()]
    ax2.barh(ys, vals, height=0.62, color=bcols, alpha=0.90, zorder=3)
    ax2.axvline(2.0, color=CORAL, ls="--", lw=0.9, alpha=0.7)
    for y, (_, r), v in zip(ys, sub_b.iterrows(), vals):
        raw_v = float(r["log10_BF_spatial_cond"])
        lv = float(r["top_pocket_BF_lovo"]) if pd.notna(r["top_pocket_BF_lovo"]) else float("nan")
        tag = "RESCUED" if r["log10_BF_nonspatial"] < 2.0 else ("OPPOSING" if r["has_opposing_pockets"] else "BOOSTED")
        lvs = f", LOVO +{lv:.1f}" if np.isfinite(lv) and lv >= 1.5 else ""
        ax2.text(v + 0.08, y, f"+{raw_v:.2f} ({tag}{lvs})", va="center", ha="left", fontsize=7.0, fontweight="bold", color=NAVY)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([f"${g}$" for g in sub_b["gene_name"]], fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 7.6)
    ax2.set_xlabel(r"Conditional 3D Gain $\log_{10}\mathrm{BF}_{\mathrm{cond}}$ (sBGMR-RE)", fontsize=8.6, fontweight="bold")
    ax2.set_title("Top Calibrated 3D Gains: Rescued vs. Opposing-Polarity", fontsize=9.6, fontweight="bold", color=NAVY, pad=8)
    panel_label(ax2, "b", -0.15, 1.08)

    # Bottom row (c, d, e): Crystal-clear 3D renders of PCSK5 (rescued #1), NPR2 (vosoritide opposing), FGFR3 (activating vs LoF)
    ax3 = fig.add_subplot(gs[1, 0:2])
    render_3d_panel_clear(
        ax3, "height_PCSK5", "PCSK5 (#1 Cond • Rescued)",
        "2,056 Å³ (15.8 Å Ø) | Cond +4.29 | LOVO +8.71",
        is_quant=True, border_col=GREEN, pocket_zoom_radius=34.0,
        active_site_label="Triad D171/H212", max_var_labels=3, yaw_nudge=0.20,
    )
    panel_label(ax3, "c", -0.05, 1.09)

    ax4 = fig.add_subplot(gs[1, 2:4])
    render_3d_panel_clear(
        ax4, "height_NPR2", "NPR2 (Vosoritide • Opposing)",
        "784 Å³ (11.4 Å Ø) | D=0.91 | LOVO +11.03",
        is_quant=True, border_col=AMBER, pocket_zoom_radius=30.0,
        active_site_label="ATP/CNP Site", max_var_labels=3, yaw_nudge=0.20,
    )
    panel_label(ax4, "d", -0.05, 1.09)

    ax5 = fig.add_subplot(gs[1, 4:6])
    render_3d_panel_clear(
        ax5, "height_FGFR3", "FGFR3 (Activating vs. LoF)",
        "Cond +3.21 | G380R (−SD) vs. Kinase (+SD)",
        is_quant=True, border_col=TEAL, pocket_zoom_radius=None, show_opposing_tall=True,
        active_site_label="Kinase ATP 478–508", max_var_labels=3, yaw_nudge=0.25,
    )
    panel_label(ax5, "e", -0.05, 1.09)

    add_3d_legend_bar(fig, is_quant=True)
    save_fig(fig, "fig5_standing_height_sbgmr")


# ======================================================================
# FIG 6: Cross-Trait Small-Molecule Binder & White-Space Pocket Atlas
# ======================================================================
def make_fig6():
    cat = pd.read_csv(f"{BASE}/results/annotations/all_traits_spatial_pocket_binder_catalog.tsv", sep="\t", low_memory=False)
    cat["best_3d"] = np.maximum.reduce([
        cat["log10_BF_spatial_pocket"].fillna(-1),
        cat["log10_BF_pocket_sev"].fillna(-1),
        cat["log10_BF_spatial_cond"].fillna(-1),
        cat["log10_BF_global_pocket_sev"].fillna(-1),
        cat["log10_BF_spatial_GP"].fillna(-1),
    ])
    uniq = cat.sort_values("best_3d", ascending=False).drop_duplicates(["trait", "gene_name"])

    fig = plt.figure(figsize=(14.0, 5.0))
    gs = GridSpec(1, 3, width_ratios=[1.22, 0.92, 1.42], wspace=0.42)

    ax1 = fig.add_subplot(gs[0])
    clean_ax(ax1)
    class_styles = [
        ("Approved Drug Target (Repurposing / Precision Pocket)", GREEN, "D", 54, "Approved Drug"),
        ("Clinical / Chemical-Probe Liganded Target", AMBER, "^", 46, "Clinical / Probe"),
        ("Unliganded Prime Druggable Pocket (White-Space Binder)", TEAL, "o", 40, "White-Space Prime (D≥0.70)"),
        ("Unliganded Moderate / Allosteric Pocket", BLUE, "s", 26, "Moderate / Allosteric"),
        ("Cryptic / PPI / Structural Target", "#94A3B8", "o", 18, "Cryptic / PPI"),
    ]
    ax1.axvspan(0.70, 1.0, ymin=0.14, ymax=1.0, color="#F0FDFA", alpha=0.75, zorder=1)
    for cls, col, mk, sz, lbl in class_styles:
        s = uniq[uniq["binder_tractability_class"] == cls]
        ax1.scatter(s["top_pocket_druggability"], np.clip(s["best_3d"], 0, 14),
                    s=sz, marker=mk, color=col, alpha=0.88, edgecolors="white", lw=0.45, label=lbl, zorder=4)
    ax1.axvline(0.70, color=TEAL, ls="--", lw=1.0)
    ax1.axhline(2.0, color=SLATE, ls="--", lw=0.9)

    callouts = {
        "PTPN11": (-0.23, -1.2), "NPR2": (-0.18, 1.1), "PCSK5": (-0.22, 0.8),
        "SLC6A1": (-0.34, 1.0), "MINDY2": (0.02, 1.2), "SHANK1": (0.05, -1.4),
        "SPTBN4": (-0.30, 0.4), "NOD2": (-0.26, 2.5), "HPD": (-0.18, -0.5),
    }
    for gn, (dx, dy) in callouts.items():
        r = uniq[uniq["gene_name"] == gn]
        if len(r) > 0:
            x0 = float(r.iloc[0]["top_pocket_druggability"])
            y0 = min(13.8, float(r.iloc[0]["best_3d"]))
            ax1.annotate(gn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy), fontsize=7.0, fontweight="bold",
                         fontstyle="italic", color=NAVY, arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.5))
    ax1.set_xlim(0.15, 1.02)
    ax1.set_ylim(0.2, 14.8)
    ax1.set_xlabel("Top Pocket Druggability Score ($D_k$)", fontsize=8.8, fontweight="bold")
    ax1.set_ylabel(r"Best 3D Spatial $\log_{10}\mathrm{BF}$ (capped at 14)", fontsize=8.8, fontweight="bold")
    ax1.set_title(f"Druggability vs. 3D Gain ({uniq['gene_name'].nunique()} Genes)", fontsize=9.5, fontweight="bold", color=NAVY, pad=9)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white")
    panel_label(ax1, "a", -0.15, 1.09)

    ax2 = fig.add_subplot(gs[1])
    clean_ax(ax2)
    tr_order = [("Standing_Height", "Standing\nHeight"), ("IBD", "IBD\n(CD/UC)"),
                ("Epilepsy", "Epilepsy\n(Epi25)"), ("Bipolar_Disorder", "Bipolar\n(BipEx v2)")]
    ys = np.arange(len(tr_order))
    lefts = np.zeros(len(tr_order))
    ws_total = 0
    for cls, col, _, _, lbl in class_styles:
        cnts = np.array([int((uniq[(uniq["trait"] == tk) & (uniq["binder_tractability_class"] == cls)]).shape[0]) for tk, _ in tr_order])
        if "White-Space" in cls:
            ws_total = int(cnts.sum())
        ax2.barh(ys, cnts, left=lefts, height=0.56, color=col, alpha=0.90, label=lbl, zorder=3)
        for j, (c, lf) in enumerate(zip(cnts, lefts)):
            if c >= 4:
                ax2.text(lf + c * 0.5, j, str(c), ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)
        lefts += cnts
    ax2.set_yticks(ys)
    ax2.set_yticklabels([t[1] for t in tr_order], fontsize=8.4, fontweight="bold")
    ax2.set_xlabel("Unique Spotlight Genes", fontsize=8.8, fontweight="bold")
    ax2.set_title(f"{ws_total} Unliganded White-Space Pockets", fontsize=9.5, fontweight="bold", color=NAVY, pad=9)
    ax2.set_xlim(0, 65)
    panel_label(ax2, "b", -0.22, 1.09)

    ax3 = fig.add_subplot(gs[2])
    ax3.axis("off")
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.text(0.0, 9.75, "Exact UniProt Active/Binding-Site Co-Localization", fontsize=9.5, fontweight="bold", color=NAVY)
    hits = [
        ("NPR2", "Height", "ATP / CNP Guanylyl", "Vosoritide", GREEN),
        ("PCSK5", "Height", "Subtilisin triad 171", "Probe (12)", AMBER),
        ("PTPN11", "Height", "Cys459 / SHP099", "JAB-3068", AMBER),
        ("DOT1L", "Height", "SAM H3K79 pocket", "Pinometostat", AMBER),
        ("MINDY2", "Epilepsy", "Cys266 / His448", "White-space", TEAL),
        ("GRIN1", "Epilepsy", "Glycine 688 / 732", "Acamprosate", GREEN),
        ("SLC6A1", "Epilepsy", "Na⁺ site 59–62", "Tiagabine", GREEN),
        ("SLC2A1", "Epilepsy", "D-glucose 282–283", "Probe (211)", AMBER),
        ("ADAM10", "Bipolar", "Catalytic Zn²⁺ 173/384", "Aderbasib", AMBER),
        ("ATP2A2", "Bipolar", "Asp351-P / Ca²⁺", "Clinical (8)", AMBER),
        ("NOD2", "IBD", "Walker-A ADP 239/252", "Mifamurtide", GREEN),
        ("PLCG1", "IBD", "Catalytic His335/380", "White-space", TEAL),
    ]
    for i, (g, tr, site, lig, col) in enumerate(hits):
        ry = 8.92 - i * 0.73
        ax3.add_patch(FancyBboxPatch((0.0, ry - 0.24), 9.95, 0.56, boxstyle="round,pad=0.02,rounding_size=0.10",
                                     facecolor=LIGHTBG if i % 2 == 0 else "white", edgecolor="#E2E8F0", lw=0.6))
        ax3.text(0.18, ry + 0.02, g, fontsize=7.8, fontweight="bold", fontstyle="italic", color=NAVY, va="center")
        ax3.text(1.90, ry + 0.02, tr, fontsize=7.0, color=SLATE, va="center")
        ax3.text(3.45, ry + 0.02, site, fontsize=7.1, color="#1E293B", va="center")
        ax3.text(9.80, ry + 0.02, lig, fontsize=7.0, fontweight="bold", color=col, ha="right", va="center")
    panel_label(ax3, "c", -0.05, 1.09)

    save_fig(fig, "fig6_binder_opportunity_atlas")


def main():
    t0 = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(WEB_FIG_DIR, exist_ok=True)
    print("[Step 8] Generating 6 publication figures with crystal-clear 3D pocket renders...", flush=True)
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    print(f"[Step 8 COMPLETE] Generated all 6 publication figures in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
