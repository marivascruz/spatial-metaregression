#!/usr/bin/env python3
"""
3Blue1Brown-Style Mathematical & Structural Animation + Neural Voiceover Generator:
"3D Spatial Bayesian Meta-Regression Uncovers Druggable Binding Pockets
 Across Bipolar Disorder, Epilepsy, Inflammatory Bowel Disease, and Standing Height"

8 Scenes, 1920x1080 @ 24 fps H.264 + AAC (CRF 24 -> compact <55 MB for GitHub Pages):
  1. The 3D Blind Spot — Why 1D gene-burden & flat meta-regression miss localized pockets
  2. AlphaFold v6 Proteome Pocket Atlas — 163,171 cavities across 21,686 structures (96.6% UniProt recall)
  3. Dual-Channel Spatial Meta-Regression Math — sBBMR (Beta-Binomial) + sBGMR (Exact Gaussian)
  4. Calibration & Full-Exome 3D Permutation Null — 0 giant-gene FPs, 0.0000 conditional FPR & LOVO
  5. Bipolar Disorder (BipEx v2) — Rotating 3D SPTBN4, SHANK1, ADAM10 & HPD pockets
  6. Epilepsy (Epi25) & IBD — Rescued Mendelian GRIN1, novel MINDY2 DUB, SEL1L ERAD & NOD2
  7. Standing Height (sBGMR) & Opposing Polarity — Rescued PDE5A sildenafil pocket & FGFR3 (+56.1 gain)
  8. Small-Molecule Binder Discovery Roadmap — Repurposing vs 93 White-Space Prime Druggable Pockets

Strictly never speaks raw alphanumeric gene symbols aloud while rendering exact symbols,
coordinates, pocket volumes, druggability scores, and equations crisply on screen.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import edge_tts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np
from PIL import Image

plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]

BASE = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression"
STRUCT_DIR = f"{BASE}/results/annotations/structures_3d"
STATS_JSON = f"{BASE}/results/annotations/manuscript_verified_stats.json"
OUT_DIR = f"{BASE}/video"
OUT_MP4 = f"{OUT_DIR}/spatial_metaregression_3b1b_explainer.mp4"
WEB_MP4 = f"{BASE}/web/public/video/spatial_metaregression_3b1b_explainer.mp4"
CHAPTERS_JSON = f"{BASE}/web/public/data/video_chapters.json"
PREVIEW_DIR = f"{OUT_DIR}/preview_sheets"

FPS = 24
W_PX, H_PX, DPI = 1920, 1080, 120
VOICE = "en-US-AndrewNeural"
VOICE_RATE = "+4%"

# 3Blue1Brown Palette
BG_DARK   = "#0b0f19"
BG_PANEL  = "#111827"
BG_CARD   = "#0f172a"
GRID_COL  = "#1e293b"
FG_WHITE  = "#f8fafc"
FG_MUTED  = "#94a3b8"
C_CYAN    = "#58C4DD"
C_TEAL    = "#2DD4BF"
C_CORAL   = "#FC6255"
C_GOLD    = "#FACC15"
C_PURPLE  = "#C084FC"
C_EMERALD = "#83C167"
C_BLUE    = "#60A5FA"

# Strict list of alphanumeric gene symbols that must NEVER be spoken aloud
FORBIDDEN_SYMBOLS = (
    r"SPTBN4|SHANK1|ADAM10|ATP2B2|ATP2A2|SLC8A2|HDAC3|NCOR1|PRMT8|PLPPR5|CTSS|HSPA2|"
    r"ADCY5|RBM12|WNK2|HPD|SIMC1|ANK3|TTN|IGLL5|GRIN1|IRF2BPL|KCNT1|SCN8A|SCN2A|SCN1A|"
    r"SETD1B|RHOBTB2|MINDY2|RGS2|AMPD3|CACNA1A|SLC2A1|SLC6A1|STXBP1|TBL1XR1|JMJD4|"
    r"SEL1L|WDR81|AGMAT|SF3B1|CYP3A5|SERPIND1|MUC6|KCNJ15|ADORA1|NOD2|SBNO2|PLCG1|"
    r"TYK2|IL23R|CARD9|XIAP|MAU2|THNSL1|ACOX3|PDE5A|PCSK5|ASH1L|NSD1|ATAD2|ADAMTS2|"
    r"BMP3|BMP6|LIN28B|EFEMP1|TMCO1|NELFA|GNA12|SKP2|STK35|LTBP3|LOX|HHIP|RUNX2|"
    r"SMAD9|EZH1|FGFR3|NPR2|NPR3|SCUBE3|FGF2|GH1|PTPN11|PTCH1|CDK6|DDR2|HTRA1|SMOX|"
    r"SERCA2|PMCA2|NCX2|SHP2|GLUT1|GAT1|NMDA"
)


def smooth(t: float) -> float:
    x = max(0.0, min(1.0, t))
    return x * x * (3.0 - 2.0 * x)


def ramp(t: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if t >= t0 else 0.0
    return smooth((t - t0) / (t1 - t0))


def probe_duration(path: str) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ], text=True).strip()
    return float(out)


def fmt_mmss(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 60}:{s % 60:02d}"


def synth_subbeat(text: str, out_wav: str, pad_after: float = 0.25) -> float:
    forbidden = re.findall(rf"\b(?:{FORBIDDEN_SYMBOLS})\b", text)
    if forbidden:
        raise ValueError(f"Voiceover contains forbidden spoken gene/protein symbol(s): {forbidden}")
    raw_mp3 = out_wav + ".mp3"

    async def _run():
        comm = edge_tts.Communicate(text, VOICE, rate=VOICE_RATE)
        await comm.save(raw_mp3)

    last_err = None
    for attempt in range(5):
        try:
            asyncio.run(_run())
            if os.path.exists(raw_mp3) and os.path.getsize(raw_mp3) > 100:
                break
        except Exception as e:
            last_err = e
            time.sleep(1.0 + attempt * 0.8)
    else:
        raise RuntimeError(f"edge_tts failed after 5 attempts: {last_err}")

    subprocess.check_call([
        "ffmpeg", "-y", "-i", raw_mp3,
        "-af", f"apad=pad_dur={pad_after:.3f}",
        "-ar", "44100", "-ac", "2", out_wav,
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(raw_mp3)
    return probe_duration(out_wav)


def concat_wavs(wav_list: List[str], out_wav: str, lead_in: float = 0.18, tail_out: float = 0.35) -> float:
    lead_wav = out_wav + ".lead.wav"
    tail_wav = out_wav + ".tail.wav"
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={lead_in:.3f}", lead_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "lavfi", "-i", f"anullsrc=r=44100:cl=stereo:d={tail_out:.3f}", tail_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    lst_txt = out_wav + ".txt"
    with open(lst_txt, "w") as f:
        for p in [lead_wav] + wav_list + [tail_wav]:
            f.write(f"file '{p}'\n")
    subprocess.check_call([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", lst_txt, "-c", "copy", out_wav
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for p in [lead_wav, tail_wav, lst_txt]:
        if os.path.exists(p):
            os.remove(p)
    return probe_duration(out_wav)


# ------------------------------------------------------------------
# Shared Blackboard & 3D AlphaFold Rendering Helpers
# ------------------------------------------------------------------
def new_canvas():
    fig = plt.figure(figsize=(16, 9), dpi=DPI, facecolor=BG_DARK)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG_DARK)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    for gx in range(1, 16):
        ax.plot([gx, gx], [0, 9], color=GRID_COL, lw=0.55, alpha=0.30, zorder=0)
    for gy in range(1, 9):
        ax.plot([0, 16], [gy, gy], color=GRID_COL, lw=0.55, alpha=0.30, zorder=0)
    return fig, ax


def draw_card(ax, x, y, w, h, edge=C_CYAN, fill=BG_PANEL, alpha=0.92, lw=1.6, z=2):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor=fill, edgecolor=edge, linewidth=lw, alpha=alpha, zorder=z,
    )
    ax.add_patch(p)
    return p


def draw_header(ax, part_label: str, title: str, subtitle: str = "", alpha: float = 1.0, title_size: float = 22.0):
    ax.text(0.65, 8.50, part_label.upper(), color=C_TEAL, fontsize=11.5, fontweight="bold",
            family="monospace", alpha=alpha, zorder=10)
    ax.text(0.65, 8.03, title, color=FG_WHITE, fontsize=title_size, fontweight="bold", alpha=alpha, zorder=10)
    if subtitle:
        ax.text(0.65, 7.64, subtitle, color=FG_MUTED, fontsize=12.0, alpha=alpha, zorder=10)
    ax.plot([0.65, 15.35], [7.46, 7.46], color=GRID_COL, lw=1.2, alpha=0.8 * alpha, zorder=9)


def draw_protein_3d(
    ax,
    struct: dict,
    x0: float,
    y0: float,
    w: float,
    h: float,
    yaw: float = 0.6,
    pitch: float = 0.28,
    alpha: float = 1.0,
    is_quant: bool = False,
    highlight_title: str = "",
    badge_text: str = "",
    badge_color: str = C_TEAL,
    zoom: float = 1.0,
):
    """Render a real AlphaFold v6 3D ribbon + translucent geometric pocket + variant spheres in a panel."""
    if alpha <= 0.01:
        return
    draw_card(ax, x0, y0, w, h, edge=badge_color, fill="#080d18", alpha=0.95 * alpha, lw=1.6, z=3)

    coords = np.asarray(struct["coords"], dtype=np.float64)
    plddt = np.asarray(struct["plddt"], dtype=np.float64)
    res_seq = np.asarray(struct["res_seq"], dtype=np.int32)
    fmask = plddt >= 45.0
    if not np.any(fmask):
        fmask = np.ones(len(coords), dtype=bool)
    max_r = max(12.0, float(np.percentile(np.linalg.norm(coords[fmask], axis=1), 96)))

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    fov = 3.2 * max_r

    cx_box = x0 + w * 0.5
    cy_box = y0 + h * 0.47
    scale = (min(w, h) * 0.39 * zoom) / max_r

    def proj(pts):
        x1 = pts[:, 0] * cy - pts[:, 2] * sy
        z1 = pts[:, 0] * sy + pts[:, 2] * cy
        y2 = pts[:, 1] * cp - z1 * sp
        z2 = pts[:, 1] * sp + z1 * cp
        persp = fov / (fov - z2 + 1e-3)
        sx = cx_box + x1 * scale * persp
        sy_ = cy_box + y2 * scale * persp
        return sx, sy_, z2, persp

    sx, sy_, z2, persp = proj(coords)

    # Top pocket lining residues
    pockets = struct.get("pockets", [])
    top_p = next((p for p in pockets if p.get("is_top")), pockets[0] if pockets else None)
    lining_set = set(top_p["lining_res_seq"]) if top_p else set()

    # Draw backbone segments clipped softly inside box
    segs = []
    cols = []
    lws = []
    # Subsample slightly for super-fast crisp matplotlib rendering if > 500 nodes
    step = 2 if len(coords) > 550 else 1
    idx = np.arange(0, len(coords), step)
    for j in range(len(idx) - 1):
        i0, i1 = idx[j], idx[j + 1]
        if plddt[i0] < 45 and plddt[i1] < 45:
            continue
        if not (x0 + 0.12 < sx[i0] < x0 + w - 0.12 and y0 + 0.45 < sy_[i0] < y0 + h - 0.55):
            continue
        segs.append([(sx[i0], sy_[i0]), (sx[i1], sy_[i1])])
        depth_a = max(0.20, min(0.92, 0.55 + z2[i0] / (2.2 * max_r))) * alpha
        if int(res_seq[i0]) in lining_set:
            cols.append((0.18, 0.83, 0.75, min(1.0, depth_a + 0.18)))
            lws.append(2.4)
        elif plddt[i0] >= 70:
            cols.append((0.39, 0.58, 0.84, depth_a * 0.62))
            lws.append(1.3)
        else:
            cols.append((0.39, 0.45, 0.55, depth_a * 0.25))
            lws.append(0.8)
    if segs:
        lc = LineCollection(segs, colors=cols, linewidths=lws, zorder=4)
        ax.add_collection(lc)

    # Draw translucent top pocket shell
    if top_p:
        pc = np.asarray([top_p["center"]], dtype=np.float64)
        px, py, pz, pp = proj(pc)
        vol = max(180.0, float(top_p.get("vol_A3", 450.0)))
        rad_ang = max(4.8, min(13.0, ((3.0 * vol) / (4.0 * math.pi)) ** (1.0 / 3.0) * 1.15))
        rad_u = rad_ang * scale * pp[0]
        if x0 + 0.2 < px[0] < x0 + w - 0.2 and y0 + 0.45 < py[0] < y0 + h - 0.55:
            for mult, fa in [(1.30, 0.10), (1.0, 0.22), (0.65, 0.30)]:
                ax.add_patch(Circle((px[0], py[0]), rad_u * mult, facecolor=C_TEAL,
                                    edgecolor="none", alpha=fa * alpha, zorder=5))
            ax.add_patch(Circle((px[0], py[0]), rad_u, facecolor="none", edgecolor=C_TEAL,
                                lw=1.2, ls="--", alpha=0.75 * alpha, zorder=5.2))

    # Draw variant spheres
    vlist = struct.get("variants", [])[:85]
    if vlist:
        v_xyz = np.asarray([v["coord"] for v in vlist], dtype=np.float64)
        vx, vy, vz, vp = proj(v_xyz)
        order = np.argsort(vz)
        for k in order:
            v = vlist[k]
            if not (x0 + 0.15 < vx[k] < x0 + w - 0.15 and y0 + 0.48 < vy[k] < y0 + h - 0.58):
                continue
            in_p = bool(v.get("in_top_pocket", False))
            pos_dir = v.get("direction", 1) >= 0
            mag = min(5.0, float(v.get("magnitude", 1.5)))
            if is_quant:
                col = C_EMERALD if pos_dir else C_CORAL
            else:
                col = C_CORAL if pos_dir else C_CYAN
            sz = (36.0 if in_p else 14.0) + mag * (12.0 if in_p else 4.0)
            if in_p:
                ax.scatter([vx[k]], [vy[k]], s=sz * 2.4, color=col, alpha=0.28 * alpha, edgecolors="none", zorder=6)
            ax.scatter([vx[k]], [vy[k]], s=sz, color=col, alpha=(0.95 if in_p else 0.55) * alpha,
                       edgecolors=(FG_WHITE if in_p else "#0f172a"), linewidths=(1.0 if in_p else 0.4), zorder=6.5)

    # Panel title, stacked badge, & compact bottom metrics strip (zero overlap at any panel width!)
    title_str = highlight_title or struct["gene_name"]
    t_fs = 12.2 if w < 4.2 else 13.8
    ax.text(x0 + 0.16, y0 + h - 0.32, title_str, color=FG_WHITE, fontsize=t_fs, fontweight="bold",
            alpha=alpha, zorder=8)
    if badge_text:
        b_fs = 8.6 if w < 4.2 else 9.6
        ax.text(x0 + 0.16, y0 + h - 0.60, badge_text, color=badge_color, fontsize=b_fs,
                fontweight="bold", family="monospace", ha="left", alpha=alpha, zorder=8)

    m = struct.get("metrics", {})
    vol_val = m.get("top_pocket_vol_A3", 0)
    d_val = float(m.get("top_pocket_druggability", 0) or 0)
    if vol_val and vol_val > 0:
        geo_txt = f"D={d_val:.2f} ({int(vol_val):,} Å³)"
    elif d_val >= 0.25:
        geo_txt = f"D={d_val:.2f} (3D Patch)"
    else:
        geo_txt = "TM/Helix Hotspot"
    lovo_val = m.get("top_pocket_BF_lovo")
    lovo_txt = f"LOVO {lovo_val:+.2f}" if lovo_val is not None else f"GP {m.get('log10_BF_spatial_GP', 0):+.2f}"
    if w < 4.2:
        foot = f"Non-sp {m.get('log10_BF_nonspatial', 0):+.1f} | D={d_val:.2f} | {lovo_txt}"
        f_fs = 8.1
    else:
        foot = f"Non-sp {m.get('log10_BF_nonspatial', 0):+.2f}  |  {geo_txt}  |  {lovo_txt}"
        f_fs = 9.0
    ax.text(x0 + 0.16, y0 + 0.15, foot, color=FG_MUTED, fontsize=f_fs, family="monospace", alpha=alpha, zorder=8)


# Global cache populated in workers
STRUCT_CACHE: Dict[str, dict] = {}
STATS_CACHE: dict = {}


def load_caches():
    if STRUCT_CACHE:
        return
    with open(STATS_JSON) as f:
        STATS_CACHE.update(json.load(f))
    needed = [
        "bipolar_SPTBN4", "bipolar_SHANK1", "bipolar_ADAM10", "bipolar_HPD",
        "epilepsy_GRIN1", "epilepsy_MINDY2", "epilepsy_SLC6A1",
        "ibd_SEL1L", "ibd_WDR81", "ibd_NOD2", "ibd_AGMAT",
        "height_PDE5A", "height_FGFR3", "height_PCSK5", "height_NPR2",
    ]
    for key in needed:
        p = f"{STRUCT_DIR}/{key}.json"
        if os.path.exists(p):
            with open(p) as f:
                STRUCT_CACHE[key] = json.load(f)


# ======================================================================
# 8 SCENE RENDERERS (1920x1080 @ 24 fps)
# ======================================================================
def render_scene_1(t: float, dur: float, beat_t: List[float]):
    """Scene 1: The 3D Blind Spot — 1D sequence dilution vs 3D AlphaFold pocket convergence."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.7)
    draw_header(
        ax,
        "Part 1 • The 3D Structural Blind Spot",
        "Why Gene-Wide Collapsing Misses Druggable Binding Pockets",
        "Rare pathogenic alleles separated by hundreds of residues in 1D converge inside a single 3D cavity",
        alpha=a0,
    )

    # Left panel: 1D Linear Sequence Dilution (flat, diluted)
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_card(ax, 0.65, 1.0, 6.9, 6.1, edge=C_CORAL, alpha=0.92 * a1)
    ax.text(0.95, 6.62, "1D Gene-Burden & Spatially Flat Models", color=C_CORAL, fontsize=15, fontweight="bold", alpha=a1)
    ax.text(0.95, 6.24, "Every residue across a 1,500–2,500 aa protein shares one global average", color=FG_MUTED, fontsize=10.5, alpha=a1)

    # Draw 1D protein ribbon bar with scattered neutral variants (gray) and 5 distant risk variants (coral)
    bar_y = 4.65
    ax.add_patch(FancyBboxPatch((1.05, bar_y - 0.20), 6.1, 0.40, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor="#1e293b", edgecolor="#475569", lw=1.2, alpha=a1, zorder=4))
    rng = np.random.default_rng(42)
    bg_x = rng.uniform(1.15, 7.05, 58)
    ax.scatter(bg_x, np.full_like(bg_x, bar_y) + rng.uniform(-0.10, 0.10, len(bg_x)),
               s=20, color=FG_MUTED, alpha=0.45 * a1, zorder=5)

    # 5 risk variants far apart in 1D sequence (e.g., aa 80, 122, 161, 201, 271)
    risk_xs = [1.55, 2.35, 3.40, 4.75, 6.35]
    risk_lbls = ["aa 80", "aa 122", "aa 161", "aa 201", "aa 271"]
    a_r = ramp(t, beat_t[1], beat_t[1] + 0.7)
    for rx, rl in zip(risk_xs, risk_lbls):
        ax.scatter([rx], [bar_y], s=110, color=C_CORAL, edgecolors=FG_WHITE, lw=1.1, alpha=a_r, zorder=6)
        ax.text(rx, bar_y + 0.42, rl, color=C_CORAL, fontsize=9.5, family="monospace", ha="center", alpha=a_r, zorder=6)

    # Show 1D span bracket (191 residues apart!)
    ax.annotate("", xy=(6.35, bar_y - 0.50), xytext=(1.55, bar_y - 0.50),
                arrowprops=dict(arrowstyle="<->", color=C_GOLD, lw=1.5), alpha=a_r, zorder=6)
    ax.text(3.95, bar_y - 0.80, "191 residues apart in linear sequence — invisible to 1D windows",
            color=C_GOLD, fontsize=10.5, ha="center", fontweight="bold", alpha=a_r, zorder=6)

    # Dilution scorecard
    draw_card(ax, 1.05, 1.38, 6.1, 1.85, edge="#334155", fill="#090f1d", alpha=0.95 * a_r)
    ax.text(1.30, 2.86, "Gene-Wide Signal Dilution:", color=FG_WHITE, fontsize=12.5, fontweight="bold", alpha=a_r)
    ax.text(1.30, 2.42, "• 500+ benign passenger variants swamp 5–10 pocket alleles", color=FG_MUTED, fontsize=10.8, alpha=a_r)
    ax.text(1.30, 2.02, "• Opposing-polarity pockets (+height vs −height) cancel out", color=FG_MUTED, fontsize=10.8, alpha=a_r)
    ax.text(1.30, 1.60, "→  Missed in BipEx v2, Epi25, IBD & Height portals!", color=C_CORAL, fontsize=11.2, fontweight="bold", alpha=a_r)

    # Right panel: Live rotating 3D AlphaFold SHANK1 pocket!
    a2 = ramp(t, beat_t[2], beat_t[2] + 0.9)
    draw_protein_3d(
        ax,
        STRUCT_CACHE["bipolar_SHANK1"],
        x0=8.05, y0=1.0, w=7.30, h=6.1,
        yaw=0.45 + t * 0.42, pitch=0.26,
        alpha=a2, is_quant=False,
        highlight_title="SHANK1 • AlphaFold v6 3D Fold",
        badge_text="1,016 Å³ Pocket • D = 0.83 • LOVO +2.77",
        badge_color=C_TEAL, zoom=1.08,
    )
    if a2 > 0.1:
        ax.text(8.25, 1.50, "Distant sequence residues fold into ONE druggable cavity!",
                color=C_TEAL, fontsize=11.5, fontweight="bold", alpha=a2, zorder=9)
    return fig


def render_scene_2(t: float, dur: float, beat_t: List[float]):
    """Scene 2: AlphaFold v6 Proteome-Wide 13-Axis Pocket Atlas & UniProt 200-Protein Validation."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 2 • Proteome-Wide 3D Pocket Atlas",
        "13-Axis Geometric Pocket Detection Across 21,686 Human AlphaFold Structures",
        "Fast Numba-accelerated heavy-atom concavity scanning validated against curated UniProt active & binding sites",
        alpha=a0,
    )

    # Left: 13-axis LIGSITE diagram
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.7)
    draw_card(ax, 0.65, 1.0, 7.1, 6.1, edge=C_CYAN, alpha=0.92 * a1)
    ax.text(0.95, 6.62, "13-Axis Protein–Solvent–Protein (PSP) Cavity Scan", color=C_CYAN, fontsize=14.5, fontweight="bold", alpha=a1)

    # Draw stylized protein horseshoe cavity with 13 rays radiating through a solvent grid point
    cx, cy = 4.2, 4.35
    theta = np.linspace(-0.75 * math.pi, 0.75 * math.pi, 180)
    r_out = 1.75 + 0.16 * np.sin(5 * theta)
    r_in = 1.05 + 0.08 * np.cos(4 * theta)
    poly_x = np.concatenate([cx + r_out * np.cos(theta), cx + r_in[::-1] * np.cos(theta[::-1])])
    poly_y = np.concatenate([cy + r_out * np.sin(theta), cy + r_in[::-1] * np.sin(theta[::-1])])
    ax.add_patch(Polygon(np.column_stack([poly_x, poly_y]), closed=True, facecolor="#1e3a5f",
                         edgecolor=C_CYAN, lw=1.6, alpha=0.85 * a1, zorder=4))
    # Glowing pocket interior
    ax.add_patch(Circle((cx + 0.12, cy), 0.78, facecolor=C_TEAL, edgecolor=C_TEAL,
                        lw=1.5, ls="--", alpha=0.28 * a1, zorder=5))

    # Animated 13 scan axes passing through cavity center
    n_rays = int(round(13 * ramp(t, beat_t[0] + 0.2, beat_t[1] + 0.4)))
    for k in range(n_rays):
        ang = k * math.pi / 13.0
        dx, dy = 1.55 * math.cos(ang), 1.55 * math.sin(ang)
        is_enclosed = (abs(math.cos(ang)) < 0.85) or (k % 3 != 0)
        rc = C_GOLD if is_enclosed else FG_MUTED
        ax.plot([cx + 0.12 - dx, cx + 0.12 + dx], [cy - dy, cy + dy],
                color=rc, lw=1.4 if is_enclosed else 0.9, alpha=(0.82 if is_enclosed else 0.35) * a1, zorder=6)
    ax.scatter([cx + 0.12], [cy], s=95, color=C_GOLD, edgecolors=FG_WHITE, lw=1.2, alpha=a1, zorder=7)

    # Druggability formula card
    a_f = ramp(t, beat_t[1], beat_t[1] + 0.7)
    draw_card(ax, 0.95, 1.30, 6.5, 1.35, edge=C_TEAL, fill="#08101c", alpha=0.95 * a_f)
    ax.text(4.2, 2.25, r"$D_k = \sigma\!\left(\beta_V \log V_k + \beta_{\mathrm{PSP}}\,\overline{\mathrm{PSP}}_k + \beta_{\mathrm{apol}}\,f_{\mathrm{apolar},k} + \beta_Q\,\overline{\mathrm{pLDDT}}_k\right)$",
            color=C_TEAL, fontsize=12.8, ha="center", alpha=a_f, zorder=8)
    ax.text(4.2, 1.56, "21,686 AlphaFold v6 PDBs  •  163,171 pockets  •  92,636 high-druggability (D ≥ 0.70)",
            color=FG_WHITE, fontsize=10.5, ha="center", fontweight="bold", alpha=a_f, zorder=8)

    # Right: Independent UniProt 200-Protein Validation Metrics
    a2 = ramp(t, beat_t[2], beat_t[2] + 0.8)
    draw_card(ax, 8.15, 1.0, 7.2, 6.1, edge=C_EMERALD, alpha=0.92 * a2)
    ax.text(8.45, 6.62, "Independent UniProt Active/Binding-Site Benchmark", color=C_EMERALD, fontsize=14.5, fontweight="bold", alpha=a2)
    ax.text(8.45, 6.22, "200 reviewed human enzymes & receptors (2,375 curated functional residues)", color=FG_MUTED, fontsize=10.5, alpha=a2)

    bars = [
        ("Within 6 Å of Detected Pocket", 0.9655, C_TEAL, "96.6%"),
        ("Within 6 Å of Top-3 Pockets", 0.8859, C_CYAN, "88.6%"),
        ("Exact Pocket-Lining Recall", 0.8518, C_EMERALD, "85.2%"),
        ("Residue-Level Pocket AUROC", 0.7679, C_GOLD, "0.768"),
    ]
    for i, (lbl, val, col, txt) in enumerate(bars):
        by = 5.25 - i * 0.92
        prog = ramp(t, beat_t[2] + 0.15 * i, beat_t[2] + 0.65 + 0.15 * i)
        ax.text(8.50, by + 0.30, lbl, color=FG_WHITE, fontsize=11.5, fontweight="bold", alpha=a2)
        ax.add_patch(FancyBboxPatch((8.50, by - 0.18), 5.65, 0.34, boxstyle="round,pad=0.01,rounding_size=0.08",
                                    facecolor="#1e293b", edgecolor="none", alpha=a2, zorder=4))
        ax.add_patch(FancyBboxPatch((8.50, by - 0.18), max(0.05, 5.65 * val * prog), 0.34,
                                    boxstyle="round,pad=0.01,rounding_size=0.08",
                                    facecolor=col, edgecolor="none", alpha=0.90 * a2, zorder=5))
        ax.text(14.32, by - 0.06, txt, color=col, fontsize=13.5, fontweight="bold", family="monospace", alpha=a2, zorder=6)

    # Exact benchmark target badges at bottom right
    a3 = ramp(t, beat_t[3] if len(beat_t) > 3 else beat_t[2] + 1.0, (beat_t[3] if len(beat_t) > 3 else beat_t[2] + 1.0) + 0.6)
    draw_card(ax, 8.45, 1.28, 6.6, 1.38, edge="#334155", fill="#09101e", alpha=0.95 * a3)
    ax.text(8.70, 2.30, "Exact #1 Pocket Recovery on Benchmark Drug Targets:", color=C_GOLD, fontsize=11, fontweight="bold", alpha=a3)
    ax.text(8.70, 1.88, "HDAC3 (6/6 Zn²⁺/valproate)  •  TYK2 (JH2 deucravacitinib)  •  NOD2 (8/8 ATP)", color=FG_WHITE, fontsize=9.8, family="monospace", alpha=a3)
    ax.text(8.70, 1.48, "PTPN11 (SHP099 tunnel)  •  ATP2A2 (Ca²⁺/ATP)  •  PDE5A (Zn²⁺/sildenafil)", color=FG_WHITE, fontsize=9.8, family="monospace", alpha=a3)
    return fig


def render_scene_3(t: float, dur: float, beat_t: List[float]):
    """Scene 3: Dual-Channel 3D Spatial Meta-Regression Mathematics (sBBMR & sBGMR)."""
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 3 • Mathematical Framework",
        "Dual-Channel 3D Spatial Bayesian Meta-Regression (sBBMR & sBGMR)",
        "Exact pseudocount-free Beta-Binomial Laplace for case-control counts & exact conjugate Gaussian for quantitative traits",
        alpha=a0,
    )

    # Top-left: sBBMR Likelihood
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.7)
    draw_card(ax, 0.65, 4.45, 7.2, 2.65, edge=C_CYAN, alpha=0.94 * a1)
    ax.text(0.95, 6.72, "Binary Case–Control Exomes (sBBMR)", color=C_CYAN, fontsize=14, fontweight="bold", alpha=a1)
    ax.text(4.25, 6.02, r"$y_i \mid m_i, p_i \sim \mathrm{BetaBinomial}\!\left(m_i,\;\phi_g p_i,\;\phi_g(1-p_i)\right)$",
            color=FG_WHITE, fontsize=13.5, ha="center", alpha=a1)
    ax.text(4.25, 5.26, r"$\mathrm{logit}(p_i) = \eta_{0,s(i)} + \alpha_g + \mathbf{x}_i^\top\boldsymbol{\beta}_g + \gamma_k\,\psi_{i,k}^{\mathrm{3D}}\cdot x_{\mathrm{AM},i}$",
            color=C_TEAL, fontsize=13.2, ha="center", alpha=a1)
    ax.text(0.95, 4.68, r"$\bullet$ Zero pseudocounts (exact Bernoulli singletons)  $\bullet$ AN-stratum offset  $\bullet$ Overdispersion $\phi_g$",
            color=FG_MUTED, fontsize=9.8, alpha=a1)

    # Top-right: sBGMR Exact Closed-Form Gaussian
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.7)
    draw_card(ax, 8.15, 4.45, 7.2, 2.65, edge=C_EMERALD, alpha=0.94 * a2)
    ax.text(8.45, 6.72, "Quantitative Traits: Standing Height (sBGMR)", color=C_EMERALD, fontsize=14, fontweight="bold", alpha=a2)
    ax.text(11.75, 6.02, r"$\hat{\beta}_i \mid \mathbf{x}_i, \psi_{i,k} \sim \mathcal{N}\!\left(\alpha_g + \mathbf{x}_i^\top\boldsymbol{\beta}_g + \gamma_k\,\psi_{i,k}^{\mathrm{3D}},\;\lambda\,\mathrm{SE}_i^2\right)$",
            color=FG_WHITE, fontsize=13.2, ha="center", alpha=a2)
    ax.text(11.75, 5.26, r"$\log\mathrm{BF}_{k} = \frac{1}{2}\left[\mathbf{b}_k^\top \mathbf{H}_k^{-1}\mathbf{b}_k - \log|\mathbf{I} + \mathbf{\Sigma}_0 \mathbf{X}_k^\top\mathbf{W}\mathbf{X}_k|\right]$",
            color=C_GOLD, fontsize=13.2, ha="center", alpha=a2)
    ax.text(8.45, 4.68, "• Exact closed-form marginal likelihood (53.9 s for 19,009 genes & 11.9M sites!)",
            color=FG_MUTED, fontsize=9.8, alpha=a2)

    # Bottom: 4 Spatial Inference Channels + Automatic Multiplicity Control
    a3 = ramp(t, beat_t[2], beat_t[2] + 0.8)
    cards = [
        ("Channel A: Pocket × AM", r"$\psi_{i,k}^{\mathrm{sev}} = e^{-d_{i,k}^2/2\sigma^2} \cdot x_{\mathrm{AM},i}$",
         "Benign variants inside the same\npocket act as local controls!", C_TEAL),
        ("Channel B: Pure 3D Pocket", r"$\psi_{i,k}^{\mathrm{raw}} = e^{-d_{i,k}^2/2\sigma^2}$",
         "Captures gain-of-function,\nallosteric & protective pockets.", C_CYAN),
        ("Conditional 3D Gain", r"$\log_{10}\mathrm{BF}_{\mathrm{cond}} = \log_{10}\!\frac{\bar{Z}_{\mathrm{M7+3D}}}{Z_{\mathrm{M7}}}$",
         "Strict 3D evidence ABOVE full\nnon-spatial LoF+AM+Con M7.", C_GOLD),
        ("Low-Rank 3D GP + BMA", r"$\bar{\mathrm{BF}}_{\mathrm{pocket}} = \frac{1}{K_g}\sum_{k=1}^{K_g} \mathrm{BF}_k$",
         "Exact Bayesian Occam penalty\ncorrects for all K_g pockets!", C_PURPLE),
    ]
    cw = 3.48
    for i, (t1, eq, desc, col) in enumerate(cards):
        cx = 0.65 + i * (cw + 0.26)
        ai = ramp(t, beat_t[2] + 0.18 * i, beat_t[2] + 0.7 + 0.18 * i)
        draw_card(ax, cx, 1.0, cw, 3.05, edge=col, fill=BG_CARD, alpha=0.94 * ai)
        ax.text(cx + 0.18, 3.65, t1, color=col, fontsize=12.2, fontweight="bold", alpha=ai)
        ax.text(cx + cw * 0.5, 2.72, eq, color=FG_WHITE, fontsize=13.2, ha="center", alpha=ai)
        ax.text(cx + 0.18, 1.42, desc, color=FG_MUTED, fontsize=10.2, linespacing=1.45, alpha=ai)
    return fig


def render_scene_4(t: float, dur: float, beat_t: List[float]):
    """Scene 4: Exome-Wide Calibration, Full-Exome 3D Coordinate-Permutation Null & LOVO."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 4 • Statistical Rigor & Calibration",
        "Zero Giant-Gene Inflation & Full-Exome 3D Permutation Null Verification",
        "Shuffling 3D coordinates inside 51,711 case-control protein-trait pairs yields 0.0000 conditional false-positive rate",
        alpha=a0,
    )

    # Left: Calibration scorecard table across all 4 cohorts
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_card(ax, 0.65, 1.05, 8.85, 6.0, edge=C_EMERALD, alpha=0.94 * a1)
    ax.text(0.95, 6.62, "Exome-Wide Calibration & 3D Coordinate-Permutation Null", color=C_EMERALD, fontsize=14.5, fontweight="bold", alpha=a1)

    headers = ["Cohort (Engine)", "3D Genes", "Median Cond", "Giants ≥2", "Perm Cond ≥2", "Perm FPR"]
    xs = [0.95, 3.70, 4.95, 6.25, 7.35, 8.55]
    for hx, htxt in zip(xs, headers):
        ax.text(hx, 6.05, htxt, color=C_CYAN, fontsize=10.5, fontweight="bold", family="monospace", alpha=a1)
    ax.plot([0.90, 9.25], [5.85, 5.85], color=GRID_COL, lw=1.2, alpha=a1)

    rows = [
        ("Bipolar BipEx v2 (sBBMR)", "17,869", "−0.038", "0 / 291", "0 / 17,869", "0.0000", C_TEAL),
        ("Epilepsy Epi25 EPI (sBBMR)", "16,933", "−0.020", "0 / 24", "0 / 16,933", "0.0000", C_TEAL),
        ("IBD Combined (sBBMR)", "16,909", "−0.049", "0 / 35", "0 / 16,909", "0.0000", C_TEAL),
        ("Standing Height (sBGMR)", "18,912", "−0.269", "TTN −0.26", "5 / 18.6k*", "0.0003", C_GOLD),
    ]
    for idx, (c0, c1, c2, c3, c4, c5, col) in enumerate(rows):
        ry = 5.25 - idx * 0.90
        ai = ramp(t, beat_t[0] + 0.15 * idx, beat_t[0] + 0.65 + 0.15 * idx)
        draw_card(ax, 0.88, ry - 0.30, 8.40, 0.68, edge="#1e293b", fill="#0c1322", alpha=0.9 * ai, lw=1.0)
        vals = [c0, c1, c2, c3, c4, c5]
        for j, (hx, vv) in enumerate(zip(xs, vals)):
            ax.text(hx, ry - 0.05, vv, color=(col if j >= 3 else FG_WHITE),
                    fontsize=10.8, fontweight=("bold" if j in (0, 3, 5) else "normal"),
                    family=("monospace" if j >= 1 else "sans-serif"), alpha=ai)

    ax.text(0.95, 1.35, "*In Standing Height, 21 of 26 permuted cond≥2 hits were giant-Z known loci (Z>10); LOVO removes 100% of single-variant hits.",
            color=FG_MUTED, fontsize=9.2, alpha=a1)

    # Right: Visual comparison — Single-Variant Artifact vs Multi-Allele 3D LOVO Convergence
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.8)
    draw_card(ax, 9.85, 4.20, 5.50, 2.85, edge=C_CORAL, alpha=0.94 * a2)
    ax.text(10.12, 6.66, "Single-Variant Outlier (Rejected)", color=C_CORAL, fontsize=13, fontweight="bold", alpha=a2)
    ax.text(10.12, 6.26, "1 big allele drives pocket → LOVO collapses < 0", color=FG_MUTED, fontsize=9.8, alpha=a2)
    ax.add_patch(Circle((12.6, 5.20), 0.72, facecolor=C_CORAL, edgecolor=C_CORAL, ls="--", lw=1.2, alpha=0.18 * a2))
    ax.scatter([12.6], [5.20], s=210, color=C_CORAL, edgecolors=FG_WHITE, lw=1.2, alpha=a2, zorder=6)
    ax.scatter([12.15, 13.05, 12.75], [5.45, 4.95, 5.55], s=24, color=FG_MUTED, alpha=0.55 * a2, zorder=5)
    ax.text(12.6, 4.35, "Drop top variant  →  LOVO BF = −0.2", color=C_CORAL, fontsize=10.5, family="monospace", fontweight="bold", ha="center", alpha=a2)

    a3 = ramp(t, beat_t[2], beat_t[2] + 0.8)
    draw_card(ax, 9.85, 1.05, 5.50, 2.85, edge=C_TEAL, alpha=0.94 * a3)
    ax.text(10.12, 3.50, "True Multi-Allele 3D Pocket (LOVO ≥ 1.5)", color=C_TEAL, fontsize=13, fontweight="bold", alpha=a3)
    ax.text(10.12, 3.10, "Multiple independent residues survive leaving #1 out", color=FG_MUTED, fontsize=9.8, alpha=a3)
    ax.add_patch(Circle((12.6, 2.08), 0.78, facecolor=C_TEAL, edgecolor=C_TEAL, ls="--", lw=1.3, alpha=0.24 * a3))
    pts_x = [12.25, 12.62, 12.95, 12.42, 12.82]
    pts_y = [2.25, 2.42, 2.12, 1.78, 1.82]
    ax.scatter(pts_x, pts_y, s=[95, 110, 88, 92, 85], color=C_CORAL, edgecolors=FG_WHITE, lw=1.1, alpha=a3, zorder=6)
    ax.text(12.6, 1.22, "Drop #1 allele  →  LOVO BF = +2.4 to +30.6!", color=C_TEAL, fontsize=10.5, family="monospace", fontweight="bold", ha="center", alpha=a3)
    return fig


def render_scene_5(t: float, dur: float, beat_t: List[float]):
    """Scene 5: Bipolar Disorder (BipEx v2) — Rotating 3D SPTBN4, SHANK1, ADAM10 & HPD."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 5 • Bipolar Disorder (BipEx v2: 64,435 Cases / 168,101 Controls)",
        "Top 6 Exome Druggable-Pocket Genes Are All Synaptic & Calcium-Clearance Loci",
        "Rescuing SPTBN4 (ANK3 partner), ADAM10, and HPD (nitisinone target) while fine-mapping SHANK1's 1,016 Å³ cavity",
        alpha=a0,
    )

    # Top row: 3 live rotating 3D AlphaFold Bipolar structures
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["bipolar_SPTBN4"],
        x0=0.65, y0=3.20, w=4.70, h=4.05,
        yaw=0.40 + t * 0.40, pitch=0.25, alpha=a1,
        highlight_title="SPTBN4 (RESCUED)",
        badge_text="Pocket×AM +2.97 • White-Space",
        badge_color=C_TEAL, zoom=1.12,
    )
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["bipolar_SHANK1"],
        x0=5.65, y0=3.20, w=4.70, h=4.05,
        yaw=1.20 + t * 0.40, pitch=0.30, alpha=a2,
        highlight_title="SHANK1 (1,016 Å³)",
        badge_text="LOVO +2.77 • D = 0.83",
        badge_color=C_GOLD, zoom=1.12,
    )
    a3 = ramp(t, beat_t[2], beat_t[2] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["bipolar_ADAM10"],
        x0=10.65, y0=3.20, w=4.70, h=4.05,
        yaw=2.10 + t * 0.40, pitch=0.22, alpha=a3,
        highlight_title="ADAM10 (RESCUED)",
        badge_text="Zn²⁺ Active Site • Aderbasib",
        badge_color=C_CORAL, zoom=1.12,
    )

    # Bottom banner: Top 6 ultra-rare Pocket×AM ranking + Approved/White-Space binder callouts
    a4 = ramp(t, beat_t[2] + 0.4, beat_t[2] + 1.1)
    draw_card(ax, 0.65, 0.85, 14.70, 2.05, edge=C_CYAN, fill=BG_CARD, alpha=0.95 * a4)
    ax.text(0.95, 2.52, "Exome-Wide #1–#6 Druggable Pocket × AlphaMissense (AF ≤ 10⁻⁴) + Binder Targets:",
            color=C_CYAN, fontsize=12.5, fontweight="bold", alpha=a4)
    chips = [
        ("1. ATP2B2", "+3.35", "Ca²⁺ Pump", C_CYAN),
        ("2. SPTBN4 ★", "+2.97", "Rescued AIS", C_TEAL),
        ("3. SHANK1", "+2.53", "1,016 Å³ Cavity", C_GOLD),
        ("4. SLC8A2", "+2.59", "Na⁺/Ca²⁺ Exch.", C_CYAN),
        ("5. ATP2A2", "+2.42", "SERCA2 1,984 Å³", C_CYAN),
        ("6. ADAM10 ★", "+2.41", "Zn²⁺ Protease", C_CORAL),
        ("HPD ★", "LOVO +2.45", "Nitisinone FDA", C_EMERALD),
    ]
    for i, (g, sc, sub, col) in enumerate(chips):
        cx = 0.92 + i * 2.04
        draw_card(ax, cx, 1.08, 1.90, 1.18, edge=col, fill="#0b1325", alpha=0.95 * a4, lw=1.3)
        ax.text(cx + 0.95, 1.92, g, color=FG_WHITE, fontsize=11.0, fontweight="bold", ha="center", alpha=a4)
        ax.text(cx + 0.95, 1.54, sc, color=col, fontsize=10.5, family="monospace", fontweight="bold", ha="center", alpha=a4)
        ax.text(cx + 0.95, 1.22, sub, color=FG_MUTED, fontsize=8.8, ha="center", alpha=a4)
    return fig


def render_scene_6(t: float, dur: float, beat_t: List[float]):
    """Scene 6: Epilepsy (Epi25) & Inflammatory Bowel Disease (IBD) 3D Pocket Rescues."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 6 • Epilepsy (Epi25) & Inflammatory Bowel Disease",
        "Rescuing 7 Mendelian Epilepsy Genes, Novel K48 DUB & IBD ERAD Pockets",
        "Zero false-positive inflation while mapping rare variants directly onto curated glycine, catalytic cysteine, and ADP sites",
        alpha=a0, title_size=21.0,
    )

    # Left half: Epilepsy (GRIN1 + MINDY2)
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["epilepsy_GRIN1"],
        x0=0.65, y0=3.15, w=3.55, h=4.05,
        yaw=0.50 + t * 0.42, pitch=0.28, alpha=a1,
        highlight_title="GRIN1 (DEE • RESCUED)",
        badge_text="1,496 Å³ • Gly688/732",
        badge_color=C_TEAL, zoom=1.10,
    )
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["epilepsy_MINDY2"],
        x0=4.35, y0=3.15, w=3.55, h=4.05,
        yaw=1.40 + t * 0.42, pitch=0.24, alpha=a2,
        highlight_title="MINDY2 (NOVEL DUB)",
        badge_text="Cys266/His448 • D=0.88",
        badge_color=C_GOLD, zoom=1.12,
    )
    draw_card(ax, 0.65, 0.85, 7.25, 2.05, edge=C_CYAN, fill=BG_CARD, alpha=0.95 * a1)
    ax.text(0.88, 2.52, "Epilepsy (Epi25): 7 Rescued Mendelian Genes + Novel Binders", color=C_CYAN, fontsize=11.4, fontweight="bold", alpha=a1)
    ax.text(0.88, 2.08, "• Rescued (portal & non-sp missed): GRIN1, IRF2BPL, KCNT1, SCN8A, SCN2A, SETD1B, RHOBTB2", color=FG_WHITE, fontsize=8.8, alpha=a1)
    ax.text(0.88, 1.66, "• Novel white-space pocket: MINDY2 (472 Å³, D=0.88, 0 ligands, hits Cys266/His448!)", color=C_GOLD, fontsize=8.9, fontweight="bold", alpha=a2)
    ax.text(0.88, 1.24, "• Fine-mapped targets: SLC6A1 (tiagabine 2,064 Å³), SLC2A1 (1,808 Å³), SCN1A (LOVO +10.2)", color=FG_MUTED, fontsize=8.7, alpha=a2)

    # Right half: IBD (SEL1L + NOD2)
    a3 = ramp(t, beat_t[2], beat_t[2] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["ibd_SEL1L"],
        x0=8.15, y0=3.15, w=3.55, h=4.05,
        yaw=0.90 + t * 0.42, pitch=0.25, alpha=a3,
        highlight_title="SEL1L (CD • RESCUED)",
        badge_text="pSev +3.27 • LOVO +2.40",
        badge_color=C_CORAL, zoom=1.10,
    )
    a4 = ramp(t, beat_t[3] if len(beat_t) > 3 else beat_t[2] + 0.8, (beat_t[3] if len(beat_t) > 3 else beat_t[2] + 0.8) + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["ibd_NOD2"],
        x0=11.85, y0=3.15, w=3.50, h=4.05,
        yaw=2.20 + t * 0.42, pitch=0.28, alpha=a4,
        highlight_title="NOD2 (IBD • ADP Site)",
        badge_text="2,008 Å³ • Walker-A",
        badge_color=C_PURPLE, zoom=1.10,
    )
    draw_card(ax, 8.15, 0.85, 7.20, 2.05, edge=C_CORAL, fill=BG_CARD, alpha=0.95 * a3)
    ax.text(8.38, 2.52, "IBD (CD / UC): ERAD, Autophagy & Heme-Pocket Signals", color=C_CORAL, fontsize=11.4, fontweight="bold", alpha=a3)
    ax.text(8.38, 2.08, "• Rescued pockets: SEL1L (CD ERAD), WDR81 (UC +2.49 cond), AGMAT (CD GP +2.82)", color=FG_WHITE, fontsize=8.9, alpha=a3)
    ax.text(8.38, 1.66, "• Protective 3D clusters: CYP3A5 (heme Cys441, LOVO +2.07) & SF3B1 (H3B-8800, GP +3.14)", color=C_TEAL, fontsize=8.8, fontweight="bold", alpha=a4)
    ax.text(8.38, 1.24, "• Fine-mapped targets: NOD2 (2,008 Å³ ADP), PLCG1 (His335/380 D=0.88), SBNO2 (+3.29)", color=FG_MUTED, fontsize=8.7, alpha=a4)
    return fig


def render_scene_7(t: float, dur: float, beat_t: List[float]):
    """Scene 7: Standing Height (Exact Closed-Form sBGMR, 826k WES) — PDE5A & FGFR3 Opposing Polarity."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 7 • Standing Height (826,066 WES • Exact Closed-Form sBGMR)",
        "72 Rescued Height Genes & 45 Opposing-Polarity 3D Pocket Architectures",
        "Green spheres increase height (+SD); coral spheres decrease height (−SD) inside distinct 3D functional cavities",
        alpha=a0,
    )

    # Left: PDE5A Sildenafil catalytic Zn2+ pocket (RESCUED!)
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["height_PDE5A"],
        x0=0.65, y0=2.80, w=7.10, h=4.42,
        yaw=0.45 + t * 0.44, pitch=0.26, alpha=a1, is_quant=True,
        highlight_title="PDE5A • RESCUED Sildenafil Zn²⁺ Pocket",
        badge_text="Non-sp +1.34 → Cond +9.39 (D=0.91)",
        badge_color=C_EMERALD, zoom=1.10,
    )
    ax.text(0.84, 3.30, "LoF in 1,072 Å³ cGMP pocket INCREASES height (+0.23 to +1.83 SD)!",
            color=C_EMERALD, fontsize=9.8, fontweight="bold", alpha=a1, zorder=9)

    # Right: FGFR3 Opposing Polarity Masterpiece (+17.2 -> +72.7!)
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.8)
    draw_protein_3d(
        ax, STRUCT_CACHE["height_FGFR3"],
        x0=8.25, y0=2.80, w=7.10, h=4.42,
        yaw=1.60 + t * 0.44, pitch=0.28, alpha=a2, is_quant=True,
        highlight_title="FGFR3 • Opposing-Polarity Masterpiece",
        badge_text="Non-sp +17.2 → +72.7 (+56.1 3D Gain!)",
        badge_color=C_GOLD, zoom=1.10,
    )
    ax.text(8.44, 3.30, "Activating dwarfism hotspot (−SD, coral) vs. LoF tall site (+SD, green)!",
            color=C_GOLD, fontsize=9.8, fontweight="bold", alpha=a2, zorder=9)

    # Bottom showcase strip of other blockbuster rescued height genes
    a3 = ramp(t, beat_t[2], beat_t[2] + 0.7)
    draw_card(ax, 0.65, 0.82, 14.70, 1.72, edge=C_TEAL, fill=BG_CARD, alpha=0.95 * a3)
    cards = [
        ("PCSK5 ★", "Non-sp −0.18 → LOVO +9.98", "Subtilisin Triad • 2,056 Å³", C_TEAL),
        ("ASH1L ★", "Non-sp +1.41 → Uni3D +9.51", "SET Methyltransferase", C_CYAN),
        ("NSD1 ★", "Portal p=0.002 → LOVO +2.07", "Sotos Overgrowth (+0.59 SD)", C_EMERALD),
        ("PTCH1 ★", "Non-sp +0.39 → Cond +6.59", "Hedgehog Pocket • 6,360 Å³", C_PURPLE),
        ("EZH1 ★", "Non-sp +0.50 → Cond +3.16", "Tazemetostat Target", C_GOLD),
    ]
    for i, (g, sc, desc, col) in enumerate(cards):
        cx = 0.88 + i * 2.88
        draw_card(ax, cx, 1.00, 2.72, 1.34, edge=col, fill="#0b1325", alpha=0.95 * a3, lw=1.2)
        ax.text(cx + 1.36, 2.02, g, color=FG_WHITE, fontsize=11.8, fontweight="bold", ha="center", alpha=a3)
        ax.text(cx + 1.36, 1.62, sc, color=col, fontsize=9.2, family="monospace", fontweight="bold", ha="center", alpha=a3)
        ax.text(cx + 1.36, 1.22, desc, color=FG_MUTED, fontsize=9.0, ha="center", alpha=a3)
    return fig


def render_scene_8(t: float, dur: float, beat_t: List[float]):
    """Scene 8: Cross-Trait Small-Molecule Binder Roadmap — Approved Repurposing vs White-Space Pockets."""
    load_caches()
    fig, ax = new_canvas()
    a0 = ramp(t, 0.0, 0.6)
    draw_header(
        ax,
        "Part 8 • Translational Roadmap",
        "From Exome-Wide 3D Pocket Enrichment to Small-Molecule Binder Discovery",
        "210 unique spotlight genes annotated via UniProt active sites, DrugBank, and ChEMBL bioactivity across 4 traits",
        alpha=a0,
    )

    # Left: Stacked horizontal bar chart of Binder Tractability across the 4 traits
    a1 = ramp(t, beat_t[0], beat_t[0] + 0.8)
    draw_card(ax, 0.65, 1.0, 8.20, 6.05, edge=C_TEAL, alpha=0.94 * a1)
    ax.text(0.95, 6.62, "Binder Tractability Across 210 Unique Spotlight Genes", color=C_TEAL, fontsize=14, fontweight="bold", alpha=a1)

    tr_data = [
        ("Bipolar Disorder", 2, 7, 20, 9, 4),
        ("Epilepsy (Epi25)", 2, 14, 26, 10, 6),
        ("IBD (CD / UC)", 2, 8, 22, 14, 9),
        ("Standing Height", 6, 14, 25, 7, 4),
    ]
    seg_cols = [C_EMERALD, C_GOLD, C_TEAL, C_CYAN, "#475569"]
    seg_lbls = ["Approved Drug", "Clinical / Probe", "White-Space Prime (D≥0.70)", "Moderate / Allosteric", "Cryptic / PPI"]

    # Legend
    for j, (sc, sl) in enumerate(zip(seg_cols, seg_lbls)):
        lx = 0.95 + (j % 3) * 2.65
        ly = 6.18 - (j // 3) * 0.34
        ax.add_patch(FancyBboxPatch((lx, ly - 0.05), 0.20, 0.18, boxstyle="round,pad=0.01,rounding_size=0.04",
                                    facecolor=sc, edgecolor="none", alpha=a1, zorder=5))
        ax.text(lx + 0.28, ly - 0.02, sl, color=FG_WHITE, fontsize=9.5, alpha=a1)

    prog = ramp(t, beat_t[0] + 0.2, beat_t[1] + 0.4)
    for idx, (name, n_app, n_cl, n_ws, n_mod, n_cr) in enumerate(tr_data):
        by = 4.90 - idx * 1.05
        tot = n_app + n_cl + n_ws + n_mod + n_cr
        ax.text(0.95, by + 0.42, f"{name}  ({tot} unique genes)", color=FG_WHITE, fontsize=11.5, fontweight="bold", alpha=a1)
        x_cur = 0.95
        max_w = 7.45
        for val, col in zip([n_app, n_cl, n_ws, n_mod, n_cr], seg_cols):
            bw = (val / 63.0) * max_w * prog
            if bw > 0.02:
                ax.add_patch(FancyBboxPatch((x_cur, by - 0.08), max(0.04, bw - 0.03), 0.38,
                                            boxstyle="round,pad=0.01,rounding_size=0.06",
                                            facecolor=col, edgecolor="none", alpha=0.92 * a1, zorder=5))
                if val >= 2 and bw > 0.20:
                    ax.text(x_cur + bw * 0.5, by + 0.09, str(val), color="#050811", fontsize=9.2,
                            fontweight="bold", ha="center", va="center", alpha=a1, zorder=6)
                x_cur += bw

    # Right: Actionable Tier 1–3 Binder Strategy Cards
    a2 = ramp(t, beat_t[1], beat_t[1] + 0.8)
    tiers = [
        ("1. Precision Repurposing (Approved Drugs)",
         "PDE5A (sildenafil)  •  HPD (nitisinone)  •  GRIN1 (acamprosate)\nSLC6A1 (tiagabine)  •  NPR2 (vosoritide)  •  NOD2 (mifamurtide)",
         C_EMERALD),
        ("2. Clinical & Chemical-Probe Expansion",
         "ADAM10 (aderbasib)  •  CTSS (2,386 ligands)  •  PTPN11 (SHP099)\nEZH1 (tazemetostat)  •  SF3B1 (H3B-8800)  •  CYP3A5 (heme)",
         C_GOLD),
        ("3. 93 Unliganded White-Space Prime Pockets",
         "SPTBN4 (1,400 Å³)  •  SHANK1 (1,016 Å³)  •  MINDY2 (Cys266)\nSTXBP1 (1,712 Å³)  •  WDR81 (D=0.80)  •  PLCG1 (His335/380)  •  PTCH1",
         C_TEAL),
    ]
    for i, (t_hdr, t_body, col) in enumerate(tiers):
        cy = 5.25 - i * 2.02
        ai = ramp(t, beat_t[1] + 0.25 * i, beat_t[1] + 0.85 + 0.25 * i)
        draw_card(ax, 9.20, cy, 6.15, 1.80, edge=col, fill=BG_CARD, alpha=0.95 * ai)
        ax.text(9.45, cy + 1.38, t_hdr, color=col, fontsize=12.5, fontweight="bold", alpha=ai)
        ax.text(9.45, cy + 0.42, t_body, color=FG_WHITE, fontsize=10.0, family="monospace", linespacing=1.55, alpha=ai)

    # Bottom footer URL
    a3 = ramp(t, beat_t[2] if len(beat_t) > 2 else beat_t[1] + 1.0, (beat_t[2] if len(beat_t) > 2 else beat_t[1] + 1.0) + 0.6)
    ax.text(8.0, 0.38, "Interactive 3D Pocket Explorer & Manuscript  •  marivascruz.github.io/spatial-metaregression",
            color=C_CYAN, fontsize=12.0, fontweight="bold", family="monospace", ha="center", alpha=a3)
    return fig


# ======================================================================
# SCRIPTED NARRATION (ZERO RAW ALPHANUMERIC GENE SYMBOLS SPOKEN ALOUD!)
# ======================================================================
SCENES = [
    {
        "id": 1,
        "title": "The 3D Structural Blind Spot",
        "renderer": render_scene_1,
        "subbeats": [
            "Whole-exome sequencing has uncovered dozens of rare-variant disease genes, yet standard gene-burden tests still collapse every coding variant across a protein into a single one-dimensional score.",
            "When five pathogenic missense alleles sit nearly two hundred residues apart along a two-thousand amino acid sequence, hundreds of benign passenger variants dilute their signal completely.",
            "In three dimensions, however, the folded protein brings those distant residues directly together into a single deep binding cavity. By modeling rare alleles directly on AlphaFold structures, we turn missed signals into actionable small-molecule pockets.",
        ],
    },
    {
        "id": 2,
        "title": "AlphaFold v6 Proteome Pocket Atlas",
        "renderer": render_scene_2,
        "subbeats": [
            "We began by constructing a proteome-wide geometric pocket atlas across twenty-one thousand six hundred eighty-six human AlphaFold structures, scanning thirteen directional axes through every solvent-accessible voxel.",
            "This detected over one hundred sixty-three thousand geometric cavities—including ninety-two thousand high-druggability pockets scored by volume, enclosure depth, hydrophobicity, and structural confidence.",
            "Benchmarked independently against two hundred reviewed human enzymes and receptors with over two thousand three hundred curated active and binding-site residues, our detector achieves ninety-six point six percent recall within six angstroms and eighty-five point two percent exact pocket-lining recall.",
            "It recovers the exact number-one catalytic and allosteric pockets across canonical targets from valproate-inhibited deacetylases to calcium pumps and phosphodiesterases.",
        ],
    },
    {
        "id": 3,
        "title": "Dual-Channel 3D Spatial Meta-Regression",
        "renderer": render_scene_3,
        "subbeats": [
            "To test whether disease alleles concentrate inside these three-dimensional cavities without inflating false positives, we built a pseudocount-free Bayesian Beta-Binomial spatial meta-regression engine for case-control exomes, preserving exact Bernoulli likelihoods on singletons and adjusting for coverage strata and cohort overdispersion.",
            "For quantitative traits like standing height, we formulated an exact closed-form conjugate Gaussian spatial meta-regression engine that scans all nineteen thousand human genes and twelve million variants in under one minute.",
            "Both engines run a dual-channel scan: interacting three-dimensional pocket proximity with continuous AlphaMissense pathogenicity so benign variants inside the same pocket serve as local controls, alongside a pure geometric channel, a strict conditional gain above full non-spatial models, a low-rank three-dimensional Gaussian process, and automatic Bayesian model-averaging multiplicity control.",
        ],
    },
    {
        "id": 4,
        "title": "Exome-Wide Calibration & 3D Permutation Null",
        "renderer": render_scene_4,
        "subbeats": [
            "Before interpreting a single discovery, we verified genome-wide calibration across all four cohorts and executed full-exome three-dimensional coordinate-permutation null experiments across over fifty-one thousand case-control protein-trait pairs. Zero giant coding genes survive in bipolar disorder, epilepsy, or inflammatory bowel disease, and the conditional permutation false-positive rate is identically zero point zero.",
            "To guard against single-variant outliers masquerading as three-dimensional pockets, we also compute an exact leave-one-variant-out Bayes factor for every top cavity.",
            "True multi-allele spatial convergence survives dropping the strongest individual variant, separating genuine functional binding pockets from isolated single-site spikes.",
        ],
    },
    {
        "id": 5,
        "title": "Bipolar Disorder (BipEx v2)",
        "renderer": render_scene_5,
        "subbeats": [
            "Applying our Beta-Binomial spatial engine first to bipolar disorder across sixty-four thousand cases and one hundred sixty-eight thousand controls, all six top exome-wide druggable-pocket genes are canonical synaptic, axon-initial-segment, calcium-clearance, or metalloprotease loci—rescuing the obligate axon-initial-segment spectrin scaffold completely missed by standard gene burden.",
            "In a core postsynaptic scaffolding protein, five ultra-rare case-only missense alleles spanning one hundred ninety-one residues in sequence fold tightly into one prime one-thousand-cubic-angstrom pocket that survives leave-one-variant-out testing.",
            "We further rescue a synaptic zinc metalloprotease right at its catalytic site alongside a tyrosine-catabolism enzyme targeted by the approved drug nitisinone—revealing both missed biology and immediate small-molecule entry points in bipolar disorder.",
        ],
    },
    {
        "id": 6,
        "title": "Epilepsy (Epi25) & Inflammatory Bowel Disease",
        "renderer": render_scene_6,
        "subbeats": [
            "Moving to epilepsy, three-dimensional spatial meta-regression rescues seven definitive Mendelian epilepsy genes missed by both the public portal and non-spatial models, including a glutamate receptor subunit whose rare alleles map directly onto its fourteen-hundred-cubic-angstrom glycine co-agonist cavity.",
            "Even more excitingly, we discover a novel unliganded prime druggable pocket in a lysine-forty-eight-specific deubiquitinase, where rare epilepsy alleles converge squarely on its catalytic cysteine nucleophile and histidine proton acceptor across both combined and focal subtypes.",
            "In inflammatory bowel disease, spatial pocket regression rescues the Paneth-cell endoplasmic-reticulum degradation regulator in Crohn's disease, an autophagy regulator in ulcerative colitis, and mucosal agmatinase—none of which crossed non-spatial thresholds.",
            "Simultaneously, it resolves protective three-dimensional clusters inside an intestinal cytochrome heme pocket and a spliceosome modulator pocket, while fine-mapping canonical Crohn's disease risk directly onto the two-thousand-cubic-angstrom nucleotide-binding pocket of the innate immune sensor.",
        ],
    },
    {
        "id": 7,
        "title": "Standing Height (sBGMR) & Opposing Polarity",
        "renderer": render_scene_7,
        "subbeats": [
            "Finally, applying our exact closed-form Gaussian spatial model to standing height across eight hundred twenty-six thousand exomes rescues seventy-two genes missed by non-spatial analysis—led by the sildenafil-targeted phosphodiesterase, where loss-of-function variants inside its zinc catalytic cavity decisively increase human height, boosting its log Bayes factor by more than nine units.",
            "Equally striking, spatial meta-regression uncovers forty-five opposing-polarity genes where opposite phenotypic effects segregate into distinct three-dimensional pockets—most dramatically in the skeletal growth-factor receptor, adding fifty-six log Bayes factor units as activating dwarfism alleles separate cleanly from loss-of-function tall-stature alleles.",
            "Additional rescued cavities span a subtilisin proprotein convertase, the Sotos overgrowth methyltransferase missed by published burden scans, the Hedgehog receptor pocket, and a clinical epigenetic target.",
        ],
    },
    {
        "id": 8,
        "title": "Small-Molecule Binder Discovery Roadmap",
        "renderer": render_scene_8,
        "subbeats": [
            "Integrating curated UniProt active sites, DrugBank, and ChEMBL bioactivity across two hundred ten unique spotlight genes maps a clear three-tier translational landscape across neuropsychiatric, neurological, immune, and skeletal traits.",
            "Twelve spotlight targets already carry approved drugs for precision pocket repurposing, forty-three possess clinical or potent chemical probes, and ninety-three expose unliganded white-space prime druggable pockets backed by human genetic validation.",
            "Explore all forty-four interactive three-dimensional structures, full exome discovery catalogs, and the complete manuscript on our GitHub Pages portal.",
        ],
    },
]


def _render_frame_worker(args):
    scene_idx, frame_idx, t, dur, beat_t, out_png = args
    renderer = SCENES[scene_idx]["renderer"]
    fig = renderer(t, dur, beat_t)
    fig.savefig(out_png, dpi=DPI, facecolor=BG_DARK)
    plt.close(fig)
    return out_png


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(WEB_MP4), exist_ok=True)
    os.makedirs(os.path.dirname(CHAPTERS_JSON), exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    load_caches()
    tmp_dir = tempfile.mkdtemp(prefix="spatial_3b1b_")
    print(f"[Video] Building 8-chapter 3Blue1Brown explainer in {tmp_dir}...", flush=True)

    chapter_meta = []
    scene_mp4s = []
    preview_pngs = []
    cum_sec = 0.0

    try:
        for s_idx, sc in enumerate(SCENES):
            sc_dir = os.path.join(tmp_dir, f"scene_{sc['id']}")
            os.makedirs(sc_dir, exist_ok=True)

            # 1. Synthesize sub-beat WAVs and compute exact beat timestamps
            wavs = []
            beat_t = []
            cur = 0.18
            for b_idx, text in enumerate(sc["subbeats"]):
                wpath = os.path.join(sc_dir, f"b{b_idx}.wav")
                d = synth_subbeat(text, wpath, pad_after=0.25)
                beat_t.append(cur)
                cur += d
                wavs.append(wpath)

            sc_wav = os.path.join(sc_dir, "scene.wav")
            sc_dur = concat_wavs(wavs, sc_wav, lead_in=0.18, tail_out=0.35)
            n_frames = max(1, int(math.ceil(sc_dur * FPS)))
            print(f"  [Scene {sc['id']}] {sc['title']} — {sc_dur:.1f}s ({n_frames} frames)", flush=True)

            # 2. Render frames in parallel (8 workers)
            tasks = [
                (s_idx, f_i, f_i / FPS, sc_dur, beat_t, os.path.join(sc_dir, f"f_{f_i:05d}.png"))
                for f_i in range(n_frames)
            ]
            with ProcessPoolExecutor(max_workers=8) as pool:
                list(pool.map(_render_frame_worker, tasks, chunksize=8))

            # Save representative late-scene frame (78% through scene) for visual inspection
            rep_idx = int(n_frames * 0.78)
            rep_src = os.path.join(sc_dir, f"f_{rep_idx:05d}.png")
            rep_dst = os.path.join(PREVIEW_DIR, f"scene_{sc['id']}_preview.png")
            shutil.copy2(rep_src, rep_dst)
            preview_pngs.append(rep_dst)

            # 3. Encode scene video + audio
            sc_mp4 = os.path.join(tmp_dir, f"scene_{sc['id']}.mp4")
            subprocess.check_call([
                "ffmpeg", "-y",
                "-framerate", str(FPS),
                "-i", os.path.join(sc_dir, "f_%05d.png"),
                "-i", sc_wav,
                "-c:v", "libx264", "-preset", "medium", "-crf", "24",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                sc_mp4,
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            scene_mp4s.append(sc_mp4)

            # Clean raw PNGs for this scene immediately to save disk space
            shutil.rmtree(sc_dir)

            chapter_meta.append({
                "id": sc["id"],
                "title": sc["title"],
                "start_sec": round(cum_sec, 2),
                "start_label": fmt_mmss(cum_sec),
                "duration_sec": round(sc_dur, 2),
            })
            cum_sec += sc_dur

        # 4. Concatenate all 8 scenes into final fast-start MP4
        concat_txt = os.path.join(tmp_dir, "all_scenes.txt")
        with open(concat_txt, "w") as f:
            for mp in scene_mp4s:
                f.write(f"file '{mp}'\n")
        subprocess.check_call([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_txt,
            "-c", "copy", "-movflags", "+faststart", OUT_MP4,
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        shutil.copy2(OUT_MP4, WEB_MP4)
        mb = os.path.getsize(OUT_MP4) / (1024 * 1024)

        with open(CHAPTERS_JSON, "w") as f:
            json.dump({
                "total_duration_sec": round(cum_sec, 2),
                "total_duration_label": fmt_mmss(cum_sec),
                "size_mb": round(mb, 2),
                "chapters": chapter_meta,
            }, f, indent=2)

        # 5. Build 2x4 visual inspection contact sheet of all 8 chapters
        sheet = Image.new("RGB", (1920, 2160), (11, 15, 25))
        for idx, pp in enumerate(preview_pngs):
            im = Image.open(pp).resize((960, 540), Image.Resampling.LANCZOS)
            sheet.paste(im, ((idx % 2) * 960, (idx // 2) * 540))
        sheet_path = os.path.join(PREVIEW_DIR, "all_8_chapters_contact_sheet.png")
        sheet.save(sheet_path)

        print(
            f"[Video COMPLETE] {OUT_MP4} ({mb:.2f} MB, {fmt_mmss(cum_sec)}, 8 chapters) "
            f"rendered in {time.time() - t0:.1f}s!\n"
            f"Contact sheet: {sheet_path}",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
