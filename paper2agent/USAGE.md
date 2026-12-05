# Paper2Agent MCP Server — 3D Spatial Bayesian Meta-Regression

Turns **"Three-Dimensional Spatial Bayesian Meta-Regression on AlphaFold Structures Uncovers Missed Disease Signals"** ([Interactive Portal](https://marivascruz.github.io/spatial-metaregression/) · [Manuscript PDF](https://marivascruz.github.io/spatial-metaregression/docs/spatial_metaregression_manuscript.pdf)) into an interactive, verified **Model Context Protocol (MCP)** research agent following the Stanford Paper2Agent architecture.

Zero mandatory third-party packages are required — Python 3.9+ runs the full MCP JSON-RPC 2.0 server out of the box and automatically caches live data from `https://marivascruz.github.io/spatial-metaregression/data/` if run outside a local clone.

---

## Quick Start

### 1. One-Line Install into Claude Code (No Repo Clone Needed)
```bash
mkdir -p ~/.rivas-paper2agent && curl -fsSL https://raw.githubusercontent.com/marivascruz/spatial-metaregression/main/paper2agent/src/spatial_metaregression_mcp.py -o ~/.rivas-paper2agent/spatial_metaregression_mcp.py && claude mcp add spatial-metaregression-paper2agent --scope user -- python3 ~/.rivas-paper2agent/spatial_metaregression_mcp.py
```

### 2. From a Local Clone
```bash
git clone https://github.com/marivascruz/spatial-metaregression.git
claude mcp add spatial-metaregression-paper2agent --scope user -- python3 "$(pwd)/spatial-metaregression/paper2agent/src/spatial_metaregression_mcp.py"
```

### 3. Claude Desktop / Cursor / Antigravity / Windsurf (`mcpServers` JSON)
```json
{
  "mcpServers": {
    "spatial-metaregression-paper2agent": {
      "command": "python3",
      "args": ["/path/to/spatial-metaregression/paper2agent/src/spatial_metaregression_mcp.py"]
    }
  }
}
```

### 4. Local Self-Test & Schema Inspection
```bash
python3 paper2agent/src/spatial_metaregression_mcp.py --self-test
python3 paper2agent/src/spatial_metaregression_mcp.py --describe
```

---

## Exposed MCP Primitives

### Tools (7)
- **`get_atlas_and_cohort_summary`** — Return proteome-wide AlphaFold v6 pocket atlas validation and cohort calibration metrics.
- **`search_spatial_discoveries`** — Search the 311 trait-gene 3D spatial pocket catalog across Bipolar, Epilepsy, IBD, and Standing Height.
- **`list_available_3d_structures`** — List all 44 spotlight proteins with exported 3D AlphaFold coordinates, pockets, and driving mutations.
- **`inspect_3d_protein_structure`** — Inspect a spotlight protein's 3D AlphaFold pockets, catalytic sites, DrugBank ligands, and top driving mutations.
- **`list_druggable_whitespace_pockets`** — List unliganded white-space prime druggable pockets (D_k >= 0.70) prioritized for de novo small-molecule binders.
- **`convert_pocket_volume_diameter`** — Convert between cubic pocket volume (A^3) and equivalent spherical linear diameter d = (6V/pi)^(1/3) (A).
- **`compute_sbgmr_re_demo`** — Run closed-form random-effects sBGMR-RE (DerSimonian-Laird tau^2 + |z_RE| Winsorization) on variant stats.

### Resources (4)
- **`paper://spatial/metadata`** (`application/json`) — Paper2Agent metadata, manuscript PDF URL, preprint ID, and software repositories.
- **`paper://spatial/abstract`** (`text/plain`) — Full calibrated sBBMR & sBGMR-RE manuscript abstract.
- **`paper://spatial/atlas-validation`** (`application/json`) — Proteome-wide pocket counts and independent UniProt active/binding-site validation metrics.
- **`paper://spatial/tractability-summary`** (`application/json`) — Cross-trait breakdown of approved drugs, clinical/probe ligands, and unliganded white-space pockets.

### Prompts (3)
- **`reproduce_standing_height_re_calibration`** — Verify the sBGMR-RE permutation null calibration and top rescued Standing Height discoveries (PCSK5, ASH1L, NPR2, PTPN11).
- **`investigate_druggable_pocket`** — Build a medicinal-chemistry and human-genetics dossier for a specific gene's 3D AlphaFold pocket.
- **`audit_gene_3d_signal`** — Check whether a candidate gene has a calibrated 3D pocket signal, opposing-polarity domains, or white-space binder opportunity.
