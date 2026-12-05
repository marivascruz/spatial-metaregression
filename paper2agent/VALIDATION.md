# Paper2Agent Validation Report — spatial-metaregression-paper2agent

- **Verified At:** `2026-12-05T20:05:27Z`
- **Protocol:** MCP JSON-RPC 2.0 (`2024-11-05`) over stdio
- **Server Entrypoint:** `paper2agent/src/spatial_metaregression_mcp.py`
- **Status:** **PASSED** (`initialize`, `ping`, `tools/list`, `resources/list`, `resources/read`, `prompts/list`, `prompts/get`, and live `tools/call` verified against published paper data)

## Ground-Truth Paper Self-Test Assertions

| Metric / Assertion | Observed Value | Status |
| :--- | :--- | :--- |
| `pdbs_processed` | `21686` | PASS |
| `total_pockets` | `163171` | PASS |
| `height_sbgmr_re_perm_fp` | `4` | PASS |
| `pcsk5_top_mutations` | `10` | PASS |
| `whitespace_pockets` | `80` | PASS |
| `pcsk5_diameter_A` | `15.776` | PASS |
| `sbgmr_re_spike_dampened_log10BF` | `9.7822` | PASS |

## End-to-End MCP `tools/call` Verification

| Tool | Test Arguments | Response Payload | Status |
| :--- | :--- | ---: | :--- |
| `get_atlas_and_cohort_summary` | `{"trait": "height"}` | 3,878 B | PASS |
| `inspect_3d_protein_structure` | `{"gene": "PCSK5", "trait": "height", "top_mutations": 5}` | 12,179 B | PASS |
| `list_druggable_whitespace_pockets` | `{"trait": "all", "limit": 5}` | 4,964 B | PASS |
| `convert_pocket_volume_diameter` | `{"volume_A3": 2056.0}` | 454 B | PASS |
