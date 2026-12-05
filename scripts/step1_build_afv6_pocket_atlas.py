#!/usr/bin/env python3
"""
Step 1: Build the Genome-Wide AlphaFold v6 3D Structural & Geometric Pocket Atlas
for all ~19,693 human proteins (21,947 AlphaFold v6 / AF3 PDB structures).

Streams the PDB section (bytes 3.455 GB - 5.499 GB) of the SIR AlphaFold v6 archive
in parallel overlapping HTTP Range chunks with RFC 1951 stored-block synchronization,
processes every PDB in memory via Numba-accelerated 13-axis LIGSITE pocket detection,
retains 0 bytes of raw tar on disk, and writes a compact HDF5 + Parquet 3D atlas.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import os
import struct
import sys
import threading
import time
import zlib
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/src")
from pocket_geometry import analyze_protein_3d

SIR_DIR = "/Users/bonanza/.gemini/antigravity/scratch/ibd-3dnt/sir-reference-data"
CACHED_PDB_DIR = os.path.join(SIR_DIR, "pdb_files")
GUIDE_PDB = os.path.join(SIR_DIR, "pdb_pae_file_pos_guide.tsv")
GUIDE_SEQ = os.path.join(SIR_DIR, "protein_sequence_guide.tsv")

OUT_DIR = "/Users/bonanza/.gemini/antigravity/scratch/spatial-metaregression/data"
OUT_H5 = os.path.join(OUT_DIR, "afv6_human_3d_pocket_atlas.h5")
OUT_POCKETS = os.path.join(OUT_DIR, "afv6_pockets_catalog.parquet")
OUT_PROT_SUM = os.path.join(OUT_DIR, "afv6_protein_summary.parquet")

DROPBOX_URL = (
    "https://www.dropbox.com/scl/fi/83t5e8u33refxp1rin2sv/sir-data.tar.gz"
    "?rlkey=ect07qn4dmp6ewhnrp7jyymej&st=u6elrcjj&dl=1"
)
PDB_SLICE_START = 3_450_000_000
PDB_SLICE_END = 5_498_701_147
ZDICT = b"\x00" * 32768

AF_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Referer": "https://alphafold.ebi.ac.uk/",
}


def decompress_range_to_tar_bytes(data: bytes) -> Optional[bytes]:
    """Synchronize to RFC 1951 stored block in gzip stream and decompress to tar stream."""
    scan_limit = min(len(data) - 4, 200_000)
    for i in range(max(0, scan_limit)):
        l, nl = struct.unpack_from("<HH", data, i)
        if (l ^ nl) == 0xFFFF and l >= 4096 and i + 4 + l <= len(data):
            nxt = i + 4 + l
            raw_prefix = data[i + 4 : nxt]
            zdict = (
                raw_prefix[-32768:]
                if len(raw_prefix) >= 32768
                else (ZDICT[: 32768 - len(raw_prefix)] + raw_prefix)
            )
            try:
                do = zlib.decompressobj(-15, zdict)
                out_full = raw_prefix + do.decompress(data[nxt:])
                idx = out_full.find(b"ustar", 257)
                if idx != -1:
                    return out_full[idx - 257 :]
            except zlib.error:
                pass
    # Fallback: scan dynamic Huffman in first 64KB
    arr = np.frombuffer(data[: min(len(data), 98304)], dtype=np.uint8)
    for b in range(8):
        shifted = arr if b == 0 else ((arr[:-1] >> b) | (arr[1:] << (8 - b)))
        sbytes = shifted.tobytes()
        limit = min(len(sbytes) - 32768, 49152)
        for i in range(max(0, limit)):
            if (sbytes[i] & 7) != 4:
                continue
            try:
                d = zlib.decompressobj(-15, ZDICT)
                out = d.decompress(sbytes[i : i + 49152])
                if len(out) > 15000 and len(d.unused_data) == 0:
                    full_arr = np.frombuffer(data[i:], dtype=np.uint8)
                    full_s = (
                        ((full_arr[:-1] >> b) | (full_arr[1:] << (8 - b))).tobytes()
                        if b > 0
                        else data[i:]
                    )
                    do = zlib.decompressobj(-15, ZDICT)
                    out_full = do.decompress(full_s)
                    idx = out_full.find(b"ustar", 32768)
                    if idx != -1:
                        return out_full[idx - 257 :]
            except zlib.error:
                pass
    return None


def extract_pdbs_from_tar_bytes(tar_bytes: bytes) -> List[Tuple[str, bytes]]:
    """Extract all complete pdb_files/*.pdb.gz members from decompressed tar slice."""
    out: List[Tuple[str, bytes]] = []
    pos = 0
    n = len(tar_bytes)
    while pos + 512 <= n:
        hdr = tar_bytes[pos : pos + 512]
        if hdr[257:262] != b"ustar":
            nxt = tar_bytes.find(b"ustar", pos + 258)
            if nxt == -1:
                break
            pos = nxt - 257
            continue
        name = hdr[:100].split(b"\x00", 1)[0].decode("ascii", "replace")
        size_str = hdr[124:136].split(b"\x00", 1)[0].strip()
        try:
            fsize = int(size_str, 8) if size_str else 0
        except ValueError:
            break
        data_start = pos + 512
        data_end = data_start + fsize
        if data_end > n:
            break
        if fsize > 100 and name.startswith("sir-reference-data/pdb_files/") and name.endswith(".pdb.gz"):
            bname = os.path.basename(name)
            out.append((bname, tar_bytes[data_start:data_end]))
        blocks = (fsize + 511) // 512
        pos = data_start + blocks * 512
    return out


def pack_protein_result(fname: str, pdb_gz_bytes: bytes) -> Optional[Tuple[str, Dict[str, object]]]:
    """Worker function: analyze PDB and pack compact arrays for HDF5 storage."""
    try:
        res = analyze_protein_3d(pdb_gz_bytes)
        L = int(res["L"])
        if L == 0:
            return None
        # Pack compactly
        p_centers = res["pocket_centers"]  # (K, 3) float32
        p_stats = res["pocket_stats"]      # (K, 7) float32
        p_mask = res["pocket_lining_mask"] # (K, L) uint8
        K = p_centers.shape[0]
        # Store lining residue indices flattened with offsets
        lining_idx_list = []
        lining_offsets = [0]
        for k in range(K):
            idx = np.where(p_mask[k] == 1)[0].astype(np.int16)
            lining_idx_list.append(idx)
            lining_offsets.append(lining_offsets[-1] + len(idx))
        lining_flat = np.concatenate(lining_idx_list) if lining_idx_list else np.empty(0, dtype=np.int16)

        packed = {
            "L": L,
            "res_seq": res["res_seq"].astype(np.int16),
            "cb_xyz": res["cb_xyz"].astype(np.float32),
            "plddt_u8": np.clip(np.round(res["plddt"] * 2.5), 0, 250).astype(np.uint8),  # /2.5 -> pLDDT
            "burial_u8": np.clip(np.round(res["burial"] * 255.0), 0, 255).astype(np.uint8),
            "cn12_u8": np.clip(res["cn12"], 0, 255).astype(np.uint8),
            "res_pid": res["res_pocket_id"].astype(np.int8),
            "res_lining_u8": np.clip(np.round(res["res_pocket_lining"] * 255.0), 0, 255).astype(np.uint8),
            "res_prox_u8": np.clip(np.round(res["res_pocket_prox"] * 255.0), 0, 255).astype(np.uint8),
            "res_psp_u8": np.clip(np.round(res["res_max_psp"]), 0, 13).astype(np.uint8),
            "pocket_centers": p_centers.astype(np.float32),
            "pocket_stats": p_stats.astype(np.float32),
            "lining_flat": lining_flat,
            "lining_offsets": np.asarray(lining_offsets, dtype=np.int32),
        }
        return (fname, packed)
    except Exception:
        return None


def _worker_from_disk(args):
    fname, path = args
    with open(path, "rb") as f:
        return pack_protein_result(fname, f.read())


def _worker_from_bytes(args):
    fname, raw_bytes = args
    return pack_protein_result(fname, raw_bytes)


def write_packed_to_h5(h5f: h5py.File, fname: str, packed: Dict[str, object]) -> Tuple[Dict, List[Dict]]:
    """Write one protein into HDF5 group and return summary dicts."""
    if fname in h5f:
        del h5f[fname]
    grp = h5f.create_group(fname)
    grp.attrs["L"] = packed["L"]
    grp.create_dataset("res_seq", data=packed["res_seq"])
    grp.create_dataset("cb_xyz", data=packed["cb_xyz"], compression="gzip", compression_opts=1)
    # Pack 6 uint8/int8 residue channels together as (L, 6) uint8 for tiny storage & 1-call reads!
    # cols: [plddt_u8, burial_u8, cn12_u8, res_lining_u8, res_prox_u8, res_psp_u8]
    feats = np.stack([
        packed["plddt_u8"],
        packed["burial_u8"],
        packed["cn12_u8"],
        packed["res_lining_u8"],
        packed["res_prox_u8"],
        packed["res_psp_u8"],
    ], axis=1)
    grp.create_dataset("res_feats_u8", data=feats, compression="gzip", compression_opts=1)
    grp.create_dataset("res_pid", data=packed["res_pid"])

    p_centers = packed["pocket_centers"]
    p_stats = packed["pocket_stats"]
    K = p_centers.shape[0]
    if K > 0:
        grp.create_dataset("pocket_centers", data=p_centers)
        grp.create_dataset("pocket_stats", data=p_stats)
        grp.create_dataset("lining_flat", data=packed["lining_flat"])
        grp.create_dataset("lining_offsets", data=packed["lining_offsets"])

    plddt = packed["plddt_u8"].astype(np.float32) / 2.5
    max_drug = float(np.max(p_stats[:, 6])) if K > 0 else 0.0
    n_drug_55 = int(np.sum(p_stats[:, 6] >= 0.55)) if K > 0 else 0
    n_drug_70 = int(np.sum(p_stats[:, 6] >= 0.70)) if K > 0 else 0
    prot_row = {
        "pdb_filename": fname,
        "L": int(packed["L"]),
        "mean_plddt": round(float(np.mean(plddt)), 2),
        "frac_folded_50": round(float(np.mean(plddt >= 50.0)), 4),
        "frac_confident_70": round(float(np.mean(plddt >= 70.0)), 4),
        "n_pockets": int(K),
        "n_druggable_55": n_drug_55,
        "n_druggable_70": n_drug_70,
        "max_druggability": round(max_drug, 4),
        "frac_pocket_lining": round(float(np.mean(packed["res_pid"] >= 0)), 4),
    }

    pock_rows = []
    offs = packed["lining_offsets"]
    for k in range(K):
        st = p_stats[k]
        pock_rows.append({
            "pdb_filename": fname,
            "pocket_rank": k + 1,
            "cx": round(float(p_centers[k, 0]), 2),
            "cy": round(float(p_centers[k, 1]), 2),
            "cz": round(float(p_centers[k, 2]), 2),
            "n_vox": int(st[0]),
            "vol_A3": round(float(st[1]), 1),
            "mean_psp": round(float(st[2]), 2),
            "max_psp": round(float(st[3]), 1),
            "apolar_atom_frac": round(float(st[4]), 3),
            "mean_plddt": round(float(st[5]), 1),
            "druggability": round(float(st[6]), 4),
            "n_lining_res": int(offs[k + 1] - offs[k]),
        })
    return prot_row, pock_rows


def fetch_chunk(args) -> Tuple[int, Optional[bytes]]:
    idx, start, end = args
    sess = requests.Session()
    for attempt in range(5):
        try:
            r = sess.get(
                DROPBOX_URL,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=60,
            )
            if r.status_code in (200, 206) and len(r.content) > 1000:
                return (idx, r.content)
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return (idx, None)


def fetch_straggler_from_af(fname: str) -> Optional[Tuple[str, bytes]]:
    if not fname.startswith("AF-"):
        return None
    raw_name = fname[:-3] if fname.endswith(".gz") else fname
    url = f"https://alphafold.ebi.ac.uk/files/{raw_name}"
    for attempt in range(3):
        try:
            r = requests.get(url, headers=AF_HEADERS, timeout=25)
            if r.status_code == 200 and len(r.content) > 500:
                return (fname, gzip.compress(r.content, compresslevel=1))
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t_start = time.time()

    pdb_guide = pd.read_csv(GUIDE_PDB, sep="\t")
    target_pdbs = set(pdb_guide["pdb_filename"].dropna().unique())
    print(f"[Step 1] Target AlphaFold v6 / AF3 PDB entries: {len(target_pdbs):,}", flush=True)

    # Warmup Numba JIT before forking processes
    sample_local = sorted(os.listdir(CACHED_PDB_DIR))[0]
    with open(os.path.join(CACHED_PDB_DIR, sample_local), "rb") as f:
        _ = analyze_protein_3d(f.read())
    print(f"[Step 1] Numba JIT ready ({time.time()-t_start:.1f}s)", flush=True)

    done_pdbs = set()
    prot_rows: List[Dict] = []
    pock_rows: List[Dict] = []

    mode = "a" if os.path.exists(OUT_H5) else "w"
    h5f = h5py.File(OUT_H5, mode)
    for k in h5f.keys():
        done_pdbs.add(k)
    print(f"[Step 1] Already in HDF5 atlas: {len(done_pdbs):,}", flush=True)

    # Phase 1: Process locally cached PDBs
    local_tasks = []
    for fn in sorted(os.listdir(CACHED_PDB_DIR)):
        if fn in target_pdbs and fn not in done_pdbs:
            p = os.path.join(CACHED_PDB_DIR, fn)
            if os.path.getsize(p) > 200:
                local_tasks.append((fn, p))

    if local_tasks:
        print(f"[Phase 1] Processing {len(local_tasks):,} locally cached PDBs across 8 cores...", flush=True)
        t1 = time.time()
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
            for res in pool.map(_worker_from_disk, local_tasks, chunksize=16):
                if res is None:
                    continue
                fn, packed = res
                pr, pks = write_packed_to_h5(h5f, fn, packed)
                prot_rows.append(pr)
                pock_rows.extend(pks)
                done_pdbs.add(fn)
        h5f.flush()
        print(f"[Phase 1] Done: {len(done_pdbs):,}/{len(target_pdbs):,} in {time.time()-t1:.1f}s", flush=True)

    # Phase 2: Stream 2.04 GB PDB section from SIR archive in overlapping 14 MB chunks
    if len(done_pdbs) < len(target_pdbs) - 50:
        chunk_step = 13_000_000
        chunk_ov = 2_000_000
        chunks = []
        off = PDB_SLICE_START
        idx = 0
        while off < PDB_SLICE_END:
            end = min(PDB_SLICE_END - 1, off + chunk_step + chunk_ov - 1)
            chunks.append((idx, off, end))
            off += chunk_step
            idx += 1

        print(f"[Phase 2] Streaming {len(chunks)} overlapping chunks ({(PDB_SLICE_END-PDB_SLICE_START)/1e9:.2f} GB) via 6 HTTP workers + 8 CPU workers...", flush=True)
        t2 = time.time()
        n_chunks_done = 0
        with (
            concurrent.futures.ThreadPoolExecutor(max_workers=6) as dl_pool,
            concurrent.futures.ProcessPoolExecutor(max_workers=8) as cpu_pool,
        ):
            # Submit in rolling window of 12 chunks to keep RAM bounded (<250 MB)
            pending = {}
            next_c = 0
            while next_c < min(12, len(chunks)):
                c = chunks[next_c]
                pending[dl_pool.submit(fetch_chunk, c)] = c
                next_c += 1

            while pending:
                done_futs, _ = concurrent.futures.wait(
                    pending.keys(), return_when=concurrent.futures.FIRST_COMPLETED
                )
                for fut in done_futs:
                    _ = pending.pop(fut)
                    if next_c < len(chunks):
                        c = chunks[next_c]
                        pending[dl_pool.submit(fetch_chunk, c)] = c
                        next_c += 1

                    c_idx, raw_data = fut.result()
                    n_chunks_done += 1
                    if not raw_data:
                        continue
                    tb = decompress_range_to_tar_bytes(raw_data)
                    del raw_data
                    if not tb:
                        continue
                    extracted = extract_pdbs_from_tar_bytes(tb)
                    del tb
                    todo = [(fn, b) for fn, b in extracted if fn in target_pdbs and fn not in done_pdbs]
                    if todo:
                        for res in cpu_pool.map(_worker_from_bytes, todo, chunksize=4):
                            if res is None:
                                continue
                            fn, packed = res
                            if fn not in done_pdbs:
                                pr, pks = write_packed_to_h5(h5f, fn, packed)
                                prot_rows.append(pr)
                                pock_rows.extend(pks)
                                done_pdbs.add(fn)
                    if n_chunks_done % 15 == 0 or n_chunks_done == len(chunks):
                        h5f.flush()
                        elapsed = time.time() - t2
                        print(
                            f"  [Chunk {n_chunks_done:3d}/{len(chunks)}] coverage={len(done_pdbs):,}/{len(target_pdbs):,} "
                            f"({100.0*len(done_pdbs)/len(target_pdbs):.1f}%) elapsed={elapsed:.1f}s",
                            flush=True,
                        )

    # Phase 3: Fetch any remaining stragglers directly from AlphaFold EBI (capped sensibly)
    missing = sorted(target_pdbs - done_pdbs)
    print(f"[Phase 3] Missing stragglers after tar sweep: {len(missing):,}", flush=True)
    if missing and len(missing) <= 600:
        t3 = time.time()
        fetched = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for item in pool.map(fetch_straggler_from_af, missing):
                if item is not None:
                    fetched.append(item)
        print(f"  Fetched {len(fetched):,}/{len(missing):,} stragglers from AFDB in {time.time()-t3:.1f}s", flush=True)
        if fetched:
            with concurrent.futures.ProcessPoolExecutor(max_workers=8) as cpu_pool:
                for res in cpu_pool.map(_worker_from_bytes, fetched, chunksize=4):
                    if res is None:
                        continue
                    fn, packed = res
                    if fn not in done_pdbs:
                        pr, pks = write_packed_to_h5(h5f, fn, packed)
                        prot_rows.append(pr)
                        pock_rows.extend(pks)
                        done_pdbs.add(fn)
            h5f.flush()

    # Rebuild complete summary parquets from H5 (in case of resumed run)
    print("[Finalizing] Exporting proteome-wide pocket & protein summary catalogs...", flush=True)
    all_prot_rows = []
    all_pock_rows = []
    seq_guide = pd.read_csv(GUIDE_SEQ, sep="\t")[["uniprot_id", "ensg", "gene_name"]].drop_duplicates("uniprot_id")
    pdb_to_uni = pdb_guide[["pdb_filename", "uniprot_id", "pos_covered"]].drop_duplicates("pdb_filename")
    meta_map = pdb_to_uni.merge(seq_guide, on="uniprot_id", how="left").set_index("pdb_filename").to_dict("index")

    for fn in h5f.keys():
        grp = h5f[fn]
        L = int(grp.attrs["L"])
        feats = grp["res_feats_u8"][:]
        res_pid = grp["res_pid"][:]
        plddt = feats[:, 0].astype(np.float32) / 2.5
        meta = meta_map.get(fn, {})
        K = int(grp["pocket_stats"].shape[0]) if "pocket_stats" in grp else 0
        p_stats = grp["pocket_stats"][:] if K > 0 else np.zeros((0, 7), dtype=np.float32)
        p_centers = grp["pocket_centers"][:] if K > 0 else np.zeros((0, 3), dtype=np.float32)
        offs = grp["lining_offsets"][:] if K > 0 else np.zeros(1, dtype=np.int32)

        all_prot_rows.append({
            "pdb_filename": fn,
            "uniprot_id": meta.get("uniprot_id", ""),
            "gene_id": meta.get("ensg", ""),
            "gene_name": meta.get("gene_name", ""),
            "pos_covered": meta.get("pos_covered", ""),
            "L": L,
            "mean_plddt": round(float(np.mean(plddt)), 2),
            "frac_folded_50": round(float(np.mean(plddt >= 50.0)), 4),
            "frac_confident_70": round(float(np.mean(plddt >= 70.0)), 4),
            "n_pockets": K,
            "n_druggable_55": int(np.sum(p_stats[:, 6] >= 0.55)) if K > 0 else 0,
            "n_druggable_70": int(np.sum(p_stats[:, 6] >= 0.70)) if K > 0 else 0,
            "max_druggability": round(float(np.max(p_stats[:, 6])), 4) if K > 0 else 0.0,
            "frac_pocket_lining": round(float(np.mean(res_pid >= 0)), 4),
        })
        for k in range(K):
            st = p_stats[k]
            all_pock_rows.append({
                "pdb_filename": fn,
                "uniprot_id": meta.get("uniprot_id", ""),
                "gene_id": meta.get("ensg", ""),
                "gene_name": meta.get("gene_name", ""),
                "pocket_rank": k + 1,
                "cx": round(float(p_centers[k, 0]), 2),
                "cy": round(float(p_centers[k, 1]), 2),
                "cz": round(float(p_centers[k, 2]), 2),
                "n_vox": int(st[0]),
                "vol_A3": round(float(st[1]), 1),
                "mean_psp": round(float(st[2]), 2),
                "max_psp": round(float(st[3]), 1),
                "apolar_atom_frac": round(float(st[4]), 3),
                "mean_plddt": round(float(st[5]), 1),
                "druggability": round(float(st[6]), 4),
                "n_lining_res": int(offs[k + 1] - offs[k]),
            })

    h5f.close()
    df_prot = pd.DataFrame(all_prot_rows)
    df_pock = pd.DataFrame(all_pock_rows)
    df_prot.to_parquet(OUT_PROT_SUM, index=False)
    df_pock.to_parquet(OUT_POCKETS, index=False)

    h5_mb = os.path.getsize(OUT_H5) / 1e6
    print(
        f"[Step 1 COMPLETE] {len(df_prot):,}/{len(target_pdbs):,} PDBs ({df_prot['gene_name'].nunique():,} unique genes), "
        f"{len(df_pock):,} 3D geometric pockets ({(df_pock['druggability']>=0.55).sum():,} druggable D>=0.55, "
        f"{(df_pock['druggability']>=0.70).sum():,} high-druggability D>=0.70). "
        f"Atlas size: {h5_mb:.1f} MB. Total time: {time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
