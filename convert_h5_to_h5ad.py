#!/usr/bin/env python3
"""
Convert h5ad_temp/*.h5 → h5ad/*.h5ad

Standalone conversion script. Processes all .h5 files in h5ad_temp/ regardless
of which worker originally wrote them. Skips cell lines where .h5ad already exists.
Logs full tracebacks so errors are visible.
"""

import gc
import json
import logging
import sys
import traceback
from pathlib import Path

import anndata
import h5py
import numpy as np
import pandas as pd
from datasets import load_dataset
from scipy.sparse import csr_matrix

BASE_DIR   = Path("/data1/project2/shinyoung/tahoe-100M")
OUTPUT_DIR = BASE_DIR / "h5ad"
TEMP_DIR   = BASE_DIR / "h5ad_temp"
LOG_FILE   = BASE_DIR / "convert.log"

OUTPUT_DIR.mkdir(exist_ok=True)

# Capture both stdout and stderr in log
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
log = logging.getLogger(__name__)

# Also redirect stderr to log file so tracebacks are captured
_log_fh = open(LOG_FILE, "a")
sys.stderr = _log_fh


# ── 1. Gene metadata ──────────────────────────────────────────────────────────
log.info("Loading gene metadata...")
gene_metadata = load_dataset("vevotx/Tahoe-100M", name="gene_metadata", split="train")
sorted_items = sorted((e["token_id"], e["ensembl_id"]) for e in gene_metadata)
_, gene_names = zip(*sorted_items)
n_genes = len(gene_names)
log.info(f"  {n_genes} genes")

# ── 2. Sample / drug / cell-line metadata ─────────────────────────────────────
log.info("Loading auxiliary metadata...")
sample_meta    = load_dataset("vevotx/Tahoe-100M", "sample_metadata",    split="train").to_pandas()
drug_meta      = load_dataset("vevotx/Tahoe-100M", "drug_metadata",      split="train").to_pandas()
cell_line_meta = load_dataset("vevotx/Tahoe-100M", "cell_line_metadata", split="train").to_pandas()

_sample_drop   = [c for c in ["drug", "plate"] if c in sample_meta.columns]
_drug_drop     = [c for c in ["canonical_smiles", "pubchem_cid", "moa-fine"] if c in drug_meta.columns]
_has_cellosaur = "Cell_ID_Cellosaur" in cell_line_meta.columns
if not _has_cellosaur:
    log.warning("  'Cell_ID_Cellosaur' not in cell_line_metadata — skipping that merge")
else:
    # cell_line_meta has multiple rows per cell line (one per driver gene).
    # Deduplicate on the merge key so the join doesn't expand obs rows.
    n_before = len(cell_line_meta)
    cell_line_meta = cell_line_meta.drop_duplicates(subset=["Cell_ID_Cellosaur"], keep="first")
    log.info(f"  cell_line_meta deduplicated: {n_before} → {len(cell_line_meta)} rows")

# ── 3. Collect .h5 files to convert (sorted small → large for early feedback) ─
h5_files = sorted(TEMP_DIR.glob("*.h5"), key=lambda p: p.stat().st_size)
log.info(f"Found {len(h5_files)} temp files to convert")

done = skipped = failed = 0

for tmp_path in h5_files:
    cl_safe   = tmp_path.stem          # filename without .h5
    out_path  = OUTPUT_DIR / f"{cl_safe}.h5ad"

    if out_path.exists():
        log.info(f"  {cl_safe}: already done, skipping")
        skipped += 1
        continue

    try:
        # ── read obs + cell count ──────────────────────────────────────────
        log.info(f"  {cl_safe} ...")
        with h5py.File(tmp_path, "r") as f:
            obs_strs = f["obs_json"][:]
            n_cells  = int(f["indptr"].shape[0]) - 1

        if n_cells == 0:
            log.warning(f"    {cl_safe}: 0 cells, removing temp file")
            tmp_path.unlink()
            skipped += 1
            continue

        log.info(f"    {n_cells:,} cells — building obs DataFrame...")
        obs_df = pd.DataFrame([json.loads(s) for s in obs_strs])
        del obs_strs
        gc.collect()

        log.info("    merging metadata...")
        obs_df = pd.merge(
            obs_df,
            sample_meta.drop(columns=_sample_drop, errors="ignore"),
            on="sample", how="left",
        ).reset_index(drop=True)
        obs_df = pd.merge(
            obs_df,
            drug_meta.drop(columns=_drug_drop, errors="ignore"),
            on="drug", how="left",
        ).reset_index(drop=True)
        if _has_cellosaur and "cell_line_id" in obs_df.columns:
            obs_df = pd.merge(
                obs_df, cell_line_meta,
                left_on="cell_line_id", right_on="Cell_ID_Cellosaur",
                how="left",
            ).reset_index(drop=True)

        # ── write skeleton h5ad (obs/var only, empty X) ───────────────────
        # h5py can't write NaN as string — fill object columns before writing
        for col in obs_df.select_dtypes(include="object").columns:
            obs_df[col] = obs_df[col].fillna("").astype(str)

        log.info("    writing h5ad skeleton...")
        adata = anndata.AnnData(
            X   = csr_matrix((n_cells, n_genes), dtype=np.float32),
            obs = obs_df,
            var = pd.DataFrame(index=pd.Index(gene_names, name="ensembl_id")),
        )
        adata.obs_names = pd.Index([f"{cl_safe}_{j}" for j in range(n_cells)])
        adata.write_h5ad(out_path)
        del adata, obs_df
        gc.collect()

        # ── patch X with real sparse data from temp file ───────────────────
        log.info("    copying sparse X from temp file...")
        with h5py.File(tmp_path, "r") as src, h5py.File(out_path, "a") as dst:
            del dst["X"]
            x_grp = dst.create_group("X")
            src.copy("data",    x_grp)
            src.copy("indices", x_grp)
            src.copy("indptr",  x_grp)
            x_grp.attrs["encoding-type"]    = "csr_matrix"
            x_grp.attrs["encoding-version"] = "0.1.0"
            x_grp.attrs["shape"]            = np.array([n_cells, n_genes], dtype="int64")

        tmp_path.unlink()
        log.info(f"    -> done  {n_cells:,} cells  {out_path.name}")
        done += 1

    except Exception:
        log.error(f"  ERROR converting {cl_safe}:\n{traceback.format_exc()}")
        failed += 1
        # leave temp file intact so we can retry

log.info(f"Finished: {done} converted, {skipped} skipped, {failed} failed")
_log_fh.close()
