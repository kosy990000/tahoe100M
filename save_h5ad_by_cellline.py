#!/usr/bin/env python3
"""
Save Tahoe-100M dataset as per-cell-line h5ad files.

Strategy:
  - Shard-by-shard streaming (one parquet file at a time) with per-shard checkpoint
  - Flush all buffers after every shard → safe to kill and resume at any shard boundary
  - Split cell lines across workers for parallelism (--worker-id 0/1 --num-workers 2)
  - Resume support: reads checkpoint_worker{id}.json to skip already-processed shards
"""

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import tempfile

import anndata
import h5py
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from scipy.sparse import csr_matrix
from tqdm import tqdm

parser = argparse.ArgumentParser()
parser.add_argument("--worker-id",   type=int, default=0, help="worker index (0-based)")
parser.add_argument("--num-workers", type=int, default=2, help="total number of workers")
args = parser.parse_args()

WORKER_ID   = args.worker_id
NUM_WORKERS = args.num_workers
N_SHARDS    = 3388

BASE_DIR       = Path("/data1/project2/shinyoung/tahoe-100M")
OUTPUT_DIR     = BASE_DIR / "h5ad"
TEMP_DIR       = BASE_DIR / "h5ad_temp"
CHECKPOINT_FILE = BASE_DIR / f"checkpoint_worker{WORKER_ID}.json"
LOG_FILE        = BASE_DIR / f"run_worker{WORKER_ID}.log"

OUTPUT_DIR.mkdir(exist_ok=True)
TEMP_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 10_000

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE),
    ],
)
log = logging.getLogger(__name__)
log.info(f"Worker {WORKER_ID}/{NUM_WORKERS}  checkpoint={CHECKPOINT_FILE}")


# ── 1. Gene metadata ──────────────────────────────────────────────────────────
log.info("Loading gene metadata...")
gene_metadata = load_dataset("vevotx/Tahoe-100M", name="gene_metadata", split="train")
gene_vocab = {e["token_id"]: e["ensembl_id"] for e in gene_metadata}
sorted_items = sorted(gene_vocab.items())
token_ids, gene_names = zip(*sorted_items)
token_id_to_col = {tid: idx for idx, tid in enumerate(token_ids)}
n_genes = len(gene_names)
log.info(f"  {n_genes} genes")


# ── 2. Sample / drug / cell-line metadata ─────────────────────────────────────
log.info("Loading auxiliary metadata...")
sample_meta    = load_dataset("vevotx/Tahoe-100M", "sample_metadata",    split="train").to_pandas()
drug_meta      = load_dataset("vevotx/Tahoe-100M", "drug_metadata",      split="train").to_pandas()
cell_line_meta = load_dataset("vevotx/Tahoe-100M", "cell_line_metadata", split="train").to_pandas()

cl_id_to_name = dict(zip(cell_line_meta["Cell_ID_Cellosaur"], cell_line_meta["cell_name"]))
all_cell_lines = cell_line_meta["cell_name"].dropna().unique().tolist()

# This worker handles every NUM_WORKERS-th cell line starting at WORKER_ID
my_cell_lines = [cl for i, cl in enumerate(all_cell_lines) if i % NUM_WORKERS == WORKER_ID]
log.info(f"  Worker {WORKER_ID}: {len(my_cell_lines)} / {len(all_cell_lines)} cell lines")
log.info(f"  First 5: {my_cell_lines[:5]}")


# ── 3. Open h5py temp files (skip already-done cell lines) ───────────────────
def _safe_name(cl: str) -> str:
    return str(cl).replace("/", "_").replace(" ", "_").replace("\\", "_")


def _open_temp(cl: str) -> h5py.File:
    path = TEMP_DIR / f"{_safe_name(cl)}.h5"
    f = h5py.File(path, "a")
    if "data" not in f:
        f.create_dataset("data",     shape=(0,), maxshape=(None,), dtype="float32",
                         chunks=(1_000_000,), compression="lzf")
        f.create_dataset("indices",  shape=(0,), maxshape=(None,), dtype="int32",
                         chunks=(1_000_000,), compression="lzf")
        f.create_dataset("indptr",   data=np.array([0], dtype="int64"),
                         maxshape=(None,), chunks=(100_000,))
        f.create_dataset("obs_json", shape=(0,), maxshape=(None,),
                         dtype=h5py.string_dtype(), chunks=(10_000,))
    return f


h5_files: dict[str, h5py.File] = {}
buffers:  dict[str, dict]      = {}

for cl in my_cell_lines:
    if (OUTPUT_DIR / f"{_safe_name(cl)}.h5ad").exists():
        log.info(f"  Skipping {cl!r} (h5ad already exists)")
        continue
    h5_files[cl] = _open_temp(cl)
    buffers[cl]  = {"data": [], "indices": [], "cell_nnz": [], "obs": []}

active_cls = set(h5_files)
log.info(f"  {len(active_cls)} cell lines to process")


# ── 4. Flush helper ───────────────────────────────────────────────────────────
def flush(cl: str) -> None:
    buf = buffers[cl]
    if not buf["obs"]:
        return
    f = h5_files[cl]

    new_data    = np.array(buf["data"],    dtype="float32")
    new_indices = np.array(buf["indices"], dtype="int32")

    cur_nnz = int(f["data"].shape[0])
    f["data"].resize((cur_nnz + len(new_data),))
    f["data"][cur_nnz:] = new_data
    f["indices"].resize((cur_nnz + len(new_indices),))
    f["indices"][cur_nnz:] = new_indices

    cell_nnz   = np.array(buf["cell_nnz"], dtype="int64")
    last_ptr   = int(f["indptr"][-1])
    new_indptr = last_ptr + np.cumsum(cell_nnz)
    cur_ptr    = int(f["indptr"].shape[0])
    f["indptr"].resize((cur_ptr + len(new_indptr),))
    f["indptr"][cur_ptr:] = new_indptr

    obs_arr = np.array([json.dumps(o) for o in buf["obs"]])
    cur_obs = int(f["obs_json"].shape[0])
    f["obs_json"].resize((cur_obs + len(obs_arr),))
    f["obs_json"][cur_obs:] = obs_arr

    f.flush()
    buf["data"].clear()
    buf["indices"].clear()
    buf["cell_nnz"].clear()
    buf["obs"].clear()


def flush_all() -> None:
    for cl in active_cls:
        flush(cl)


# ── 5. Shard-by-shard streaming with checkpoint ───────────────────────────────
start_shard = 0
if CHECKPOINT_FILE.exists():
    with open(CHECKPOINT_FILE) as f:
        start_shard = json.load(f).get("next_shard", 0)
    log.info(f"Resuming from shard {start_shard} / {N_SHARDS}")
else:
    log.info(f"Starting from shard 0 / {N_SHARDS}")

log.info("Streaming Tahoe-100M shard by shard...")

for shard_idx in range(start_shard, N_SHARDS):
    log.info(f"  Shard {shard_idx + 1}/{N_SHARDS}")

    with tempfile.TemporaryDirectory(dir=str(BASE_DIR)) as _tmpdir:
        _local = hf_hub_download(
            repo_id="vevotx/Tahoe-100M",
            filename=f"data/train-{shard_idx:05d}-of-{N_SHARDS:05d}.parquet",
            repo_type="dataset",
            local_dir=_tmpdir,
            local_dir_use_symlinks=False,
        )
        _shard_table = pq.read_table(_local)
    shard_rows = _shard_table.to_pylist()
    del _shard_table

    for cell in tqdm(shard_rows, unit="cell", desc=f"shard {shard_idx+1:05d}", leave=False):
        cl = cl_id_to_name.get(cell.get("cell_line_id", ""))
        if cl not in active_cls:
            continue

        genes = cell["genes"]
        exprs = cell["expressions"]
        if exprs and exprs[0] < 0:
            genes = genes[1:]
            exprs = exprs[1:]

        col_idx    = [token_id_to_col[g] for g in genes if g in token_id_to_col]
        valid_expr = [e for g, e in zip(genes, exprs) if g in token_id_to_col]

        buf = buffers[cl]
        buf["data"].extend(valid_expr)
        buf["indices"].extend(col_idx)
        buf["cell_nnz"].append(len(valid_expr))
        buf["obs"].append({k: v for k, v in cell.items() if k not in ("genes", "expressions")})

        if len(buf["obs"]) >= BATCH_SIZE:
            flush(cl)

    del shard_rows
    gc.collect()
    # Flush all and checkpoint after every shard — safe resume point
    flush_all()
    with open(CHECKPOINT_FILE, "w") as ckpt:
        json.dump({"next_shard": shard_idx + 1, "worker_id": WORKER_ID}, ckpt)

for f in h5_files.values():
    f.close()
log.info("Streaming complete.")


# ── 6. Convert temp h5 → h5ad ────────────────────────────────────────────────
_sample_drop = [c for c in ["drug", "plate"] if c in sample_meta.columns]
_drug_drop   = [c for c in ["canonical_smiles", "pubchem_cid", "moa-fine"] if c in drug_meta.columns]

_has_cellosaur = "Cell_ID_Cellosaur" in cell_line_meta.columns
if not _has_cellosaur:
    log.warning("  'Cell_ID_Cellosaur' not in cell_line_metadata — skipping that merge")

log.info("Converting temp files → h5ad...")
for cl in my_cell_lines:
    safe = _safe_name(cl)
    out_path = OUTPUT_DIR / f"{safe}.h5ad"
    if out_path.exists():
        continue
    tmp_path = TEMP_DIR / f"{safe}.h5"
    if not tmp_path.exists():
        log.warning(f"  {cl}: temp file missing, skipping")
        continue

    log.info(f"  {cl} ...")

    with h5py.File(tmp_path, "r") as f:
        obs_strs = f["obs_json"][:]
        n_cells  = int(f["indptr"].shape[0]) - 1

    if n_cells == 0:
        log.warning(f"  {cl}: 0 cells, skipping")
        tmp_path.unlink()
        continue

    obs_df = pd.DataFrame([json.loads(s) for s in obs_strs])
    del obs_strs
    gc.collect()

    obs_df = pd.merge(obs_df, sample_meta.drop(columns=_sample_drop, errors="ignore"),
                      on="sample", how="left").reset_index(drop=True)
    obs_df = pd.merge(obs_df, drug_meta.drop(columns=_drug_drop, errors="ignore"),
                      on="drug", how="left").reset_index(drop=True)
    if _has_cellosaur and "cell_line_id" in obs_df.columns:
        obs_df = pd.merge(obs_df, cell_line_meta,
                          left_on="cell_line_id", right_on="Cell_ID_Cellosaur",
                          how="left").reset_index(drop=True)

    adata = anndata.AnnData(
        X   = csr_matrix((n_cells, n_genes), dtype=np.float32),
        obs = obs_df,
        var = pd.DataFrame(index=pd.Index(gene_names, name="ensembl_id")),
    )
    adata.obs_names = pd.Index([f"{safe}_{j}" for j in range(n_cells)])
    adata.write_h5ad(out_path)
    del adata, obs_df
    gc.collect()

    with h5py.File(tmp_path, "r") as src, h5py.File(out_path, "a") as dst:
        del dst["X"]
        x_grp = dst.create_group("X")
        src.copy("data",    x_grp)
        src.copy("indices", x_grp)
        src.copy("indptr",  x_grp)
        x_grp.attrs["encoding-type"]    = "csr_matrix"
        x_grp.attrs["encoding-version"] = "0.1.0"
        x_grp.attrs["shape"]            = np.array([n_cells, n_genes], dtype="int64")

    log.info(f"    -> {n_cells:,} cells  {out_path}")
    tmp_path.unlink()

log.info(f"Worker {WORKER_ID} done!")
