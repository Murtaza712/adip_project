"""
cache_graph_dataset.py
======================
Extract and serialize high-resolution ETDRS-tagged heterogeneous retinal graphs
for every APTOS split (`train`, `val`, `test`), with periodic checkpointing so
extraction can be safely resumed if interrupted.

Usage:
    .venv/bin/python 05_Novel_Contribution_ETDRS_VasculoGNN/code/cache_graph_dataset.py \
        --target-size 1024 --workers 4
"""

import os
import sys
import csv
import time
import argparse
import concurrent.futures
import cv2
import torch

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(CODE_DIR)
MODELS_DIR = os.path.join(MODULE_DIR, "models")
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

from data_splits import build_and_save_splits
from vasculo_etdrs_dip import extract_etdrs_heterogeneous_graph


def _process_row(args):
    row, target_size = args
    img = cv2.imread(row["filepath"])
    if img is None:
        return None
    data = extract_etdrs_heterogeneous_graph(
        img,
        binary_label=int(row["binary_label"]),
        diagnosis=int(row["diagnosis"]),
        id_code=row["id_code"],
        target_size=target_size,
        return_debug=False,
    )
    if data is None:
        return None

    # Serialize as plain dict of numpy arrays to avoid PyG IPC file-descriptor limits
    return {
        "x": data.x.numpy(),
        "edge_index": data.edge_index.numpy(),
        "edge_attr": data.edge_attr.numpy(),
        "sector_id": data.sector_id.numpy(),
        "global_biomarkers": data.global_biomarkers.numpy(),
        "y": data.y.numpy(),
        "diagnosis": data.diagnosis.numpy(),
        "id_code": data.id_code,
    }


def _to_pyg_data(rec):
    from torch_geometric.data import Data

    return Data(
        x=torch.from_numpy(rec["x"]),
        edge_index=torch.from_numpy(rec["edge_index"]),
        edge_attr=torch.from_numpy(rec["edge_attr"]),
        sector_id=torch.from_numpy(rec["sector_id"]),
        global_biomarkers=torch.from_numpy(rec["global_biomarkers"]),
        y=torch.from_numpy(rec["y"]),
        diagnosis=torch.from_numpy(rec["diagnosis"]),
        id_code=rec["id_code"],
    )


def cache_split(split_name: str, target_size: int = 1024, workers: int = 4, limit: int = 0):
    split_csv = os.path.join(MODELS_DIR, f"aptos_raw_{split_name}_split.csv")
    if not os.path.exists(split_csv):
        build_and_save_splits()

    rows = list(csv.DictReader(open(split_csv, encoding="utf-8")))
    if limit > 0:
        rows = rows[:limit]

    out_path = os.path.join(MODELS_DIR, f"etdrs_graphs_{split_name}_{target_size}.pt")
    partial_path = os.path.join(MODELS_DIR, f"etdrs_graphs_{split_name}_{target_size}.partial.pt")

    if os.path.exists(out_path) and limit == 0:
        print(f"[{split_name}] Already cached: {out_path}")
        return

    records = []
    done_ids = set()
    if os.path.exists(partial_path) and limit == 0:
        records = torch.load(partial_path, weights_only=False)
        done_ids = {r["id_code"] for r in records}
        print(f"[{split_name}] Resuming from partial checkpoint: {len(records)}/{len(rows)}")

    pending = [(r, target_size) for r in rows if r["id_code"] not in done_ids]
    if not pending:
        pyg_list = [_to_pyg_data(r) for r in records]
        torch.save(pyg_list, out_path)
        if os.path.exists(partial_path):
            os.remove(partial_path)
        return

    t0 = time.time()
    dropped = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(_process_row, pending, chunksize=8), 1):
            if res is None:
                dropped += 1
            else:
                records.append(res)

            if idx % 200 == 0 or idx == len(pending):
                elapsed = time.time() - t0
                rate = idx / max(elapsed, 1e-6)
                print(
                    f"  [{split_name}] {len(done_ids) + idx}/{len(rows)} "
                    f"({rate:.2f} img/s | valid={len(records)} | dropped={dropped})",
                    flush=True,
                )
                if limit == 0:
                    torch.save(records, partial_path)

    pyg_list = [_to_pyg_data(r) for r in records]
    torch.save(pyg_list, out_path)
    if os.path.exists(partial_path) and limit == 0:
        os.remove(partial_path)
    print(f"[OK] Saved {len(pyg_list)} graphs to {out_path} in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Extract and cache high-res ETDRS VasculoGNN graphs.")
    parser.add_argument("--target-size", type=int, default=1024, help="Normalized FOV square resolution.")
    parser.add_argument("--workers", type=int, default=4, help="Number of CPU worker processes.")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap per split for quick dry runs.")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    for split in ["train", "val", "test"]:
        cache_split(split, target_size=args.target_size, workers=args.workers, limit=args.limit)


if __name__ == "__main__":
    main()
