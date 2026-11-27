"""Evaluate the frozen fovea and optic-disc locator on three annotated cohorts."""

import argparse
import csv
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np
import torch

from etdrs_grid import find_fovea_and_disc_learned, fov_mask


PANEL = Path(__file__).resolve().parent.parent
IDRID = "IDRiD C"
GAMMA = "GAMMA"
REFUGE = "REFUGE2"
IDRID_SPLIT = "test"
GAMMA_SPLIT = "training"
REFUGE_SPLITS = ("train", "val", "test")
WORKING_SIDE = 512
COORDINATE = "expert coordinate"
CENTROID = "expert mask centroid"


def index_unique(rows, source):
    indexed = {}
    for scan_id, value in rows:
        if not scan_id or scan_id in indexed:
            raise ValueError(f"{source}: empty or duplicate scan ID {scan_id!r}")
        indexed[scan_id] = value
    return indexed


def index_files(directory, suffixes):
    return index_unique(
        ((p.stem, p) for p in sorted(directory.iterdir())
         if p.is_file() and p.suffix.lower() in suffixes),
        directory,
    )


def idrid_coordinates(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = csv.reader(handle)
        next(rows)
        return index_unique(
            ((row[0].strip(), (float(row[1]), float(row[2])))
             for row in rows if row and any(field.strip() for field in row)),
            path,
        )


def gamma_coordinates(path):
    # The local workbook is a single sheet with inline text IDs and numeric X/Y.
    # Reading these cells directly preserves leading zeros without an Excel dependency.
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as workbook:
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))

    def read_row(row):
        cells = {}
        for cell in row.findall("x:c", ns):
            column = cell.attrib["r"].rstrip("0123456789")
            if cell.get("t") == "inlineStr":
                cells[column] = cell.findtext("x:is/x:t", namespaces=ns)
            else:
                cells[column] = cell.findtext("x:v", namespaces=ns)
        return cells

    rows = iter(sheet.findall("x:sheetData/x:row", ns))
    header = read_row(next(rows))
    if [header.get(column) for column in "ABC"] != ["data", "Fovea_X", "Fovea_Y"]:
        raise ValueError(f"{path}: expected data, Fovea_X, and Fovea_Y in columns A–C")
    return index_unique(
        ((cells["A"].strip().zfill(4), (float(cells["B"]), float(cells["C"])))
         for cells in map(read_row, rows)),
        path,
    )


def require_match(label, images, expected, **annotations):
    for name, entries in annotations.items():
        missing = sorted(images.keys() - entries.keys())
        extra = sorted(entries.keys() - images.keys())
        if missing or extra:
            raise ValueError(f"{label} {name}: missing IDs {missing}, unmatched IDs {extra}")
    if len(images) != expected:
        raise ValueError(f"{label}: expected {expected} scans, found {len(images)}")


def load_cohorts(data_root):
    idrid = data_root / "IDRiD" / "C. Localization"
    gt = idrid / "2. Groundtruths"
    images = index_files(idrid / "1. Original Images" / "b. Testing Set", {".jpg"})
    fovea = idrid_coordinates(gt / "2. Fovea Center Location" / "IDRiD_Fovea_Center_Testing Set_Markups.csv")
    disc = idrid_coordinates(gt / "1. Optic Disc Center Location" / "b. IDRiD_OD_Center_Testing Set_Markups.csv")
    require_match(IDRID, images, 103, fovea=fovea, optic_disc=disc)
    yield IDRID, IDRID_SPLIT, images, fovea, disc, COORDINATE

    gamma = data_root / GAMMA
    images = index_files(gamma / "images", {".jpg"})
    fovea = gamma_coordinates(gamma / "fovea_localization_training_GT.xlsx")
    masks = index_files(gamma / "mask_DC", {".png"})
    require_match(GAMMA, images, 100, fovea=fovea, optic_disc=masks)
    yield GAMMA, GAMMA_SPLIT, images, fovea, masks, CENTROID

    for split in REFUGE_SPLITS:
        refuge = data_root / REFUGE / split
        images = index_files(refuge / "images", {".jpg"})
        masks = index_files(refuge / "mask", {".bmp", ".png"})
        require_match(f"{REFUGE}/{split}", images, 400, optic_disc=masks)
        yield REFUGE, split, images, None, masks, CENTROID


def disc_centroid(path, shape):
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"unreadable mask {path}")
    if mask.ndim != 2 or mask.shape != shape:
        raise ValueError(f"mask shape {mask.shape} does not match image shape {shape}")
    # 128 marks the disc outside the cup, 0 marks the cup, 255 marks the background.
    disc = (mask == 128) | (mask == 0)
    if not np.all(disc | (mask == 255)):
        raise ValueError(f"unexpected labels in mask {path}")
    moments = cv2.moments(disc.astype(np.uint8), binaryImage=True)
    area = moments["m00"]
    if not 0 < area < mask.size:
        raise ValueError(f"mask has no disc or no background: {path}")
    return moments["m10"] / area, moments["m01"] / area


def score_scan(dataset, split, scan_id, path, fovea_gt, disc_gt, disc_source, checkpoint, device):
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"unreadable image {path}")
    h, w = img.shape[:2]
    if disc_source == CENTROID:
        disc_gt = disc_centroid(disc_gt, (h, w))

    scale = WORKING_SIDE / max(h, w)
    small = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    fov, (cx, cy, radius) = fov_mask(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
    if radius <= 0 or not fov.any():
        raise ValueError("cannot measure a valid field-of-view radius")
    fovea_pred, disc_pred = find_fovea_and_disc_learned(
        small, cx, cy, radius, ckpt_path=str(checkpoint), device=device,
    )

    radius_px = radius / scale
    landmarks = [("optic_disc", disc_gt, disc_pred, disc_source)]
    if fovea_gt is not None:
        landmarks.insert(0, ("fovea", fovea_gt, fovea_pred, COORDINATE))
    for landmark, gt, pred, source in landmarks:
        if not (0 <= gt[0] < w and 0 <= gt[1] < h):
            raise ValueError(f"{landmark} reference {gt} outside the {w}×{h} image")
        if pred is None or not all(math.isfinite(value) for value in pred):
            raise ValueError(f"missing or invalid {landmark} prediction")
        x, y = (value / scale for value in pred)
        error = math.hypot(x - gt[0], y - gt[1])
        yield {
            "dataset": dataset, "split": split, "scan_id": scan_id,
            "landmark": landmark, "reference_source": source,
            "gt_x": gt[0], "gt_y": gt[1], "pred_x": x, "pred_y": y,
            "fov_radius_px": radius_px, "error_px": error,
            "error_pct_fov_radius": 100 * error / radius_px,
        }


def summarize(rows, dataset, split, landmark):
    cohort = [
        r for r in rows if r["dataset"] == dataset and r["landmark"] == landmark
        and (split == "all" or r["split"] == split)
    ]
    px = np.array([r["error_px"] for r in cohort])
    pct = np.array([r["error_pct_fov_radius"] for r in cohort])
    return {
        "dataset": dataset, "split": split, "landmark": landmark,
        "reference_source": cohort[0]["reference_source"], "n": len(cohort),
        "mean_px": round(float(px.mean()), 4), "median_px": round(float(np.median(px)), 4),
        "mean_pct_fov_radius": round(float(pct.mean()), 4),
        "median_pct_fov_radius": round(float(np.median(pct)), 4),
        "hit_within_5pct_pct": round(float((pct <= 5).mean()) * 100, 4),
        "hit_within_10pct_pct": round(float((pct <= 10).mean()) * 100, 4),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=PANEL.parent / "dataset")
    parser.add_argument("--checkpoint", type=Path, default=PANEL / "models" / "fovea_disc_locator.pt")
    parser.add_argument("--output-dir", type=Path, default=PANEL / "results" / "detector_zero_shot")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint is missing: {args.checkpoint}")

    cohorts = list(load_cohorts(args.data_root))
    cv2.setNumThreads(1)
    if torch.device(args.device).type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    rows = []
    for dataset, split, images, fovea, disc, disc_source in cohorts:
        for scan_id, path in images.items():
            try:
                rows.extend(score_scan(
                    dataset, split, scan_id, path, None if fovea is None else fovea[scan_id],
                    disc[scan_id], disc_source, args.checkpoint.resolve(), args.device,
                ))
            except (ValueError, RuntimeError, cv2.error) as exc:
                raise RuntimeError(f"{dataset}/{split}/{scan_id}: {exc}") from exc
        print(f"{dataset}/{split}: scored {len(images)} scans", flush=True)

    groups = [
        (IDRID, IDRID_SPLIT, "fovea"), (IDRID, IDRID_SPLIT, "optic_disc"),
        (GAMMA, GAMMA_SPLIT, "fovea"), (GAMMA, GAMMA_SPLIT, "optic_disc"),
        (REFUGE, "all", "optic_disc"),
        *((REFUGE, split, "optic_disc") for split in REFUGE_SPLITS),
    ]
    summary = [summarize(rows, *group) for group in groups]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_scan.csv", rows)
    write_csv(args.output_dir / "summary.csv", summary)
    print(f"Saved {len(rows)} landmark measurements in {args.output_dir}")


if __name__ == "__main__":
    main()
