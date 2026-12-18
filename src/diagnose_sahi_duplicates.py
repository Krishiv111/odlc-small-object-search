"""Is SAHI double-counting detections, or is something else going on?

During the batching benchmark, SAHI's get_prediction reported 2 boxes on a
tile where a direct ultralytics call reported 1. Two things differ between
those paths, so this runs all four combinations on every tile of every real
base frame to separate them:

  A. SAHI   + tile saved to a temp JPEG   (what build_oracle_multi.py does)
  B. SAHI   + raw pixel array             (no JPEG round-trip)
  C. direct + raw pixel array             (what the batched benchmark does)
  D. direct + tile saved to a temp JPEG

A vs D and B vs C isolate SAHI. A vs B and C vs D isolate the JPEG
round-trip. A "duplicate pair" is two boxes on the same tile with IoU > 0.5.

Usage:
    python src/diagnose_sahi_duplicates.py
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sahi import AutoDetectionModel
from sahi.predict import get_prediction

from build_oracle_multi import REAL_BASE_IMAGES
from tile_grid import build_grid, crop

CONF = 0.25


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def dup_pairs(boxes):
    return sum(
        1
        for i in range(len(boxes))
        for j in range(i + 1, len(boxes))
        if iou(boxes[i][2], boxes[j][2]) > 0.5
    )


def sahi_boxes(model, image):
    preds = get_prediction(image, model).object_prediction_list
    return [(p.category.name, round(p.score.value, 3), p.bbox.to_xyxy()) for p in preds]


def direct_boxes(model, image):
    r = model.model.predict(image, conf=CONF, verbose=False)[0]
    names = r.names
    return [
        (names[int(c)], round(float(s), 3), b.tolist())
        for c, s, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)
    ]


def fmt(boxes):
    return "; ".join(f"{name}@{conf}" for name, conf, _ in boxes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/forge_yolo11n_v19_best.pt")
    parser.add_argument("--out", default="results/sahi_duplicate_diagnosis.csv")
    args = parser.parse_args()

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics", model_path=args.model,
        confidence_threshold=CONF, device="cpu",
    )
    tmp = Path("data/_diag_tmp.jpg")
    rows = []

    for image_id, path in REAL_BASE_IMAGES.items():
        for tile in build_grid(path, tile_size=320):
            bgr = crop(path, tile)
            cv2.imwrite(str(tmp), bgr)
            rgb = np.ascontiguousarray(bgr[:, :, ::-1])

            paths = {
                "A_sahi_jpeg": sahi_boxes(model, str(tmp)),
                "B_sahi_array": sahi_boxes(model, rgb),
                "C_direct_array": direct_boxes(model, bgr),
                "D_direct_jpeg": direct_boxes(model, str(tmp)),
            }
            row = {"image_id": image_id, "tile_id": tile.tile_id}
            for name, boxes in paths.items():
                row[f"{name}_n"] = len(boxes)
                row[f"{name}_dups"] = dup_pairs(boxes)
                row[f"{name}_boxes"] = fmt(boxes)
            rows.append(row)

    tmp.unlink(missing_ok=True)
    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    count_cols = [c for c in df.columns if c.endswith("_n")]
    dup_cols = [c for c in df.columns if c.endswith("_dups")]
    print("Total detections per path, per frame:")
    print(df.groupby("image_id")[count_cols].sum().to_string())
    print("\nTotal over all frames:")
    print(df[count_cols].sum().to_string())
    print("\nDuplicate pairs (IoU > 0.5, same tile) per path:")
    print(df[dup_cols].sum().to_string())

    disagree = df[df[count_cols].nunique(axis=1) > 1]
    print(f"\nTiles where the four paths disagree on count: {len(disagree)} of {len(df)}")
    for _, r in disagree.iterrows():
        print(f"\n{r.image_id} tile {r.tile_id}:")
        for name in ["A_sahi_jpeg", "B_sahi_array", "C_direct_array", "D_direct_jpeg"]:
            print(f"  {name:15s} n={r[name + '_n']}  {r[name + '_boxes']}")
    print(f"\nSaved {args.out}")

    print("\nTile detections in full-image coordinates vs. a full-image run:")
    frag_rows = []
    for image_id, path in REAL_BASE_IMAGES.items():
        full = direct_boxes(model, cv2.imread(path))
        print(f"\n{image_id}: full image -> {len(full)} boxes")
        for name, conf, b in full:
            print(f"  full      [{', '.join(str(round(v)) for v in b)}] {name}@{conf}")
        for tile in build_grid(path, tile_size=320):
            for name, conf, (x1, y1, x2, y2) in direct_boxes(model, crop(path, tile)):
                edges = "".join(
                    s for s, hit in [("L", x1 < 2), ("T", y1 < 2), ("R", x2 > tile.w - 2), ("B", y2 > tile.h - 2)] if hit
                ) or "-"
                box = [x1 + tile.x, y1 + tile.y, x2 + tile.x, y2 + tile.y]
                print(f"  tile {tile.tile_id:2d}   [{', '.join(str(round(v)) for v in box)}] {name}@{conf} edge={edges}")
                frag_rows.append({"image_id": image_id, "tile_id": tile.tile_id, "conf": conf,
                                  "x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "edges": edges})
    frag_out = Path(args.out).with_name("tile_fragments_vs_full.csv")
    pd.DataFrame(frag_rows).to_csv(frag_out, index=False)
    print(f"\nSaved {frag_out}")


if __name__ == "__main__":
    main()
