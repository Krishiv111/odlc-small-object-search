"""Precompute per-tile detections + features across MULTIPLE images, on a
shared grid, for the generalization experiment (train on some images, test
on a held-out one the agent never saw).

Usage:
    python src/build_oracle_multi.py --out results/tile_oracle_multi.csv
"""
import argparse
from pathlib import Path

import cv2
import pandas as pd
from sahi import AutoDetectionModel
from sahi.predict import get_prediction

from multi_image_grid import tile_features
from multi_image_grid import build_grid as build_grid_resized
from multi_image_grid import crop as crop_resized
from multi_image_grid import load_resized
from tile_grid import build_grid as build_grid_native
from tile_grid import crop as crop_native

PLACEHOLDER_IMAGES = {
    "vehicles_lot": "data/sample.jpg",
    "desert_convoy": "data/multi/terrain2.png",
    "marina_boats": "data/multi/obb_test_image.png",
}

# Real frames pulled from Forge's own flight_video.mp4 (clean, no baked-in
# overlay), all from one flight pass but at different points in the
# recording, so target position/background varies between them.
REAL_BASE_IMAGES = {
    "frame_multi": "data/real/tent_mannequin_multi.jpg",
    "frame_mannequin_tent": "data/real/mannequin_tent.jpg",
    "frame_single_tent": "data/real/single_tent.jpg",
    "frame_tent_closeup": "data/real/tent_closeup.jpg",
}

# Synthetic brightness/rotation/flip variants of each base frame (see
# augment_frames.py). These only ever appear on the TRAINING side of a
# generalization split -- the held-out scene's base id and all its variants
# are excluded together (see train_rl_generalization.py --held-out-base), so
# augmenting doesn't leak the held-out scene's content into training.
REAL_AUGMENTED_IMAGES = {
    f"{base_id}_{variant}": f"data/real/augmented/{base_id}_{variant}.jpg"
    for base_id in REAL_BASE_IMAGES
    for variant in ["bright", "dark", "rot", "flip"]
}

REAL_IMAGES = {**REAL_BASE_IMAGES, **REAL_AUGMENTED_IMAGES}

# The tile grid doesn't overlap, so a tent sitting on a grid line is detected
# as separate pieces in neighboring tiles (see RESULTS.md, Dec 17 correction).
SAME_TILE_GAP_PX = 8
EDGE_TOUCH_PX = 2


def _same_object(a, ta, b, tb):
    """a, b: full-image boxes; ta, tb: the tiles they were detected in."""
    if ta.tile_id == tb.tile_id:
        gap_x = max(0, b[0] - a[2], a[0] - b[2])
        gap_y = max(0, b[1] - a[3], a[1] - b[3])
        return gap_x <= SAME_TILE_GAP_PX and gap_y <= SAME_TILE_GAP_PX
    if tb.x + tb.w == ta.x and tb.y == ta.y:  # make ta the left/top tile
        a, ta, b, tb = b, tb, a, ta
    if tb.y + tb.h == ta.y and tb.x == ta.x:
        a, ta, b, tb = b, tb, a, ta
    if ta.x + ta.w == tb.x and ta.y == tb.y:  # side by side: shared vertical line
        line = tb.x
        touches = a[2] >= line - EDGE_TOUCH_PX or b[0] <= line + EDGE_TOUCH_PX
        return touches and min(a[3], b[3]) > max(a[1], b[1])
    if ta.y + ta.h == tb.y and ta.x == tb.x:  # stacked: shared horizontal line
        line = tb.y
        touches = a[3] >= line - EDGE_TOUCH_PX or b[1] <= line + EDGE_TOUCH_PX
        return touches and min(a[2], b[2]) > max(a[0], b[0])
    return False


def merge_into_objects(boxes, box_tiles):
    """Group full-image boxes into objects: pieces of one target cut by a grid
    line, or overlapping boxes in one tile. Returns one object index per box."""
    parent = list(range(len(boxes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _same_object(boxes[i], box_tiles[i], boxes[j], box_tiles[j]):
                parent[find(i)] = find(j)

    roots = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(boxes))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--out", default="results/tile_oracle_multi.csv")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--dataset", choices=["placeholder", "real"], default="placeholder")
    args = parser.parse_args()
    IMAGES = REAL_IMAGES if args.dataset == "real" else PLACEHOLDER_IMAGES

    model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.model,
        confidence_threshold=args.confidence,
        device="cpu",
    )

    rows = []
    tmp_path = Path("data/_tile_tmp.jpg")

    for image_id, path in IMAGES.items():
        print(f"\n{image_id} ({path}):")
        if args.dataset == "real":
            # Real frames all share native resolution (1920x1080), so grid
            # natively instead of resizing -- resizing shrinks already-tiny
            # targets below what the model can reliably catch (see RESULTS.md).
            tiles = build_grid_native(path, tile_size=320)
            img = None
        else:
            tiles = build_grid_resized()
            img = load_resized(path)

        image_rows, box_tiles, boxes = [], [], []
        for tile in tiles:
            tile_img = crop_native(path, tile) if args.dataset == "real" else crop_resized(img, tile)
            if args.dataset == "real":
                # Raw pixels straight to the model: the old temp-JPEG round-trip
                # changed the input enough to create a duplicate box.
                result = model.model.predict(tile_img, conf=args.confidence, verbose=False)[0]
                tile_boxes = [
                    [x1 + tile.x, y1 + tile.y, x2 + tile.x, y2 + tile.y]
                    for x1, y1, x2, y2 in result.boxes.xyxy.tolist()
                ]
                boxes.extend(tile_boxes)
                box_tiles.extend([tile] * len(tile_boxes))
                n = len(tile_boxes)
            else:
                cv2.imwrite(str(tmp_path), tile_img)
                n = len(get_prediction(str(tmp_path), model).object_prediction_list)
            feats = tile_features(tile_img)
            image_rows.append(
                {
                    "image_id": image_id,
                    "tile_id": tile.tile_id,
                    "x": tile.x, "y": tile.y, "w": tile.w, "h": tile.h,
                    "num_detections": n,
                    "mean_r": feats[0], "mean_g": feats[1], "mean_b": feats[2],
                    "edge_density": feats[3],
                }
            )

        if args.dataset == "real":
            object_of_box = merge_into_objects(boxes, box_tiles)
            for row in image_rows:
                objs = sorted({o for o, t in zip(object_of_box, box_tiles) if t.tile_id == row["tile_id"]})
                # "o" prefix keeps pandas from parsing the ids as floats.
                row["object_ids"] = ";".join(f"o{o}" for o in objs)
                row["num_objects"] = len(objs)
            print(f"  {len(boxes)} box pieces -> {len(set(object_of_box))} objects")
        for row in image_rows:
            if row["num_detections"]:
                print(f"  tile {row['tile_id']}: {row['num_detections']} pieces, objects {row.get('object_ids', '-')}")
        rows.extend(image_rows)
    tmp_path.unlink(missing_ok=True)

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print(f"\nSaved {len(df)} rows across {len(IMAGES)} images to {args.out}")
    for image_id in IMAGES:
        total = df[df.image_id == image_id]["num_detections"].sum()
        print(f"  {image_id}: {total} box pieces across grid")


if __name__ == "__main__":
    main()
