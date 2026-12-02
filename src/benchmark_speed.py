"""Real wall-clock speed benchmark: how long does each approach actually
take, in seconds, on Forge's real model? Every speed claim made so far in
RESULTS.md ("2 tiles vs 24") is a proxy -- this measures real time, which is
the number that actually decides whether tiling/RL is worth it for
competition, versus just running the detector on the full image.

Compares, on the same real frame + same loaded model:
  1. full-image detection (one call)
  2. budget tiling: only the 2 tiles an RL agent with budget=2 would check
     (the actual best 2 tiles, from the oracle -- stands in for "agent
     picks, then we run the detector on its picks")
  3. exhaustive tiling: all 24 tiles, same crop/detect method as the oracle

Also times a DQN forward pass (the agent's own "thinking" cost) separately,
since that's the one part of "RL overhead" that isn't just YOLO calls.

Usage:
    python src/benchmark_speed.py --image data/real/tent_mannequin_multi.jpg \
        --model models/forge_yolo11n_v19_best.pt --oracle results/tile_oracle_real.csv
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from sahi.predict import get_prediction

from dqn_agent import QNet
from tile_grid import build_grid, crop
from tiled_inference import build_model


def time_it(fn, repeats: int):
    times = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return float(np.mean(times)), float(np.std(times)), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="data/real/tent_mannequin_multi.jpg")
    parser.add_argument("--model", default="models/forge_yolo11n_v19_best.pt")
    parser.add_argument("--oracle", default="results/tile_oracle_real.csv")
    parser.add_argument("--budget", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--out", default="results/speed_benchmark.csv")
    args = parser.parse_args()

    model = build_model(confidence_threshold=0.25, model_path=args.model)
    tmp_path = Path("data/_bench_tmp.jpg")

    # Warm-up: the model's first call pays one-time setup cost (lazy init,
    # whatever internal caching ultralytics/torch does on first inference).
    # Without this, whichever method runs first in the script unfairly eats
    # that cost. Do a throwaway call before timing anything.
    _warmup_img = cv2.imread(args.image)
    model.model.predict(_warmup_img, conf=0.25, verbose=False)

    # --- 1. Full image ---
    def run_full():
        return get_prediction(args.image, model)

    full_mean, full_std, full_result = time_it(run_full, args.repeats)
    full_dets = len(full_result.object_prediction_list)

    # --- 2. Exhaustive tiling (all tiles, native grid, same method as oracle) ---
    tiles = build_grid(args.image, tile_size=args.tile_size)

    def run_exhaustive():
        total_dets = 0
        for tile in tiles:
            tile_img = crop(args.image, tile)
            cv2.imwrite(str(tmp_path), tile_img)
            result = get_prediction(str(tmp_path), model)
            total_dets += len(result.object_prediction_list)
        return total_dets

    exhaustive_mean, exhaustive_std, exhaustive_dets = time_it(run_exhaustive, args.repeats)

    # --- 3. Budget tiling (only the real oracle-best N tiles) ---
    oracle = pd.read_csv(args.oracle)
    best_tile_ids = oracle.nlargest(args.budget, "num_detections")["tile_id"].tolist()
    best_tiles = [t for t in tiles if t.tile_id in best_tile_ids]

    def run_budget():
        total_dets = 0
        for tile in best_tiles:
            tile_img = crop(args.image, tile)
            cv2.imwrite(str(tmp_path), tile_img)
            result = get_prediction(str(tmp_path), model)
            total_dets += len(result.object_prediction_list)
        return total_dets

    budget_mean, budget_std, budget_dets = time_it(run_budget, args.repeats)
    tmp_path.unlink(missing_ok=True)

    # --- 3b. Budget tiling, BATCHED: one forward pass for all picked tiles,
    # no per-tile temp-file writes. Bypasses SAHI's get_prediction (which is
    # built for one image at a time) and calls the underlying ultralytics
    # model directly with a list of crops. ---
    def run_budget_batched():
        imgs = [crop(args.image, tile) for tile in best_tiles]
        results = model.model.predict(imgs, conf=0.25, verbose=False)
        return sum(len(r.boxes) for r in results)

    budget_batched_mean, budget_batched_std, budget_batched_dets = time_it(run_budget_batched, args.repeats)

    # --- 3c. Exhaustive tiling, BATCHED: same idea, all tiles in one call ---
    def run_exhaustive_batched():
        imgs = [crop(args.image, tile) for tile in tiles]
        results = model.model.predict(imgs, conf=0.25, verbose=False)
        return sum(len(r.boxes) for r in results)

    exhaustive_batched_mean, exhaustive_batched_std, exhaustive_batched_dets = time_it(run_exhaustive_batched, args.repeats)

    # --- 4. DQN agent's own "thinking" cost (forward pass only, not YOLO) ---
    num_tiles = len(tiles)
    state_dim = num_tiles  # single-image env: just the visited mask
    qnet = QNet(state_dim=state_dim, action_dim=num_tiles)
    state = torch.zeros(state_dim)

    def run_agent_think():
        for _ in range(args.budget):
            with torch.no_grad():
                qnet(state)
        return None

    agent_mean, agent_std, _ = time_it(run_agent_think, args.repeats)

    rows = [
        {"method": "full image (1 call)", "mean_sec": full_mean, "std_sec": full_std,
         "detector_calls": 1, "detections": full_dets},
        {"method": f"budget tiling, sequential ({args.budget} calls)", "mean_sec": budget_mean, "std_sec": budget_std,
         "detector_calls": args.budget, "detections": budget_dets},
        {"method": f"budget tiling, BATCHED (1 call, {args.budget} tiles)", "mean_sec": budget_batched_mean,
         "std_sec": budget_batched_std, "detector_calls": 1, "detections": budget_batched_dets},
        {"method": f"exhaustive tiling, sequential ({num_tiles} calls)", "mean_sec": exhaustive_mean,
         "std_sec": exhaustive_std, "detector_calls": num_tiles, "detections": exhaustive_dets},
        {"method": f"exhaustive tiling, BATCHED (1 call, {num_tiles} tiles)", "mean_sec": exhaustive_batched_mean,
         "std_sec": exhaustive_batched_std, "detector_calls": 1, "detections": exhaustive_batched_dets},
        {"method": f"DQN agent thinking ({args.budget} picks, no YOLO)", "mean_sec": agent_mean,
         "std_sec": agent_std, "detector_calls": 0, "detections": None},
    ]
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    print(df.to_string(index=False))
    print(f"\nSequential budget tiling vs full image: "
          f"{'faster' if budget_mean < full_mean else 'SLOWER'} ({budget_mean:.2f}s vs {full_mean:.2f}s)")
    print(f"BATCHED budget tiling vs full image: "
          f"{'faster' if budget_batched_mean < full_mean else 'SLOWER'} "
          f"({budget_batched_mean:.2f}s vs {full_mean:.2f}s)")
    print(f"Batching speedup on budget tiling: {budget_mean / budget_batched_mean:.2f}x")
    print(f"Batching speedup on exhaustive tiling: {exhaustive_mean / exhaustive_batched_mean:.2f}x")
    print(f"Agent's own decision cost is {agent_mean*1000:.3f}ms total -- "
          f"{'negligible' if agent_mean < 0.01 * budget_mean else 'NOT negligible'} next to detector calls")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
