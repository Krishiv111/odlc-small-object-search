"""Summarize the leave-one-scene-out sweep across seeds, scored on merged
objects (not box pieces). One DQN run is noisy, so each feature set is trained
with several seeds and reported as a mean and a min-max range.

Expects results/loso_objects/{raw,anomaly}_{base}_s{seed}.csv from
train_rl_generalization.py, plus results/anomaly_sort_baseline.csv.

Usage:
    python src/compare_loso_seeds.py
"""
from pathlib import Path

import pandas as pd

BASES = ["frame_multi", "frame_mannequin_tent", "frame_single_tent", "frame_tent_closeup"]
DIR = Path("results/loso_objects")


def held_out(feature: str, seed: int) -> pd.DataFrame:
    parts = []
    for base in BASES:
        df = pd.read_csv(DIR / f"{feature}_{base}_s{seed}.csv")
        df = df[df["status"].str.contains("HELD OUT")].copy()
        df["scene"] = base
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def main():
    seeds = sorted({int(p.stem.rsplit("_s", 1)[1]) for p in DIR.glob("raw_*_s*.csv")})
    rows, per_scene = [], []
    for feature in ["raw", "anomaly"]:
        pcts = []
        for seed in seeds:
            df = held_out(feature, seed)
            pcts.append(100 * df.trained_agent.sum() / df.oracle_best.sum())
            for scene, g in df.groupby("scene"):
                per_scene.append({"features": feature, "seed": seed, "scene": scene,
                                  "found": g.trained_agent.sum(), "oracle_best": g.oracle_best.sum()})
        rows.append({"method": f"{feature} features + RL", "mean_pct": sum(pcts) / len(pcts),
                     "min_pct": min(pcts), "max_pct": max(pcts), "seeds": len(seeds)})

    ref = held_out("raw", seeds[0])
    best = ref.oracle_best.sum()
    rows.append({"method": "random tiles", "mean_pct": 100 * ref.random_avg.sum() / best,
                 "min_pct": None, "max_pct": None, "seeds": None})
    sort = pd.read_csv("results/anomaly_sort_baseline.csv")
    rows.append({"method": "anomaly sort, no RL", "mean_pct": 100 * sort.anomaly_sort_found.sum() / sort.oracle_best.sum(),
                 "min_pct": None, "max_pct": None, "seeds": None})

    summary = pd.DataFrame(rows)
    scenes = pd.DataFrame(per_scene)
    summary.to_csv(DIR / "summary.csv", index=False)
    scenes.to_csv(DIR / "per_scene.csv", index=False)

    print(f"Held-out objects found, % of oracle-best ({best:.0f} objects over all held-out frames):")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.0f}"))
    print("\nPer scene (found / oracle best), each seed:")
    pivot = scenes.assign(score=lambda d: d.found.astype(int).astype(str) + "/" + d.oracle_best.astype(int).astype(str))
    print(pivot.pivot_table(index=["features", "seed"], columns="scene", values="score", aggfunc="first").to_string())


if __name__ == "__main__":
    main()
