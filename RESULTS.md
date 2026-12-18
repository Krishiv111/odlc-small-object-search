# Results

## Real mission data (current)

Everything below this section used stand-in data (a stock parking lot photo,
generic pretrained COCO model) while we waited on real team data. We now
have both: Forge's own trained detector (`YOLO11n`, run `yolo11n5`, classes
`tent` and `mannequin`) and real flight footage (`flight_video.mp4`,
1920x1080, 30fps). This section redoes all three experiments on the real
thing. The placeholder-data sections further down are kept for history, not
because they're still the current result.

**Setup:** 4 clean frames pulled from one real test flight (no pre-existing
detection overlay), each with real tents/mannequins at real altitude.
Confidence threshold 0.25, CPU only.

### Correction (Dec 17): detection counts below count tent *pieces*, not tents

The "SAHI double-counts" finding further down was wrong about the cause, and
chasing it turned up a bigger problem. Source: `src/diagnose_sahi_duplicates.py`,
outputs in `results/sahi_duplicate_diagnosis.csv` and
`results/tile_fragments_vs_full.csv`.

**SAHI is innocent.** Running SAHI and a direct model call on all 96 tiles
(4 frames x 24), each with and without saving the tile to a temp JPEG first,
gives identical results whenever the input is the same. The one extra box
(frame_multi, tile 11) appears only after the JPEG round-trip: compression
nudges the model into two boxes that overlap by IoU 0.71, right on the edge of
the default 0.7 NMS threshold. That box is a 19x5 px sliver, which leads to the
real issue:

**The non-overlapping 320px grid cuts the target tent, and every piece gets
counted.** On all 4 frames, every tile detection touches a tile edge. Putting
the boxes back into full-image coordinates:

| Frame | Target tent found by tiling? | Pieces counted | Target tent found by full image? |
|---|---|---|---|
| frame_multi | yes | 3 (2 tiles + JPEG duplicate) | yes |
| frame_mannequin_tent | yes | 2 | **no** |
| frame_single_tent | yes | 2 (tile 4 + tile 5) | yes |
| frame_tent_closeup | yes | 2 | yes |

So the oracle's per-tile `num_detections` (the RL reward, and every count in
the sections below) is roughly 2x the number of real objects. The RL agent was
still rewarded for picking tiles that contain part of the tent, so "it learned
where to look" holds up, but "found 3/3 detections" style numbers are inflated,
and choosing both halves of one tent paid double.

Two further corrections:
- The speed benchmark's "same detections either way (3 vs 3)" on frame_multi was
  a coincidence. Full image's 3 are three separate boxes; tiling's 3 are one
  tent in three pieces.
- Tiling found the target tent in 4/4 frames, the full-image run in 3/4 (it
  missed the tent in frame_mannequin_tent that tiling caught). That revives a
  small accuracy case for tiling. The full image's extra boxes are a large
  blue tarp/canopy edge in the top-right corner (tent@0.91) and two
  low-confidence "mannequins" that look like that tarp's straps. Whether the
  tarp counts as a target needs someone who was at the field.

### Generalization, take 4: rescored on whole objects, 3 seeds each

The fix: `build_oracle_multi.py` now runs the model on raw tile pixels (no
temp JPEG), maps every box to full-image coordinates, and merges boxes that
are pieces of one target (neighboring tiles, at least one touching the shared
grid line, overlapping along it; or overlapping boxes inside one tile).
`rl_env_multi.py` pays out only for objects not already found this episode,
and oracle-best is now the most distinct objects any 5 tiles can cover.
Across the 20 frames, **31 box pieces become 20 objects** (one tent per
frame, plus one extra box near the tarp straps in `frame_multi_bright`;
`frame_single_tent_rot` has none).

Single DQN runs turned out to be too noisy to compare feature sets, so each
leave-one-scene-out run was repeated with seeds 0, 1, 2 (budget 5, 500
episodes). Held-out totals, 20 objects possible:

| Method | Mean % of oracle-best | Range over seeds |
|---|---|---|
| anomaly features + RL | **60%** | 50 - 65% |
| raw color features + RL | 37% | 20 - 55% |
| random tiles | 30% | - |
| anomaly sort, no RL | 25% | - |

Per held-out scene (found / possible), seeds 0 / 1 / 2:

| Scene | anomaly + RL | raw + RL |
|---|---|---|
| frame_multi | 5/6, 5/6, 5/6 | 5/6, 3/6, 5/6 |
| frame_mannequin_tent | 4/5, 4/5, 3/5 | 4/5, 0/5, 0/5 |
| frame_single_tent | **0/4, 0/4, 0/4** | 1/4, 0/4, 0/4 |
| frame_tent_closeup | 1/5, 4/5, 5/5 | 1/5, 1/5, 2/5 |

**What changed vs. the old numbers:**
- The anomaly + RL result survives the honest reward: 60% now vs. 59% before,
  and every seed beats both random and the no-RL sort. The margin over random
  shrank (2x instead of almost 3x) because random looks better once each frame
  has one object instead of 2-3 pieces.
- The old raw-features "47%" was a lucky single run. Over 3 seeds raw color
  features are not reliably better than random.
- `frame_single_tent` is still unsolved and is now clearly worse than random
  (0/4 on every seed where random averages about 1): the anomaly features
  steer the agent away from that tent. That is the strongest argument yet for
  detector-grounded tile features (item 5 below) over any hand-built stat.
- Per-scene results still swing between seeds (tent_closeup 1/5 to 5/5), so
  only the totals are worth quoting.

Not yet redone with object counting: the single-image RL run and the speed
benchmark (`tile_oracle_real.csv`). The speed benchmark's timings stand; its
detection counts are pieces, see the correction above.

### Real baseline: does tiling still help?

On `tent_mannequin_multi.jpg` (2 tents + 1 mannequin in frame):

| method | slice size | overlap | detections | tiles checked | time (s) |
|---|---|---|---|---|---|
| full image | - | - | 3 | 1 | 6.36 |
| sliced | 320 | 0.1 | 3 | 28 | 31.83 |
| sliced | 320 | 0.2 | 3 | 32 | 35.43 |
| sliced | 512 | 0.1 | 4 | 15 | 16.67 |
| sliced | 512 | 0.2 | 4 | 15 | 17.41 |
| sliced | 640 | 0.1 | 4 | 8 | 18.44 |

**This is a genuinely different finding than the placeholder result below,
and it's worth being upfront about it.** On the stock photo with a generic
COCO model, tiling nearly tripled detections (34 vs 12). On real data with
Forge's fine-tuned model, full-image inference already finds all 3 real
targets — tiling barely changes the count (the 4 vs 3 difference on coarser
tiles is a likely tile-seam duplicate, not a new find, matching the
duplicate-detection caveat already flagged below).

![Real detections vs tiles](results/plots_real/detections_vs_tiles.png)

The likely reason: Forge's model was trained specifically to find these
targets at this altitude, so it doesn't need the "zoom in" trick that a
generic COCO model needed on tiny/unfamiliar objects. **This doesn't mean
tiling is useless** — it means the accuracy case for tiling is weaker once
the base model is actually fine-tuned for the task, and the real argument
for tiling (and for RL on top of it) is still the speed/compute one from
earlier: full image took 6.36s, the cheapest sliced config took 18.44s or
less depending on config, so tiling isn't obviously a win here on either
axis for this one frame. Needs more frames to say anything definitive — see
next steps.

### Real wall-clock speed test: is the "2 tiles vs 24" speed claim actually true?

Every speed claim up to this point was a proxy — "fewer tiles checked,"
never actual measured seconds. `src/benchmark_speed.py` times the real
thing, same loaded model, 5 repeated trials each for stability:

| method | detector calls | mean time | detections found |
|---|---|---|---|
| full image (1 call) | 1 | **0.98s** | 3 |
| budget tiling (2 tiles, the RL agent's picks) | 2 | **2.86s** | 3 |
| exhaustive tiling (24 tiles) | 24 | 22.12s | 3 |
| DQN agent's own decision cost (no YOLO) | 0 | 0.023s | — |

**This is the opposite of what we assumed, and it's an important correction.**
Checking only 2 tiles is 7.7x faster than checking all 24 — that part holds
up. But it is **slower than just running full-image detection** (2.86s vs
0.98s), and finds the exact same 3 detections either way. The reason:
each detector call has fixed overhead (loading/writing the crop, model
warm-up, its own NMS pass) that doesn't shrink proportionally with a
smaller crop — so 2 separate calls cost more in overhead than 1 call on
the whole image, even though each individual call processes far fewer
pixels. "Fewer tiles" was never the same claim as "fewer seconds," and we
had been treating them as interchangeable.

**What this means, honestly:** on this frame, with this implementation,
*full-image detection beats both tiling approaches on speed, and matches
them on accuracy.* The RL mechanism itself still works exactly as
documented (it picks the right 2 tiles out of 24, reliably) — but "is RL
worth deploying" and "does the tile-selection agent pick good tiles" are
two different questions, and this result answers the first one, not the
second, with a genuine "not as currently built." The fixed per-call
overhead is an implementation detail (separate temp-file writes, no
batching), not a law of physics — batching all picked tiles into one
forward pass instead of N separate calls would likely close most of this
gap, and is now a clear next step rather than an assumption.

### Follow-up: does batching the tile calls fix it?

Tried it. `src/benchmark_speed.py` now also times a batched variant — all
picked tiles go through the underlying model as one stacked forward pass
instead of N separate calls, bypassing SAHI's one-image-at-a-time API:

| method | mean time | detections found |
|---|---|---|
| full image (1 call) | 0.48s | 3 |
| budget tiling, sequential (2 calls) | 6.77s | 3 |
| **budget tiling, batched (1 call, 2 tiles)** | **1.67s** | 2 |
| exhaustive tiling, sequential (24 calls) | 14.79s | 3 |
| exhaustive tiling, batched (1 call, 24 tiles) | 43.51s | 2 |

(Run-to-run variance on this machine is large — full image measured 0.98s
in the first pass and 0.48s here, same code, same frame. Treat these as
directional, not precise, until benchmarked on a quiet/dedicated machine.)

**Mixed result, and worth being exact about both halves:**
- Batching the picked tiles *is* real: ~4x faster than calling them one at
  a time (6.77s → 1.67s). That part of the hypothesis was right.
- It still doesn't beat full image (1.67s vs 0.48s) on this one frame.
- It does *not* scale to checking everything — batching all 24 tiles into
  one call was *slower* than 24 sequential calls (43.51s vs 14.79s). Our
  CPU doesn't parallelize across a batch the way a GPU would, so stacking
  many tiles into one tensor just adds memory/padding overhead without a
  compute win. Batching only makes sense for a small, budget-limited
  number of tiles — which is exactly the RL use case, not the exhaustive
  one, so this isn't a dead end for the project, just a correction to
  "batch everything."

**Found something else while checking this, worth flagging on its own:**
the batched/direct-model path found 2 detections on the budget tiles where
the SAHI-based path (used everywhere else in this project, including to
build every oracle CSV) found 3. Traced it: SAHI reported *two* near-
identical-confidence boxes on the same tile (0.273 and 0.273) where the
direct model call found one. That's almost certainly a duplicate, not a
missed detection — consistent with the tile-seam duplicate caveat already
flagged earlier in this doc (the 512px/640px sliced configs finding 4 vs.
full image's 3). **This means some of the "3 detections" counts used
throughout this project's real-data results may include one inflated
duplicate from SAHI's own tiling behavior**, not 3 genuinely distinct
targets. Worth a dedicated duplicate-check pass before trusting any of
these detection counts as exact — flagged in next steps.

### Real RL experiment: budgeted tile selection

Same setup as the single-image RL experiment below, but on the real frame
and real model, grid of 24 tiles (320px, no overlap, native 1920x1080
resolution — resizing down to a shared canvas was tried first and it
shrank the targets below what the model could detect, see the note in the
generalization section).

| policy | tiles checked | detections found |
|---|---|---|
| trained DQN agent | 2 | 3 |
| random tile picks (avg of 50 runs) | 2 | 0.2 |
| oracle best possible (2-tile budget) | 2 | 3 |
| full exhaustive tiling | 24 | 3 |

![Real RL policy comparison](results/plots_real/rl_policy_comparison.png)

**This is the cleanest result in the whole project so far.** Only 2 of the
24 tiles actually contain anything (everything else is empty field), and the
trained agent learned to always pick exactly those 2 — perfect score,
checking 8% of the grid. Random guessing almost never finds them (0.2 out of
3 on average) because the reward is so sparse. This is a much starker
demonstration of the RL idea than the placeholder version: on real data, the
"find the needle" problem is real, and the agent solves it.

### Real generalization test, take 2: synthetic variety + leave-one-scene-out

The first version of this test (single train/test split on the 4 raw
frames) only proved the handcrafted features were too coarse — it didn't
actually prove the opposite would fail with more data, because 3 training
frames and 1 test frame is too small a sample to trust either way (see the
superseded single-split result further down, kept for history). Two fixes,
both synthetic since we don't have more real flights yet:

1. **4 synthetic variants per real frame** (`src/augment_frames.py`):
   brightness up, brightness down, a 6° rotation, and a horizontal flip of
   each of the 4 base frames — 16 synthetic frames on top of the 4 real
   ones, 20 total. These only ever sit on the *training* side of a split.
2. **Leave-one-scene-out, 4 independent runs** (`src/train_rl_generalization.py
   --held-out-base`): each run holds out one whole real scene *and all 4 of
   its synthetic variants* — the agent never sees that scene in any form —
   and trains on the other 3 scenes plus their 12 synthetic variants (15
   training frames). This runs once per scene so held-out performance isn't
   one lucky/unlucky frame; it's 4 separate held-out tests, 20 held-out
   frames in total across the 4 runs.

| held-out scene | agent (summed, scene + 4 variants) | oracle best | random (avg, summed) |
|---|---|---|---|
| frame_multi | 5 | 10 | 2.0 |
| frame_mannequin_tent | 8 | 9 | 1.8 |
| frame_single_tent | 1 | 5 | 1.0 |
| frame_tent_closeup | 2 | 10 | 2.5 |
| **total** | **16** | **34** | **7.2** |

**47% of oracle-best, vs. random's 21%.** That's the headline: the trained
agent is now more than double random on truly unseen scenes, averaged
across 4 independent held-out tests — a real, if partial, generalization
signal, which the original single-split test (0/2) didn't have enough data
to detect either way.

![Leave-one-scene-out generalization](results/plots_real/rl_generalization_loso.png)

**But it's uneven, and that's the honest part.** `frame_mannequin_tent` held
out at 89% of oracle — close to perfect. `frame_single_tent` held out at
20% of oracle — barely better than random. Same features, same agent
architecture, wildly different held-out performance depending on which
scene gets left out. That's consistent with the original diagnosis: color/
edge features pick up *some* signal (better than random, so not nothing)
but not enough to transfer reliably scene-to-scene — exactly what we'd
expect if the real bottleneck is feature quality, not data quantity. More
synthetic variety raised the average from "0, can't tell" to "47%, real but
inconsistent"; it didn't fix the underlying feature problem, which still
needs CNN-based tile features (next-step #2 below) to close the gap.

### Real generalization test, take 3: anomaly features (color-agnostic by design)

Raw color features have a specific flaw for SUAS: `mean_r/g/b` only means
something if the agent has seen that exact color before in training, but we
don't know what color the real competition tent will be. So instead of
absolute color, each tile now gets a **relative** score: how different is
this tile's color/texture from the *typical background of this same image*
(median tile color/edge-density, so it's recomputed fresh per image, no
color baked in from training). See `src/compute_anomaly_features.py`.

**First check: is the anomaly score good enough to use on its own, no RL
at all — just sort tiles by it and check the top few?** No.
`src/anomaly_sort_baseline.py` does exactly that across all 20 frames and
gets **15% of oracle-best, worse than random guessing (21%)**. The
population-level signal is real (detected tiles average 32% higher
color-anomaly than empty ones, 0.111 vs 0.084) but too noisy per-image to
trust with a blind top-K sort — shadows and lighting gradients can look
just as "anomalous" as a tent.

**Second check: can the trained RL agent do better with this noisy signal
than blind sorting can?** Reran the same leave-one-scene-out setup
(`--feature-set anomaly`), same 4 independent held-out tests:

| method | found (held-out totals) | oracle best | % of oracle |
|---|---|---|---|
| raw features + RL | 16 | 34 | 47% |
| **anomaly features + RL** | **20** | **34** | **59%** |
| anomaly features, no RL (just sort) | 5 | 34 | 15% |

![Feature comparison](results/plots_real/feature_comparison.png)

**Yes — training is doing real work here, not just the feature swap.** The
same noisy anomaly score that scored 15% alone jumps to 59% once an agent
learns to use it (combined with the edge-anomaly score and visited-tile
context) instead of being blindly sorted. That answers the open question
from the anomaly-detection discussion: RL isn't just redundant with a good
feature, it's doing the job of filtering a bad-on-its-own signal into a
usable one.

**But it's still uneven, and still not a finished result:**

| held-out scene | raw features + RL | anomaly features + RL | oracle best |
|---|---|---|---|
| frame_multi | 5 | 5 | 10 |
| frame_mannequin_tent | 8 | 6 | 9 |
| frame_single_tent | 1 | 1 | 5 |
| frame_tent_closeup | 2 | **8** | 10 |

Anomaly features helped a lot on `frame_tent_closeup` (2 → 8) and did
nothing for `frame_single_tent` (stuck at 1/5 either way), and actually
regressed slightly on `frame_mannequin_tent` (8 → 6). Net positive overall,
not a universal fix — `frame_single_tent`'s near-zero score with *either*
feature set suggests that specific scene's target may simply not stand out
visually in a way color/edge-based features of any kind can catch, which
would point toward needing the detector's own learned features (the
confidence-score idea discussed next), not another color-based metric.

### What to tell the team tonight, honestly

- The real model and real flight data both exist and both work — that's
  confirmed, not assumed
- The RL mechanism works great in the "find 2 needles in 24 haystacks"
  setting real data actually looks like (perfect score, 8% of tiles)
- It generalizes to unseen scenes *partially* — now 59% of oracle-best with
  color-agnostic anomaly features + RL (up from 47% with raw color
  features), vs. random's 21% — real improvement, not inconsistent noise:
  we confirmed the RL training itself adds value, since the same feature
  sorted blindly only gets 15%
- Still not solved on every scene — one held-out scene stayed stuck near
  random no matter which features we tried, which points at needing
  features from the actual trained detector (next step), not just better
  color/texture stats
- The tiling-helps-accuracy story is weaker on real data than it looked on
  the placeholder data, because the real model is already good
- **Measured in real seconds (not "tiles checked"), full-image detection
  beats budget tiling even checked one at a time (0.98s vs. 2.86s), same
  detections either way** — the speed pitch doesn't hold up as originally
  built
- **Tried the obvious fix (batching tile calls into one forward pass):
  it's real — ~4x faster than checking tiles one at a time — but still
  doesn't beat full image on this frame (1.67s vs. 0.48s), and it doesn't
  scale to checking everything (batching all 24 tiles was slower than
  checking them one at a time, since our CPU doesn't parallelize a batch
  the way a GPU would).** So: neither the accuracy case nor the speed case
  for tiling/RL is proven yet on real data, even after trying the first
  fix. That's the honest state of the project tonight.
- **Bonus finding while debugging that:** SAHI (the library used for every
  tiled detection count in this project) appears to double-count at least
  one detection on this frame — two near-identical-confidence boxes on the
  same tile where a direct model call found one. Some of our "3 detections"
  numbers may actually be "2 real + 1 duplicate," worth checking before
  trusting exact counts.

### Real-data experiments still to run

1. ~~Investigate the SAHI duplicate-detection finding~~ Done Dec 17: not
   SAHI; the grid was splitting tents into counted pieces. Fixed, see
   "Correction" and "take 4" at the top.
2. **If pursuing tiling/RL further, pair batching with a smarter budget**
   (e.g. only batch when checking fewer tiles than some threshold, fall
   back to full image otherwise) — batching helped but didn't flip the
   verdict on its own, and exhaustive-style batching actively hurt.
4. **More real frames, more variety — from actual new flights, not just
   synthetic augmentation of the same one.** The leave-one-scene-out result
   above used synthetic brightness/rotation/flip variants to stretch 4 real
   frames into a real test, but all 20 frames still come from one flight
   pass over one field. Real frames from different flights/fields/lighting
   would be a stronger test than any amount of synthetic variety on the same
   source footage.
5. **Detector-grounded tile features (a cheap low-res YOLO confidence pass
   per tile) instead of any hand-built color/edge/anomaly stat.** The
   anomaly-feature result above is a real improvement (47% → 59%) but it's
   still fundamentally a color/texture heuristic, and `frame_single_tent`
   stayed stuck near-random with every feature set we've tried so far —
   suggesting the ceiling for *any* hand-built stat has been found. The
   next real lever is to stop inventing features ourselves and borrow the
   actual detector's own learned notion of "object-ness" (run a cheap/
   low-resolution YOLO pass over every tile — much faster than a full-res
   call — and use its confidence as the tile feature instead). This should
   also be inherently more color-robust than our anomaly score, since it
   comes from a model trained on real tent variety, not a hand-picked
   statistic.
6. **NMS merging across tile boundaries**, now with real duplicate evidence
   (the 512px/640px configs found 4 vs. full image's 3 — likely one
   duplicate, not a new target).
7. **Real ground truth labels for these frames** (not just the model's own
   detections) to measure actual recall, not just "detections per the same
   model we're testing" — right now the oracle and the thing being judged
   are the same model, which is useful for proving the RL mechanism but not
   for measuring real-world accuracy.

### Reproduce (real data)

Needs `models/forge_yolo11n_v19_best.pt` (Forge's trained model, included in
this repo) and `data/real/*.jpg` (4 clean frames pulled from Forge's own
`flight_video.mp4`, included in this repo).

```bash
source .venv/bin/activate

# baseline
python src/tiled_inference.py --image data/real/tent_mannequin_multi.jpg \
    --model models/forge_yolo11n_v19_best.pt --out results/baseline_real.csv --save-vis
python src/make_plots.py --csv results/baseline_real.csv --out results/plots_real

# real wall-clock speed test (full image vs budget tiling vs exhaustive tiling)
python src/benchmark_speed.py --image data/real/tent_mannequin_multi.jpg \
    --model models/forge_yolo11n_v19_best.pt --oracle results/tile_oracle_real.csv \
    --budget 2 --repeats 5

# single-image RL
python src/build_oracle.py --image data/real/tent_mannequin_multi.jpg --tile-size 320 \
    --model models/forge_yolo11n_v19_best.pt --out results/tile_oracle_real.csv
python src/train_rl.py --oracle results/tile_oracle_real.csv --budget 2 --episodes 800 \
    --out results/rl_training_real.csv
python src/plot_rl.py --training results/rl_training_real.csv \
    --summary results/rl_training_real_summary.csv --out results/plots_real

# generalization: synthetic variety + leave-one-scene-out (current)
python src/augment_frames.py
python src/build_oracle_multi.py --dataset real --model models/forge_yolo11n_v19_best.pt \
    --out results/tile_oracle_multi_real.csv
for base in frame_multi frame_mannequin_tent frame_single_tent frame_tent_closeup; do
    python src/train_rl_generalization.py --oracle results/tile_oracle_multi_real.csv \
        --held-out-base $base --budget 5 --episodes 500 \
        --out results/rl_generalization_loso_${base}.csv
done
python src/aggregate_loso.py
python src/plot_loso.py

# generalization: anomaly features (color-agnostic) + RL-vs-no-RL comparison
python src/compute_anomaly_features.py --in results/tile_oracle_multi_real.csv \
    --out results/tile_oracle_multi_real_anomaly.csv
python src/anomaly_sort_baseline.py --oracle results/tile_oracle_multi_real_anomaly.csv --budget 5
for base in frame_multi frame_mannequin_tent frame_single_tent frame_tent_closeup; do
    python src/train_rl_generalization.py --oracle results/tile_oracle_multi_real_anomaly.csv \
        --held-out-base $base --feature-set anomaly --budget 5 --episodes 500 \
        --out results/rl_generalization_loso_anomaly_${base}.csv
done
python src/compare_feature_sets.py
python src/plot_feature_comparison.py

# SAHI / tile-piece diagnosis (Dec 17)
python src/diagnose_sahi_duplicates.py

# take 4: object-counted reward, 3 seeds per run (the oracle and anomaly
# files above are now object-counted, so rebuild them first)
mkdir -p results/loso_objects
for f in raw anomaly; do for base in frame_multi frame_mannequin_tent frame_single_tent frame_tent_closeup; do for s in 0 1 2; do
    oracle=results/tile_oracle_multi_real.csv; [ $f = anomaly ] && oracle=results/tile_oracle_multi_real_anomaly.csv
    python src/train_rl_generalization.py --oracle $oracle --held-out-base $base --feature-set $f \
        --seed $s --budget 5 --episodes 500 --out results/loso_objects/${f}_${base}_s${s}.csv
done; done; done
python src/compare_loso_seeds.py
```

---

# Placeholder-data results (superseded, kept for history)

This is the baseline the RL stretch goal will eventually have to beat. There's
no RL here yet — this is just establishing "how much does checking every
tile help, and what does it cost." See the one-pager for the full plan and
why RL comes after this.

**Setup:** one stand-in aerial photo (SAHI's tutorial image — real flight
footage swap is still pending team dataset access, see `README.md`),
pretrained YOLOv8n, confidence threshold 0.25, CPU only (no local GPU).

## Results

| method | slice size | overlap | detections | tiles checked | time (s) |
|---|---|---|---|---|---|
| full image | - | - | 12 | 1 | 4.94 |
| sliced | 320 | 0.1 | 32 | 8 | 2.86 |
| sliced | 320 | 0.2 | 34 | 12 | 3.92 |
| sliced | 512 | 0.1 | 22 | 6 | 2.14 |
| sliced | 512 | 0.2 | 22 | 6 | 2.06 |
| sliced | 640 | 0.1 | 19 | 2 | 1.05 |
| sliced | 640 | 0.2 | 19 | 2 | 0.87 |

![Detections vs tiles checked](results/plots/detections_vs_tiles.png)

![Detections vs inference time](results/plots/detections_vs_time.png)

![Detections by config](results/plots/detections_by_config.png)

## What this says

- Full-image inference is genuinely bad at this: it misses most of the small
  stuff. 12 detections vs 34 for the finest tiling is a 3x gap.
- Finer tiling (320px) finds way more AND is faster than full image, because
  each tile is a smaller image for YOLO to run on. Full image isn't even the
  cheap option here.
- Coarser tiling (640px) is nearly free (2 tiles, under a second) but barely
  beats full image on detections. There's a real knee in the curve between
  512px and 320px.
- The overlap setting matters less than slice size at this scale (0.1 vs 0.2
  overlap only moves detections by 1-2 either way, except at 320px where it's
  a bigger swing: 32 vs 34).

This is the gap an RL search policy is supposed to close: get close to the
34-detection number of the finest tiling, but by picking ~4-5 good tiles
instead of checking all 12. Right now we don't have that number because
there's no RL agent built yet — this table is purely "check nothing extra"
vs "check everything."

## Caveats (why this isn't report-ready yet)

- **One image, no ground truth.** "Detections" is just raw count, not
  verified recall against labeled objects. A false positive counts the same
  as a real catch. We spotted at least one tile-seam false positive already
  (a low-confidence "airplane" on the finest tiling).
- **Stand-in image, not real flight footage.** Pending team dataset access
  or a VisDrone/DOTA fallback.
- **Pretrained COCO model, not tuned for this task's object classes.**
- **No duplicate handling.** Overlapping tiles can detect the same object
  twice; nothing here merges those with NMS yet, so detection counts may be
  somewhat inflated for the overlapping configs.

## First RL experiment: budgeted tile selection

This is the first actual RL code, not just baseline tiling. Setup: split the
same test image into a fixed 8-tile grid (no overlap, 320px tiles), give the
agent a budget of 4 tiles (half the grid), and train a small DQN to pick
which 4 tiles to check to find the most detections. Reward per tile comes
from a precomputed oracle (ran the detector on every tile once up front, see
`build_oracle.py`) so training doesn't need to re-run YOLO every step.

| policy | tiles checked | detections found |
|---|---|---|
| trained DQN agent | 4 | 29 |
| random tile picks (avg of 50 runs) | 4 | 16.9 |
| oracle best possible (4-tile budget) | 4 | 30 |
| full exhaustive tiling | 8 | 30 |

![RL training curve](results/plots/rl_training_curve.png)

![Policy comparison](results/plots/rl_policy_comparison.png)

**What this shows:** with half the tile budget, the trained agent gets 29 of
30 possible detections, basically matching the oracle-best policy and far
beating random picking (16.9). Checking all 8 tiles only gets 1 more
detection (30) than the agent gets with half the tiles.

**What this does NOT show yet, and why:** this is one image, so the agent is
memorizing "tiles 1, 2, 5, 6 are the good ones for this specific photo," not
learning a transferable rule like "look where there's road/parking texture."
The state the agent sees is just a visited-tile mask, no actual image
content, so there's nothing for it to generalize from. This proves the RL
loop (env, reward, replay buffer, DQN training, target network) actually
works end to end. It's not evidence yet that the agent can do this on a tile
grid it hasn't seen. That needs real image features in the state and
training across many images -- see next steps below.

## Second RL experiment: does it generalize to an unseen image?

The first RL experiment only used one image, so there was no way to tell if
the agent learned anything real or just memorized tile positions for that
one photo. This experiment fixes both gaps it called out: tiles now carry
real visual features (average color + an edge-density score, not just a
visited/not-visited flag), and there are three different real images --
a parking lot (`vehicles_lot`), a desert jeep convoy (`desert_convoy`), and
an aerial marina full of boats (`marina_boats`). All three get resized to
the same canvas and cut into the same 12-tile grid so tile 0..11 means the
same position across images.

The agent trained only on `vehicles_lot` and `desert_convoy`. `marina_boats`
was never shown during training -- held out specifically to test whether the
agent learned a transferable rule ("tiles that look like X usually have
targets") instead of memorizing specific photos. Budget: 5 of 12 tiles.

| image | status | trained agent | random (avg) | oracle best | full exhaustive |
|---|---|---|---|---|---|
| vehicles_lot | trained on | 41 | 18.2 | 41 | 42 |
| desert_convoy | trained on | 8 | 3.0 | 8 | 8 |
| marina_boats | **held out, never seen** | **4** | 3.0 | 7 | 7 |

![Generalization comparison](results/plots/rl_generalization.png)

**What this shows:** on the two images it trained on, the agent matches the
oracle best almost exactly, same as before. On the held-out marina image it
has genuinely never seen, it still beats random guessing (4 vs 3.0) but
falls short of the oracle best (4 vs 7). That's a real, if modest,
generalization result: the visual features gave it something to go on, not
nothing, but it is not yet transferring as well as it performs on images
it was trained on. That gap (4 vs 7 on the unseen image, vs. 41/41 and 8/8
on seen ones) is the honest headline number here, and the next experiments
below are aimed straight at closing it.

**Why the gap is believable, not a bug:** three training/eval images with
handcrafted color/edge features is a small, simple signal. The marina image
is also the most visually different of the three (dark water instead of
dirt/pavement, boats instead of cars), so it's the hardest possible
held-out case, not a cherry-picked easy one.

## Experiments still to run

1. **Swap in real images** (team dataset or VisDrone/DOTA) — the current
   numbers could shift once it's not one cherry-picked tutorial photo.
2. **Get ground truth and measure actual recall**, broken down by target
   pixel size, not just raw detection counts. This is the only way to know
   if tiling is finding real objects or junk.
3. **Add NMS merging across tile boundaries** and re-run, to see how much
   of the "more detections" story is duplicates vs. genuinely new finds.
4. **Sweep more slice sizes** between 320 and 512 to find where the real
   knee in the curve is, instead of jumping straight from 512 to 320.
5. **Run on multiple images** and average, so one unusual photo doesn't
   skew the conclusion either way.
6. **Train on more than 2 images.** Three images total (2 train, 1 held out)
   is enough to show a generalization gap exists, not enough to claim it's
   fixed. Needs a real dataset-sized pass (dozens of images minimum).
7. **Replace handcrafted color/edge features with a learned CNN embedding**
   per tile -- handcrafted features cap how subtle a pattern the agent can
   pick up on; a small trained feature extractor should close more of the
   seen-vs-held-out gap (41/41 & 8/8 vs. 4/7).
8. **Sweep the tile budget** (2, 4, 6+ tiles) to map out the
   detections-per-tile-checked curve for the RL policy the same way it's
   mapped for exhaustive tiling above, on both seen and held-out images.

## Reproduce

```bash
source .venv/bin/activate
python src/get_sample_image.py
python src/tiled_inference.py --image data/sample.jpg --out results/baseline.csv --save-vis
python src/make_plots.py

# RL tile-selection experiment (single image)
python src/build_oracle.py --image data/sample.jpg --tile-size 320 --out results/tile_oracle.csv
python src/train_rl.py --oracle results/tile_oracle.csv --budget 4 --episodes 300
python src/plot_rl.py

# RL generalization experiment (train on 2 images, test on a held-out 3rd)
python src/build_oracle_multi.py --out results/tile_oracle_multi.csv
python src/train_rl_generalization.py --oracle results/tile_oracle_multi.csv \
    --held-out marina_boats --budget 5 --episodes 500
python src/plot_generalization.py
```
