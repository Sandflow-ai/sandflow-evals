# Evaluation protocol

## 3DCodeBench

- **Sample**: one seed0 task per category, `sandflow_evals/data/bench-3dcodebench-212.json`.
  ElkhornCoral and FanCoral have no usable reference mesh, which leaves 210 scored categories.
  The earlier sample, `bench-3dcodebench-184.json`, left out the 20 fauna and 8 textile
  categories. For the two-way breakdown, fauna count as `organic` and textiles as `hard-surface`.
- **Inputs**: text is the seed0 description; the four views are images 005, 015, 025 and 035
  of the published inputs; the Cycles orbit renders the published geometry with a fixed rig.
  The orbit targets can differ from the others, so compare results within a track.
- **Prompt**: dust-research-v1 uses its model card's format with the `parts` header. The
  instance name seeds the view order. Images are composited on white and resized to the
  32-pixel grid, at most 512² pixels. API models write Blender Python.
- **Metrics**: F-Score@2% (`f1_yaw4`), zero on failure, and the upstream yaw-minimum Chamfer,
  averaged over successes. HF sources sample Chamfer in one seeded group stream (8,192 points
  per mesh; `--historical-cohorts` restarts it for each release cohort); API and chat sources
  sample per item. `--chamfer` overrides the default. `--encoders` adds the upstream Uni3D and
  image-similarity metrics.

## CADBench

- **Sample**: 300 parts per family, drawn with seed 0 from the published labels; families with
  a difficulty label give 100 easy, 100 medium and 100 hard. The tables cover the 1,500 parts
  of five families; Fusion 360 Gallery is drawn but left out (non-commercial licence).
- **Inputs**: the published grey view, or the published 2 × 2 grid. Sand3D inputs split the
  grid at its 10-pixel gutters. dust-research-v1 uses the `parts` header.
- **Other systems**: CADBench's published `eval_vlm` system and user prompts, image first;
  they write CadQuery with the output in `result`.
- **Corrected execution**: the official evaluator runs each program with two namespaces, which
  hides its imports from its functions. Programs that fail on such a name are re-run unchanged
  in one namespace. Both outcomes are kept per item; `--execution official` selects the original.
- **Metrics**: VSR counts parts executed and officially evaluated within 30 s (worker warmup
  excluded). IoU comes from the upstream evaluator (trimesh Manifold backend); a timeout scores
  0. F-Score@2% (`f1_rigid`) scores every valid mesh, regardless of time.

## Sand3D-Bench

- **Sample**: 600 assets drawn with seed 0 from public validation splits. The manifest
  `sandflow_evals/data/sand3d-bench.json` pins each item, its source digest and its file digests.

| Validation split | Revision | Items | Label |
|---|---|---:|---|
| Sandflow/sand3d-nature | `740f8e5971174df9652935adca632b113180302e` | 300 | organic |
| Sandflow/sand3d-objaverse | `92dd5858c177734782734c20f20b2de522b229bf` | 280 | hard-surface |
| Sandflow/sand3d-simready | `ba1baf9d89ddf57433d7c47cb461f6d8883067a1` | 20 | hard-surface |

- **Inputs**: recipe v1 (`2fc62cbc02601dc47c7ef376476b6ae7b4e939fdeef9d8accc46202f8602862a`).
  Blender 5.0.1 exports the rest geometry to GLB; Cycles renders four 512 × 512 views (32
  samples, 50 mm camera, 30° elevation, azimuths 45°, 135°, 225°, 315°). The released inputs
  used a T4 with OptiX; rebuilds record the device and the hash of every view.
- **Metrics**: execution rate and F-Score@2% (`f1_cube24`), means over all items. DINOv3 and
  SigLIP-2 render both meshes in the same clay, in the prediction's orientation and the
  target's framing, and average the four view cosines. Failures, empty exports and failed clay
  renders score zero on the metrics they prevent.
- **Truncation**: `--truncation fail` counts a token-limit completion as a failure, `execute`
  runs the partial program. The OpenRouter routes for DeepSeek-V4.1-Flash, Mistral Large 4,
  Qwen3.8-27B, GLM-5.3-Flash and Qwen4-35B-A3B default to `fail`, the other sources to
  `execute`. `run.json` records the policy.

## F-Score@2%

Scale each mesh by its own bounding box so that its longest edge is 1, draw 100,000
area-weighted surface samples (seed 0), and report the F-score (Tatarchenko et al., 2019) at
τ = 0.02. Before scoring, rigid ICP (rotation and translation, no scale, no reflection) keeps
the fit with the lowest symmetric Chamfer among its seeds: four yaw angles about the glTF Y axis
for 3DCodeBench (`f1_yaw4`), the 24 cube orientations for CADBench and Sand3D-Bench (`f1_cube24`,
named `f1_rigid` in CADBench). `f1_strict` skips ICP. A failure scores zero.

## Statistics

3DCodeBench and Sand3D-Bench report means; CADBench reports mean VSR and median IoU and
F-Score@2%. `report --by label` splits by label or family. `compare` pairs items and bootstraps
the mean (100,000 draws) or median (20,000 draws) of the differences, over 20 seeds derived from
the display name; it prints a mark only when all 20 agree. `results <benchmark>` applies the same
aggregation to the published item-level rows of `Sandflow/sandflow-evals-results` (`--revision` picks
the dataset tag).
