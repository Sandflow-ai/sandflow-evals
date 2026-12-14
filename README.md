<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/sandflow-symbol-white.svg">
    <img src="docs/assets/sandflow-symbol-black.svg" alt="Sandflow" height="26">
  </picture>
  &nbsp;Sandflow Evals
</h1>

Evaluation harness for image- and text-to-3D code generation on 3DCodeBench, CADBench and
Sand3D-Bench.

<p align="center"><img src="docs/assets/cover.webp" alt="One hand-picked item per benchmark (Sand3D-Bench, 3DCodeBench, CADBench): the input images beside a render of the object built by the program Dust 9B wrote" width="830"><br>
<sub>One hand-picked item per benchmark. Left of each pair: the four input views. Right: Cycles render of the program Dust 9B wrote, executed with sand3d.</sub></p>

<p align="center">
  <a href="https://sandflow.ai/dust/"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/sandflow-symbol-white.svg"><img src="docs/assets/sandflow-symbol-black.svg" alt="" height="16" align="absmiddle"></picture>&nbsp;Website</a> ·
  <a href="https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9"><img src="docs/assets/hf-logo.svg" alt="" height="16" align="absmiddle">&nbsp;Models</a> ·
  <a href="https://huggingface.co/collections/Sandflow/sand3d-datasets-6aec268fbdcd3bc174236168"><img src="docs/assets/hf-logo.svg" alt="" height="16" align="absmiddle">&nbsp;Datasets</a> ·
  <a href="https://huggingface.co/datasets/Sandflow/sandflow-evals-results"><img src="docs/assets/hf-logo.svg" alt="" height="16" align="absmiddle">&nbsp;Results</a> ·
  <picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/lucide-file-text-white.svg"><img src="docs/assets/lucide-file-text.svg" alt="" height="16" align="absmiddle"></picture>&nbsp;Paper (arXiv, coming soon)
</p>

<p align="center">
  <img alt="Code: Apache-2.0" src="https://img.shields.io/badge/code-Apache--2.0-793CFF">
  <a href="https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9"><img alt="Dust weights: CC BY-NC 4.0" src="https://img.shields.io/badge/Dust%20weights-CC%20BY--NC%204.0-793CFF"></a>
</p>

## Results

dust-research-v1 ([`2b`](https://huggingface.co/Sandflow/dust-research-v1-2b),
[`4b`](https://huggingface.co/Sandflow/dust-research-v1-4b),
[`9b`](https://huggingface.co/Sandflow/dust-research-v1-9b)) against published systems, rescored
from their released outputs, and against frontier and open-weight models we ran at minimal
reasoning. Every cell is computed from the item-level rows of
[`Sandflow/sandflow-evals-results`](https://huggingface.co/datasets/Sandflow/sandflow-evals-results)
(see [Results data](#results-data)). Bold: top three of each column.

<!-- results:start -->
![3DCodeBench, four official views: F-Score@2% versus model size](docs/assets/size-3dcodebench.png)

**3DCodeBench, four official views (210 categories)**

| System | Executed programs ↑ | F-Score@2% ↑ | Official Chamfer ↓ |
|---|---:|---:|---:|
| *dust-research-v1 (ours)* | | | |
| `Sandflow/dust-research-v1-9b` | **99.5 %** | **0.475** | 0.064 |
| `Sandflow/dust-research-v1-4b` | **99.5 %** | 0.467 | 0.067 |
| `Sandflow/dust-research-v1-2b` | **98.6 %** | 0.452 | 0.064 |
| *Published systems, benchmark authors' outputs* | | | |
| GPT-5.5 | 93.3 % | 0.468 | **0.052** |
| Claude Opus 4.7 | 93.3 % | 0.380 | 0.065 |
| Gemini 3.1 Pro | 76.7 % | 0.364 | 0.063 |
| *Current frontier, our runs, minimal reasoning* | | | |
| GPT-6.2 Sol | 98.1 % | **0.537** | **0.052** |
| Claude Opus 5.5 | **98.6 %** | **0.485** | 0.066 |
| *Open-weight, our runs, minimal reasoning* | | | |
| Kimi K3.1 Pro | 94.8 % | 0.438 | **0.060** |
| Mistral Large 4 | 84.3 % | 0.357 | 0.062 |
| Qwen4-35B-A3B | 67.1 % | 0.294 | 0.064 |
| GLM-5.3-Flash | 63.3 % | 0.271 | 0.081 |
| DeepSeek-V4.1-Flash | 61.0 % | 0.258 | 0.062 |
| *Open-weight fine-tune and its base, our runs* | | | |
| CodingDINO | 81.0 % | 0.314 | 0.083 |
| Qwen3.8-27B (base) | 73.3 % | 0.278 | 0.071 |

210 categories, one task each (two corals have no usable target). Failures score 0; Chamfer averages successes. Published systems ran at medium reasoning.

![CADBench, single grey view: F-Score@2% versus model size](docs/assets/size-cadbench.png)

**CADBench, one grey view (1,500 parts across five families, corrected execution)**

| System | VSR ↑ | IoU ↑ | F-Score@2% ↑ |
|---|---:|---:|---:|
| *dust-research-v1 (ours)* | | | |
| `Sandflow/dust-research-v1-9b` | 0.945 | 0.507 | **0.712** |
| `Sandflow/dust-research-v1-4b` | **0.949** | **0.540** | 0.694 |
| `Sandflow/dust-research-v1-2b` | **0.955** | 0.509 | 0.686 |
| *Published systems, benchmark authors' outputs* | | | |
| Gemini 3.1 | 0.791 (0.716) | 0.464 (0.419) | 0.577 |
| Claude Opus 4.7 | 0.859 (0.791) | 0.452 (0.431) | 0.533 |
| CAD-Coder | 0.927 | 0.341 | 0.393 |
| *Current frontier, our runs, minimal reasoning* | | | |
| GPT-6.2 Sol | 0.935 (0.660) | **0.754** (0.666) | **0.959** |
| Claude Opus 5.5 | **0.954** (0.889) | **0.585** (0.574) | **0.777** |
| *Open-weight, our runs, minimal reasoning* | | | |
| Mistral Large 4 | 0.929 (0.805) | 0.434 (0.405) | 0.512 |
| Kimi K3.1 Pro | 0.749 (0.677) | 0.382 (0.319) | 0.509 |
| GLM-5.3-Flash | 0.783 (0.709) | 0.373 (0.322) | 0.448 |
| Qwen4-35B-A3B | 0.749 (0.720) | 0.319 (0.308) | 0.339 |
| DeepSeek-V4.1-Flash | 0.645 (0.623) | 0.224 (0.211) | 0.280 |
| *Open-weight fine-tune and its base, our runs* | | | |
| Qwen3.8-27B (base) | 0.669 (0.626) | 0.242 (0.193) | 0.260 |

1,500 parts, 300 per family, drawn with seed 0; Fusion 360 is left out (non-commercial licence). VSR: parts built within 30 s. IoU and F-Score@2%: medians, failures at 0.

Corrected execution: the official evaluator hides a program's imports from its own functions, so every program is re-run unchanged in a single namespace, as our executor does. Official values in parentheses.

cadrille and CADEvolve are left out: they depend heavily on their input format and collapse on the single grey view. No scored part appears in the training data of dust-research-v1 (checked by source identifier).

![Sand3D-Bench, four orbit views: F-Score@2% versus model size](docs/assets/size-sand3d-bench.png)

**Sand3D-Bench, four orbit views of the asset (600 items: 300 organic, 300 hard-surface)**

| System | Executed programs ↑ | F-Score@2% ↑ | DINOv3, clay ↑ |
|---|---:|---:|---:|
| *dust-research-v1 (ours)* | | | |
| `Sandflow/dust-research-v1-9b` | **98.2 %** | **0.666** | **0.788** |
| `Sandflow/dust-research-v1-4b` | **98.2 %** | **0.663** | **0.785** |
| `Sandflow/dust-research-v1-2b` | **98.2 %** | 0.627 | 0.766 |
| *Current frontier, our runs, minimal reasoning* | | | |
| GPT-6.2 Sol | **98.3 %** | **0.717** | **0.844** |
| Claude Opus 5.5 | **98.7 %** | 0.625 | 0.772 |
| *Open-weight, our runs, minimal reasoning* | | | |
| Kimi K3.1 Pro | 94.7 % | 0.581 | 0.744 |
| Mistral Large 4 | 85.8 % | 0.441 | 0.634 |
| Qwen4-35B-A3B | 63.2 % | 0.324 | 0.440 |
| DeepSeek-V4.1-Flash | 52.8 % | 0.276 | 0.386 |
| GLM-5.3-Flash | 51.0 % | 0.252 | 0.353 |
| *Open-weight fine-tune and its base, our runs* | | | |
| Qwen3.8-27B (base) | 72.0 % | 0.370 | 0.485 |
| CodingDINO | 68.3 % | 0.335 | 0.445 |

600 assets drawn with seed 0 from the validation splits of `Sandflow/sand3d-nature` (300 organic, `740f8e5`), `Sandflow/sand3d-objaverse` (280, `92dd585`) and `Sandflow/sand3d-simready` (20, `ba1baf9`), the sources of our training data: in-distribution for our models. DINOv3 compares clay renders view by view.
<!-- results:end -->

F-Score@2%: F-score at 2 % of the longest bounding-box edge, after per-mesh normalisation and
rigid ICP; failures score 0. Formerly called rigid F1; details in [the protocol](docs/PROTOCOL.md).
Hosts: DeepSeek-V4.1-Flash at DeepInfra (fp8), Qwen models through OpenRouter, CodingDINO on our
A100s (single-turn). Greedy vLLM outputs vary with batch composition: averages are stable, single
programs are not. The public runner covers 3DCodeBench, CADBench and Sand3D-Bench.

### Results data

Every cell above is an aggregate of
[`Sandflow/sandflow-evals-results`](https://huggingface.co/datasets/Sandflow/sandflow-evals-results), tag `v2`:
one row per task and per system, with the generated program, its execution and its scores. Recompute a
table from it with `sandflow-evals results 3dcodebench` (or `cadbench`, `sand3d-bench`).

### Target size

The prompt header accepts an optional target size in millimetres, `bbox` or `largest_dimension`
(see the [model card](https://huggingface.co/Sandflow/dust-research-v1-2b#target-size)). The model
follows the overall size closely, and most outputs land within 10 % of the box on every axis. A box
whose proportions differ from the images is followed only partly. Measure the exported mesh when
dimensions must be exact.

## Benchmark inputs

**3DCodeBench, text**: the official description.

> A 3D model of an upholstered armchair rendered from an elevated three-quarter perspective,
> featuring a boxy frame with two raised armrests, a cushioned seat, a slightly reclined
> backrest, and a separate matching footrest or ottoman extending from the front.

**3DCodeBench, four official views** (`official`):

![Four official views of the 3DCodeBench armchair](docs/assets/input-3dcodebench-official.png)

**3DCodeBench, fixed Cycles orbit** (`orbit`):

![Four Cycles orbit views of the 3DCodeBench armchair](docs/assets/input-3dcodebench-orbit.png)

**CADBench, one grey view** (`singleview`) and **2 × 2 grid** (`multiview`):

![CADBench grey view of a threaded clevis rod](docs/assets/input-cadbench-singleview.png)
![CADBench 2 x 2 grid of the same part](docs/assets/input-cadbench-grid.png)

Images from [3DCodeBench](https://huggingface.co/datasets/YipengGao/3DCodeBench) (MIT) and
[CADBench](https://huggingface.co/datasets/DeCoDELab/CADBench).

## Run

Linux with an NVIDIA GPU, Python 3.12 and Bubblewrap with user namespaces. On Debian or Ubuntu:

```sh
sudo apt-get update
sudo apt-get install -y bubblewrap git libgl1 libegl1 libxrender1 libx11-6 \
  libxi6 libxkbcommon0 libsm6 libice6 libxxf86vm1
```

One environment for the harness, one per executor:

```sh
uv venv --seed --python 3.12 .venv
. .venv/bin/activate
python -m pip install -e '.[hf]'
python -m pip install -e '.[cad]'
hf auth login

uv venv --seed --python 3.11 .venv-blender
.venv-blender/bin/python -m pip install 'bpy==5.0.1' scipy scikit-image trimesh shapely dracopy pillow
export BLENDER_PYTHON="$PWD/.venv-blender/bin/python"

uv venv --seed --python 3.13 .venv-sand3d
.venv-sand3d/bin/python -m pip install 'bpy==5.2.5' \
  'sand3d @ git+https://github.com/Sandflow-ai/sand3d.git@v1.7.0' numpy trimesh
export SAND3D_PYTHON="$PWD/.venv-sand3d/bin/python"
```

- `.[hf]` runs dust-research-v1 (vLLM 0.26.0); `.[open]` runs chat models (vLLM 0.29.0), in a separate
  environment. For non-interactive runs, set `HF_TOKEN` and run `hf auth whoami` in place of
  `hf auth login`. Downloading released weights requires read access to the model repository.
- `.[api]` with the provider's key for `api:MODEL`; `OPENROUTER_API_KEY` for `openrouter:` (routes in
  `sandflow_evals/data/openrouter-routes.json`).

For 3DCodeBench orbit inputs:

```sh
uv venv --seed --python 3.11 .venv-cycles
.venv-cycles/bin/python -m pip install 'bpy==4.5.3' pillow
export CYCLES_PYTHON="$PWD/.venv-cycles/bin/python"
```

One system and modality per output directory. Defaults: 210 categories, 1,500 parts, 600 assets;
`--limit N` for a smoke run. Other sizes: `hf:Sandflow/dust-research-v1-4b`, `-9b`.

```sh
sandflow-evals run 3dcodebench official --model hf:Sandflow/dust-research-v1-2b --historical-cohorts --output dust-code
sandflow-evals run cadbench singleview --model hf:Sandflow/dust-research-v1-2b --workers 58 --output dust-cad
sandflow-evals run 3dcodebench official --model vllm-chat:Skywalker0410/CodingDINO \
  --revision 58c4a638993b90bf7bcf1369577dea30aebb3926 --system CodingDINO --chamfer item --output dino
sandflow-evals run 3dcodebench official --model openrouter:openai/gpt-6.2-sol \
  --system 'GPT-6.2 Sol' --chamfer item --output sol
```

Sand3D-Bench needs `.[encoders]`, a token with access to DINOv3, and `bpy==5.0.1`, `numpy==1.26.4`,
`trimesh==5.2.2` in the Blender environment. `SAND3D_BENCH_DEVICE=cpu` renders inputs on CPU (keep one
input cache per device); `--render-workers N` sets parallel clay renders.

```sh
python -m pip install -e '.[encoders]'
"$BLENDER_PYTHON" -m pip install 'numpy==1.26.4' 'trimesh==5.2.2'
python -m sandflow_evals.benchmarks.sand3d_bench.build --cache val-inputs --limit 1
sandflow-evals run sand3d-bench orbit --cache val-inputs --model hf:Sandflow/dust-research-v1-2b --output dust-val
sandflow-evals run sand3d-bench orbit --cache val-inputs --model openrouter:anthropic/claude-opus-5.5 --system 'Claude Opus 5.5' --output opus-val
sandflow-evals report dust-val --by label
sandflow-evals compare dust-val --reference opus-val
```

`--snapshot DIR` runs a local copy of the weights (e.g. quantized) under the same `--model hf:...`;
`run.json` records its weight fingerprint.

```sh
sandflow-evals run 3dcodebench official --model hf:Sandflow/dust-research-v1-2b \
  --snapshot ./local-weights --output local-code
```

Rescore the authors' published programs:

```sh
sandflow-evals rescore 3dcodebench official --model gpt-5.5 --system GPT-5.5 --output gpt-reference
git clone https://github.com/anniedoris/CADBench.git cad-upstream
git -C cad-upstream checkout 99e41a2eeb351f04611e83980f9f23cb0ca216c7
sandflow-evals rescore cadbench singleview --checkout cad-upstream --model claude4.7 --system 'Claude Opus 4.7' --workers 58 --output cad-reference
sandflow-evals report dust-code --by label
sandflow-evals compare dust-code sol dino --reference gpt-reference
```

Published IDs: `gpt-5.5`, `claude-opus-4-7`, `gemini-3.1-pro-preview` (3DCodeBench); `claude4.7`,
`gemini3.1`, `gpt5.4`, `cadcoder` (CADBench). `score` reuses saved executions; on CADBench,
`--execution official` uses the original evaluator and `--families ... benchF` adds Fusion 360.

### Hardware

- 2B and 4B fit on one 24 GB GPU; 9B ran on one 40 or 80 GB GPU.
- CADBench VSR depends on CPU speed: scoring used 58 workers on 60 vCPUs. Fewer cores can move parts
  across the 30 s threshold.
- Allow 120 to 160 GB of disk per generation job.

## Known gaps

- Sand3D-Bench inputs rendered on CPU or another GPU differ slightly from the released T4 inputs (at
  most 0.0033 mean RGB difference per view), which can change the generated programs. Scoring is
  unchanged: clay renders run on CPU.
- `--verify-targets` checks 71 of the 210 3DCodeBench targets byte for byte; the 139 Blender exports
  can differ in bytes.

## Encoder metrics

For the original 3DCodeBench Uni3D and embedding metrics, install `.[encoders]`, set `UNI3D_REPO` to a
checkout of [Uni3D](https://github.com/baaivision/Uni3D) at `64e03c3c42c196e8cb5ed03857810af9fc9ac39c`,
and add `--encoders` to `run` or `score`.

## License

Code: Apache License 2.0, see `LICENSE`. Vendored code under `sandflow_evals/vendor/` keeps its upstream
license, next to it.

The Dust weights are not covered by this license: they are released under CC BY-NC 4.0, see the
[model cards](https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9).
