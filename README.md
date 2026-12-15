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

<div align="center" style="line-height: 1;">
  <a href="https://sandflow.ai/dust/" target="_blank" style="margin: 2px;"><img alt="Website" src="https://img.shields.io/badge/Website-793CFF?logo=data%3Aimage%2Fsvg%2Bxml%3Bbase64%2CPHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSI2NzguMTk0MjIyIiBoZWlnaHQ9IjY3NC4zNDkxODAiIHZpZXdCb3g9IjAgMCA2NzguMTk0MjIyIDY3NC4zNDkxODAiPjxnIGZpbGw9IiNmZmZmZmYiPjxwYXRoIGQ9Ik0xOTIuMDc0MzEwNzUzNjM4NyAwLjBINTc5LjQ2OTMxMDc1MzYzODhDNjAxLjU5MzMxMDc1MzYzODggMC4wIDYxOS41MjkzMTA3NTM2Mzg3IDE3LjkzNTAwMDAwMDAwMDAwMiA2MTkuNTI5MzEwNzUzNjM4NyA0MC4wNlYxNTcuMTY3OTk5OTk5OTk5OThDNjE5LjUyOTMxMDc1MzYzODcgMTc5LjQ0MDAwMDAwMDAwMDAzIDYwMS40NzMzMTA3NTM2Mzg3IDE5Ny40OTYgNTc5LjIwMTMxMDc1MzYzODcgMTk3LjQ5NkgxOTkuMzY1MzEwNzUzNjM4N0wzMzkuMDQ3MzEwNzUzNjM4NyAzMzcuMTc4TDIyOC4xOTczMTA3NTM2Mzg3IDQ0OC4wMjcwMDAwMDAwMDAwNEMyMTIuNjY0MzEwNzUzNjM4NyA0NjMuNTYxMDAwMDAwMDAwMDQgMTg3LjQ3ODMxMDc1MzYzODcgNDYzLjU2MTAwMDAwMDAwMDA0IDE3MS45NDUzMTA3NTM2Mzg3IDQ0OC4wMjcwMDAwMDAwMDAwNEw1MS45NTEzMTA3NTM2Mzg3MiAzMjguMDM0QzQyLjg5ODMxMDc1MzYzODcyNSAzMTguOTgxIDM0Ljg3MzMxMDc1MzYzODcyIDMwOC45MjkgMjguMzI3MzEwNzUzNjM4NyAyOTcuOTI2MDAwMDAwMDAwMDRDLTUuNDQzNjg5MjQ2MzYxMjg4IDI0MS4xNjEwMDAwMDAwMDAwMyAtOS41MzI2ODkyNDYzNjEyODYgMTcxLjA0MiAxOC44MjczMTA3NTM2Mzg3IDExMS4zNzk5OTk5OTk5OTk5N0M1MS4xNTgzMTA3NTM2Mzg3MTYgNDMuMzYzIDExMi42NDIzMTA3NTM2Mzg3IDE2LjMyNTk5OTk5OTk5OTk5MyAxNDguNzM0MzEwNzUzNjM4NzQgNS45OTE5OTk5OTk5OTk5OUMxNjIuODIxMzEwNzUzNjM4NzMgMS45NTkwMDAwMDAwMDAwMDMyIDE3Ny40MjEzMTA3NTM2Mzg3IDAuMCAxOTIuMDc0MzEwNzUzNjM4NyAwLjAiLz48cGF0aCBkPSJNNDg2LjExOTkxMDc1MzYzODcgNjc0LjM0OTE4SDk4LjcyNDkxMDc1MzYzODcxQzc2LjYwMDkxMDc1MzYzODY5IDY3NC4zNDkxOCA1OC42NjQ5MTA3NTM2Mzg3MSA2NTYuNDE0MTgwMDAwMDAwMSA1OC42NjQ5MTA3NTM2Mzg3MSA2MzQuMjg5MThWNTE3LjE4MjE4QzU4LjY2NDkxMDc1MzYzODcxIDQ5NC45MDkxODAwMDAwMDAxIDc2LjcyMDkxMDc1MzYzODY5IDQ3Ni44NTMxODAwMDAwMDAwNyA5OC45OTI5MTA3NTM2Mzg2OCA0NzYuODUzMTgwMDAwMDAwMDdINDc4LjgyODkxMDc1MzYzODY0TDMzOS4xNDY5MTA3NTM2Mzg3NCAzMzcuMTcxMTgwMDAwMDAwMDVMNDQ5Ljk5NjkxMDc1MzYzODY0IDIyNi4zMjIxODAwMDAwMDAwM0M0NjUuNTI5OTEwNzUzNjM4NjYgMjEwLjc4ODE4MDAwMDAwMDA0IDQ5MC43MTU5MTA3NTM2Mzg3IDIxMC43ODgxODAwMDAwMDAwNCA1MDYuMjQ4OTEwNzUzNjM4NyAyMjYuMzIyMTgwMDAwMDAwMDNMNjI2LjI0MjkxMDc1MzYzODcgMzQ2LjMxNTE4MDAwMDAwMDA1QzYzNS4yOTU5MTA3NTM2Mzg2IDM1NS4zNjgxODAwMDAwMDAwNSA2NDMuMzIwOTEwNzUzNjM4NyAzNjUuNDIwMTgwMDAwMDAwMSA2NDkuODY2OTEwNzUzNjM4OCAzNzYuNDIzMThDNjgzLjYzNzkxMDc1MzYzODcgNDMzLjE4ODE4MDAwMDAwMDEgNjg3LjcyNjkxMDc1MzYzODcgNTAzLjMwNzE4IDY1OS4zNjY5MTA3NTM2Mzg4IDU2Mi45NjkxOEM2MjcuMDM1OTEwNzUzNjM4NiA2MzAuOTg2MTgwMDAwMDAwMSA1NjUuNTUxOTEwNzUzNjM4NyA2NTguMDIzMTggNTI5LjQ2MDkxMDc1MzYzODcgNjY4LjM1NzE4MDAwMDAwMDFDNTE1LjM3MjkxMDc1MzYzODcgNjcyLjM5MDE4MDAwMDAwMDEgNTAwLjc3MzkxMDc1MzYzODcgNjc0LjM0OTE4IDQ4Ni4xMTk5MTA3NTM2Mzg3IDY3NC4zNDkxOCIvPjwvZz48L3N2Zz4%3D&logoColor=white" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9" target="_blank" style="margin: 2px;"><img alt="Models" src="https://img.shields.io/badge/Models-FFD21E?logo=huggingface&logoColor=black" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://arxiv.org/abs/2612.20963" target="_blank" style="margin: 2px;"><img alt="Paper" src="https://img.shields.io/badge/Paper-B31B1B?logo=arxiv&logoColor=white" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://huggingface.co/collections/Sandflow/sand3d-datasets-6aec268fbdcd3bc174236168" target="_blank" style="margin: 2px;"><img alt="Datasets" src="https://img.shields.io/badge/Datasets-FFD21E?logo=huggingface&logoColor=black" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://huggingface.co/datasets/Sandflow/sand3d-bench" target="_blank" style="margin: 2px;"><img alt="Benchmark" src="https://img.shields.io/badge/Benchmark-FFD21E?logo=huggingface&logoColor=black" style="display: inline-block; vertical-align: middle;"/></a>
  <a href="https://huggingface.co/datasets/Sandflow/sandflow-evals-results" target="_blank" style="margin: 2px;"><img alt="Results" src="https://img.shields.io/badge/Results-FFD21E?logo=huggingface&logoColor=black" style="display: inline-block; vertical-align: middle;"/></a>
</div>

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

F-Score@2%: F-score at 2 % of the longest bounding-box edge, after per-mesh normalisation and rigid ICP;
failures score 0. Hosts, prompts and statistics: [the protocol](docs/PROTOCOL.md).

### Results data

Every cell above is an aggregate of
[`Sandflow/sandflow-evals-results`](https://huggingface.co/datasets/Sandflow/sandflow-evals-results), tag `v3`:
one row per task and per system, with the generated program, its execution and its scores. Recompute a
table from it with `sandflow-evals results 3dcodebench` (or `cadbench`, `sand3d-bench`).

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
python -m pip install -e '.[hf,cad,encoders]'
hf auth login

uv venv --seed --python 3.11 .venv-blender
.venv-blender/bin/python -m pip install 'bpy==5.0.1' 'numpy==1.26.4' 'trimesh==5.2.2' scipy scikit-image \
  shapely dracopy pillow
export BLENDER_PYTHON="$PWD/.venv-blender/bin/python"

uv venv --seed --python 3.13 .venv-sand3d
.venv-sand3d/bin/python -m pip install 'bpy==5.2.5' \
  'sand3d @ git+https://github.com/Sandflow-ai/sand3d.git@v1.7.0' numpy trimesh
export SAND3D_PYTHON="$PWD/.venv-sand3d/bin/python"
```

Then one system and benchmark per output directory (`--limit N` for a smoke run; `-4b` and `-9b` for the
other sizes):

```sh
sandflow-evals run 3dcodebench official --model hf:Sandflow/dust-research-v1-2b --historical-cohorts --output dust-code
sandflow-evals run cadbench singleview --model hf:Sandflow/dust-research-v1-2b --workers 58 --output dust-cad
sandflow-evals run sand3d-bench orbit --model hf:Sandflow/dust-research-v1-2b --output dust-bench
sandflow-evals report dust-code --by label
```

Sand3D-Bench reads its inputs from [`Sandflow/sand3d-bench`](https://huggingface.co/datasets/Sandflow/sand3d-bench).
Other models (OpenRouter, provider APIs, vLLM), rescoring the authors' outputs, comparisons, local weights
and hardware: [usage](docs/USAGE.md).

## License

Code: Apache License 2.0, see `LICENSE`. Vendored code under `sandflow_evals/vendor/` keeps its upstream
license, next to it.

The Dust weights are not covered by this license: they are released under CC BY-NC 4.0, see the
[model cards](https://huggingface.co/collections/Sandflow/dust-6b1bbe646519381be3a9e4d9).
