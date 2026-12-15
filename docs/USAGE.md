# Usage

The [README](../README.md) installs the harness and runs dust-research-v1 on the three benchmarks. This page
covers the rest. The protocol behind every score is in [PROTOCOL.md](PROTOCOL.md).

## Model sources

- `hf:Sandflow/dust-research-v1-2b` (or `-4b`, `-9b`) runs the released weights with `.[hf]` (vLLM 0.26.0).
  Downloading them requires read access to the model repository; for non-interactive runs, set `HF_TOKEN`
  and run `hf auth whoami` in place of `hf auth login`.
- `vllm-chat:REPO` runs open chat models with `.[open]` (vLLM 0.29.0), in a separate environment.
- `openrouter:MODEL` needs `OPENROUTER_API_KEY` (routes in `sandflow_evals/data/openrouter-routes.json`);
  `api:MODEL` needs `.[api]` and the provider's key.

```sh
sandflow-evals run 3dcodebench official --model vllm-chat:Skywalker0410/CodingDINO \
  --revision 58c4a638993b90bf7bcf1369577dea30aebb3926 --system CodingDINO --chamfer item --output dino
sandflow-evals run 3dcodebench official --model openrouter:openai/gpt-6.2-sol \
  --system 'GPT-6.2 Sol' --chamfer item --output sol
sandflow-evals run sand3d-bench orbit --model openrouter:anthropic/claude-opus-5.5 \
  --system 'Claude Opus 5.5' --output opus-bench
```

`--snapshot DIR` runs a local copy of the weights (e.g. quantized) under the same `--model hf:...`;
`run.json` records its weight fingerprint.

```sh
sandflow-evals run 3dcodebench official --model hf:Sandflow/dust-research-v1-2b \
  --snapshot ./local-weights --output local-code
```

## Tracks

- 3DCodeBench `text` (the official description) and `orbit`; the orbit track renders the published geometry
  with Cycles, in its own environment:

  ```sh
  uv venv --seed --python 3.11 .venv-cycles
  .venv-cycles/bin/python -m pip install 'bpy==4.5.3' pillow
  export CYCLES_PYTHON="$PWD/.venv-cycles/bin/python"
  ```

- CADBench `multiview`: the published 2 × 2 grid in place of the grey view.
- Sand3D-Bench reads the released inputs from
  [`Sandflow/sand3d-bench`](https://huggingface.co/datasets/Sandflow/sand3d-bench) at a pinned revision,
  checks every file against `sandflow_evals/data/sand3d-bench.json` and writes them under `<output>/inputs/`.
  Scoring needs a token with access to DINOv3; `--render-workers N` sets parallel clay renders. To rebuild
  the inputs from the source assets, pass `--cache DIR`: an empty directory is filled by Blender 5.0.1
  (`SAND3D_BENCH_DEVICE=cpu` renders on CPU; keep one directory per device), a directory holding an input
  archive (`sample.json`, `recipe.json`, `items/<id>/`) is read as is.

  ```sh
  python -m sandflow_evals.benchmarks.sand3d_bench.build --cache bench-inputs --limit 1
  sandflow-evals run sand3d-bench orbit --cache bench-inputs --model hf:Sandflow/dust-research-v1-2b --output dust-rebuilt
  ```

## Rescore, report, compare

Rescore the authors' published programs, then compare systems item by item:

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

For the original 3DCodeBench Uni3D and embedding metrics, set `UNI3D_REPO` to a checkout of
[Uni3D](https://github.com/baaivision/Uni3D) at `64e03c3c42c196e8cb5ed03857810af9fc9ac39c` and add
`--encoders` to `run` or `score`.

## Hardware

- 2B and 4B fit on one 24 GB GPU; 9B ran on one 40 or 80 GB GPU.
- CADBench VSR depends on CPU speed: scoring used 58 workers on 60 vCPUs. Fewer cores can move parts
  across the 30 s threshold.
- Allow 120 to 160 GB of disk per generation job.
