From gaoypeng/3dcodebench commit `42c7780ed3fcbd466f17f058f62e7996233777f7`.
Licensed under Apache 2.0. The benchmark assets are downloaded separately.

The local patch to `core/export_glb.py` adds `--preserve-materials` to the
Blender worker. When enabled, it exports the selected meshes through
`sandflow_evals.execute.material_glb` and records the material export metadata
so the exported colors can be rendered and evaluated. The default still
strips materials for the upstream geometry-only protocol.

The provider adapters retain the native finish reason in generation receipts
so benchmarks can distinguish token-limit completions from complete programs.
