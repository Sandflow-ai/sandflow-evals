"""Read the programs released by the benchmark authors, preserving empty responses."""


class Published:
    def __init__(self, benchmark, modality, model, checkout, selected):
        self.programs = {}
        self.variable = "result"
        if benchmark == "3dcodebench":
            from .benchmarks.code3d.dataset import REV, published
            self.execution = "blender"
            self.revision = REV
            for row in published(modality):
                if row["model"] == model and row["instance"] == row["factory"] + "_seed0":
                    self.programs[row["instance"]] = row["code"] or ""
        else:
            import subprocess
            from .benchmarks.cadbench.sample import CODE_REV
            from .benchmarks.cadbench.score import published
            self.execution = "cadquery"
            self.revision = CODE_REV
            if checkout is None or subprocess.check_output(
                    ["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip() != CODE_REV:
                raise ValueError(f"Provide --checkout at CADBench revision {CODE_REV}")
            for row in published(checkout, "final", model_name=model, modality=modality, families=selected):
                self.programs[row["family"] + "/" + row["file_id"]] = row["program"]
                self.variable = row["variable"]
        if not self.programs:
            raise ValueError(f"No published {modality} outputs for {model}")

    def generate(self, cases):
        for item, _, _, _ in cases:
            yield self.programs[item], "", {"published": True}
