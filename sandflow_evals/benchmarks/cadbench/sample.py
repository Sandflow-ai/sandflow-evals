"""The frozen nested CADBench sample: 300 parts per family, drawn with seed 0 from the published labels."""
import hashlib
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data"
SAMPLE = DATA / "bench-cadbench-v1.json"
DATASET = "DeCoDELab/CADBench"
DATASET_REV = "7cf5b3ec195228e4342cfa534d25662d36e96cbc"
CODE_REV = "99e41a2eeb351f04611e83980f9f23cb0ca216c7"
FAMILIES = dict(benchB="bench0", benchF="bench0F", benchE="bench1A",
                benchA="bench1B", benchM="bench2", benchO="bench3")


def load():
    raw = SAMPLE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SAMPLE.with_suffix(".sha256").read_text().split()[0]
    return json.loads(raw)


def items(draw="final"):
    """{family: {file_id: label}} of the pilot or the final draw."""
    return {family: {item: label for label, stratum in strata.items() for item in stratum[draw]}
            for family, strata in load()["families"].items()}


SCORED_FAMILIES = tuple(f for f in FAMILIES if f != "benchF")


def freeze(upstream):
    from collections import Counter
    import random

    rng = random.Random(0)
    families = {}
    for family in FAMILIES:
        directory = upstream / "tested_models/gpt5.4/singleview/r1"
        records = json.loads((directory / f"{family}_results/{family}_logs.json").read_text())
        labels = {row["file_id"]: row["label"] or "all" for row in records}
        assert len(records) == len(labels) == 3000
        strata = Counter(labels.values())
        expected = {"all": 3000} if family in {"benchM", "benchO"} else dict(easy=1000, medium=1000, hard=1000)
        assert strata == expected, (family, strata)
        # Rotate the one missing seat in the 7/7/6 draw across successive families.
        draw = {}
        for i, label in enumerate(expected):
            ids = sorted(key for key, value in labels.items() if value == label)
            final = rng.sample(ids, 300 // len(expected))
            pilot_n = 20 if len(expected) == 1 else 7 - (i == len(families) % 3)
            draw[label] = dict(final=final, pilot=final[:pilot_n])
        families[family] = draw
    return dict(dataset=DATASET, revision=DATASET_REV, code_revision=CODE_REV, seed=0, families=families)
