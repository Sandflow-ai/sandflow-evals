"""Table cells recomputed from item-level rows of the results dataset."""
import pandas as pd

from sandflow_evals.results import cells, load


def test_3dcodebench_cells_score_failures_zero_and_average_chamfer_over_successes():
    frame = pd.DataFrame(dict(item_id=["a", "b", "c", "d"], system="S", executed=[1, 1, 1, 0],
                              f1_rigid=[.5, .4, .3, .9], chamfer_official=[.06, .04, .05, None]))
    assert cells(frame, "3dcodebench") == {"S": ["75.0 %", "0.300", "0.050"]}


def test_cadbench_cells_use_medians_and_show_the_official_evaluator_when_it_differs():
    frame = pd.DataFrame(dict(item_id=list("abc") * 2, system=["Ours"] * 3 + ["Published"] * 3,
                              executed=[1, 1, 1, 1, 1, 0], executed_original=[None] * 3 + [1, 0, 0],
                              vsr_30=[1, 1, 1, 1, 1, 0], vsr_30_original=[None] * 3 + [1, 0, 0],
                              iou_30=[.5, .6, .7, .4, .2, .9], iou_30_original=[None] * 3 + [.4, .1, .9],
                              f1_rigid=[.8, .7, .9, .6, .5, .9]))
    assert cells(frame, "cadbench") == {"Ours": ["1.000", "0.600", "0.800"],
                                        "Published": ["0.667 (0.333)", "0.200 (0.000)", "0.500"]}


def test_sand3d_bench_cells_read_the_clay_columns(tmp_path):
    frame = pd.DataFrame(dict(item_id=["a", "b"], system="S", executed=[1, 0], f1_rigid=[.6, .2],
                              dinov3_clay=[.8, .1]))
    (tmp_path / "sand3d-bench-orbit").mkdir()
    frame.to_parquet(tmp_path / "sand3d-bench-orbit" / "test.parquet")
    assert cells(load("sand3d-bench", data=tmp_path), "sand3d-bench") == {"S": ["50.0 %", "0.300", "0.400"]}
