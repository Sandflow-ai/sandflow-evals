from sandflow_evals.benchmarks.sand3d_bench.render import recipe_digest


def test_release_recipe_digest():
    assert recipe_digest() == "2fc62cbc02601dc47c7ef376476b6ae7b4e939fdeef9d8accc46202f8602862a"
