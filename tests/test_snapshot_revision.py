from sandflow_evals.models.hf import weights_digest


def test_local_weights_get_their_own_revision(tmp_path):
    for name, payload in (("bf16", b"a"), ("copy", b"a"), ("quantized", b"b")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(payload)
    assert weights_digest(tmp_path / "bf16") == weights_digest(tmp_path / "copy")
    assert weights_digest(tmp_path / "bf16") != weights_digest(tmp_path / "quantized")
