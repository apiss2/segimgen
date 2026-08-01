from io import BytesIO
from pathlib import Path

import torch

from usimgen.core import serialization


def test_load_model_artifact_preserves_tensor_values_from_path(tmp_path: Path) -> None:
    artifact_path = tmp_path / "artifact.pt"
    expected = torch.tensor(
        [[1.25, -2.5], [3.75, 4.125]],
        dtype=torch.float64,
    )
    torch.save(expected, artifact_path)

    actual = serialization.load_model_artifact(artifact_path)

    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)
    assert actual.dtype == torch.float64


def test_load_model_artifact_accepts_binary_file_object() -> None:
    artifact = BytesIO()
    expected = {"weight": torch.tensor([1, 2, 3], dtype=torch.int64)}
    torch.save(expected, artifact)
    artifact.seek(0)

    actual = serialization.load_model_artifact(artifact)

    assert isinstance(actual, dict)
    torch.testing.assert_close(actual["weight"], expected["weight"], rtol=0.0, atol=0.0)


def test_load_model_artifact_forwards_loading_options(monkeypatch) -> None:
    source = BytesIO(b"artifact")
    sentinel = object()
    observed: dict[str, object] = {}

    def _load(actual_source, **kwargs):
        observed["source"] = actual_source
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(serialization.torch, "load", _load)

    actual = serialization.load_model_artifact(
        source,
        map_location=torch.device("cpu"),
        weights_only=False,
    )

    assert actual is sentinel
    assert observed == {
        "source": source,
        "map_location": torch.device("cpu"),
        "weights_only": False,
    }
