import torch

from usimgen.eval import clip_similarity as clip_similarity_module


def test_compute_clip_similarity_uses_cosine_mean(monkeypatch) -> None:
    def _fake_features(images, *, device=None, model_name_or_path=None):
        del device, model_name_or_path
        if torch.all(images == 0):
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        return torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    monkeypatch.setattr(clip_similarity_module, "compute_clip_image_features", _fake_features)

    real_images = torch.zeros((2, 3, 4, 4), dtype=torch.float32)
    generated_images = torch.ones((2, 3, 4, 4), dtype=torch.float32)

    similarity = clip_similarity_module.compute_clip_similarity(real_images, generated_images)

    assert similarity == 0.5
