import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import torch

from usimgen.config.schema import CardiacUDAConfig, DataConfig
from usimgen.data.cardiacudc import (
    CardiacUDAFrameDataset,
    build_cardiacudc_sequence_dataset,
    discover_cardiacudc_volumes,
    prepare_cardiacudc,
)
from usimgen.eval.temporal import build_basic_temporal_metrics
from usimgen.infer.sequence_noise import build_sequence_noise


def _save_volume(
    root: Path,
    group: str,
    stem: str,
    *,
    frame_count: int,
    masked_frames: tuple[int, ...] | None,
) -> None:
    group_root = root / group
    group_root.mkdir(parents=True, exist_ok=True)
    image = np.zeros((12, 10, frame_count), dtype=np.uint8)
    for index in range(frame_count):
        image[:, :, index] = index * 10
    nib.save(nib.Nifti1Image(image, np.eye(4)), group_root / f"{stem}_image.nii.gz")
    if masked_frames is None:
        return
    mask = np.zeros_like(image, dtype=np.int8)
    for index in masked_frames:
        mask[2:6, 3:7, index] = 1
    nib.save(nib.Nifti1Image(mask, np.eye(4)), group_root / f"{stem}_label.nii.gz")


def _make_source(root: Path, *, validation_gap: bool = False) -> None:
    _save_volume(
        root,
        "Site_G_100",
        "patient1-4",
        frame_count=5,
        masked_frames=(0, 2, 4),
    )
    validation_frames = (0, 1, 3) if validation_gap else (0, 1, 2, 3)
    _save_volume(
        root,
        "label_all_frame",
        "patient-17-4",
        frame_count=4,
        masked_frames=validation_frames,
    )
    _save_volume(
        root,
        "Site_R_73",
        "patient-100-4",
        frame_count=4,
        masked_frames=None,
    )


def _configs(source: Path, prepared: Path) -> tuple[CardiacUDAConfig, DataConfig]:
    cardiac = CardiacUDAConfig(
        source_root=source,
        prepared_root=prepared,
        sequence_length=3,
        frame_stride=1,
    )
    data = DataConfig(
        dataset="standard_pairs",
        root_dir=prepared,
        image_size=8,
        image_channels=1,
        num_classes=3,
        ignore_index=255,
        batch_size=1,
        num_workers=0,
    )
    return cardiac, data


def test_discovery_reads_h_w_t_and_mask_presence_without_interpolation(tmp_path: Path) -> None:
    _make_source(tmp_path / "source")
    volumes = discover_cardiacudc_volumes(
        tmp_path / "source",
        num_classes=3,
        min_mask_pixels=1,
    )

    train = next(volume for volume in volumes if volume.group_name == "Site_G_100")
    validation = next(volume for volume in volumes if volume.group_name == "label_all_frame")
    unlabeled = next(volume for volume in volumes if volume.group_name == "Site_R_73")
    assert train.frame_count == 5
    assert train.mask_frame_indices == (0, 2, 4)
    assert validation.mask_frame_indices == (0, 1, 2, 3)
    assert unlabeled.mask_path is None
    assert unlabeled.mask_frame_indices == ()
    assert {volume.split for volume in volumes} == {"train", "val", "exclude"}


def test_prepare_writes_common_metadata_and_paired_geometry(tmp_path: Path) -> None:
    source = tmp_path / "source"
    prepared = tmp_path / "prepared"
    _make_source(source)
    cardiac, data = _configs(source, prepared)
    metadata_path = prepare_cardiacudc(
        cardiac,
        image_size=data.image_size,
        num_classes=data.num_classes,
    )
    records = [json.loads(line) for line in metadata_path.read_text(encoding="utf-8").splitlines()]
    masked_records = [record for record in records if record["has_mask"]]
    assert len(records) == 9
    assert all(record["image_path"] and record["mask_path"] for record in masked_records)
    assert all(record["source_member"].endswith("_image.nii.gz") for record in records)
    assert not any(record["split"] == "exclude" for record in records)

    frame_dataset = CardiacUDAFrameDataset(data, "train", metadata_path)
    sample = frame_dataset[0]
    assert sample["image"].shape == (1, 8, 8)
    assert sample["mask_index"].shape == (8, 8)
    assert sample["semantic_map"].shape == (3, 8, 8)
    assert sample["patient_id"] == "Site_G_100:patient1"

    sequence_dataset = build_cardiacudc_sequence_dataset(cardiac, data)
    assert len(sequence_dataset) == 2
    sequence = sequence_dataset[0]
    assert sequence["images"].shape == (3, 1, 8, 8)
    assert sequence["masks"].shape == (3, 8, 8)
    assert sequence["frame_indices"] == [0, 1, 2]


def test_sequence_dataset_rejects_mask_gap(tmp_path: Path) -> None:
    source = tmp_path / "source"
    prepared = tmp_path / "prepared"
    _make_source(source, validation_gap=True)
    cardiac, data = _configs(source, prepared)
    metadata_path = prepare_cardiacudc(
        cardiac,
        image_size=data.image_size,
        num_classes=data.num_classes,
    )
    assert metadata_path.is_file()
    with pytest.raises(RuntimeError, match="連続するマスク付き区間"):
        build_cardiacudc_sequence_dataset(cardiac, data)


def test_sequence_noise_is_deterministic_and_distinguishes_two_baselines() -> None:
    first = build_sequence_noise(
        (1, 2, 4, 4),
        base_seed=7,
        patient_id="patient",
        video_id="video",
        frame_indices=[3, 4, 5],
    )
    second = build_sequence_noise(
        (1, 2, 4, 4),
        base_seed=7,
        patient_id="patient",
        video_id="video",
        frame_indices=[3, 4, 5],
    )
    independent, common, independent_seeds, common_seed = first
    other_independent, other_common, other_seeds, other_common_seed = second
    assert independent_seeds == other_seeds
    assert common_seed == other_common_seed
    assert all(
        torch.equal(left, right) for left, right in zip(independent, other_independent, strict=True)
    )
    assert all(torch.equal(left, right) for left, right in zip(common, other_common, strict=True))
    assert not torch.equal(independent[0], independent[1])
    assert torch.equal(common[0], common[1])


def test_temporal_metric_uses_reference_frame_differences() -> None:
    reference = torch.zeros(3, 1, 2, 2)
    reference[1] = 0.5
    reference[2] = 1.0
    generated = reference.clone()
    generated[1] += 0.25
    metrics = build_basic_temporal_metrics(reference, generated)
    assert metrics["reference_adjacent_mean_abs_diff"] == pytest.approx(0.5)
    assert metrics["frame_difference_abs_error"] == pytest.approx(0.25)
