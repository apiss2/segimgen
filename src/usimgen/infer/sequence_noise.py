"""連続フレーム基準法で使う初期ノイズの決定的な生成。"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch


def derive_sequence_seed(
    base_seed: int,
    *,
    patient_id: str,
    video_id: str,
    frame_index: int | None = None,
) -> int:
    """区間とフレーム番号から、Pythonのhashに依存しないseedを作る。"""

    frame_token = "sequence" if frame_index is None else str(frame_index)
    payload = f"{base_seed}\0{patient_id}\0{video_id}\0{frame_token}".encode()
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**63 - 1)


def _sample_noise(shape: Sequence[int], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float32)


def build_sequence_noise(
    shape: Sequence[int],
    *,
    base_seed: int,
    patient_id: str,
    video_id: str,
    frame_indices: Sequence[int],
) -> tuple[list[torch.Tensor], list[torch.Tensor], list[int], int]:
    """独立ノイズ列と共通ノイズ列を同じ条件から作る。"""

    common_seed = derive_sequence_seed(
        base_seed,
        patient_id=patient_id,
        video_id=video_id,
    )
    common_noise = _sample_noise(shape, common_seed)
    independent_noises: list[torch.Tensor] = []
    independent_seeds: list[int] = []
    common_noises: list[torch.Tensor] = []
    for frame_index in frame_indices:
        seed = derive_sequence_seed(
            base_seed,
            patient_id=patient_id,
            video_id=video_id,
            frame_index=int(frame_index),
        )
        independent_seeds.append(seed)
        independent_noises.append(_sample_noise(shape, seed))
        common_noises.append(common_noise.clone())
    return independent_noises, common_noises, independent_seeds, common_seed
