import importlib
from collections.abc import Callable

from torch.utils.data import Dataset

from usimgen.config.schema import DataConfig

DatasetFactory = Callable[[DataConfig, str], Dataset]

_DATASET_REGISTRY: dict[str, DatasetFactory] = {}
_BUILTIN_REGISTERED = False


def register_dataset(name: str, factory: DatasetFactory) -> None:
    if name in _DATASET_REGISTRY:
        raise ValueError(f"Dataset is already registered: {name}")
    _DATASET_REGISTRY[name] = factory


def get_dataset_factory(name: str) -> DatasetFactory:
    if name not in _DATASET_REGISTRY:
        available = ", ".join(sorted(_DATASET_REGISTRY.keys()))
        raise ValueError(f"Unsupported dataset: {name}. Available: {available}")
    return _DATASET_REGISTRY[name]


def ensure_builtin_datasets_registered() -> None:
    global _BUILTIN_REGISTERED
    if _BUILTIN_REGISTERED:
        return

    importlib.import_module("usimgen.data.cityscapes")
    importlib.import_module("usimgen.data.standard_pairs")

    _BUILTIN_REGISTERED = True
