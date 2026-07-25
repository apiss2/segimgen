import importlib
from collections.abc import Callable

from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import MethodAdapter

MethodFactory = Callable[[ExperimentConfig, ExecutionContext], MethodAdapter]

_METHOD_REGISTRY: dict[str, MethodFactory] = {}
_BUILTIN_REGISTERED = False


def register_method(name: str, factory: MethodFactory) -> None:
    if name in _METHOD_REGISTRY:
        raise ValueError(f"Method is already registered: {name}")
    _METHOD_REGISTRY[name] = factory


def get_method_factory(name: str) -> MethodFactory:
    if name not in _METHOD_REGISTRY:
        available = ", ".join(sorted(_METHOD_REGISTRY.keys()))
        raise ValueError(f"Unsupported method: {name}. Available: {available}")
    return _METHOD_REGISTRY[name]


def ensure_builtin_methods_registered() -> None:
    global _BUILTIN_REGISTERED
    if _BUILTIN_REGISTERED:
        return

    importlib.import_module("usimgen.methods.sdm.adapter")
    importlib.import_module("usimgen.methods.scdm.adapter")
    importlib.import_module("usimgen.methods.controlnet.adapter")
    importlib.import_module("usimgen.methods.scp_diff.adapter")
    importlib.import_module("usimgen.methods.semflow.adapter")
    importlib.import_module("usimgen.methods.symmflow.adapter")
    importlib.import_module("usimgen.methods.symmflow_lite.adapter")
    importlib.import_module("usimgen.methods.placeholders")
    _BUILTIN_REGISTERED = True
