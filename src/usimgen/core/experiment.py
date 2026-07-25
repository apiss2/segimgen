from usimgen.config.schema import ExperimentConfig
from usimgen.core.execution import ExecutionContext
from usimgen.core.interfaces import MethodAdapter
from usimgen.core.registry import ensure_builtin_methods_registered, get_method_factory


def build_method_adapter(
    config: ExperimentConfig,
    execution_context: ExecutionContext,
) -> MethodAdapter:
    ensure_builtin_methods_registered()
    factory = get_method_factory(config.method.name)
    adapter = factory(config, execution_context)
    adapter.build()
    return adapter
