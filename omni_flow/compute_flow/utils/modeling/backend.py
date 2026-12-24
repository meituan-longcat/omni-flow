# SPDX-License-Identifier: Apache-2.0
"""Model construction, parallel binding and numerical execution contracts.

This is a compute adapter, not a scheduler or resource owner. Deployments own
process groups and MM owns parameter storage. Adapters are explicitly bound; unbound numerical calls need no engine.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .parallel import TensorParallelContext


@dataclass(frozen=True)
class PipelineStageBinding:
    stage: int
    size: int
    layer_start: int
    layer_end: int
    num_layers: int
    participants: tuple[int, ...]

    def __post_init__(self):
        values = (self.stage, self.size, self.layer_start, self.layer_end, self.num_layers)
        if any(type(value) is not int for value in values):
            raise ValueError('pipeline geometry must contain integers')
        if not (0 <= self.stage < self.size and 0 <= self.layer_start < self.layer_end <= self.num_layers):
            raise ValueError('pipeline stage must own a nonempty valid layer window')
        if (len(self.participants) != self.size or len(set(self.participants)) != self.size
                or any(type(rank) is not int or rank < 0 for rank in self.participants)):
            raise ValueError('pipeline participants must declare unique physical ranks')

def validate_pipeline_weight_coverage(model, binding):
    """Check explicitly declared global parameter prefixes against one stage.

    Models declare numerical ownership paths; the deployment supplies the
    stage/window. Neither declaration authorizes storage or creates an owner.
    """
    declaration = getattr(model, 'pipeline_weight_coverage', None)
    if not callable(declaration):
        raise ValueError('pipeline shared weights require explicit model coverage')
    coverage = declaration()
    expected = {'layer_prefix', 'layer_start', 'layer_end', 'num_layers',
                'first_stage_prefixes', 'last_stage_prefixes'}
    if not isinstance(coverage, dict) or set(coverage) != expected:
        raise ValueError('invalid pipeline weight coverage schema')
    if tuple(coverage[key] for key in ('layer_start', 'layer_end', 'num_layers')) != (
            binding.layer_start, binding.layer_end, binding.num_layers):
        raise ValueError('model layer window differs from deployment pipeline binding')
    layer_prefix = coverage['layer_prefix']
    endpoints = (coverage['first_stage_prefixes'], coverage['last_stage_prefixes'])
    if (not isinstance(layer_prefix, str) or not layer_prefix
            or any(not isinstance(group, (tuple, list)) for group in endpoints)
            or any(not isinstance(prefix, str) or not prefix for group in endpoints for prefix in group)):
        raise ValueError('pipeline coverage requires explicit nonempty parameter prefixes')
    def under(name, prefix):
        return name == prefix or name.startswith(prefix + '.')
    for name, _ in model.named_parameters():
        if under(name, layer_prefix):
            suffix = name[len(layer_prefix) + 1:]
            layer = suffix.split('.', 1)[0]
            if not layer.isdecimal() or not binding.layer_start <= int(layer) < binding.layer_end:
                raise ValueError(f'parameter {name} is outside the declared pipeline layer window')
        elif any(under(name, prefix) for prefix in endpoints[0]):
            if binding.stage != 0:
                raise ValueError(f'non-first pipeline stage owns input parameter {name}')
        elif any(under(name, prefix) for prefix in endpoints[1]):
            if binding.stage != binding.size - 1:
                raise ValueError(f'non-last pipeline stage owns output parameter {name}')
        else:
            raise ValueError(f'parameter {name} has no explicit pipeline coverage')
    return model


@dataclass(frozen=True)
class ModelParallelBinding:
    """Rank-local handles supplied by the deployment, never guessed by a model."""
    tensor: TensorParallelContext
    sequence: Any = None
    guidance: Any = None
    expert: Any = None
    data: Any = None
    # Explicit layer-local axes in heterogeneous deployments. They authorize
    # parameter shard identity, not new collectives or resource ownership.
    parameter_tensor: tuple[TensorParallelContext, ...] = ()
    parameter_expert: tuple[TensorParallelContext, ...] = ()
    pipeline: PipelineStageBinding | None = None


class ModelBackend(Protocol):
    name: str

    def layer(self, operation: str) -> type: ...
    def initialize_parallel(self, binding: ModelParallelBinding) -> None: ...
    def build_model(self, definition: Callable[[], Any], binding: ModelParallelBinding) -> Any: ...
    def forward(self, model: Any, *args: Any, **kwargs: Any) -> Any: ...
    def bind_graph_regions(self, model: Any, runner: Any) -> Any: ...


class NumericalModelBackend:
    """Shared model execution with deployment-owned tensor parallel binding."""

    def initialize_parallel(self, binding):
        binding.tensor.validate_binding()
        if any(getattr(binding, axis) is not None for axis in ('sequence', 'guidance', 'expert', 'data')):
            raise NotImplementedError('additional model parallel axes require a registered lowering rule')

    def build_model(self, definition, binding):
        self.initialize_parallel(binding)
        with construction_binding(binding, backend=self):
            return definition()

    def bind_graph_regions(self, model, runner):
        from .regions import TensorGraphRegions
        return TensorGraphRegions(model, runner)

    def forward(self, model, *args, **kwargs):
        # Preserve Module.__call__ hooks; callers own compute execution and IO.
        return model(*args, **kwargs)


_active_binding = ContextVar('model_construction_binding', default=None)
_active_backend = ContextVar('model_construction_backend', default=None)


def active_parallel_binding(*, required=False):
    """Return only explicitly bound topology, without engine probing."""
    binding = _active_binding.get()
    if binding is None and required:
        raise RuntimeError("shared sharded weights require an explicit model parallel binding")
    return binding


def tensor_parallel_context(explicit=None):
    binding = _active_binding.get()
    if explicit is not None:
        if binding is not None and explicit != binding.tensor:
            raise ValueError('component TP context differs from backend construction binding')
        return explicit
    return binding.tensor if binding is not None else TensorParallelContext()


@contextmanager
def construction_binding(binding, *, backend=None):
    resolved_backend = get_model_backend(backend) if backend is not None else None
    token = _active_binding.set(binding)
    backend_token = _active_backend.set(resolved_backend) if backend is not None else None
    try:
        yield
    finally:
        if backend_token is not None:
            _active_backend.reset(backend_token)
        _active_binding.reset(token)


def construction_backend(explicit=None):
    """Resolve only explicit model/layer binding; never inspect environment."""
    bound = _active_backend.get()
    backend = get_model_backend(explicit) if explicit is not None else bound
    if bound is not None and backend is not bound:
        raise ValueError('layer backend differs from model construction binding')
    return backend if backend is not None else get_model_backend('sglang')


def get_model_backend(name: str | ModelBackend = 'sglang') -> ModelBackend:
    if not isinstance(name, str):
        required = ('layer', 'initialize_parallel', 'build_model', 'forward', 'bind_graph_regions')
        if not isinstance(getattr(name, 'name', None), str) or not name.name:
            raise TypeError('model backend requires a nonempty name')
        missing = [method for method in required if not callable(getattr(name, method, None))]
        if missing:
            raise TypeError(f'model backend is missing callable contracts: {missing}')
        return name
    if name != 'sglang':
        raise ValueError(f'unsupported model backend: {name}')
    from omni_flow.compute_flow.utils.modeling.sglang import MODEL_BACKEND
    return MODEL_BACKEND


def resolve_parallel_binding(*, tp_group=None, config=None):
    """Resolve a deployment-owned group without guessing from global state.

    A group may be a torch ProcessGroup or SGLang GroupCoordinator. Serialized
    deployments can explicitly select ``world`` or ``sglang`` in model_parallel.
    Missing groups never silently turn a requested multi-rank model into TP=1.
    """
    options = dict((config or {}).get("model_parallel", {}) or {})
    if tp_group is None:
        selector = options.get("group")
        if selector == "world":
            import torch.distributed as dist
            if not dist.is_available() or not dist.is_initialized():
                raise RuntimeError("model_parallel.group=world requires an initialized process group")
            tp_group = dist.group.WORLD
        elif selector == "sglang":
            from omni_flow.compute_flow.utils.modeling.sglang import tensor_parallel_context as srt_context
            context = srt_context()
            tp_group = context.process_group
        elif selector is not None:
            raise ValueError(f"unsupported model_parallel group: {selector!r}")
    if tp_group is None:
        context = TensorParallelContext()
    else:
        import torch.distributed as dist
        group = getattr(tp_group, "device_group", tp_group)
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("TP group requires initialized torch.distributed")
        if group is dist.GroupMember.NON_GROUP_MEMBER:
            raise ValueError("current process is not a member of the supplied TP group")
        context = TensorParallelContext.from_torch_distributed(group)
    requested = options.get("size", (config or {}).get("tp_size", context.world_size))
    if int(requested) != context.world_size:
        raise ValueError(f"requested TP size {requested} differs from bound group size {context.world_size}")
    return ModelParallelBinding(tensor=context)


def model_forward(callback, *args, **kwargs):
    """Shared numerical boundary preserving the actual business override.

    Does not schedule work or perform IO. The component calls this on its
    existing compute owner, including graph capture/replay fallback callbacks.
    """
    owner = getattr(callback, "__self__", callback)
    backend = getattr(owner, "_model_backend", None)
    if backend is None:
        # Unbound numerical calls already carry their execution implementation.
        # Preserve Module.__call__ hooks without selecting a serving engine.
        return callback(*args, **kwargs)
    return backend.forward(callback, *args, **kwargs)
