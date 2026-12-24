"""V2 graph wire values. Physical authority is an MM binding, never a pointer."""
from dataclasses import asdict, dataclass
from typing import Any

ACCELERATOR_REPLICAS_DEVICE = "accelerator_replicas"


@dataclass(frozen=True)
class TensorReplicaSet:
    replicas: tuple
    group_id: str

    def __post_init__(self):
        if not self.replicas or any(v is None for v in self.replicas) or not self.group_id:
            raise ValueError("replicas and a nonempty group identity are required")


@dataclass
class AllocationInfo:
    shape: list[int]
    dtype: str
    device: str
    source: dict | None = None
    value: Any = None
    is_tensor: bool = True
    cache_hit: bool = False
    cache_key: str | None = None
    aux: Any = None
    replica_group: str | None = None
    replica_index: int | None = None

    @property
    def tensor_name(self):
        return "" if self.source is None else self.source["name"]

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_json(cls, data):
        return cls(**data)



# Explicit native record declarations, not runtime ownership or a value cache.
# The bridge checks the real type, methods and instance overrides on capture.
from dataclasses import fields as _record_fields
_NATIVE_WIRE_RECORDS = tuple(
    (cls, tuple((name, next((vars(base)[name] for base in cls.__mro__ if name in vars(base)), None)) for name in
                ("to_dict", "from_json", "__init__", "__getattribute__", "__setattr__", "__new__", "__del__", "__dict__")
                + (("__post_init__",) if hasattr(cls, "__post_init__") else ())),
     tuple(field.name for field in _record_fields(cls)))
    for cls in (AllocationInfo,)
)


_NATIVE_ALLOCATION_RECORD = _NATIVE_WIRE_RECORDS[0]
