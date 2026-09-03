

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from omni_flow.utils.dataclass_dict_convet import dict_to_dataclass, dataclass_to_dict


# Public producer-side residency policy.  A MemoryManager client expands this
# logical device into one equivalent tensor on every accelerator pool it owns;
# downstream consumers select the cheapest physical replica automatically.
ACCELERATOR_REPLICAS_DEVICE = "accelerator_replicas"


@dataclass(frozen=True)
class TensorReplicaSet:
    """Equivalent device-resident copies of one logical tensor.

    The wrapper exists only at the producer-side graph boundary.  The memory
    manager converts every member to an ordinary ``TensorMeta`` carrying the
    same ``replica_group``; a consumer then selects its cheapest usable copy.
    Keeping this semantic explicit avoids confusing replicas with a normal
    list of independent tensors.
    """

    replicas: Tuple[Any, ...]
    group_id: str

    def __post_init__(self) -> None:
        if not self.replicas:
            raise ValueError("TensorReplicaSet requires at least one replica")
        if any(replica is None for replica in self.replicas):
            raise ValueError("TensorReplicaSet replicas must be allocated tensors")
        if not isinstance(self.group_id, str) or not self.group_id:
            raise ValueError("TensorReplicaSet group_id must be non-empty")


@dataclass
class TensorMeta:
    shape: List[int]
    dtype: str
    device: str
    source_ptr: int = field(default=None)
    source_ip: str = field(default=None)
    value: Any = field(default=None)
    is_tensor: bool = field(default=True)
    transfer_session_id: str = field(default=None)
    # Lengths of consecutive source ranges that each stay inside one
    # TransferEngine registration. Older Mooncake releases split requests at
    # a fixed slice size but do not respect MR boundaries, so a logical tensor
    # transfer must preserve these producer-side boundaries on the consumer.
    source_transfer_chunk_lengths: Optional[List[int]] = field(default=None)
    # Members with the same non-empty group are equivalent copies of one
    # logical tensor.  ``replica_index`` is deterministic metadata only; the
    # receiver chooses by physical residency before using it as a tie-breaker.
    replica_group: Optional[str] = field(default=None)
    replica_index: Optional[int] = field(default=None)
    
    def to_dict(self) -> Dict[str, Any]:
        return dataclass_to_dict(self, recursive=True)
    
    @classmethod
    def from_json(cls, json_data: Dict[str, Any]):
        return dict_to_dataclass(json_data, cls)
