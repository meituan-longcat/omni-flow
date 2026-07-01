

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from omni_flow.utils.dataclass_dict_convet import dict_to_dataclass, dataclass_to_dict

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
    
    def to_dict(self) -> Dict[str, Any]:
        return dataclass_to_dict(self, recursive=True)
    
    @classmethod
    def from_json(cls, json_data: Dict[str, Any]):
        return dict_to_dataclass(json_data, cls)
