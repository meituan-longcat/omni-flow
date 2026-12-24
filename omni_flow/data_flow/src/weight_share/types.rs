use serde::{Deserialize, Serialize};
use crate::types::{DataFlowError, Result};

#[derive(Clone, Debug, Eq, PartialEq, Hash, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightKey { pub model: String, pub revision: String, pub tensor: String }
impl WeightKey {
    pub(crate) fn validate(&self) -> Result<()> {
        if [&self.model, &self.revision, &self.tensor].iter().any(|s| s.is_empty() || s.len() > 512) {
            return Err(DataFlowError::Invalid("weight model/revision/tensor identity".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Dtype { Bool, U8, I8, U16, I16, U32, I32, U64, I64, F16, Bf16, F32, F64, Float8E4m3fn, Float8E5m2 }
impl Dtype {
    pub fn bytes(self) -> usize { match self { Self::Bool|Self::U8 | Self::I8|Self::Float8E4m3fn|Self::Float8E5m2 => 1, Self::U16|Self::I16|Self::F16 | Self::Bf16 => 2,
        Self::U32|Self::I32 | Self::F32 => 4, Self::U64|Self::I64 | Self::F64 => 8 } }
}
/// Dense contiguous CPU tensors only. No implicit device, stride or TP conversion.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightSpec { pub dtype: Dtype, pub shape: Vec<usize> }
impl WeightSpec {
    pub fn byte_len(&self) -> Result<usize> {
        if self.shape.len() > 16 || self.shape.contains(&0) {
            return Err(DataFlowError::Invalid("weight shape".into()));
        }
        self.shape.iter().try_fold(self.dtype.bytes(), |n, dim| n.checked_mul(*dim))
            .filter(|n| *n <= isize::MAX as usize)
            .ok_or_else(|| DataFlowError::Invalid("weight shape overflow".into()))
    }
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WeightLimits { pub capacity_bytes: usize, pub max_weights: usize, pub max_weight_bytes: usize }
impl WeightLimits {
    pub fn validate(&self) -> Result<()> {
        if self.capacity_bytes == 0 || self.max_weights == 0 || self.max_weights > 1_048_576
            || self.max_weight_bytes == 0 || super::mapped::MappedWeight::reservation_bytes(self.max_weight_bytes)? > self.capacity_bytes {
            return Err(DataFlowError::Invalid("weight limits".into()));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoadToken { pub epoch: u64, pub sequence: u64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct LoadTicket { pub loader: LoadToken, pub generation: u64 }
#[derive(Clone, Debug, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum WeightStatus { Loading { spec: WeightSpec }, Ready { spec: WeightSpec } }
