//! Shared accelerator identity and compute-device parsing across native runtime,
//! Control Flow, LLM engine, and backend adapters.

use std::ffi::CStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AcceleratorKind {
    Cuda,
    Npu,
}

impl AcceleratorKind {
    pub const ALL: &'static [Self] = &[Self::Cuda, Self::Npu];

    pub fn parse(kind: &str) -> Option<Self> {
        match kind.trim() {
            "cuda" | "CUDA" => Some(Self::Cuda),
            "npu" | "NPU" => Some(Self::Npu),
            _ => None,
        }
    }

    pub fn is_known(kind: &str) -> bool {
        Self::parse(kind).is_some()
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Npu => "npu",
        }
    }

    pub const fn stream_attr(self) -> &'static str {
        match self {
            Self::Cuda => "cuda_stream",
            Self::Npu => "npu_stream",
        }
    }

    pub const fn aoti_current_stream_symbol(self) -> &'static CStr {
        match self {
            Self::Cuda => c"aoti_torch_get_current_cuda_stream",
            Self::Npu => c"aoti_torch_get_current_npu_stream",
        }
    }

    pub fn format_device(self, ordinal: u32) -> String {
        format!("{}:{ordinal}", self.as_str())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComputeDevice {
    Cpu,
    Accelerator(AcceleratorKind, u32),
}

impl ComputeDevice {
    pub const fn cuda(ordinal: u32) -> Self {
        Self::Accelerator(AcceleratorKind::Cuda, ordinal)
    }

    pub const fn npu(ordinal: u32) -> Self {
        Self::Accelerator(AcceleratorKind::Npu, ordinal)
    }

    pub fn parse(label: &str, default_ordinal: Option<u32>) -> Result<Self, String> {
        let trimmed = label.trim();
        if trimmed == "cpu" {
            return Ok(Self::Cpu);
        }
        if let Some((prefix, rest)) = trimmed.split_once(':') {
            let kind = AcceleratorKind::parse(prefix)
                .ok_or_else(|| format!("unsupported compute device '{trimmed}'"))?;
            let ordinal = rest
                .parse::<u32>()
                .map_err(|_| format!("invalid {} device ordinal in '{trimmed}'", kind.as_str()))?;
            return Ok(Self::Accelerator(kind, ordinal));
        }
        if let Some(kind) = AcceleratorKind::parse(trimmed) {
            let ordinal = default_ordinal.ok_or_else(|| {
                format!("explicit {} ordinal required for '{trimmed}'", kind.as_str())
            })?;
            return Ok(Self::Accelerator(kind, ordinal));
        }
        Err(format!("unsupported compute device '{trimmed}'"))
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }

    pub const fn is_accelerator(self) -> bool {
        matches!(self, Self::Accelerator(_, _))
    }

    pub const fn accelerator_ordinal(self) -> Option<u32> {
        match self {
            Self::Cpu => None,
            Self::Accelerator(_, ordinal) => Some(ordinal),
        }
    }

    pub const fn accelerator_kind(self) -> Option<AcceleratorKind> {
        match self {
            Self::Cpu => None,
            Self::Accelerator(kind, _) => Some(kind),
        }
    }

    pub fn matches_declared(self, declared: &str) -> bool {
        match self {
            Self::Cpu => declared == "cpu",
            Self::Accelerator(kind, ordinal) => {
                declared == kind.as_str() || declared == kind.format_device(ordinal)
            }
        }
    }

    pub fn format_label(self) -> String {
        match self {
            Self::Cpu => "cpu".to_owned(),
            Self::Accelerator(kind, ordinal) => kind.format_device(ordinal),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cpu_and_accelerators_consistently() {
        assert_eq!(ComputeDevice::parse("cpu", None).unwrap(), ComputeDevice::Cpu);
        assert_eq!(
            ComputeDevice::parse("cuda:2", None).unwrap(),
            ComputeDevice::Accelerator(AcceleratorKind::Cuda, 2)
        );
        assert_eq!(
            ComputeDevice::parse("npu:3", None).unwrap(),
            ComputeDevice::Accelerator(AcceleratorKind::Npu, 3)
        );
        assert_eq!(
            ComputeDevice::parse("npu", Some(1)).unwrap(),
            ComputeDevice::Accelerator(AcceleratorKind::Npu, 1)
        );
        assert!(ComputeDevice::parse("npu", None).is_err());
        assert!(ComputeDevice::parse("tpu:0", None).is_err());
        assert!(ComputeDevice::Accelerator(AcceleratorKind::Npu, 1).matches_declared("npu"));
        assert!(ComputeDevice::Accelerator(AcceleratorKind::Npu, 1).matches_declared("npu:1"));
        assert!(!ComputeDevice::Accelerator(AcceleratorKind::Npu, 1).matches_declared("cuda:1"));
        assert_eq!(
            ComputeDevice::Accelerator(AcceleratorKind::Cuda, 0).format_label(),
            "cuda:0"
        );
    }
}
