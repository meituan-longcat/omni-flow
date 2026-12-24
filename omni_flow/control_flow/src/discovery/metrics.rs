//! Re-export the shared 5-minute sliding-window metric tracker and mergeable
//! histogram digest from `omni-native-runtime` so every role and extension
//! shares one implementation and wire format.
pub use omni_native_runtime::metrics::*;
