use super::invocation::ForwardInvocation;
use crate::runtime::models::{ActivationPayload, Fields};
use crate::{nonempty, Error, Result};
use omni_native_runtime::service_abi::ExecutionContract;
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

pub type ForwardFuture = Pin<Box<dyn Future<Output = Result<()>> + Send + 'static>>;
pub type AsyncEmit = Arc<dyn Fn(Fields) -> ForwardFuture + Send + Sync>;
pub type AsyncEmitBatch = Arc<dyn Fn(Vec<Fields>) -> ForwardFuture + Send + Sync>;
pub type AsyncEmitIndexedBatch = Arc<dyn Fn(Vec<(usize, Fields)>) -> ForwardFuture + Send + Sync>;

/// One asynchronous completion contract. Preparation is bounded and native when
/// nonblocking_start is true; otherwise it runs on the isolated compute worker.
pub trait Forward: Send + Sync + 'static {
    /// Actual implementation and downstream effects; Rust trait dispatch alone
    /// is not proof that an adapter cannot enter Python.
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn nonblocking_start(&self) -> bool { false }
    /// Stronger than nonblocking_start: every Future poll is framework IO or
    /// bounded metadata; user computation must use submit_business_cpu/runner.
    /// Custom implementations remain isolated unless they explicitly opt in.
    fn nonblocking_future(&self)->bool {false}
    /// True when each activation of this forward emits at most one frame
    /// before returning. Allows the engine to inline incoming lease seals onto
    /// that single emission without a second seal RPC after forward exit.
    fn emits_single_frame(&self) -> bool { false }
    fn start(&self, input: ActivationPayload, invocation: &ForwardInvocation,
        emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit_async: AsyncEmit) -> Result<ForwardFuture>;
    /// Optional multi-frame emission hook. Implementations that produce
    /// multiple frames at once can call `emit_batch` so the runtime coalesces
    /// same-endpoint `DataEvent`s into a single `DataEventBatch` delivery.
    fn start_with_batch(
        &self,
        input: ActivationPayload,
        invocation: &ForwardInvocation,
        emit_sync: &mut (dyn FnMut(Fields) -> Result<()> + Send),
        emit_async: AsyncEmit,
        _emit_batch: AsyncEmitBatch,
    ) -> Result<ForwardFuture> {
        self.start(input, invocation, emit_sync, emit_async)
    }
    /// True when this forward can execute a batch of same-request activations
    /// together via `start_activation_batch` (e.g., native dynamic batching).
    fn supports_activation_batch(&self) -> bool {
        false
    }
    fn start_activation_batch(
        &self,
        _inputs: Vec<ActivationPayload>,
        _invocation: &ForwardInvocation,
        _emit_indexed: AsyncEmitIndexedBatch,
    ) -> Result<ForwardFuture> {
        Err(Error::Runtime("activation batching unsupported".into()))
    }
}
/// Explicit adapter for local synchronous CPU/GPU computations. The engine
/// isolates this adapter on a worker; native IO implementations return Futures.
impl<F> Forward for F
where F: Fn(ActivationPayload, &ForwardInvocation,
        &mut (dyn FnMut(Fields) -> Result<()> + Send)) -> Result<()> + Send + Sync + 'static,
{
    fn start(&self, input: ActivationPayload, invocation: &ForwardInvocation,
        emit: &mut (dyn FnMut(Fields) -> Result<()> + Send), _emit_async: AsyncEmit) -> Result<ForwardFuture> {
        let result=self(input,invocation,emit);
        Ok(Box::pin(async move {result}))
    }
}
#[derive(Default)]
struct Bindings { forwards: HashMap<String, Arc<dyn Forward>>, sealed: bool }
#[derive(Clone, Default)]
pub struct ForwardRegistry { forwards: Arc<RwLock<Bindings>> }

impl ForwardRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register(&self, node: &str, forward: Arc<dyn Forward>) -> Result<Arc<dyn Forward>> {
        nonempty(node, "node_key")?;
        let old = {
            let mut bindings = self.forwards.write().unwrap();
            if bindings.sealed { return Err(Error::Protocol("forward bindings are sealed".into())); }
            bindings.forwards.insert(node.into(), forward.clone())
        };
        drop(old);
        Ok(forward)
    }
    pub fn forward(&self, node: &str) -> Result<Arc<dyn Forward>> {
        self.forwards
            .read()
            .unwrap()
            .forwards.get(node)
            .cloned()
            .ok_or_else(|| Error::Runtime(format!("no forward registered for {node:?}")))
    }
    pub fn native_snapshot(&self) -> Result<Self> {
        let forwards = self.forwards.read().unwrap().forwards.clone();
        let snapshot = Self { forwards: Arc::new(RwLock::new(Bindings { forwards, sealed: true })) };
        snapshot.execution_contract().require_native_framework("native forward bindings", true).map_err(Error::Protocol)?;
        Ok(snapshot)
    }
    /// Freeze implementation identities before collecting effects. User code
    /// runs after releasing the registry lock and may safely reenter lookup.
    pub fn seal_execution_contract(&self) -> ExecutionContract {
        let forwards = {
            let mut bindings = self.forwards.write().unwrap();
            bindings.sealed = true;
            bindings.forwards.values().cloned().collect::<Vec<_>>()
        };
        forwards.into_iter().fold(ExecutionContract::NATIVE,
            |effects, forward| effects.union(forward.execution_contract()))
    }
    pub fn execution_contract(&self) -> ExecutionContract {
        let (sealed, forwards) = {
            let bindings = self.forwards.read().unwrap();
            (bindings.sealed, bindings.forwards.values().cloned().collect::<Vec<_>>())
        };
        forwards.into_iter().fold(if sealed { ExecutionContract::NATIVE } else { ExecutionContract::UNVERIFIED },
            |effects, forward| effects.union(forward.execution_contract()))
    }
    pub fn require_native_framework(&self, allow_model_compute: bool) -> Result<()> {
        self.seal_execution_contract().require_native_framework("forward registry", allow_model_compute)
            .map_err(Error::Protocol)
    }
    pub fn contains(&self, node: &str) -> bool {
        self.forwards.read().unwrap().forwards.contains_key(node)
    }
    pub fn clear(&self) {
        let removed = std::mem::take(&mut self.forwards.write().unwrap().forwards);
        // Python callback owners and other user destructors may reenter.
        drop(removed);
    }
}

#[cfg(test)]
mod contract_tests {
    use super::*;
    struct Declared { effects: ExecutionContract, registry: Option<ForwardRegistry> }
    impl Forward for Declared {
        fn execution_contract(&self) -> ExecutionContract {
            if let Some(registry) = &self.registry {
                assert!(registry.contains("work"));
                // No registry lock may be held while consulting user code.
                assert!(registry.register("late", Arc::new(Declared { effects: ExecutionContract::NATIVE, registry: None })).is_err());
            }
            self.effects
        }
        fn start(&self, _: ActivationPayload, _: &ForwardInvocation,
            _: &mut (dyn FnMut(Fields) -> Result<()> + Send), _: AsyncEmit) -> Result<ForwardFuture> {
            Ok(Box::pin(async { Ok(()) }))
        }
    }
    #[test]
    fn registry_contract_requires_explicit_freeze_and_blocks_replacement() {
        let registry = ForwardRegistry::new();
        registry.register("work", Arc::new(Declared { effects: ExecutionContract::NATIVE, registry: None })).unwrap();
        assert!(registry.execution_contract().require_native_framework("mutable", false).is_err());
        assert_eq!(registry.seal_execution_contract(), ExecutionContract::NATIVE);
        assert!(registry.register("work", Arc::new(Declared { effects: ExecutionContract::PYTHON_RUNTIME, registry: None })).is_err());
        assert!(registry.register("new", Arc::new(Declared { effects: ExecutionContract::PYTHON_RUNTIME, registry: None })).is_err());
        assert_eq!(registry.execution_contract(), ExecutionContract::NATIVE);
    }
    #[test]
    fn registry_propagates_unknown_python_and_compute_effects_without_locked_callbacks() {
        for effects in [ExecutionContract::UNVERIFIED, ExecutionContract::PYTHON_RUNTIME, ExecutionContract::MODEL_COMPUTE] {
            let registry = ForwardRegistry::new();
            registry.register("work", Arc::new(Declared { effects, registry: Some(registry.clone()) })).unwrap();
            assert_eq!(registry.seal_execution_contract(), effects);
            assert!(registry.require_native_framework(false).is_err());
            assert_eq!(registry.require_native_framework(true).is_ok(), effects == ExecutionContract::MODEL_COMPUTE);
            // Break the deliberately reentrant test owner cycle.
            registry.clear();
        }
    }
}
