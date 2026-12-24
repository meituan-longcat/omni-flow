//! Transfer initialized role resources to the existing context's physical tail.
use super::service::{AdmissionGrant, RoleAdmission};
use crate::execution::GraphCallContext;
use crate::Result;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

/// Register cleanup before acquiring anything. The temporary slot only transfers
/// the original grant/resources to the context finalizer; it owns no lifecycle.
pub(crate) fn initialize_with_cleanup<T: Clone + Send + 'static>(
    context: &Arc<GraphCallContext>,
    admission: &RoleAdmission,
    acquire: impl FnOnce() -> Result<AdmissionGrant>,
    prepare: impl FnOnce(&AdmissionGrant) -> Result<T>,
    after_prepare: impl FnOnce(&AdmissionGrant, &T) -> Result<()>,
    owns_cleanup: bool,
    finish: impl FnOnce(AdmissionGrant, T) -> Pin<Box<dyn Future<Output = Result<()>> + Send>>
        + Send + 'static,
) -> Result<()> {
    let prepared = Arc::new(Mutex::new(None));
    let final_prepared = prepared.clone();
    context.register_async_finalizer(Box::new(move || Box::pin(async move {
        let owned = final_prepared.lock().unwrap().take();
        match owned {
            Some((grant, resources)) => finish(grant, resources).await,
            None => Ok(()),
        }
    })))?;
    let grant = acquire()?;
    if let Err(error) = admission.commit_context(&context.request, grant.generation) {
        admission.release(&context.request, grant.generation);
        return Err(error);
    }
    let resources = match prepare(&grant) {
        Ok(resources) => resources,
        Err(error) => {
            admission.release(&context.request, grant.generation);
            return Err(error);
        }
    };
    *prepared.lock().unwrap() = Some((grant.clone(), resources.clone()));
    if owns_cleanup { context.claim_initialization_cleanup(); }
    // The initialization registration fence prevents physical cleanup from
    // overtaking this transfer. Every subsequent failure uses the same tail.
    after_prepare(&grant, &resources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::{ControlFlowEngine, EngineOptions, ForwardRegistry};
    use crate::graph::{compiler::compile_graph, model::{Dependency, Node, StructuredGraph}};
    use crate::protocol::RequestKey;
    use crate::roles::resources::{ReleasePhase, RequestResourceCoordinator, ResourceRelease, ResourceReleaseFuture};
    use crate::runtime::models::Fields;
    use crate::support::promise::promise;
    use crate::Error;
    use omni_native_runtime::service_abi::ExecutionContract;
    use std::sync::{atomic::{AtomicUsize, Ordering}, mpsc};
    use std::time::Duration;

    struct Backend;
    impl ResourceRelease for Backend {
        fn execution_contract(&self) -> ExecutionContract { ExecutionContract::NATIVE }
        fn native_snapshot(&self) -> Result<Arc<dyn ResourceRelease>> { Ok(Arc::new(Self)) }
        fn begin_release(&self, _: &RequestKey, _: u64, _: ReleasePhase) -> Result<ResourceReleaseFuture> {
            Ok(Box::pin(async { Ok(()) }))
        }
    }
    fn engine() -> ControlFlowEngine {
        let mut model = StructuredGraph::default();
        model.add_graph_call(Node::graph_call("entry", "run", vec![vec![Dependency::external("request")]]));
        ControlFlowEngine::new(Arc::new(compile_graph(&model).unwrap()), ForwardRegistry::new(),
            EngineOptions::default(), None).unwrap()
    }
    fn start(engine: &ControlFlowEngine, request: RequestKey) -> Result<crate::execution::GraphCallHandle> {
        engine.start_graph_call(request, "run", serde_json::json!({"request":1}).as_object().unwrap().clone(), Fields::new())
    }

    #[test]
    fn retired_admission_commit_failure_does_not_prepare_or_finalize() {
        let engine = engine();
        let admission = Arc::new(RoleAdmission::new(1, 1, true));
        let prepared = Arc::new(AtomicUsize::new(0));
        let finalized = Arc::new(AtomicUsize::new(0));
        let (owner, prepare_count, finish_count) = (admission.clone(), prepared.clone(), finalized.clone());
        engine.set_context_initializer(Arc::new(move |context| {
            let count = finish_count.clone();
            initialize_with_cleanup(context, &owner, || {
                let grant = owner.try_admit(&context.request, "run")?;
                // A real retirement races the handoff to the context owner.
                assert!(owner.release(&context.request, grant.generation));
                Ok(grant)
            }, |_| { prepare_count.fetch_add(1, Ordering::SeqCst); Ok(()) },
            |_, _| Ok(()), true,
            move |_, ()| Box::pin(async move { count.fetch_add(1, Ordering::SeqCst); Ok(()) }))
        })).unwrap();
        assert!(start(&engine, RequestKey::new("initialization", "commit-failure").unwrap())
            .err().unwrap().to_string().contains("generation retired"));
        crate::support::task::block_on(engine.close()).unwrap();
        assert_eq!(admission.retained_count(), 0);
        assert_eq!(admission.active_request_count(), 0);
        assert_eq!(prepared.load(Ordering::SeqCst), 0);
        assert_eq!(finalized.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn generation_rejection_releases_committed_admission_without_claiming_mm_cleanup() {
        let engine = engine();
        let admission = Arc::new(RoleAdmission::new(1, 1, true));
        let manager = RequestResourceCoordinator::new(Arc::new(Backend)).unwrap().native_snapshot().unwrap();
        let finalized = Arc::new(AtomicUsize::new(0));
        let (owner, resources, count) = (admission.clone(), manager.clone(), finalized.clone());
        engine.set_context_initializer(Arc::new(move |context| {
            let count = count.clone();
            initialize_with_cleanup(context, &owner,
                || owner.try_admit(&context.request, "run"),
                |_| resources.start_generation(context.request.clone()),
                |_, _| Ok(()), true,
                move |_, _| Box::pin(async move { count.fetch_add(1, Ordering::SeqCst); Ok(()) }))
        })).unwrap();
        assert!(start(&engine, RequestKey::new("initialization", "scope-missing").unwrap())
            .err().unwrap().to_string().contains("scope"));
        crate::support::task::block_on(engine.close()).unwrap();
        assert_eq!(admission.retained_count(), 0);
        assert_eq!(admission.active_request_count(), 0);
        assert_eq!(manager.generation_count(), 0);
        assert_eq!(finalized.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn post_generation_failure_keeps_admission_until_original_physical_cleanup_finishes() {
        let engine = engine();
        let admission = Arc::new(RoleAdmission::new(1, 1, true));
        let manager = RequestResourceCoordinator::new(Arc::new(Backend)).unwrap();
        let (ready, drain) = promise();
        let drain = Arc::new(Mutex::new(Some(drain)));
        let (entered, observed) = mpsc::channel();
        let finalized = Arc::new(AtomicUsize::new(0));
        let (owner, resources, count) = (admission.clone(), manager.clone(), finalized.clone());
        engine.set_context_initializer(Arc::new(move |context| {
            let (owner, resources, count, request, entered, drain) =
                (owner.clone(), resources.clone(), count.clone(), context.request.clone(), entered.clone(), drain.clone());
            let final_owner = owner.clone();
            let final_resources = resources.clone();
            let final_request = request.clone();
            initialize_with_cleanup(context, &owner,
                || owner.try_admit(&request, "run"),
                |_| resources.start_generation(request.clone()),
                |_, _| Err(Error::Runtime("post-generation registration failed".into())), true,
                move |grant, gate| Box::pin(async move {
                    let request = final_request;
                    entered.send(()).unwrap();
                    let physical = drain.lock().unwrap().take().unwrap();
                    physical.await.ok_or_else(|| Error::Runtime("physical owner stopped".into()))?;
                    final_resources.terminal_release(&gate)?.wait().await.unwrap()?;
                    assert!(final_owner.release(&request, grant.generation));
                    count.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                }))
        })).unwrap();
        assert!(start(&engine, RequestKey::new("initialization", "registration-failure").unwrap())
            .err().unwrap().to_string().contains("post-generation"));
        observed.recv_timeout(Duration::from_secs(3)).unwrap();
        assert_eq!(admission.retained_count(), 1);
        assert_eq!(admission.active_request_count(), 1);
        assert_eq!(manager.generation_count(), 1);
        assert_eq!(finalized.load(Ordering::SeqCst), 0);
        ready.resolve(());
        crate::support::task::block_on(engine.close()).unwrap();
        assert_eq!(admission.retained_count(), 0);
        assert_eq!(admission.active_request_count(), 0);
        assert_eq!(manager.generation_count(), 0);
        assert_eq!(finalized.load(Ordering::SeqCst), 1);
    }
}
