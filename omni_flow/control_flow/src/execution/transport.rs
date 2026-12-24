//! Execution-to-transport ownership and physical completion contract.
use super::engine::{ContextInitialization, GraphCallContext};
use super::registry::ForwardFuture;
use crate::protocol::*;
use crate::{Error, Result};
use std::{pin::Pin, sync::Arc};

/// Remote ownership is explicit: ACK admits an envelope; work settlement is
/// returned later by receive_work after the destination's physical drain.
pub trait ExecutionTransport: Send + Sync + 'static {
    fn native_snapshot(self: Arc<Self>) -> Result<Arc<dyn ExecutionTransport>> {
        Err(Error::Protocol("execution transport cannot export native bindings".into()))
    }
    /// Include routing, registration, payload and downstream IO providers.
    fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn register_origin(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<()>;
    fn register_remote(&self, _context: &Arc<GraphCallContext>, _graph_id: &str) -> Result<()> {
        Ok(())
    }
    /// Snapshot the complete registration operation before choosing its executor.
    /// Unknown transports retain the worker boundary; native implementations must
    /// capture every mutable business hook and never acquire the GIL when Native.
    fn context_registration(self: Arc<Self>, graph_id: String) -> ContextInitialization {
        ContextInitialization::Worker(Arc::new(move |context| {
            if context.remote { self.register_remote(context, &graph_id) }
            else { self.register_origin(context, &graph_id) }
        }))
    }

    /// Routing and all IO return an owned physical-completion Future.
    fn start_destination(self: Arc<Self>, request: RequestKey, target: String) -> Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>>;


    /// Field affinity must also select among co-located role replicas.
    fn requires_destination_selection(&self,_target:&str)->bool {false}

    /// Native field routing may fan control out to multiple physical DPs.
    fn start_destinations(self: Arc<Self>, event: Event, target: String)
        -> Pin<Box<dyn std::future::Future<Output = Result<Vec<String>>> + Send>> {
        Box::pin(async move {Ok(vec![self.start_destination(event.request().clone(),target).await?])})
    }

    /// True when `start_route_metadata` may modify `DataEvent` metadata for `target`.
    fn has_route_metadata(&self, _target: &str) -> bool {
        true
    }
    /// Upstream-owned routing metadata. This is a declaration of potential
    /// consumers, never permission to allocate or release their resources.
    fn start_route_metadata(self:Arc<Self>,event:Event,_target:String)
        -> Pin<Box<dyn std::future::Future<Output=Result<Event>>+Send>> {
        Box::pin(async move {Ok(event)})
    }

    /// Synchronous single-destination fast path for cached replicas; returns
    /// `None` when asynchronous resolution or fanout is required.
    fn try_resolve_destination_sync(
        &self,
        _event: &Event,
        _target: &str,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        Ok(None)
    }
    /// Synchronous single-destination fast path with optional route-table
    /// recording control. Callers resolving a batch of events for the same
    /// request can record the resolved `(target, address)` once and skip
    /// redundant per-item route-table locking for repeated destinations.
    fn try_resolve_destination_sync_batched(
        &self,
        event: &Event,
        target: &str,
        _already_recorded: &mut std::collections::HashSet<(String, String)>,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        self.try_resolve_destination_sync(event, target)
    }
    /// Batch-scoped single-replica fast-path resolver: caches verified single
    /// replica lookup across events targeting the same input-routed node while
    /// still validating every event's affinity key and recording the route once.
    fn try_resolve_destination_sync_cached(
        &self,
        event: &Event,
        target: &str,
        _already_recorded: &mut std::collections::HashSet<(String, String)>,
        _single_replica_cache: &mut std::collections::HashMap<
            String,
            Option<(String, crate::transport::Endpoint, Option<String>)>,
        >,
    ) -> Result<Option<(String, crate::transport::Endpoint)>> {
        self.try_resolve_destination_sync(event, target)
    }
    /// Optional typed destination resolution that carries both the canonical
    /// serialized address (for work_id compatibility) and the parsed Endpoint
    /// so delivery avoids re-parsing JSON on every frame.
    fn start_resolved_destinations(
        self: Arc<Self>,
        event: Event,
        target: String,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<Vec<(String, Option<crate::transport::Endpoint>)>>> + Send>> {
        Box::pin(async move {
            Ok(self
                .start_destinations(event, target)
                .await?
                .into_iter()
                .map(|address| (address, None))
                .collect())
        })
    }
    /// True when `endpoint` belongs to the same process as the origin owner
    /// for `request` (so work ownership can be piggybacked directly on a
    /// DataEvent sent to that endpoint without a separate WorkBatch RPC).
    fn is_origin_endpoint(&self, _request: &RequestKey, _endpoint: &crate::transport::Endpoint) -> bool {
        false
    }
    /// Register newly announced remote work destinations discovered via an
    /// inline `WorkBatch` delivered to the origin process.
    fn register_work_destinations(&self, _request: &RequestKey, _opened: &[String]) -> Result<()> {
        Ok(())
    }

    /// Delivery owns its physical completion; no synchronous fallback exists.
    fn start_delivery(self: Arc<Self>, event: Event, target: String, work_id: Option<String>, context: Arc<GraphCallContext>) -> ForwardFuture;

    /// Delivery with an already-resolved destination Endpoint, avoiding
    /// `prepared_endpoint(&work_id)` JSON deserialization on hot paths.
    fn start_delivery_resolved(
        self: Arc<Self>,
        event: Event,
        target: String,
        work_id: Option<String>,
        _endpoint: Option<crate::transport::Endpoint>,
        context: Arc<GraphCallContext>,
    ) -> ForwardFuture {
        self.start_delivery(event, target, work_id, context)
    }


    fn start_publish_result(self: Arc<Self>, event: ResultEnvelope) -> ForwardFuture;

    fn start_publish_work(self: Arc<Self>, event: WorkBatch) -> ForwardFuture;

    fn start_flush(self: Arc<Self>, request: RequestKey) -> ForwardFuture;

    fn start_flush_remote_retirement(self: Arc<Self>, request: RequestKey) -> ForwardFuture;

    /// Evented fence fanout retains every physical ACK until all participants
    /// finish. A participant may need another participant's fence to drain.
    fn start_fence(self: Arc<Self>, request: RequestKey, status: TerminalStatus, reason: String) -> ForwardFuture;
    /// Optional ingress hook, matching Python transports without this hook.

    fn start_begin_closing(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> ForwardFuture;

    fn start_mark_terminal(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> ForwardFuture;
    fn publish_terminal_status(
        &self,
        _request: &RequestKey,
        _status: TerminalStatus,
    ) -> Result<()> {
        Ok(())
    }
    /// Remove business handlers after public final ACK, retaining the owner
    /// result handler until resource finalizers and request retirement finish.
    fn discard_request_handlers(&self, _request: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn cleanup_request(&self, _request: &RequestKey) -> Result<()> {
        Ok(())
    }
    fn abort_registration(&self, _context: &Arc<GraphCallContext>) -> Result<()> {
        Ok(())
    }
    fn begin_remote_retirement(
        &self,
        _request: &RequestKey,
    ) -> Result<Option<crate::transport::lifecycle::RetirementLease>> {
        Ok(None)
    }
    fn finish_remote_retirement(
        &self,
        _request: &RequestKey,
        _lease: Option<&crate::transport::lifecycle::RetirementLease>,
    ) -> Result<()> {
        Ok(())
    }
    fn abort_remote_retirement(
        &self,
        _request: &RequestKey,
        _lease: Option<&crate::transport::lifecycle::RetirementLease>,
    ) {
    }
    fn is_delivery_rejected(&self, error: &Error) -> bool {
        matches!(
            error,
            Error::ResourceBusy(_)
                | Error::RpcBusy(_)
                | Error::DeliveryRejected(_)
                | Error::Settled
        )
    }
}
