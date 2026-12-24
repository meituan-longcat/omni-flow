//! Explicit blocking fault injection for transport regression tests only.
//! Execution-to-transport ownership and physical completion contract.
use crate::execution::engine::{ContextInitialization, GraphCallContext};
use crate::execution::registry::ForwardFuture;
use crate::protocol::*;
use crate::{Error, Result};
use std::{pin::Pin, sync::Arc};

/// Remote ownership is explicit: ACK admits an envelope; work settlement is
/// returned later by receive_work after the destination's physical drain.
pub trait FaultTransport: Send + Sync + 'static {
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
    fn destination(&self, request: &RequestKey, target: &str) -> Result<String>;
    /// Native routing suspends on discovery IO. Custom synchronous transports
    /// retain the explicit callback worker contract.
    fn start_destination(&self, _request: RequestKey, _target: String)
        -> Option<Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>>> { None }

    fn deliver(&self, event: Event, target: &str, work_id: &str) -> Result<()>;
    /// Optional evented delivery. Synchronous native SDKs keep their fixed
    /// blocking-worker boundary; async SDKs expose physical completion here.
    fn start_delivery(
        &self,
        _event: Event,
        _target: String,
        _work_id: Option<String>,
        _context: Arc<GraphCallContext>,
    ) -> Option<ForwardFuture> {
        None
    }
    fn deliver_local(
        &self,
        event: Event,
        target: &str,
        context: &Arc<GraphCallContext>,
    ) -> Result<()> {
        context.receive(event, target)
    }
    fn publish_result(&self, event: ResultEnvelope) -> Result<()>;
    fn start_publish_result(&self, _event: ResultEnvelope) -> Option<ForwardFuture> {
        None
    }
    fn publish_work(&self, event: WorkBatch) -> Result<()>;
    fn start_publish_work(&self, _event: WorkBatch) -> Option<ForwardFuture> { None }
    fn flush(&self, request: &RequestKey) -> Result<()>;
    fn start_flush(&self, _request: RequestKey) -> Option<ForwardFuture> { None }
    fn flush_remote_retirement(&self, request: &RequestKey) -> Result<()> { self.flush(request) }
    fn start_flush_remote_retirement(&self, request: RequestKey) -> Option<ForwardFuture> {
        self.start_flush(request)
    }
    fn fence(&self, request: &RequestKey, status: TerminalStatus, reason: &str) -> Result<()>;
    /// Evented fence fanout retains every physical ACK until all participants
    /// finish. A participant may need another participant's fence to drain.
    fn start_fence(
        &self,
        _request: RequestKey,
        _status: TerminalStatus,
        _reason: String,
    ) -> Option<ForwardFuture> {
        None
    }
    /// Optional ingress hook, matching Python transports without this hook.
    fn begin_closing(&self, _request: &RequestKey, _status: TerminalStatus) -> Result<()> {
        Ok(())
    }
    fn start_begin_closing(&self, _request: RequestKey, _status: TerminalStatus) -> Option<ForwardFuture> { None }
    fn mark_terminal(&self, request: &RequestKey, status: TerminalStatus) -> Result<()>;
    fn start_mark_terminal(&self, _request: RequestKey, _status: TerminalStatus) -> Option<ForwardFuture> { None }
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

fn fault<T: Send + 'static>(operation: impl FnOnce() -> Result<T> + Send + 'static) -> Pin<Box<dyn std::future::Future<Output=Result<T>> + Send>> {
    let (ready, done) = crate::support::promise::promise();
    std::thread::spawn(move || ready.resolve(std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation))
        .unwrap_or_else(|_| Err(Error::Runtime("injected transport callback panicked".into())))));
    Box::pin(async move {done.await.unwrap_or_else(||Err(Error::Runtime("fault fixture stopped".into())))})
}
impl<T: FaultTransport> crate::execution::transport::ExecutionTransport for T {
    fn register_origin(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<()> { FaultTransport::register_origin(self, context, graph_id) }
    fn register_remote(&self, context: &Arc<GraphCallContext>, graph_id: &str) -> Result<()>  { FaultTransport::register_remote(self, context, graph_id) }
    fn context_registration(self: Arc<Self>, graph_id: String) -> ContextInitialization  { FaultTransport::context_registration(self, graph_id) }










    fn publish_terminal_status(
        &self,
        request: &RequestKey,
        status: TerminalStatus,
    ) -> Result<()>  { FaultTransport::publish_terminal_status(self, request, status) }
    fn discard_request_handlers(&self, request: &RequestKey) -> Result<()>  { FaultTransport::discard_request_handlers(self, request) }
    fn cleanup_request(&self, request: &RequestKey) -> Result<()>  { FaultTransport::cleanup_request(self, request) }
    fn abort_registration(&self, context: &Arc<GraphCallContext>) -> Result<()>  { FaultTransport::abort_registration(self, context) }
    fn begin_remote_retirement(
        &self,
        request: &RequestKey,
    ) -> Result<Option<crate::transport::lifecycle::RetirementLease>>  { FaultTransport::begin_remote_retirement(self, request) }
    fn finish_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&crate::transport::lifecycle::RetirementLease>,
    ) -> Result<()>  { FaultTransport::finish_remote_retirement(self, request, lease) }
    fn abort_remote_retirement(
        &self,
        request: &RequestKey,
        lease: Option<&crate::transport::lifecycle::RetirementLease>,
    )  { FaultTransport::abort_remote_retirement(self, request, lease) }
    fn is_delivery_rejected(&self, error: &Error) -> bool  { FaultTransport::is_delivery_rejected(self, error) }
    fn start_destination(self: Arc<Self>, request: RequestKey, target: String) -> Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>> {
        if let Some(operation) = FaultTransport::start_destination(&*self, request.clone(), target.clone()) { return operation; }
        fault(move || { FaultTransport::destination(&*self, &request, &target) })
    }
    fn start_delivery(self: Arc<Self>, event: Event, target: String, work_id: Option<String>, context: Arc<GraphCallContext>) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_delivery(&*self, event.clone(), target.clone(), work_id.clone(), context.clone()) { return operation; }
        fault(move || { match work_id {Some(work) => FaultTransport::deliver(&*self, event, &target, &work), None => FaultTransport::deliver_local(&*self, event, &target, &context)} })
    }
    fn start_publish_result(self: Arc<Self>, event: ResultEnvelope) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_publish_result(&*self, event.clone()) { return operation; }
        fault(move || { FaultTransport::publish_result(&*self, event) })
    }
    fn start_publish_work(self: Arc<Self>, event: WorkBatch) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_publish_work(&*self, event.clone()) { return operation; }
        fault(move || { FaultTransport::publish_work(&*self, event) })
    }
    fn start_flush(self: Arc<Self>, request: RequestKey) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_flush(&*self, request.clone()) { return operation; }
        fault(move || { FaultTransport::flush(&*self, &request) })
    }
    fn start_flush_remote_retirement(self: Arc<Self>, request: RequestKey) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_flush_remote_retirement(&*self, request.clone()) { return operation; }
        fault(move || { FaultTransport::flush_remote_retirement(&*self, &request) })
    }
    fn start_fence(self: Arc<Self>, request: RequestKey, status: TerminalStatus, reason: String) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_fence(&*self, request.clone(), status, reason.clone()) { return operation; }
        fault(move || { FaultTransport::fence(&*self, &request, status, &reason) })
    }
    fn start_begin_closing(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_begin_closing(&*self, request.clone(), status) { return operation; }
        fault(move || { FaultTransport::begin_closing(&*self, &request, status) })
    }
    fn start_mark_terminal(self: Arc<Self>, request: RequestKey, status: TerminalStatus) -> ForwardFuture {
        if let Some(operation) = FaultTransport::start_mark_terminal(&*self, request.clone(), status) { return operation; }
        fault(move || { FaultTransport::mark_terminal(&*self, &request, status) })
    }
}
