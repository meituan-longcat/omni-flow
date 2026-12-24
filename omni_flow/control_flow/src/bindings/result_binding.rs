//! Native graph-call result view. The original handle owns ACK, cancellation,
//! timeout and physical drain; this view owns only business conversion/cache.
use crate::{
    execution::GraphCallHandle,
    protocol::{ResultEnvelope, ResultKind},
    runtime::models::Fields,
    Error, Result,
};
use omni_flow_compute_entry::result_formatter::{Factory, Formatter};
use omni_flow_data_flow_v2::sdk::{
    graph_output,
    output::{self, OutputBridge},
};
use omni_native_runtime::io::StateMutex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
#[derive(Default)]
struct ConvertedResults {
    indices: HashMap<String, usize>,
    values: Vec<Result<ResultEnvelope>>,
}

pub(crate) struct Binding {
    formatter: Arc<Mutex<Formatter>>,
    abandoned: Arc<AtomicBool>,
    fields: Vec<String>,
    terminal_policy: omni_flow_compute_entry::terminal_fields::Policy,
    terminal_values: Mutex<Fields>,
    output: Option<OutputBridge>,
    serial: StateMutex<()>,
    cache: Mutex<ConvertedResults>,
}
fn invalid(value: impl ToString) -> Error {
    Error::Protocol(value.to_string())
}
impl Binding {
    pub(crate) fn new(
        factory: &Factory,
        request: &Fields,
        fields: Vec<String>,
        output: Option<OutputBridge>,
        terminal_policy: omni_flow_compute_entry::terminal_fields::Policy,
    ) -> Result<Self> {
        Ok(Self {
            formatter: Arc::new(Mutex::new(factory.stream(request).map_err(invalid)?)),
            abandoned: Arc::new(AtomicBool::new(false)),
            fields,
            output,
            terminal_policy,
            terminal_values: Mutex::new(Fields::new()),
            serial: StateMutex::new(()),
            cache: Mutex::new(ConvertedResults::default()),
        })
    }
    /// Explicit consumer abandonment does not wait for an active CPU job or
    /// touch graph ownership. A running job clears its state before returning.
    pub(crate) fn abandon(&self) {
        self.abandoned.store(true, Ordering::Release);
        if let Ok(mut formatter) = self.formatter.try_lock() {
            formatter.abort();
        }
        if let Ok(mut values) = self.terminal_values.try_lock() {
            values.clear();
        }
    }
    pub(crate) fn decoder_active(&self) -> bool {
        // Diagnostics never block on a CPU worker holding the formatter lock.
        self.formatter
            .try_lock()
            .map(|formatter| formatter.is_active())
            .unwrap_or(true)
    }
    pub(crate) fn results(&self) -> Vec<ResultEnvelope> {
        self.cache
            .lock()
            .unwrap()
            .values
            .iter()
            .filter_map(|value| value.as_ref().ok().cloned())
            .collect()
    }
    pub(crate) async fn apply(&self, mut event: ResultEnvelope) -> Result<ResultEnvelope> {
        let diagnostic = crate::observability::first_output::FirstOutput::once(
            "result_binding", &event.request,
        );
        let _guard = self.serial.lock_async().await;
        diagnostic.mark("serial_acquired");
        {
            let cache = self.cache.lock().unwrap();
            if let Some(index) = cache.indices.get(&event.result_id) {
                return cache.values[*index].clone();
            }
        }
        let id = event.result_id.clone();
        let result = async {
            if self.abandoned.load(Ordering::Acquire) {
                return Ok(event);
            }
            if event.kind == ResultKind::Error
                || (event.kind == ResultKind::SystemFinish && event.success == Some(false))
            {
                self.abandon();
                return Ok(event);
            }
            // BUSINESS_FINISH may precede the physical graph end, and its
            // summary can repeat generated tokens. Only SYSTEM_FINISH flushes.
            if event.kind == ResultKind::BusinessFinish {
                if self.terminal_policy.fields.is_empty() {
                    return Ok(event);
                }
                let selected = event
                    .data
                    .iter()
                    .filter(|(key, _)| {
                        self.terminal_policy
                            .fields
                            .iter()
                            .any(|rule| rule.name == **key)
                    })
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                let values = self.materialize(&event.request,selected).await?;
                let policy = self.terminal_policy.clone();
                let decoded = omni_native_runtime::task::submit_cpu(move || policy.decode(values))
                    .map_err(invalid)?
                    .await
                    .ok_or_else(|| invalid("terminal payload CPU owner stopped"))?
                    .map_err(invalid)?;
                if self.abandoned.load(Ordering::Acquire) {
                    self.abandon();
                    return Ok(event);
                }
                {
                    let mut values = self.terminal_values.lock().unwrap();
                    if self.abandoned.load(Ordering::Acquire) {
                        values.clear();
                        return Ok(event);
                    }
                    values.extend(decoded);
                }
                let data = Arc::make_mut(&mut event.data);
                for rule in &self.terminal_policy.fields {
                    data.remove(&rule.name);
                }
                return Ok(event);
            }
            let selected = if event.kind == ResultKind::Wait {
                event
                    .data
                    .iter()
                    .filter(|(key, _)| self.fields.contains(key))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect()
            } else {
                Fields::new()
            };
            diagnostic.mark("fields_selected");
            let values = self.materialize(&event.request,selected).await?;
            diagnostic.mark("fields_materialized");
            let formatter = self.formatter.clone();
            let abandoned = self.abandoned.clone();
            let terminal = event.kind == ResultKind::SystemFinish;
            let cpu_diagnostic = diagnostic.clone();
            diagnostic.mark("formatter_queued");
            let converted = omni_native_runtime::task::submit_cpu(move || {
                cpu_diagnostic.mark("formatter_running");
                let mut formatter = formatter.lock().unwrap();
                cpu_diagnostic.mark("formatter_locked");
                if abandoned.load(Ordering::Acquire) {
                    formatter.abort();
                    return Ok(Fields::new());
                }
                let result = if terminal {
                    formatter.finish()
                } else {
                    formatter.wait(values)
                };
                if abandoned.load(Ordering::Acquire) {
                    formatter.abort();
                    return Ok(Fields::new());
                }
                cpu_diagnostic.mark("formatter_finished");
                result
            })
            .map_err(invalid)?
            .await
            .ok_or_else(|| invalid("result formatter CPU owner stopped"))?
            .map_err(invalid)?;
            diagnostic.mark("formatter_resumed");
            if self.abandoned.load(Ordering::Acquire) {
                self.abandon();
                return Ok(event);
            }
            let mut data = Arc::unwrap_or_clone(event.data);
            // Existing media/tensor descriptors retain their original owner.
            // Conversion adds semantic fields without copying unrelated outputs.
            if terminal {
                let retained = std::mem::take(&mut *self.terminal_values.lock().unwrap());
                let mut converted = converted;
                converted.extend(retained.clone());
                if !retained.is_empty() {
                    data.insert("_omni_result_finish".into(), Value::Object(retained));
                }
                data.insert("_omni_result_tail".into(), Value::Object(converted));
            } else {
                for (key, value) in graph_output::fields(converted).map_err(invalid)? {
                    if !self.fields.contains(&key) {
                        data.insert(key, value);
                    }
                }
            }
            event.data = Arc::new(data);
            diagnostic.mark("result_projected");
            Ok(event)
        }
        .await;
        if result.is_err() {
            self.abandon();
        }
        {
            let mut cache = self.cache.lock().unwrap();
            let index = cache.values.len();
            cache.indices.insert(id, index);
            cache.values.push(result.clone());
        }
        diagnostic.mark("result_cached");
        result
    }
    async fn materialize(&self, request:&crate::protocol::RequestKey, fields: Fields) -> Result<Fields> {
        let value = if let Some(output) = &self.output {
            output.for_request(request.gc_id(),Some(request.session_id())).materialize(fields).await.map_err(invalid)?
        } else {
            let plan = output::plan(fields, "cpu").map_err(invalid)?;
            if !plan.reads.is_empty() {
                return Err(invalid(
                    "result conversion requires native MM output service for physical fields",
                ));
            }
            output::finish(plan.fields)
        };
        value
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("result fields must be an object"))
    }
    pub(crate) async fn next(
        &self,
        handle: &GraphCallHandle,
        index: usize,
    ) -> Result<Option<ResultEnvelope>> {
        let event = handle.next_result(index).await.flatten();
        match event {
            Some(event) => match self.apply(event).await {
                Ok(event) => Ok(Some(event)),
                Err(error) => {
                    handle.request_cancel(&error.to_string());
                    Err(error)
                }
            },
            None => Ok(None),
        }
    }
    pub(crate) async fn collect(
        self: &Arc<Self>,
        handle: &GraphCallHandle,
        _drain: bool,
    ) -> Result<Vec<ResultEnvelope>> {
        // Reuse the existing native consumer's ACK, cancellation, failure and
        // physical-drain contract. This adapter never drives a second ledger.
        let consumed = crate::roles::graph_call::consume_graph(
            handle.clone(),
            crate::execution::invocation::CancellationToken::default(),
            Arc::new(Collector {
                binding: self.clone(),
            }),
            None,
        )
        .await;
        if consumed.is_err() {
            self.abandon();
        }
        consumed?;
        // consume_graph intentionally turns cancellation ERROR into the
        // cancellation notification. A handle snapshot still exposes that
        // original terminal outcome; projecting it performs no IO or ACK.
        for event in handle
            .results()
            .into_iter()
            .filter(|event| event.kind == ResultKind::Error)
        {
            self.apply(event).await?;
        }
        Ok(self.results())
    }
}
struct Collector {
    binding: Arc<Binding>,
}
impl crate::roles::graph_call::ResultBinding for Collector {
    fn result(
        &self,
        event: ResultEnvelope,
        _cancel: crate::execution::invocation::CancellationToken,
    ) -> crate::roles::graph_call::OriginFuture<bool> {
        let binding = self.binding.clone();
        Box::pin(async move {
            binding.apply(event).await?;
            Ok(true)
        })
    }
    fn cancelled(&self) -> crate::roles::graph_call::OriginFuture<()> {
        self.binding.abandon();
        Box::pin(async { Ok(()) })
    }
}
pub(crate) struct Consumer {
    pub inner: Arc<dyn crate::roles::graph_call::ResultBinding>,
    pub binding: Arc<Binding>,
}
impl crate::roles::graph_call::ResultBinding for Consumer {
    fn result(
        &self,
        event: ResultEnvelope,
        cancel: crate::execution::invocation::CancellationToken,
    ) -> crate::roles::graph_call::OriginFuture<bool> {
        let inner = self.inner.clone();
        let binding = self.binding.clone();
        Box::pin(async move { inner.result(binding.apply(event).await?, cancel).await })
    }
    fn cancelled(&self) -> crate::roles::graph_call::OriginFuture<()> {
        self.binding.abandon();
        self.inner.cancelled()
    }
}
#[derive(Clone)]
pub(crate) struct Plan {
    factory: Arc<Factory>,
    fields: Vec<String>,
    output: Option<OutputBridge>,
    terminal_policy: omni_flow_compute_entry::terminal_fields::Policy,
}
impl Plan {
    pub(crate) fn execution_contract(&self) -> omni_native_runtime::service_abi::ExecutionContract {
        self.output.as_ref().map_or(omni_native_runtime::service_abi::ExecutionContract::NATIVE,
            |output| output.execution_contract())
    }
    pub(crate) fn new(mut config: Value, output: Option<OutputBridge>) -> Result<Option<Self>> {
        let terminal = config
            .as_object_mut()
            .ok_or_else(|| invalid("result config must be an object"))?
            .remove("terminal_fields")
            .unwrap_or_else(|| serde_json::json!([]));
        let terminal_policy = omni_flow_compute_entry::terminal_fields::Policy::new(
            serde_json::from_value(terminal).map_err(invalid)?,
        )
        .map_err(invalid)?;
        let config: omni_flow_compute_entry::result_formatter::Config =
            serde_json::from_value(config).map_err(invalid)?;
        if !config.decode_text && terminal_policy.fields.is_empty() {
            return Ok(None);
        }
        let fields = config
            .codecs
            .iter()
            .map(|codec| codec.token_ids_field.clone())
            .chain(["usage".into(), "finish_reason".into()])
            .collect();
        Ok(Some(Self {
            factory: Arc::new(Factory::new(config).map_err(invalid)?),
            fields,
            output,
            terminal_policy,
        }))
    }
    pub(crate) fn bind(&self, request: &Fields) -> Result<Arc<Binding>> {
        Ok(Arc::new(Binding::new(
            &self.factory,
            request,
            self.fields.clone(),
            self.output.clone(),
            self.terminal_policy.clone(),
        )?))
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        self.binding.abandon();
    }
}
